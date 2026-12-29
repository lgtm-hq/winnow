"""Shared low-level filesystem path helpers.

These utilities are shared infrastructure used by both :mod:`winnow.fs.backup`
and :mod:`winnow.fs.transaction`. Keeping them in one dedicated module gives
both callers a single stable import location instead of reaching across modules
for private helpers.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from winnow.fs._compare import Identity, LeaveOut, entry_identity
from winnow.fs._tree_removal import remove_tree

_ACTIVE_SLOT: ContextVar[TemporarySlot | None] = ContextVar(
    "_ACTIVE_SLOT", default=None
)


@dataclass(slots=True)
class TemporarySlot:
    """Tracks whether this step exclusively created a temporary path."""

    path: Path
    state: str = "uncreated"
    identity: Identity | None = None

    @contextlib.contextmanager
    def track(self) -> Iterator[None]:
        """Activate ownership tracking while copying into ``path``."""
        self.state, token = "unknown", _ACTIVE_SLOT.set(self)
        try:
            yield
        except FileExistsError:
            self.state = "uncreated" if self.state == "unknown" else self.state
            raise
        finally:
            _ACTIVE_SLOT.reset(token)

    def is_owned(self) -> bool:
        """Return whether ``path`` belongs to this step and may be removed."""
        if self.state == "created":
            return self.identity is None or entry_identity(self.path) == self.identity
        return self.state == "unknown"


def _mark_created(path: Path, identity: Identity | None) -> None:
    """Record exclusive creation on the active slot when ``path`` matches."""
    if (slot := _ACTIVE_SLOT.get()) is not None and slot.path == path:
        slot.state, slot.identity = "created", identity


def _copy_file_exclusive(source: Path | str, destination: Path | str) -> None:
    """Copy one regular file exclusively without following or overwriting."""
    nf = getattr(os, "O_NOFOLLOW", 0)
    src_fd = os.open(source, os.O_RDONLY | nf)
    try:
        dst_fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | nf, 0o600)
    except BaseException:
        os.close(src_fd)
        raise
    with os.fdopen(src_fd, "rb") as sf, os.fdopen(dst_fd, "wb") as df:
        st = os.fstat(dst_fd)
        _mark_created(
            Path(destination), (st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode))
        )
        shutil.copyfileobj(sf, df)
    shutil.copystat(source, destination, follow_symlinks=False)


def copy_path(
    *,
    source: Path,
    destination: Path,
    leave_out: LeaveOut | None = None,
) -> None:
    """Copy a file, directory, or symlink exclusively, preserving metadata."""
    slot = _ACTIVE_SLOT.get()
    if slot is not None and slot.path == destination and slot.state == "unknown":
        slot.state = "uncreated"
    if source.is_symlink():
        os.symlink(os.readlink(source), destination)
        _mark_created(destination, entry_identity(destination))
        shutil.copystat(source, destination, follow_symlinks=False)
        return
    if source.is_dir():
        os.mkdir(destination, 0o700)
        _mark_created(destination, entry_identity(destination))
        shutil.copytree(
            source,
            destination,
            symlinks=True,
            ignore=leave_out,
            copy_function=_copy_file_exclusive,
            dirs_exist_ok=True,
        )
        return
    _copy_file_exclusive(source, destination)


def path_exists(path: Path) -> bool:
    """Return whether a path exists, including broken symlinks."""
    return path.exists() or path.is_symlink()


def missing_directories(path: Path) -> list[Path]:
    """Return missing directories from highest parent to leaf.

    Args:
        path: Directory path whose missing ancestors should be collected.

    Returns:
        Missing directories ordered so they can be created top-down.
    """
    missing_paths: list[Path] = []
    cursor = path
    while not path_exists(cursor):
        missing_paths.append(cursor)
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent
    missing_paths.reverse()
    return missing_paths


def remove_path(path: Path) -> None:
    """Remove a file, directory, or symlink path.

    A copy of a read-only directory is read-only too, and has to be made writable
    before anything in it can be removed. If that does not help, the directories
    that are left get their modes back.
    """
    if not path.is_dir() or path.is_symlink():
        path.unlink()
        return
    try:
        remove_tree(path)
    except PermissionError:
        modes: list[tuple[str, int]] = []

        def unlock(folder: str) -> None:
            """Open a folder to its owner, and note the mode it had."""
            modes.append((folder, os.stat(folder).st_mode))
            os.chmod(folder, stat.S_IRWXU)

        try:
            # Each folder is opened before the walk lists it.
            unlock(str(path))
            for folder, names, _ in os.walk(path):
                for name in names:
                    child = os.path.join(folder, name)
                    if not os.path.islink(child):
                        unlock(child)
            remove_tree(path)
        except OSError:
            for folder, mode in reversed(modes):
                with contextlib.suppress(OSError):
                    os.chmod(folder, stat.S_IMODE(mode))
            raise


def temporary_path(path: Path) -> Path:
    """Return a unique staging path next to a destination path.

    Args:
        path: Destination path the staging path should sit beside.

    Returns:
        Hidden sibling path that does not already exist.
    """
    while True:
        candidate = path.parent / f".{path.name}.{uuid4().hex}.tmp"
        if not path_exists(candidate):
            return candidate


def sync_path(path: Path) -> None:
    """Flush a staged file or directory tree to stable storage, best effort.

    Called on staged content before an atomic replace so a crash cannot leave
    a successfully renamed destination with unwritten data. Directory trees are
    synced file by file, then their directory entries are fsynced bottom-up
    (deepest first) before the staged root directory, so the tree structure is
    durable and not just the file contents; symlinks need no syncing.
    """
    if path.is_symlink():
        return
    if path.is_file():
        _sync_file(path)
        return
    if path.is_dir():
        nested_directories: list[Path] = []
        for child in sorted(path.rglob("*")):
            if child.is_symlink():
                continue
            if child.is_file():
                _sync_file(child)
            elif child.is_dir():
                nested_directories.append(child)
        for directory in sorted(
            nested_directories,
            key=lambda entry: len(entry.parts),
            reverse=True,
        ):
            sync_directory(directory)
        sync_directory(path)


def sync_directory(path: Path) -> None:
    """Flush a directory entry so renames inside it are durable, best effort.

    POSIX requires fsyncing the parent directory for a rename to be durable.
    Platforms that cannot open directories for reading (e.g. Windows) are
    skipped silently.
    """
    try:
        directory_fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(directory_fd)
    except OSError:  # pragma: no cover - platform-specific
        pass
    finally:
        os.close(directory_fd)


def _sync_file(path: Path) -> None:
    """Flush one regular file's contents to stable storage, best effort."""
    try:
        file_fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - permission-specific
        return
    try:
        os.fsync(file_fd)
    except OSError:  # pragma: no cover - platform-specific
        pass
    finally:
        os.close(file_fd)
