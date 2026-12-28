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
from pathlib import Path
from uuid import uuid4

from winnow.fs._compare import LeaveOut
from winnow.fs._tree_removal import remove_tree


def copy_path(
    *,
    source: Path,
    destination: Path,
    leave_out: LeaveOut | None = None,
) -> None:
    """Copy a file, directory, or symlink preserving metadata.

    Mode and timestamps are preserved via ``copy2``/``copytree``; file
    ownership is not.

    Args:
        source: Entry to copy.
        destination: Path of the copy.
        leave_out: Picks the entries beneath a directory that are not copied.
    """
    if source.is_dir() and not source.is_symlink():
        shutil.copytree(source, destination, symlinks=True, ignore=leave_out)
        return
    shutil.copy2(source, destination, follow_symlinks=False)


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
