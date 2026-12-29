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
import sys
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

from winnow.fs._compare import LeaveOut
from winnow.fs._tree_removal import remove_tree

_LONGEST_NAME = 255


class NameTakenError(FileExistsError):
    """Raised when something that is not ours sits on the name for a new copy."""


@contextlib.contextmanager
def _claim(path: Path) -> Iterator[None]:
    """Tell a name that was taken apart from every later failure of the copy."""
    try:
        yield
    except FileExistsError as error:
        raise NameTakenError(error.errno, error.strerror, os.fspath(path)) from error


def _copy_file(source: Path, destination: Path) -> None:
    """Copy one file to a new name with the system's fast copy."""
    os.lstat(source)  # A source that is gone leaves no empty file behind.
    with _claim(destination):
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        os.close(os.open(destination, flags, stat.S_IRUSR | stat.S_IWUSR))
    shutil.copy2(source, destination, follow_symlinks=False)


def _is_system_companion(path: str) -> bool:
    """Return whether macOS made this "._" file for the file copied before it.

    It does so on disks without extended attributes, such as exFAT. Its stored name
    is then exactly the one asked for. Another spelling belongs to another file.
    """
    if sys.platform != "darwin" or not os.path.basename(path).startswith("._"):
        return False
    import fcntl  # Windows has no such module.

    try:
        opened = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        is_file = stat.S_ISREG(os.fstat(opened).st_mode)
        stored = fcntl.fcntl(opened, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0")
    finally:
        os.close(opened)
    names = (os.path.basename(os.fsdecode(stored)), os.path.basename(path))
    return is_file and len({unicodedata.normalize("NFD", n) for n in names}) == 1


def _copy_nested_file(source: str, destination: str) -> None:
    """Copy a file inside a folder that is ours, never over another file of it."""
    try:
        _copy_file(Path(source), Path(destination))
    except NameTakenError:
        if not _is_system_companion(destination):
            raise
        shutil.copy2(source, destination, follow_symlinks=False)


def copy_path(
    *,
    source: Path,
    destination: Path,
    leave_out: LeaveOut | None = None,
) -> None:
    """Copy a file, directory, or symlink to a new name, preserving metadata.

    Mode and timestamps are preserved via ``copy2``/``copytree``; file
    ownership is not.

    Args:
        source: Entry to copy.
        destination: Path of the copy. It is created here and never replaced.
        leave_out: Picks the entries beneath a directory that are not copied.

    Raises:
        NameTakenError: When ``destination`` exists. Whatever is there is not ours.
            After any other error, what is left there is.
    """
    if source.is_symlink():
        with _claim(destination):
            os.symlink(os.readlink(source), destination)
        shutil.copystat(source, destination, follow_symlinks=False)
        return
    if source.is_dir():
        # Only the top folder raises this itself. copytree collects what goes wrong
        # below it, such as two names that differ only in case, as shutil.Error.
        with _claim(destination):
            shutil.copytree(
                source,
                destination,
                symlinks=True,
                ignore=leave_out,
                copy_function=_copy_nested_file,
            )
        return
    _copy_file(source, destination)


def private_name(path: Path, suffix: str) -> Path:
    """Return a unique hidden name of ours beside a path, cut to a legal length.

    Args:
        path: Path the name should sit beside and resemble.
        suffix: Ending that tells what the name is for.

    Returns:
        Hidden sibling path.
    """
    ending = f".{uuid4().hex}{suffix}"
    room = _LONGEST_NAME - 1 - len(ending)
    start = os.fsencode(path.name)[:room].decode(errors="ignore")
    return path.parent / f".{start}{ending}"


def path_exists(path: Path) -> bool:
    """Return whether a path exists, including broken symlinks."""
    # One look: a link that arrives between two would be missed by both.
    return os.path.lexists(path)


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
        candidate = private_name(path, ".tmp")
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
        with contextlib.suppress(OSError):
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
