"""Rollback primitives that never lose a version of a file.

A rollback runs after other code had a chance to touch the same paths, so a name
alone proves nothing about what is stored there. Every helper here follows the
same rules:

- An entry is published only into a vacant slot, never over an occupant.
- An entry leaves a contested path by an atomic rename to a private name, and is
  checked again under that name, so the check and its effect cannot be split.
- An entry is deleted only while its bytes are proven to exist elsewhere.
- Whatever cannot be finished stays on disk and is named in a
  :class:`RecoveryReport`, which becomes a
  :class:`~winnow.fs.errors.FileSystemRecoveryError`.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from winnow.fs._path_ops import remove_path
from winnow.fs.errors import FileSystemRecoveryError

EntryCheck = Callable[[Path], bool]

# No longer than the ".tmp" staging suffix, so a file name that could be staged
# can always be moved aside as well.
_RECOVERY_SUFFIX = ".rec"
_COMPARE_CHUNK_BYTES = 1024 * 1024


@dataclass(slots=True)
class RecoveryReport:
    """Problems met during a rollback and the paths that still hold data.

    Attributes:
        problems: Human-readable description of each unfinished step.
        retained: Existing paths involved in those steps, without duplicates.
    """

    problems: list[str] = field(default_factory=list)
    retained: list[Path] = field(default_factory=list)

    def add(
        self,
        problem: str,
        *paths: Path,
        error: Exception | None = None,
    ) -> None:
        """Record an unfinished step and the paths it leaves behind.

        Args:
            problem: Description of what could not be done.
            *paths: Paths affected by the problem.
            error: Underlying failure, if any.
        """
        self.problems.append(problem if error is None else f"{problem}: {error}")
        self.retain(*paths)

    def retain(self, *paths: Path) -> None:
        """Record paths that still hold data, skipping absent ones.

        Args:
            *paths: Paths to record.
        """
        for path in paths:
            if path not in self.retained and entry_present(path):
                self.retained.append(path)

    def to_error(
        self,
        message: str,
        *,
        operation: str,
        file_path: Path,
        details: Mapping[str, object] | None = None,
    ) -> FileSystemRecoveryError:
        """Build the structured error describing this report.

        Args:
            message: Error message.
            operation: Name of the operation being recovered.
            file_path: Path the operation was applied to.
            details: Additional structured metadata.

        Returns:
            Error naming every problem and retained path.
        """
        return FileSystemRecoveryError(
            message,
            operation=operation,
            file_path=file_path,
            retained_paths=self.retained,
            details={**(details or {}), "problems": list(self.problems)},
        )


def entry_present(path: Path) -> bool:
    """Return whether a path may hold an entry, broken symlinks included.

    Args:
        path: Path to inspect.

    Returns:
        ``False`` only when the path is known to be vacant. A path that cannot
        be inspected counts as present.
    """
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return True


def metadata_fingerprint(path: Path) -> str | None:
    """Return a cheap fingerprint of an entry that renames do not change.

    Covers entry kinds, names, symlink targets, and file sizes and modification
    times. File contents are not read. Inode numbers are left out because an
    earlier rollback step may have restored the entry from a staged copy.

    Args:
        path: File, directory, or symlink to describe.

    Returns:
        Hex digest, or ``None`` when the path itself cannot be inspected.
    """
    digest = hashlib.sha256()
    pending = [(path, "")]
    while pending:
        current, relative = pending.pop()
        try:
            detail, names = _describe_entry(current)
        except OSError:
            if current == path:
                return None
            detail, names = "uninspectable", []
        digest.update(repr((relative, detail)).encode("utf-8", "backslashreplace"))
        pending.extend((current / name, f"{relative}/{name}") for name in names)
    return digest.hexdigest()


def same_content(left: Path, right: Path) -> bool:
    """Return whether two entries are proven to hold the same bytes.

    Args:
        left: First file, directory, or symlink.
        right: Second file, directory, or symlink.

    Returns:
        ``True`` only when kinds, names, symlink targets, and file bytes all
        match. Anything unreadable counts as different.
    """
    pending = [(left, right)]
    try:
        while pending:
            first, second = pending.pop()
            kind = stat.S_IFMT(first.lstat().st_mode)
            if kind != stat.S_IFMT(second.lstat().st_mode):
                return False
            if kind == stat.S_IFDIR:
                names = sorted(os.listdir(first))
                if names != sorted(os.listdir(second)):
                    return False
                pending.extend((first / name, second / name) for name in names)
            elif kind == stat.S_IFLNK:
                if first.readlink() != second.readlink():
                    return False
            elif kind != stat.S_IFREG or not _same_bytes(first, second):
                return False
    except OSError:
        return False
    return True


def claim_entry(
    path: Path,
    *,
    matches: EntryCheck,
    report: RecoveryReport,
) -> Path | None:
    """Move an entry to a private name, provided it is the expected one.

    Args:
        path: Contested path to vacate.
        matches: Check that an entry is the expected one. It runs before the
            entry is touched and again under the private name.
        report: Report that receives any conflict.

    Returns:
        Private path now holding the entry, or ``None`` when ``path`` could not
        be vacated. An unexpected entry is left at, or returned to, ``path``.
    """
    if not matches(path):
        report.add(f"left a changed entry in place at {path}", path)
        return None
    try:
        held = _move_aside(path)
    except OSError as error:
        report.add(f"could not move {path} aside", path, error=error)
        return None
    if matches(held):
        return held
    restore_entry(held, path, report=report)
    report.add(f"kept an entry that appeared at {path} during recovery", path)
    return None


def restore_entry(staged: Path, target: Path, *, report: RecoveryReport) -> bool:
    """Move a privately named entry to its target if the target is vacant.

    Args:
        staged: Private path holding the entry.
        target: Path the entry belongs at.
        report: Report that receives any conflict.

    Returns:
        Whether the entry is now at ``target`` alone. Otherwise the staged
        entry and any occupant of ``target`` both stay where they are.
    """
    if not entry_present(staged):
        report.add(f"staged entry for {target} is missing: {staged}", target)
        return False
    try:
        _publish_exclusive(staged=staged, target=target)
    except OSError as error:
        report.add(f"could not restore {target}", target, staged, error=error)
        return False
    return True


def discard_duplicate(path: Path, *, of: Path, report: RecoveryReport) -> bool:
    """Delete a private copy once its bytes are proven to exist elsewhere.

    Args:
        path: Private copy to delete.
        of: Entry that must hold the same bytes.
        report: Report that receives any conflict.

    Returns:
        Whether the copy was deleted.
    """
    if not same_content(path, of):
        report.add(f"kept {path}, which differs from {of}", path, of)
        return False
    try:
        remove_path(path)
    except (OSError, shutil.Error) as error:
        report.add(f"could not remove duplicate {path}", path, of, error=error)
        return False
    return True


def holds_retained_path(target: Path, retained: Iterable[Path]) -> bool:
    """Return whether clearing a target would remove a retained path.

    Entries are compared by identity, so symlinked parents, relative paths, and
    case-insensitive names cannot hide an overlap.

    Args:
        target: Path a rollback step is about to clear.
        retained: Paths that hold data an earlier step could not restore.

    Returns:
        Whether the target is, or contains, a retained path.
    """
    try:
        target_stat = target.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    for path in retained:
        located = Path(os.path.realpath(path.parent)) / path.name
        for candidate in (located, *located.parents):
            with contextlib.suppress(OSError):
                if os.path.samestat(candidate.lstat(), target_stat):
                    return True
    return False


def _describe_entry(path: Path) -> tuple[str, list[str]]:
    """Return fingerprint details and child names for one entry."""
    info = path.lstat()
    if stat.S_ISDIR(info.st_mode):
        try:
            return "directory", sorted(os.listdir(path))
        except PermissionError:
            return "unreadable directory", []
    if stat.S_ISLNK(info.st_mode):
        return f"symlink {path.readlink()}", []
    kind = stat.S_IFMT(info.st_mode)
    return f"{kind} {info.st_size} {info.st_mtime_ns}", []


def _same_bytes(left: Path, right: Path) -> bool:
    """Return whether two regular files hold the same bytes."""
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as first, right.open("rb") as second:
        while chunk := first.read(_COMPARE_CHUNK_BYTES):
            if chunk != second.read(_COMPARE_CHUNK_BYTES):
                return False
        return not second.read(1)


def _is_real_directory(path: Path) -> bool:
    """Return whether a path is a directory and not a symlink to one."""
    return path.is_dir() and not path.is_symlink()


def _move_aside(path: Path) -> Path:
    """Rename an entry to an unused private name beside it."""
    while True:
        held = path.parent / f".{path.name}.{uuid4().hex}{_RECOVERY_SUFFIX}"
        try:
            _rename_into_reserved_slot(source=path, target=held)
        except FileExistsError:
            continue
        return held


def _publish_exclusive(*, staged: Path, target: Path) -> None:
    """Move a private entry to a target, failing if the target is occupied.

    A hard link refuses an existing name atomically. Directories, and
    filesystems without hard links, reserve the name with an empty placeholder
    instead.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if not _is_real_directory(staged):
        try:
            os.link(staged, target, follow_symlinks=False)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError):
            pass
        else:
            staged.unlink()
            return
    _rename_into_reserved_slot(source=staged, target=target)


def _rename_into_reserved_slot(*, source: Path, target: Path) -> None:
    """Reserve a vacant name with an empty placeholder, then rename onto it.

    A directory can only replace an empty directory, so nothing written into
    the placeholder can be lost. A file placeholder is checked right before the
    rename.

    Raises:
        FileExistsError: When the target is, or becomes, occupied.
        OSError: When the rename fails. The placeholder is removed again.
    """
    if _is_real_directory(source):
        target.mkdir()
        try:
            source.replace(target)
        except OSError:
            with contextlib.suppress(OSError):
                target.rmdir()
            raise
        return
    descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        placeholder = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        if not _is_untouched(target, placeholder):
            raise FileExistsError(target)
        source.replace(target)
    except OSError:
        if _is_untouched(target, placeholder):
            with contextlib.suppress(OSError):
                target.unlink()
        raise


def _is_untouched(path: Path, placeholder: os.stat_result) -> bool:
    """Return whether a path still holds the empty placeholder file."""
    try:
        current = path.lstat()
    except OSError:
        return False
    return os.path.samestat(current, placeholder) and current.st_size == 0
