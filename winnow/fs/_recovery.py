"""Rollback primitives that never lose a version of a file.

A rollback runs after other code had a chance to touch the same paths, so a name
alone proves nothing about what is stored there. Every helper here follows the
same rules:

- An entry is published only into a vacant slot, never over an occupant.
- An entry leaves a contested path by an atomic rename to a private name, and is
  checked again under that name, so the check and its effect cannot be split.
- An entry is deleted only while its bytes are proven to exist elsewhere.
- An entry that the shared :class:`~winnow.fs._ledger.RecoveryLedger` holds is
  neither moved nor deleted.
- Whatever cannot be finished stays on disk and is named in a
  :class:`RecoveryReport`, which becomes a
  :class:`~winnow.fs.errors.FileSystemRecoveryError`.

Two gaps remain. Undoing a copy, or a move between two devices, deletes the copy, so
a program that still has that copy open can lose an edit it writes after the last
check, right before or after the delete. An edit made before that check keeps the
copy. Undoing a delete or a move on one device renames the file and has no such gap.

A volume without hard links, such as exFAT, cannot refuse an occupied name in the same
call that publishes a file. The name is reserved with an empty placeholder instead.
Bytes another program writes into the placeholder are saved under a private name and
reported, also when they arrive after the last check. What is still lost there is a
file that another program renames onto the placeholder between that check and the
rename, and bytes written through a handle that is still open after the rename.

The original returns to its public path only after that delete. A program that writes
to it there has made a normal write to a restored file, even while the rollback is
still busy elsewhere, and this module does not guard against that.
"""

from __future__ import annotations

import contextlib
import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import BinaryIO
from uuid import uuid4

from winnow.fs._compare import (
    Identity,
    entry_identity,
    entry_present,
    locate_entry,
    same_content,
    same_entry,
    take_snapshot,
)
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._path_ops import remove_path
from winnow.fs.errors import FileSystemRecoveryError

EntryCheck = Callable[[Path], bool]

# No longer than the ".tmp" staging suffix, so a file name that could be staged
# can always be moved aside as well.
_RECOVERY_SUFFIX = ".rec"


@dataclass(slots=True)
class RecoveryReport:
    """Problems met during a rollback and the paths that still hold data.

    A path is watched from the moment a rollback starts until its content is
    known to be what it should be. Watched paths are named along with the
    problems, so a conflict anywhere reports every version it leaves behind.

    Attributes:
        problems: Human-readable description of each unfinished step.
        retained: Existing paths involved in those steps, without duplicates.
        watched: Paths whose content is not accounted for yet.
        ledger: Paths that earlier undone steps already had to keep.
    """

    problems: list[str] = field(default_factory=list)
    retained: list[Path] = field(default_factory=list)
    watched: list[Path] = field(default_factory=list)
    ledger: RecoveryLedger = field(default_factory=RecoveryLedger)

    def watch(self, *paths: Path | None) -> None:
        """Name paths in any conflict unless they are settled first.

        Args:
            *paths: Paths that may hold data; ``None`` entries are skipped.
        """
        self.watched.extend(path for path in paths if path is not None)

    def settle(self, path: Path) -> None:
        """Stop watching a path whose content is accounted for.

        Args:
            path: Path that holds exactly what it should.
        """
        self.watched = [watched for watched in self.watched if watched != path]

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
        """Record where data still is, skipping absent paths.

        Parent symlinks are resolved, because undoing an earlier step may remove
        a link that a path goes through.

        Args:
            *paths: Paths to record.
        """
        for path in paths:
            located = locate_entry(path)
            if located not in self.retained and entry_present(located):
                self.retained.append(located)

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
            Error naming every problem, and every retained or watched path that
            is still there.
        """
        self.retain(*self.watched)
        self.retained = [path for path in self.retained if entry_present(path)]
        return FileSystemRecoveryError(
            message,
            operation=operation,
            file_path=file_path,
            retained_paths=self.retained,
            details={**(details or {}), "problems": list(self.problems)},
        )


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
        The private path is watched for as long as it exists.
    """
    if report.ledger.holds(path):
        report.add(f"kept {path} because it holds retained data", path)
        return None
    if not matches(path):
        report.add(f"left a changed entry in place at {path}", path)
        return None
    try:
        held = _move_aside(path)
    except OSError as error:
        report.add(f"could not move {path} aside", path, error=error)
        return None
    if matches(held):
        report.watch(held)
        return held
    restore_entry(held, path, report=report)
    report.add(f"kept an entry that appeared at {path} during recovery", path)
    return None


def restore_entry(
    staged: Path,
    target: Path,
    *,
    report: RecoveryReport,
    stands_for: Identity | None = None,
) -> bool:
    """Move a privately named entry to its target if the target is vacant.

    Args:
        staged: Private path holding the entry.
        target: Path the entry belongs at.
        report: Report that receives any conflict.
        stands_for: Identity of the file that the staged entry is a copy of, so
            that the undo of earlier steps takes the one for the other.

    Returns:
        Whether the entry is now at ``target`` alone. Otherwise the staged
        entry and any occupant of ``target`` both stay where they are.
    """
    if not entry_present(staged):
        report.add(f"staged entry for {target} is missing: {staged}", target)
        return False
    identity = entry_identity(staged)
    try:
        late = _publish_exclusive(staged=staged, target=target)
    except OSError as error:
        report.add(f"could not restore {target}", target, staged, error=error)
        return False
    if late is not None:
        report.add(f"saved bytes written to {target} during recovery", target, late)
    if stands_for is not None and identity is not None and stands_for != identity:
        report.ledger.stand_ins[stands_for] = identity
    return True


def discard_duplicate(
    path: Path,
    *,
    of: Path,
    report: RecoveryReport,
    additions: Iterable[PurePath] = (),
    contained: bool = False,
    home: Path | None = None,
) -> bool:
    """Delete a private copy once its bytes are proven to exist elsewhere.

    Both entries are checked for writes made during the comparison right before
    the delete. See the module documentation for the gap that remains.

    Args:
        path: Private copy to delete.
        of: Entry that must hold the same bytes.
        report: Report that receives any conflict.
        additions: Relative paths that only the copy may hold.
        contained: Accept that the other entry holds more than the copy.
        home: Public path the copy was claimed from. It returns there when it is
            not proven to be a duplicate, because then it may be a newer file.

    Returns:
        Whether the copy was deleted.
    """
    if same_entry(path, of):
        report.add(f"kept {path}, which is the same entry as {of}", path)
        return False
    if report.ledger.holds(path):
        report.add(f"kept {path} because it holds retained data", path)
        return False
    before = [take_snapshot(entry, strict=True) for entry in (path, of)]
    problem = None
    if None in before or not same_content(
        path,
        of,
        additions=additions,
        contained=contained,
    ):
        problem = f"kept {home or path}, which is not proven to equal {of}"
    elif before != [take_snapshot(entry, strict=True) for entry in (path, of)]:
        problem = f"kept {home or path}, which changed while it was compared"
    if problem is not None:
        if home is not None:
            restore_entry(path, home, report=report)
        report.add(problem, home or path, path, of)
        return False
    try:
        remove_path(path)
    except (OSError, shutil.Error) as error:
        report.add(f"could not remove duplicate {path}", path, of, error=error)
        return False
    return True


def _is_real_directory(path: Path) -> bool:
    """Return whether a path is a directory and not a symlink to one."""
    return path.is_dir() and not path.is_symlink()


def _move_aside(path: Path) -> Path:
    """Rename an entry to an unused private name beside it."""
    while True:
        held = _private_name(path)
        try:
            _rename_into_reserved_slot(source=path, target=held)
        except FileExistsError:
            continue
        return held


def _private_name(path: Path) -> Path:
    """Return a new private name beside a path."""
    return path.parent / f".{path.name}.{uuid4().hex}{_RECOVERY_SUFFIX}"


def _publish_exclusive(*, staged: Path, target: Path) -> Path | None:
    """Move a private entry to a target, failing if the target is occupied.

    A hard link refuses an existing name atomically. Directories, and
    filesystems without hard links, reserve the name with an empty placeholder
    instead.

    Returns:
        File holding bytes that were written to the target in the last moment,
        or ``None`` when there were none.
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
            return None
    return _rename_into_reserved_slot(source=staged, target=target)


def _rename_into_reserved_slot(*, source: Path, target: Path) -> Path | None:
    """Reserve a vacant name with an empty placeholder, then rename onto it.

    A directory can only replace an empty directory, so nothing written into
    the placeholder can be lost. A file placeholder is checked right before the
    rename and kept open across it, so bytes written in between can be saved.

    Returns:
        File holding such bytes, or ``None`` when there were none.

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
        return None
    descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "rb") as reserved:
        placeholder = os.fstat(descriptor)
        try:
            if not _is_untouched(target, placeholder):
                raise FileExistsError(target)
            source.replace(target)
        except OSError:
            if _is_untouched(target, placeholder):
                with contextlib.suppress(OSError):
                    target.unlink()
            raise
        return _save_late_bytes(reserved, target=target)


def _save_late_bytes(reserved: BinaryIO, *, target: Path) -> Path | None:
    """Save what was written into a placeholder that a rename has replaced."""
    if os.fstat(reserved.fileno()).st_size == 0:
        return None
    saved = _private_name(target)
    with saved.open("xb") as file:
        shutil.copyfileobj(reserved, file)
    return saved


def _is_untouched(path: Path, placeholder: os.stat_result) -> bool:
    """Return whether a path still holds the empty placeholder file."""
    try:
        current = path.lstat()
    except OSError:
        return False
    return os.path.samestat(current, placeholder) and current.st_size == 0
