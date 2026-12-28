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

Some gaps remain, because no portable call checks an entry and acts on it at once:

- Undoing a copy, or a move between two devices, deletes the copy. A program that still
  has that copy open can lose an edit it writes after the last check, right before or
  after the delete. If the original is changed or replaced between that check and the
  delete, the version the copy held is lost. A change made before the check keeps the
  copy. Undoing a delete or a move on one device renames the file and has no such gap.
- A volume without hard links, such as exFAT, cannot refuse an occupied name in the
  same call that publishes a file. The name is reserved with an empty placeholder
  instead. Bytes another program writes into the placeholder are saved under a private
  name and reported, also when they arrive after the last check. If saving them fails,
  the report says that they were lost. What is lost without a report is a file that
  another program renames onto the placeholder between that check and the rename or
  removal of the placeholder, and bytes written through a handle that is still open
  after that.
- A folder is renamed onto a name found vacant right before. An empty folder that
  another program makes there in between is replaced. Anything else refuses the rename.
- What is added to a copied folder under its private name after the last check, but
  before the removal lists the folder it is in, is deleted along with the copy. What is
  added later stays, and is reported, unless a missing permission stops the removal:
  it then starts again, and lists what is there by then.
- After a hard link has published a file, its private name is removed. A file that
  another program renames onto that name between the check of its number and the
  removal is lost.
- If the folder of an entry is replaced right after it was checked, a restore can still
  put the entry into the replacement, but never over anything that is there. In the
  same moment, undoing a mkdir can remove an empty folder of the same name.
- exFAT numbers an empty file anew on each rename. Where a step has seen that happen
  to its own empty file, any empty file at that path is taken for it, and only an empty
  file can be lost by that.
- A backup inside a copied folder is recognized by its folder and its unique name. A
  change is noticed by the number, size, kind or modification time of each entry in it,
  not by its bytes. An edit in place that sets the old time again and keeps the size
  goes unnoticed, and the backup is deleted along with the folder. For an empty file
  the number is not compared.
- On a volume where macOS makes companion files itself, a foreign AppleDouble file
  added beside an unchanged entry still passes for one.
- Without a copy to compare with, a foreign entry reusing a set-aside entry's number
  (and, for files, its size and time) still passes for it.
- Only the nearest existing folder is checked; moving an original folder into a
  replaced ancestor is not detected.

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
from functools import partial
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from winnow.fs._compare import (
    Folder,
    Identity,
    entry_folder,
    entry_identity,
    entry_present,
    locate_entry,
    same_content,
    same_entry,
    take_snapshot,
)
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._path_ops import missing_directories, remove_path
from winnow.fs.errors import FileSystemRecoveryError

EntryCheck = Callable[[Path], bool]
StandIn = tuple[Identity | None, Identity | None]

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
        held = _at_private_name(
            path,
            lambda name: _rename_into_reserved_slot(
                source=path,
                target=name,
                report=report,
            ),
        )
    except OSError as error:
        report.add(f"could not move {path} aside", path, error=error)
        return None
    if matches(held):
        report.watch(held)
        return held
    restore_entry(held, path, folder=entry_folder(held), report=report)
    report.add(f"kept an entry that appeared at {path} during recovery", path)
    return None


def check_undo(
    report: RecoveryReport,
    *,
    folders: Iterable[tuple[Path, Folder, bool]] = (),
    staged: Iterable[tuple[Path | None, Iterable[Path]]] = (),
) -> bool:
    """Check every target folder and set-aside entry before any change.

    Args:
        report: Report that receives any conflict.
        folders: ``(target, folder, allow_missing)`` checks for target folders.
        staged: ``(staged_path, copies)`` checks for set-aside entries and any
            unchanged copies whose bytes they must match.

    Returns:
        Whether every folder and set-aside entry passed without adding problems.
    """
    ledger, before = report.ledger, len(report.problems)
    for target, folder, missing in folders:
        if not ledger.is_folder(target, folder, missing=missing):
            report.add(f"the folder of {target} was moved or replaced", target)
    for path, copies in staged:
        if path is None:
            continue
        if not entry_present(path):
            report.add(f"staged content is missing: {path}")
        elif not ledger.set_aside.holds(path):
            report.add(f"kept {path}, which is not what was set aside", path)
        elif any(not ledger.same_content(copy, path) for copy in copies):
            report.add(f"kept {path}, which does not match its copy", path)
    return len(report.problems) == before


def restore_entry(
    staged: Path,
    target: Path,
    *,
    folder: Folder,
    report: RecoveryReport,
    stand_in: StandIn | None = None,
) -> bool:
    """Move a privately named entry to its target if the target is vacant.

    Nothing is moved when a link or another folder took the place of the target's
    folder or nearest existing ancestor. Missing folders are remade below that.

    Args:
        staged: Private path holding the entry.
        target: Path the entry belongs at, as :func:`locate_entry` gave it when
            the entry was there.
        folder: Folder of the target, as :func:`entry_folder` gave it then.
        report: Report that receives any conflict.
        stand_in: Identity of a file and of its staged copy. If the staged entry
            still is that copy, the undo of earlier steps takes it for the file.

    Returns:
        Whether the entry is now at ``target`` alone. Otherwise the staged
        entry and any occupant of ``target`` both stay where they are.
    """
    ledger, location = report.ledger, folder[0][0]
    if not ledger.is_folder(target, folder, missing=True):
        report.add(f"the folder of {target} was moved or replaced", target, staged)
        return False
    if not entry_present(staged):
        report.add(f"staged entry for {target} is missing: {staged}", target)
        return False
    identity = entry_identity(staged)
    try:
        for missing in missing_directories(location):
            missing.mkdir()
            if (made := entry_identity(missing)) is not None:
                ledger.remade.add(made)
        _publish_exclusive(
            staged=staged,
            target=target,
            identity=identity,
            report=report,
        )
    except OSError as error:
        report.add(f"could not restore {target}", target, staged, error=error)
        return False
    if stand_in is not None:
        original, copy = stand_in
        if original is not None and identity is not None and identity == copy:
            ledger.stand_ins[original] = identity
    return True


def discard_duplicate(
    path: Path,
    *,
    of: Path,
    report: RecoveryReport,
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
        contained: Accept that the other entry holds more than the copy, and that
            the copy holds backups of later steps. They go away with it if nobody
            has changed them.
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
        additions=report.ledger.unchanged_backups if contained else None,
        omitted=report.ledger.set_aside.leave_out,
        contained=contained,
    ):
        problem = f"kept {home or path}, which is not proven to equal {of}"
    elif before != [take_snapshot(entry, strict=True) for entry in (path, of)]:
        problem = f"kept {home or path}, which changed while it was compared"
    if problem is not None:
        if home is not None:
            restore_entry(path, home, folder=entry_folder(path), report=report)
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


def _at_private_name(path: Path, make: Callable[[Path], object]) -> Path:
    """Make an entry at an unused private name beside a path.

    Args:
        path: Path whose folder and name are used.
        make: Callable that makes the entry, or raises ``FileExistsError`` when
            the name is taken. It then gets another name.

    Returns:
        Private path of the entry.
    """
    while True:
        name = path.parent / f".{path.name}.{uuid4().hex}{_RECOVERY_SUFFIX}"
        try:
            make(name)
        except FileExistsError:
            continue
        return name


def _publish_exclusive(
    *,
    staged: Path,
    target: Path,
    identity: Identity | None,
    report: RecoveryReport,
) -> None:
    """Move a private entry to a target, failing if the target is occupied.

    A hard link refuses an existing name atomically. The private name is removed
    after that, unless something with another identity has taken it. Filesystems
    without hard links reserve the name with an empty placeholder instead.
    """
    if not _is_real_directory(staged):
        try:
            os.link(staged, target, follow_symlinks=False)
        except FileExistsError:
            raise
        except (OSError, NotImplementedError):
            pass
        else:
            if entry_identity(staged) == identity:
                staged.unlink()
            else:
                report.add(f"kept an entry that appeared at {staged}", staged)
            return
    _rename_into_reserved_slot(source=staged, target=target, report=report)


def _rename_into_reserved_slot(
    *,
    source: Path,
    target: Path,
    report: RecoveryReport,
) -> None:
    """Reserve a vacant name with an empty placeholder, then rename onto it.

    A file placeholder is checked right before the rename and kept open across it,
    so bytes written in between can be saved. A directory needs no placeholder,
    because it can only replace an empty directory, and macOS does not even allow
    that to a read-only one.

    Raises:
        FileExistsError: When the target is, or becomes, occupied.
        OSError: When the rename fails. The placeholder is removed again.
    """
    if _is_real_directory(source):
        if entry_present(target):
            raise FileExistsError(target)
        source.replace(target)
        return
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
                    _save_late_bytes(reserved, target=target, report=report)
            elif entry_present(target):
                report.add(f"kept what was written to {target}", target)
            raise
        _save_late_bytes(reserved, target=target, report=report)


def _save_late_bytes(
    reserved: BinaryIO,
    *,
    target: Path,
    report: RecoveryReport,
) -> None:
    """Save and report what was written into a placeholder that is gone."""
    if os.fstat(reserved.fileno()).st_size == 0:
        return
    made: list[Path] = []

    def save(name: Path) -> None:
        """Write the bytes to a new file, as private as the placeholder was."""
        with open(name, "xb", opener=partial(os.open, mode=0o600)) as file:
            made.append(name)
            shutil.copyfileobj(reserved, file)

    try:
        _at_private_name(target, save)
    except OSError as error:
        problem = f"lost bytes written to {target} during recovery"
        report.add(problem, target, *made, error=error)
    else:
        problem = f"saved bytes written to {target} during recovery"
        report.add(problem, target, *made)


def _is_untouched(path: Path, placeholder: os.stat_result) -> bool:
    """Return whether a path still holds the empty placeholder file."""
    try:
        current = path.lstat()
    except OSError:
        return False
    return os.path.samestat(current, placeholder) and current.st_size == 0
