"""Only retire the version that a persistent backup actually holds.

Without exchange, a crash between the two renames leaves the old entry under
its private name, the replacement staged beside it and the public name vacant.
exFAT and FAT32 on macOS have no exclusive rename either: a file that arrives
there between the last look at the name and the rename is overwritten.
An open handle can still write after the final comparison.
"""

from __future__ import annotations

import errno
import stat
from pathlib import Path

from winnow.fs import _exclusive_rename
from winnow.fs._compare import (
    EntryRecord,
    entry_identity,
    entry_present,
    file_evidence,
    same_content,
    take_snapshot,
)
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._path_ops import temporary_path
from winnow.fs._recovery import RecoveryReport, discard_duplicate
from winnow.fs.errors import FileSystemRecoveryError
from winnow.fs.operation_log import UndoEvidence


class BackupConflict(OSError):
    """The staged source is safe to unwind, but keep the backup and old entry."""

    def __init__(self, path: Path, held: Path, backup: Path) -> None:
        super().__init__(f"{path} changed since backup or could not be restored")
        self.paths = (path, held, backup)


def rename_to_free(source: Path, target: Path) -> None:
    """Rename exclusively, or right after a look where the volume cannot do that."""
    try:
        _exclusive_rename.rename_exclusive(source, target)
    except _exclusive_rename.ExclusiveRenameUnsupportedError:
        if entry_present(target):
            raise FileExistsError(
                errno.EEXIST, "destination already exists", str(target)
            ) from None
        source.replace(target)


def _matches(
    held: Path, backup: Path, undo: UndoEvidence | None, ledger: RecoveryLedger
) -> bool:
    """A rename changes ctime and even an unchanged mtime cannot prove equality."""
    if undo is not None and undo.backup is not None:
        return file_evidence(held) == undo.backup
    # Folders can contain private entries deliberately left out of the backup.
    before = take_snapshot(held, strict=True)
    return (
        before is not None
        and same_content(backup, held, omitted=ledger.set_aside.leave_out)
        and before == take_snapshot(held, strict=True)
    )


def take_backed(
    path: Path,
    *,
    backup: Path,
    undo: UndoEvidence | None,
    ledger: RecoveryLedger,
    staged: Path | None = None,
) -> Path:
    """Take an entry for deletion or replacement without occupying another name."""
    held = temporary_path(path)
    rename_to_free(path, held)
    try:
        if not _matches(held, backup, undo, ledger):
            raise BackupConflict(path, held, backup)
        if staged is not None:
            rename_to_free(staged, path)
    except BaseException:  # An interrupt during a long comparison counts too.
        try:
            rename_to_free(held, path)
        except OSError as error:
            raise BackupConflict(path, held, backup) from error
        raise
    return held


def replace_backed(
    path: Path,
    *,
    staged: Path,
    record: EntryRecord,
    original: Path | None,
    backup: Path,
    undo: UndoEvidence | None,
    ledger: RecoveryLedger,
) -> Path:
    """Exchange files, checking what was really displaced under the private name.

    On failure the caller may unwind the staged source only after we have
    reclaimed it. If a third version arrived during the swap back, keep it too.
    """
    # Only a same-disk move has no other copy to compare its source with later.
    published = undo.published if undo is not None else None
    if undo is None and original is None:
        published = file_evidence(staged)
    if (
        record.identity is None
        or record.identity[2] == stat.S_IFDIR
        or stat.S_ISDIR(backup.lstat().st_mode)
        or not _exclusive_rename.exchange(staged, path)
    ):
        return take_backed(path, backup=backup, undo=undo, ledger=ledger, staged=staged)
    interrupted = None
    try:
        if _matches(staged, backup, undo, ledger):
            return staged
    except KeyboardInterrupt as stop:
        # The caller takes the private name for the new entry: swap back first.
        interrupted = stop

    try:
        if (
            entry_identity(path) != record.identity
            or not _exclusive_rename.exchange(staged, path)
            or entry_identity(staged) != record.identity
            # The published file can be the source itself, saved to by its new name.
            or take_snapshot(staged) != record.snapshot
            or (published is not None and file_evidence(staged) != published)
            or (original is not None and not same_content(staged, original))
        ):
            raise OSError("the published entry changed during recovery")
    except OSError as error:
        raise FileSystemRecoveryError(
            f"{path} changed since backup, kept both entries at {path} and {staged}",
            file_path=path,
            retained_paths=(path, staged, backup),
            details={"error": str(error)},
        ) from error
    if interrupted is not None:
        raise interrupted
    raise BackupConflict(path, path, backup)


def failed_backup(
    path: Path,
    backup: Path,
    error: OSError,
    *,
    operation: str,
    ledger: RecoveryLedger,
) -> FileSystemRecoveryError | None:
    """On a failed rename, the backup may already be the last copy."""
    # The backup leaves out what earlier steps set aside inside the entry.
    report = RecoveryReport(ledger=RecoveryLedger(set_aside=ledger.set_aside))
    if isinstance(error, BackupConflict):
        report.add(str(error), *error.paths)
    elif discard_duplicate(backup, of=path, report=report):
        return None
    return report.to_error(
        f"kept the backup of {path} after {error}", operation=operation, file_path=path
    )
