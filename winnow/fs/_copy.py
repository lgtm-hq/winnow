"""Copy operation: forward apply, rollback, and replace-staging helpers.

Patchable filesystem helpers (``copy_path``, ``_cleanup_path``,
``_restore_tombstone``, ...) are resolved through
:mod:`winnow.fs.transaction` at call time so failure-injection tests keep a
single stable patch point.
"""

from __future__ import annotations

import errno
import shutil
from pathlib import Path, PurePath

# Circular by design: winnow.fs.transaction imports this module and hosts the
# patchable helper bindings. Attributes are only resolved at call time, after
# both modules have fully initialized.
from winnow.fs import _exclusive_rename
from winnow.fs import transaction as _txn
from winnow.fs._cleanup import CleanupStep, drop_empty_directories
from winnow.fs._compare import (
    EntryRecord,
    entry_identity,
    entry_lineage,
    entry_present,
    file_evidence,
    locate_entry,
    record_entry,
)
from winnow.fs._guard import failed_backup, replace_backed
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._operation import (
    AppliedOperation,
    operation_error,
    validate_destination_parent,
    validate_source,
)
from winnow.fs._path_ops import (
    NameTakenError,
    path_exists,
    sync_directory,
    sync_path,
    temporary_path,
)
from winnow.fs._recovery import (
    RecoveryReport,
    StandIn,
    check_undo,
    claim_entry,
    discard_duplicate,
    restore_entry,
)
from winnow.fs.backup import create_backup
from winnow.fs.backup_options import BackupOptions
from winnow.fs.errors import BackupRequiredError, FileSystemOperationError
from winnow.fs.operation_log import OperationLog, UndoEvidence
from winnow.fs.operations import FileOperation


def apply_copy(
    *,
    source: Path,
    destination: Path,
    backup_options: BackupOptions,
    ledger: RecoveryLedger,
    undo: UndoEvidence | None = None,
) -> AppliedOperation:
    """Atomically copy a path into place.

    Args:
        source: Existing file, directory, or symlink to copy.
        destination: Destination path to create or replace.
        backup_options: Backup configuration for a replaced destination.
        undo: Evidence to fill for later command reversal.
        ledger: Record shared by all steps, which receives the backup and what is
            set aside.

    Returns:
        Applied operation with its log entry and lifecycle hooks.

    Raises:
        FileSystemOperationError: When the copy cannot be applied.
    """
    try:
        _validate_copy(source=source, destination=destination)
    except OSError as error:
        raise operation_error(
            operation=FileOperation.COPY,
            path=source,
            error=error,
        ) from error
    given, destination = destination, locate_entry(destination)
    target_vacant = not path_exists(destination)
    if not target_vacant and undo is not None and not backup_options.enabled:
        raise BackupRequiredError(FileOperation.COPY, given)
    temp_path = temporary_path(destination)
    destination_tombstone: Path | None = None
    destination_renamed = False
    stand_in: StandIn | None = None
    inside = None
    backups: list[Path] = []
    backup_directories: list[Path] = []

    try:
        if target_vacant:
            _exclusive_rename.check_exclusive_rename_support(destination.parent)
        _stage_source_copy(source=source, temp_path=temp_path, ledger=ledger)
        original = locate_entry(source)
        # A command that planned an overwrite must obtain its backup even if
        # the destination disappeared while the source was being copied.
        if not target_vacant and (backup_options.enabled or path_exists(destination)):
            inside = _path_inside(source, destination)
            destination_tombstone, destination_renamed, stand_in = (
                _stage_existing_destination(
                    temp_path=temp_path,
                    destination=destination,
                    backup_options=backup_options,
                    backups=backups,
                    backup_directories=backup_directories,
                    ledger=ledger,
                    undo=undo,
                )
            )
        if undo is not None:
            undo.overwritten = not target_vacant
            undo.published = file_evidence(temp_path)
        copied = record_entry(temp_path)
        if backups:
            destination_tombstone = replace_backed(
                destination,
                staged=temp_path,
                record=copied,
                original=original,
                backup=backups[0],
                undo=undo,
                ledger=ledger,
            )
        elif target_vacant:
            _exclusive_rename.rename_exclusive(temp_path, destination)
        else:
            temp_path.replace(destination)
        sync_directory(destination.parent)
        copied = copied.published_at(destination)
    except (OSError, shutil.Error) as error:
        failure = _copy_failure(
            source=source,
            destination=destination,
            temp_path=None if isinstance(error, NameTakenError) else temp_path,
            destination_tombstone=destination_tombstone,
            destination_renamed=destination_renamed,
            backups=backups,
            error=error,
        )
        drop_empty_directories(backup_directories)
        raise failure from error

    if inside is not None and destination_tombstone is not None:
        original = destination_tombstone / inside
    ledger.set_aside.add(destination_tombstone)
    log = OperationLog(
        undo=undo,
        operation=FileOperation.COPY,
        source=source,
        destination=given,
        backups=tuple(backups),
        created_paths=(given,),
    )
    return AppliedOperation(
        log=log,
        rollback=lambda ledger: rollback_copy(
            original=original,
            destination=destination,
            copied=copied,
            destination_tombstone=destination_tombstone,
            stand_in=stand_in,
            backups=backups,
            ledger=ledger,
        ),
        commit=lambda: _txn._commit_tombstones(
            ledger.set_aside,
            destination_tombstone,
        ),
    )


def rollback_copy(
    *,
    original: Path,
    destination: Path,
    copied: EntryRecord,
    destination_tombstone: Path | None,
    stand_in: StandIn | None,
    backups: list[Path],
    ledger: RecoveryLedger,
) -> None:
    """Roll back a completed copy operation.

    Args:
        original: Where the copied entry is, also if the copy replaced it.
        destination: Destination path created by the copy.
        copied: Evidence that identifies the copy.
        destination_tombstone: Staged prior destination content, if any.
        stand_in: Identity of the prior destination and of its staged form.
        backups: Persistent backups of the prior destination, which are kept.
        ledger: Paths that the whole rollback has to keep.

    Raises:
        FileSystemRecoveryError: When prior state could not be fully restored.
            It names every path that still holds data.
    """
    report = RecoveryReport(ledger=ledger)
    report.watch(destination, destination_tombstone, *backups)
    if check_undo(
        report,
        folders=[(destination, copied.folder, destination_tombstone is not None)],
        staged=[destination_tombstone],
    ):
        _remove_copy(
            original=original,
            destination=destination,
            copied=copied,
            report=report,
        )
        # An occupied destination refuses this, and the staged content is named.
        if destination_tombstone is not None and restore_entry(
            destination_tombstone,
            destination,
            folder=copied.folder,
            report=report,
            stand_in=stand_in,
        ):
            report.settle(destination)
    if report.problems:
        raise report.to_error(
            "could not fully roll back filesystem copy",
            operation="fs.copy.rollback",
            file_path=destination,
        )


def _remove_copy(
    *,
    original: Path,
    destination: Path,
    copied: EntryRecord,
    report: RecoveryReport,
) -> None:
    """Delete a copy once it is proven to be an unchanged duplicate.

    Backups that later steps made inside a copied folder go away with it if nobody
    has changed them. They hold versions which the undo of those steps has already
    put back.

    Args:
        original: Entry that must hold the same bytes.
        destination: Path the copy was published at.
        copied: Evidence that identifies the copy.
        report: Report that receives any conflict.
    """
    ledger = report.ledger
    if not entry_present(destination):
        return
    held = claim_entry(
        destination,
        matches=lambda path: ledger.unchanged(path, copied),
        report=report,
    )
    if held is None:
        return
    discard_duplicate(
        held,
        of=original,
        report=report,
        contained=True,
        home=destination,
    )
    ledger.relocate_backups(held)


def _path_inside(path: Path, root: Path) -> PurePath | None:
    """Return where a path lies in an entry, or ``None`` when it is outside."""
    lineage = entry_lineage(path)
    identity = entry_identity(root)
    for level, level_identity in lineage:
        if identity is not None and level_identity == identity:
            return lineage[0][0].relative_to(level)
    return None


def reject_recursive_directory_copy(
    *,
    source: Path,
    destination: Path,
    operation: FileOperation,
) -> None:
    """Reject copying a real directory into a destination inside its own tree.

    Staging happens in the folder of the destination, so a destination in a folder
    beneath the source would create the temporary copy within the source and
    recurse into it, consuming disk without bound. Where the destination itself
    leads does not matter. Symlinked and non-directory sources cannot recurse and
    are left untouched.

    Args:
        source: Source path about to be copied.
        destination: Destination path the copy would create.
        operation: Operation being validated, used in the error message.

    Raises:
        OSError: With ``errno.EINVAL`` when the folder of the destination is
            inside the source directory tree.
    """
    if not source.is_dir() or source.is_symlink():
        return
    # By identity, because a volume may accept a folder name in several spellings.
    inside = entry_identity(source)
    if any(identity == inside for _, identity in entry_lineage(destination)[1:]):
        raise OSError(
            errno.EINVAL,
            f"cannot {operation.value} directory into its own subtree: "
            f"{source} -> {destination}",
        )


def stage_destination_for_replace(destination: Path) -> tuple[Path, bool]:
    """Stage an existing destination so it can be replaced atomically.

    Regular files and symlinks are preserved by copying them aside, so the
    destination itself never disappears before ``Path.replace`` atomically
    overwrites it. Real directories cannot be replaced atomically, so they are
    renamed aside instead, which briefly removes the destination.

    Args:
        destination: Existing destination path about to be replaced.

    Returns:
        Tombstone path and whether the destination was renamed rather than
        copied.
    """
    tombstone = temporary_path(destination)
    if destination.is_dir() and not destination.is_symlink():
        destination.replace(tombstone)
        return tombstone, True
    try:
        _txn.copy_path(source=destination, destination=tombstone)
    except NameTakenError:
        raise
    except (OSError, shutil.Error) as error:
        try:
            _txn._cleanup_path(tombstone)
        except (OSError, shutil.Error) as cleanup_error:
            error.add_note(f"cleanup failed: {cleanup_error}")
        raise
    return tombstone, False


def _copy_failure(
    *,
    source: Path,
    destination: Path,
    temp_path: Path | None,
    destination_tombstone: Path | None,
    destination_renamed: bool,
    backups: list[Path],
    error: OSError | shutil.Error,
) -> Exception:
    """Build the copy failure error after running staging cleanups.

    Args:
        source: Source path of the failed copy.
        destination: Destination path of the failed copy.
        temp_path: Staging path holding our partial copy, or ``None`` when not ours.
        destination_tombstone: Staged prior destination content, if any.
        destination_renamed: Whether the destination was renamed aside.
        backups: Backups created before the failure.
        error: Underlying filesystem error.

    Returns:
        Structured operation error annotated with any cleanup failures. When a
        directory that was renamed aside could not be put back it is a
        ``FileSystemRecoveryError`` naming where the directory is.
    """
    failure = operation_error(
        operation=FileOperation.COPY,
        path=source,
        error=error,
    )
    cleanups: list[CleanupStep] = []
    if temp_path is not None:
        staged = temp_path
        cleanups.append(lambda: _txn._cleanup_path(staged))
    if backups:
        failure = (
            failed_backup(destination, backups[0], error, operation="fs.copy")
            or failure
        )
        _txn._run_cleanups(failure, cleanups)
        return failure
    if destination_tombstone is not None:
        tombstone = destination_tombstone
        if destination_renamed:
            cleanups.append(
                lambda: _txn._restore_tombstone(
                    tombstone=tombstone,
                    destination=destination,
                ),
            )
        else:
            cleanups.append(lambda: _txn._cleanup_path(tombstone))
    _txn._run_cleanups(failure, cleanups)
    if (
        destination_tombstone is None
        or not destination_renamed
        or not entry_present(destination_tombstone)
    ):
        return failure
    report = RecoveryReport()
    report.watch(destination, *backups)
    report.add(f"could not restore {destination}", destination_tombstone)
    recovery_error = report.to_error(
        "failed to apply filesystem copy and to restore prior state",
        operation="fs.copy",
        file_path=source,
        details={"error": str(error)},
    )
    for note in getattr(failure, "__notes__", ()):
        recovery_error.add_note(note)
    return recovery_error


def _stage_existing_destination(
    *,
    temp_path: Path,
    destination: Path,
    backup_options: BackupOptions,
    backups: list[Path],
    backup_directories: list[Path],
    ledger: RecoveryLedger,
    undo: UndoEvidence | None,
) -> tuple[Path | None, bool, StandIn | None]:
    """Back up and stage an existing destination before replacing it.

    Args:
        temp_path: Staged source to clean up if the backup is refused.
        destination: Existing destination path about to be replaced.
        backup_options: Backup configuration for the replaced destination.
        backups: Backup accumulator the created backup is appended to.
        backup_directories: Accumulator for a backup directory that is new.
        undo: Evidence for later command reversal.
        ledger: Record shared by all steps, which receives the backup.

    Returns:
        Tombstone, rename flag and identity pair for unbacked staging.
        Backed copies set the destination aside at publication.
    """
    if not backup_options.enabled:
        replaced = entry_identity(destination)
        held, renamed = stage_destination_for_replace(destination)
        return held, renamed, (replaced, entry_identity(held))
    try:
        backup_path = create_backup(
            destination,
            options=backup_options,
            undo=undo,
            created_directories=backup_directories,
            leave_out=ledger.set_aside.leave_out,
        )
    except FileSystemOperationError as error:
        _txn._run_cleanups(error, [lambda: _txn._cleanup_path(temp_path)])
        raise
    if backup_path is None:
        raise OSError("could not keep a backup of the destination")
    backups.append(backup_path)
    ledger.record_backup(backup_path)
    return None, False, None


def _stage_source_copy(
    *,
    source: Path,
    temp_path: Path,
    ledger: RecoveryLedger,
) -> None:
    """Copy the source into the staging path and flush it to stable storage.

    Args:
        source: Source path to copy.
        temp_path: Staging path next to the destination.
        ledger: Record shared by all steps. What they set aside is not copied.
    """
    _txn.copy_path(
        source=source,
        destination=temp_path,
        leave_out=ledger.set_aside.leave_out,
    )
    sync_path(temp_path)


def _validate_copy(
    *,
    source: Path,
    destination: Path,
) -> None:
    """Validate a copy request before touching the filesystem.

    Args:
        source: Source path to copy.
        destination: Destination path to create or replace.

    Raises:
        FileNotFoundError: When the source or destination parent is missing.
        OSError: When the destination resolves inside the source tree.
    """
    validate_source(source=source, operation=FileOperation.COPY)
    validate_destination_parent(destination)
    reject_recursive_directory_copy(
        source=source,
        destination=destination,
        operation=FileOperation.COPY,
    )
