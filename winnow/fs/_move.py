"""Move operation: forward apply, rollback, and replace staging.

Patchable filesystem helpers (``copy_path``, ``_cleanup_path``, ...) are resolved
through :mod:`winnow.fs.transaction` at call time so failure-injection tests keep
a single stable patch point. Rollback goes through :mod:`winnow.fs._recovery`,
which never replaces or deletes an entry it cannot account for, nor one that the
rollback of a later step had to keep.
"""

from __future__ import annotations

import contextlib
import errno
import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path

# Circular by design: winnow.fs.transaction imports this module and hosts the
# patchable helper bindings. Attributes are only resolved at call time, after
# both modules have fully initialized.
from winnow.fs import _exclusive_rename
from winnow.fs import transaction as _txn
from winnow.fs._cleanup import drop_empty_directories
from winnow.fs._compare import (
    EntryRecord,
    Folder,
    entry_folder,
    entry_identity,
    entry_present,
    file_evidence,
    locate_entry,
    record_entry,
    same_content,
    same_entry,
)
from winnow.fs._copy import (
    reject_recursive_directory_copy,
    stage_destination_for_replace,
)
from winnow.fs._guard import BackupConflict, rename_to_free, replace_backed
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
from winnow.fs._verify_move import CAN_PIN, Entry, MoveCopy, flush_directory
from winnow.fs.backup import create_backup
from winnow.fs.backup_options import BackupOptions
from winnow.fs.errors import BackupRequiredError
from winnow.fs.operation_log import OperationLog, UndoEvidence
from winnow.fs.operations import FileOperation


@dataclass(slots=True)
class _MoveStaging:
    """Mutable staging state accumulated while applying a move.

    Attributes:
        temp_path: Staging path next to the destination.
        source_folder: Folder the source was in.
        destination_folder: Folder of the destination.
        backups: Backups created for an overwritten destination.
        backup_directories: Backup directories that did not exist before.
        destination_tombstone: Staged prior destination content, if any.
        destination_replaced: Whether the destination was atomically replaced.
        source_tombstone: Staged source path for the copy fallback, if any.
        source_touched: Whether the move got as far as reading the source.
        source_moved_to_temp: Whether the source was renamed into staging.
        source_copied: Whether the copy fallback staged a complete copy.
        verified: Open evidence until a cross-device move finishes.
        stand_in: Identity of the prior destination and of its staged form.
        moved: Evidence that identifies what the move published, used to
            recognize it at the destination during a rollback. Without it a
            rollback could not tell the original from what another program put
            there, and nothing can describe it afterwards, so every move pays for
            it: one look at each entry of a moved folder, also when it commits.
    """

    source_folder: Folder
    destination_folder: Folder
    temp_path: Path | None = None
    backups: list[Path] = field(default_factory=list)
    backup_directories: list[Path] = field(default_factory=list)
    destination_tombstone: Path | None = None
    destination_replaced: bool = False
    source_tombstone: Path | None = None
    source_touched: bool = False
    source_moved_to_temp: bool = False
    source_copied: bool = False
    verified: MoveCopy | None = None
    stand_in: StandIn | None = None
    moved: EntryRecord | None = None


def apply_move(
    *,
    source: Path,
    destination: Path,
    backup_options: BackupOptions,
    ledger: RecoveryLedger,
    undo: UndoEvidence | None = None,
) -> AppliedOperation:
    """Atomically move a path into place.

    Only an overwritten destination is backed up: a plain rename destroys
    nothing (rollback restores it by renaming back), so backing up the
    source would double I/O for every move.

    Args:
        source: Existing file, directory, or symlink to move.
        destination: Destination path to create or replace.
        backup_options: Backup configuration for a replaced destination.
        undo: Evidence to fill for later command reversal.
        ledger: Record shared by all steps, which receives the backup and what is
            set aside. A failed move that restored the destination from its staged
            copy notes there what the copy stands for.

    Returns:
        Applied operation with its log entry and lifecycle hooks.

    Raises:
        FileSystemOperationError: When the move cannot be applied.
    """
    try:
        _validate_move(source=source, destination=destination)
    except OSError as error:
        raise operation_error(
            operation=FileOperation.MOVE,
            path=source,
            error=error,
        ) from error
    given_source, source = source, locate_entry(source)
    given_destination, destination = destination, locate_entry(destination)
    if source == destination:
        return AppliedOperation(
            log=OperationLog(
                undo=undo,
                operation=FileOperation.MOVE,
                source=given_source,
                destination=given_destination,
            ),
            rollback=lambda _: None,
            commit=lambda: None,
        )
    occupied = path_exists(destination)
    target_vacant = not occupied or same_entry(source, destination)
    if not target_vacant and undo is not None and not backup_options.enabled:
        raise BackupRequiredError(FileOperation.MOVE, given_destination)
    staging = _MoveStaging(
        source_folder=entry_folder(source),
        destination_folder=entry_folder(destination),
    )

    try:
        if not target_vacant:
            _stage_existing_destination(
                destination=destination,
                backup_options=backup_options,
                staging=staging,
                ledger=ledger,
                undo=undo,
            )
        if undo is not None:
            undo.overwritten = not target_vacant
            undo.spelling = occupied and target_vacant
            left, right = staging.source_folder[0][1], staging.destination_folder[0][1]
            if target_vacant and left and right and left[0] == right[0]:
                undo.published = file_evidence(source)
        with contextlib.ExitStack() as stack:
            _stage_source_into_temp(
                source=source,
                destination=destination,
                staging=staging,
                ledger=ledger,
                vacant=target_vacant,
                stack=stack,
            )
            if undo is not None and staging.temp_path is not None:
                undo.copied = staging.source_copied
                undo.published = (
                    staging.verified.content
                    if staging.verified
                    else file_evidence(staging.temp_path)
                )
            _execute_replace(
                source=source,
                destination=destination,
                staging=staging,
                ledger=ledger,
                undo=undo,
                exclusive=target_vacant,
            )
    except (OSError, shutil.Error, KeyboardInterrupt) as error:
        failure = _move_failure(
            source=source,
            destination=destination,
            staging=staging,
            ledger=ledger,
            file_path=given_source,
            error=(
                OSError("interrupted")
                if isinstance(error, KeyboardInterrupt)
                else error
            ),
        )
        if isinstance(error, KeyboardInterrupt):
            error.add_note(str(failure))
            # The transaction reads from the cause what has to stay where it is.
            raise error from failure
        raise failure from error

    staging.verified = None  # Release the tree snapshots before the next step.
    ledger.set_aside.add(staging.destination_tombstone, staging.source_tombstone)
    ledger.set_aside.follow(destination)
    log = OperationLog(
        undo=undo,
        operation=FileOperation.MOVE,
        source=given_source,
        destination=given_destination,
        backups=tuple(staging.backups),
        created_paths=(given_destination,),
    )
    return AppliedOperation(
        log=log,
        rollback=lambda ledger: rollback_move(
            source=source,
            destination=destination,
            staging=staging,
            ledger=ledger,
        ),
        commit=lambda: _txn._commit_tombstones(
            ledger.set_aside,
            staging.destination_tombstone,
            staging.source_tombstone,
        ),
    )


def rollback_move(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    ledger: RecoveryLedger,
) -> None:
    """Roll back a completed move operation.

    Persistent backups are kept and stay listed in the operation log.

    Args:
        source: Source path of the move.
        destination: Destination path of the move.
        staging: Staging state accumulated while applying the move.
        ledger: Paths that the whole rollback has to keep.

    Raises:
        FileSystemRecoveryError: When prior state could not be fully restored.
            It names every path that still holds data.
    """
    report = RecoveryReport(ledger=ledger)
    _restore_prior_state(
        source=source,
        destination=destination,
        staging=staging,
        report=report,
        check=True,
    )
    if report.problems:
        raise report.to_error(
            "could not fully roll back filesystem move",
            operation="fs.move.rollback",
            file_path=source,
        )


def _restore_prior_state(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    report: RecoveryReport,
    check: bool = False,
) -> None:
    """Undo a completed or partially completed move.

    Every step is attempted. The source and destination are only restored into
    vacant slots, and staged data is only deleted once its bytes are proven to
    exist elsewhere, so a conflict never costs a version of either file.

    Args:
        source: Source path of the move.
        destination: Destination path of the move.
        staging: Staging state accumulated while applying the move.
        report: Report that receives any conflict.
        check: Whether to verify folders and set-aside entries before changing
            anything.
    """
    report.watch(
        source if staging.source_touched else None,
        destination,
        staging.temp_path,
        staging.source_tombstone,
        staging.destination_tombstone,
        *staging.backups,
    )
    replaced = staging.destination_tombstone
    readable = True
    if check:
        folders = [(source, staging.source_folder, True)]
        staged = [staging.source_tombstone]
        # A target that is gone or cannot be read, as on a failing drive, is left
        # alone. It must not keep the source from returning.
        readable = any(p and entry_identity(p) for p in (destination, replaced))
        if readable:
            folders.append(
                (destination, staging.destination_folder, replaced is not None),
            )
            staged.append(replaced)
        if not check_undo(report, folders=folders, staged=staged):
            return
    if staging.source_moved_to_temp:
        vacated = _return_renamed_source(
            source=source,
            destination=destination,
            staging=staging,
            report=report,
        )
    else:
        vacated = _retire_copied_source(
            source=source,
            destination=destination,
            staging=staging,
            report=report,
        )
    if replaced is not None and not readable:
        report.add(f"could not check what {destination} held", destination, replaced)
    elif replaced is not None:
        _restore_prior_destination(
            tombstone=replaced,
            staging=staging,
            destination=destination,
            vacated=vacated,
            report=report,
        )


def _return_renamed_source(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    report: RecoveryReport,
) -> bool:
    """Return the renamed original to the source path if that is vacant.

    The renamed entry is the only original. When the source is occupied it is
    kept under a private name beside the destination, or at the destination when
    nothing else belongs there.

    Args:
        source: Source path of the move.
        destination: Destination path of the move.
        staging: Staging state accumulated while applying the move.
        report: Report that receives any conflict.

    Returns:
        Whether the original no longer occupies the destination.
    """
    if not staging.destination_replaced:
        if (
            staging.temp_path is not None
            and staging.moved is not None
            and entry_identity(staging.temp_path) != staging.moved.identity
        ):
            # An interrupted exchange left the prior destination there.
            report.add(
                f"cannot tell what {staging.temp_path} holds",
                source,
                destination,
                staging.temp_path,
            )
            return True
        if staging.temp_path is not None and restore_entry(
            staging.temp_path,
            source,
            folder=staging.source_folder,
            report=report,
        ):
            report.settle(source)
        return True
    if not entry_present(destination):
        report.add(f"moved original is no longer at {destination}", source)
        return True
    if (
        staging.destination_tombstone is None
        and entry_present(source)
        and not same_entry(source, destination)
    ):
        report.add(
            f"left the original at {destination} because {source} exists again",
            source,
            destination,
        )
        return False
    held = claim_entry(
        destination,
        matches=lambda path: report.ledger.unchanged(path, staging.moved),
        report=report,
    )
    if held is None:
        return False
    restored = restore_entry(
        held,
        source,
        folder=staging.source_folder,
        report=report,
    )
    if restored:
        report.settle(source)
    report.ledger.relocate_backups(source if restored else held)
    return True


def _retire_copied_source(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    report: RecoveryReport,
) -> bool:
    """Drop the copy of a copied move and restore its staged original.

    The copy is deleted only after comparing it with the original byte for byte.
    The original keeps its private name until then, so no other program can write
    to it in between. Backups that later steps made inside the copy are first
    added to the original.

    Args:
        source: Source path of the move.
        destination: Destination path of the move.
        staging: Staging state accumulated while applying the move.
        report: Report that receives any conflict.

    Returns:
        Whether the copy no longer occupies the destination.
    """
    if not staging.destination_replaced:
        _discard_staged_copy(original=source, staging=staging, report=report)
        return True
    original, staged = source, False
    ledger, moved = report.ledger, staging.moved
    tombstone = staging.source_tombstone
    if tombstone is not None and entry_present(tombstone):
        original, staged = tombstone, True
    held: Path | None = None
    discarded = False
    vacated = not entry_present(destination)
    if not vacated:
        held = claim_entry(
            destination,
            matches=lambda path: (
                moved is not None
                and ledger.recognizes(path, moved)
                and same_content(
                    path,
                    original,
                    additions=ledger.unchanged_backups,
                    omitted=ledger.set_aside.leave_out,
                )
            ),
            report=report,
        )
        vacated = held is not None
    elif not entry_present(original):
        report.add(f"no copy of {source} is left to restore", source)
    if held is not None:
        carried = all(
            _carry_backup(
                backup,
                original / backup.relative_to(held),
                report=report,
            )
            for backup in ledger.backups_in(held)
        )
        discarded = carried and discard_duplicate(held, of=original, report=report)

    restored = staged and restore_entry(
        original,
        source,
        folder=staging.source_folder,
        report=report,
    )
    if discarded or (restored and held is None):
        report.settle(source if restored else original)
    if held is not None:
        for home in (held, source if restored else original):
            ledger.relocate_backups(home)
    return vacated


def _carry_backup(backup: Path, target: Path, *, report: RecoveryReport) -> bool:
    """Copy a backup out of a moved copy that is about to be deleted.

    Args:
        backup: Backup inside the copy.
        target: Same place inside the original.
        report: Report that receives any conflict.

    Returns:
        Whether the backup is now at ``target`` as well.
    """
    staged = temporary_path(target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        _txn.copy_path(source=backup, destination=staged)
        sync_path(staged)
    except (OSError, shutil.Error) as error:
        report.add(f"could not copy backup {backup}", backup, error=error)
        with contextlib.suppress(OSError, shutil.Error):
            _txn._cleanup_path(staged)
        return False
    if restore_entry(staged, target, folder=entry_folder(target), report=report):
        report.ledger.record_backup(target)
        return True
    report.retain(backup)
    with contextlib.suppress(OSError, shutil.Error):
        _txn._cleanup_path(staged)
    return False


def _discard_staged_copy(
    *,
    original: Path,
    staging: _MoveStaging,
    report: RecoveryReport,
) -> None:
    """Drop a staged copy that never reached the destination.

    Args:
        original: Path expected to hold the original.
        staging: Staging state accumulated while applying the move.
        report: Report that receives any conflict.
    """
    copy = staging.temp_path
    if copy is None or not entry_present(copy):
        return
    if staging.source_copied or not os.path.lexists(original):
        if discard_duplicate(copy, of=original, report=report):
            report.settle(original)
        return
    # The copy was interrupted and its source is still there, so what was
    # written so far is only a fragment.
    try:
        _txn._cleanup_path(copy)
    except (OSError, shutil.Error) as error:
        report.add(f"could not remove partial copy {copy}", copy, error=error)


def _restore_prior_destination(
    *,
    tombstone: Path,
    staging: _MoveStaging,
    destination: Path,
    vacated: bool,
    report: RecoveryReport,
) -> None:
    """Restore the content the move replaced, or prove it is still there.

    Args:
        tombstone: Staged prior destination content.
        staging: Staging state accumulated while applying the move.
        destination: Destination path of the move.
        vacated: Whether the moved data no longer occupies the destination.
        report: Report that receives any conflict.
    """
    if not vacated:
        report.add(f"kept the prior content of {destination} aside", tombstone)
        return
    if entry_present(tombstone) and entry_present(destination):
        # Either the move failed before replacing the destination, or something
        # else claimed the path since.
        restored = discard_duplicate(tombstone, of=destination, report=report)
    else:
        restored = restore_entry(
            tombstone,
            destination,
            folder=staging.destination_folder,
            report=report,
            stand_in=staging.stand_in,
        )
    if restored:
        report.settle(destination)


def _execute_replace(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    ledger: RecoveryLedger,
    undo: UndoEvidence | None,
    exclusive: bool = False,
) -> None:
    """Publish staged content at the destination and retire an EXDEV source.

    Args:
        source: Source path of the move.
        destination: Destination path to create or replace.
        staging: Staging state accumulated while applying the move.
        ledger: Entries set aside by earlier steps.
        undo: Evidence recorded from the backup.
        exclusive: Whether to refuse an occupied destination atomically.
    """
    if staging.destination_replaced:
        return
    if staging.temp_path is None:
        raise OSError(errno.EINVAL, "missing move staging path")
    staging.moved = record_entry(staging.temp_path, folder=staging.destination_folder)
    if staging.backups:
        staging.destination_tombstone = replace_backed(
            destination,
            staged=staging.temp_path,
            record=staging.moved,
            original=source if staging.source_copied else None,
            backup=staging.backups[0],
            undo=undo,
            ledger=ledger,
        )
        staging.temp_path = None
    elif exclusive:
        _exclusive_rename.rename_exclusive(staging.temp_path, destination)
    else:
        staging.temp_path.replace(destination)
    staging.destination_replaced = True
    staging.moved = staging.moved.published_at(destination)
    if staging.verified is None:
        sync_directory(destination.parent)
    else:
        try:
            flush_directory(destination.parent)
        except OSError as error:
            # Publication may or may not survive a crash. Keep every version.
            report = RecoveryReport()
            report.watch(
                source, destination, staging.destination_tombstone, *staging.backups
            )
            raise report.to_error(
                "could not flush the published move",
                operation="fs.move",
                file_path=source,
                details={"error": str(error)},
            ) from error
    if not staging.source_moved_to_temp:
        held = temporary_path(source)
        rename_to_free(source, held)
        staging.source_tombstone = held

    if source.parent != destination.parent:
        sync_directory(source.parent)
    if staging.verified and staging.source_tombstone:
        staging.verified.verify(staging.source_tombstone, destination, renamed=True)


def _move_failure(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    ledger: RecoveryLedger,
    file_path: Path,
    error: OSError | shutil.Error,
) -> Exception:
    """Build the move failure error after rolling back staged state.

    Args:
        source: Source path of the failed move.
        destination: Destination path of the failed move.
        staging: Staging state accumulated before the failure.
        ledger: Record shared by all steps of the transaction.
        file_path: Source path as the caller gave it.
        error: Underlying filesystem error.

    Returns:
        Structured operation error. When prior state could not be restored it is
        a ``FileSystemRecoveryError`` naming every path that still holds data.
    """
    # The logs are not complete yet, so nothing that depends on them is shared.
    report = RecoveryReport(
        ledger=RecoveryLedger(
            stand_ins=ledger.stand_ins,
            remade=ledger.remade,
            set_aside=ledger.set_aside,
        ),
    )
    _restore_prior_state(
        source=source,
        destination=destination,
        staging=staging,
        report=report,
    )
    if staging.source_tombstone is not None:
        report.watch(source)
    if isinstance(error, BackupConflict):
        report.add(str(error), *error.paths)
    if not report.problems:
        for backup in staging.backups:
            discard_duplicate(backup, of=destination, report=report)
        drop_empty_directories(staging.backup_directories)
    if report.problems:
        return report.to_error(
            "failed to apply filesystem move and to restore prior state",
            operation="fs.move",
            file_path=file_path,
            details={"error": str(error)},
        )
    return operation_error(
        operation=FileOperation.MOVE,
        path=file_path,
        error=error,
    )


def _stage_existing_destination(
    *,
    destination: Path,
    backup_options: BackupOptions,
    staging: _MoveStaging,
    ledger: RecoveryLedger,
    undo: UndoEvidence | None,
) -> None:
    """Back up and stage an existing destination before replacing it.

    Args:
        destination: Existing destination path about to be replaced.
        backup_options: Backup configuration for the replaced destination.
        staging: Staging state to record the backup and tombstone in.
        undo: Evidence for later command reversal.
        ledger: Record shared by all steps, which receives the backup.
    """
    if backup_options.enabled and (target := entry_identity(destination)) is not None:
        if any(identity == target for _, identity in staging.source_folder):
            raise OSError(errno.EINVAL, "cannot move an entry over its own ancestor")
    destination_backup = create_backup(
        destination,
        options=backup_options,
        undo=undo,
        created_directories=staging.backup_directories,
        leave_out=ledger.set_aside.leave_out,
    )
    if destination_backup is not None:
        staging.backups.append(destination_backup)
        ledger.record_backup(destination_backup)
        return
    if backup_options.enabled:
        raise OSError("could not keep a backup of the destination")
    replaced = entry_identity(destination)
    tombstone, _ = stage_destination_for_replace(destination)
    staging.destination_tombstone = tombstone
    staging.stand_in = replaced, entry_identity(tombstone)


def _is_other_spelling(source: Path, destination: Path) -> bool:
    """Return whether both names are known to be spellings of one entry.

    Linux calls the target taken when only upper and lower case change, and macOS
    when only the Unicode form does. Nothing else can be there then.
    """
    try:
        if not os.path.samestat(source.lstat(), destination.lstat()):
            return False
    except OSError:
        return False
    return same_entry(source, destination)


def _rename_to_vacant(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
) -> None:
    """Rename the source straight to a vacant target, or to another spelling.

    Args:
        source: Source path to move.
        destination: Target that was vacant when checked.
        staging: Staging state to record the outcome in.

    Raises:
        OSError: When the rename fails, or the target is taken by now.
    """
    staging.moved = record_entry(source, folder=staging.destination_folder)
    try:
        _exclusive_rename.rename_exclusive(source, destination)
    except _exclusive_rename.ExclusiveRenameUnsupportedError:
        # Linux answers an ordinary rename with success here and does nothing.
        if platform.system() == "Linux" or not _is_other_spelling(source, destination):
            raise
        source.replace(destination)
    except FileExistsError:
        if not _is_other_spelling(source, destination):
            raise
        temp_path = temporary_path(destination)
        _exclusive_rename.rename_exclusive(source, temp_path)
        staging.temp_path = temp_path
        staging.source_moved_to_temp = True
        return
    staging.source_moved_to_temp = True
    staging.destination_replaced = True
    staging.moved = staging.moved.published_at(destination)
    sync_directory(destination.parent)
    if source.parent != destination.parent:
        sync_directory(source.parent)


def _stage_source_into_temp(
    *,
    source: Path,
    destination: Path,
    staging: _MoveStaging,
    ledger: RecoveryLedger,
    stack: contextlib.ExitStack,
    vacant: bool = False,
) -> None:
    """Move the source directly or into staging, falling back to copy on EXDEV.

    Args:
        source: Source path to move.
        destination: Destination path, used for direct rename and recursion guard.
        staging: Staging state to record the rename outcome in.
        ledger: Record shared by all steps. What they set aside is not copied.
        stack: Keeps verification handles open through retirement.
        vacant: Whether ``destination`` was vacant when checked.

    Raises:
        OSError: When the rename fails for a reason other than ``EXDEV``, or
            when the copy fallback would recurse into the source tree.
    """
    staging.source_touched = True
    try:
        if vacant:
            _rename_to_vacant(source=source, destination=destination, staging=staging)
        else:
            staging.temp_path = temporary_path(destination)
            source.replace(staging.temp_path)
            staging.source_moved_to_temp = True
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        # No private name is ours until the copy claims it.
        temp_path, staging.temp_path = staging.temp_path, None
        reject_recursive_directory_copy(
            source=source,
            destination=destination,
            operation=FileOperation.MOVE,
        )
        if vacant:
            _exclusive_rename.check_exclusive_rename_support(destination.parent)
        omitted = ledger.set_aside.leave_out
        original = Entry.capture(source, stack, omitted) if CAN_PIN else None
        temp_path = temp_path or temporary_path(destination)
        staging.temp_path = temp_path
        try:
            _txn.copy_path(
                source=source,
                destination=temp_path,
                leave_out=ledger.set_aside.leave_out,
            )
        except NameTakenError:
            staging.temp_path = None
            raise
        staging.source_copied = True
        if original is None:
            # Windows cannot rename a file that is held open: compare it once.
            sync_path(temp_path)
            if not same_content(temp_path, source, omitted=omitted):
                raise OSError(f"copy of {source} differs at {temp_path}") from None
            return
        staging.verified = MoveCopy(original, Entry.capture(temp_path, stack), omitted)
        staging.verified.verify(source, temp_path)


def _validate_move(
    *,
    source: Path,
    destination: Path,
) -> None:
    """Validate a move request before touching the filesystem.

    Args:
        source: Source path to move.
        destination: Destination path to create or replace.

    Raises:
        FileNotFoundError: When the source or destination parent is missing.
    """
    validate_source(source=source, operation=FileOperation.MOVE)
    validate_destination_parent(destination)
