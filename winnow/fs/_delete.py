"""Delete operation: forward apply and tombstone handling.

Patchable filesystem helpers (``_cleanup_path``, ``_commit_tombstones``, ...)
are resolved through :mod:`winnow.fs.transaction` at call time so
failure-injection tests keep a single stable patch point.
"""

from __future__ import annotations

import shutil
from pathlib import Path

# Circular by design: winnow.fs.transaction imports this module and hosts the
# patchable helper bindings. Attributes are only resolved at call time, after
# both modules have fully initialized.
from winnow.fs import transaction as _txn
from winnow.fs._cleanup import drop_empty_directories
from winnow.fs._compare import Folder, entry_folder, locate_entry
from winnow.fs._guard import failed_backup, take_backed
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._operation import (
    AppliedOperation,
    operation_error,
    validate_source,
)
from winnow.fs._path_ops import temporary_path
from winnow.fs._recovery import RecoveryReport, check_undo, restore_entry
from winnow.fs.backup import create_backup
from winnow.fs.backup_options import BackupOptions
from winnow.fs.errors import BackupRequiredError
from winnow.fs.operation_log import OperationLog, UndoEvidence
from winnow.fs.operations import FileOperation


def apply_delete(
    *,
    path: Path,
    backup_options: BackupOptions,
    ledger: RecoveryLedger,
    undo: UndoEvidence | None = None,
) -> AppliedOperation:
    """Atomically delete a path using a staged tombstone.

    Args:
        path: Existing file, directory, or symlink to delete.
        backup_options: Backup configuration for the deleted path.
        undo: Evidence to fill for later command reversal.
        ledger: Record shared by all steps, which receives the backup
            and what is set aside.

    Returns:
        Applied operation with its log entry and lifecycle hooks.

    Raises:
        FileSystemOperationError: When the path cannot be deleted.
    """
    try:
        validate_source(source=path, operation=FileOperation.DELETE)
    except OSError as error:
        raise operation_error(
            operation=FileOperation.DELETE,
            path=path,
            error=error,
        ) from error
    if undo is not None and not backup_options.enabled:
        raise BackupRequiredError(FileOperation.DELETE, path)
    given, path = path, locate_entry(path)
    folder = entry_folder(path)
    backups: list[Path] = []
    backup_directories: list[Path] = []

    try:
        backup_path = create_backup(
            path,
            options=backup_options,
            undo=undo,
            created_directories=backup_directories,
            leave_out=ledger.set_aside.leave_out,
        )
        if backup_path is not None:
            backups.append(backup_path)
            ledger.record_backup(backup_path)
            tombstone = take_backed(path, backup=backup_path, undo=undo, ledger=ledger)
        elif backup_options.enabled:
            raise OSError("could not keep a backup of the entry to delete")
        else:
            tombstone = temporary_path(path)
            path.replace(tombstone)
    except (OSError, shutil.Error) as error:
        failure = operation_error(
            operation=FileOperation.DELETE,
            path=given,
            error=error,
        )
        if backups:
            failure = (
                failed_backup(
                    path, backups[0], error, operation="fs.delete", ledger=ledger
                )
                or failure
            )
        drop_empty_directories(backup_directories)
        raise failure from error

    ledger.set_aside.add(tombstone)
    log = OperationLog(
        undo=undo,
        operation=FileOperation.DELETE,
        source=given,
        backups=tuple(backups),
    )
    return AppliedOperation(
        log=log,
        rollback=lambda ledger: rollback_delete(
            path=path,
            folder=folder,
            tombstone=tombstone,
            backups=backups,
            ledger=ledger,
        ),
        commit=lambda: _txn._commit_tombstones(ledger.set_aside, tombstone),
    )


def rollback_delete(
    *,
    path: Path,
    folder: Folder,
    tombstone: Path,
    backups: list[Path],
    ledger: RecoveryLedger,
) -> None:
    """Return a deleted entry to its path if that is still vacant.

    Args:
        path: Path the entry was deleted from.
        folder: Folder the entry was deleted from.
        tombstone: Private name that holds the entry.
        backups: Persistent backups of the entry, which are kept.
        ledger: Paths that the whole rollback has to keep.

    Raises:
        FileSystemRecoveryError: When the entry could not be returned. It names
            every path that still holds data.
    """
    report = RecoveryReport(ledger=ledger)
    report.watch(path, tombstone, *backups)
    if check_undo(
        report,
        folders=[(path, folder, True)],
        staged=[tombstone],
    ):
        restore_entry(tombstone, path, folder=folder, report=report)
    if report.problems:
        raise report.to_error(
            "could not fully roll back filesystem delete",
            operation="fs.delete.rollback",
            file_path=path,
        )
