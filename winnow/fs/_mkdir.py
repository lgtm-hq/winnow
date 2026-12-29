"""Mkdir operation: forward apply and rollback of created directories.

Patchable filesystem helpers (``_missing_directories``, ...) are resolved
through :mod:`winnow.fs.transaction` at call time so failure-injection tests
keep a single stable patch point.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

# Circular by design: winnow.fs.transaction imports this module and hosts the
# patchable helper bindings. Attributes are only resolved at call time, after
# both modules have fully initialized.
from winnow.fs import transaction as _txn
from winnow.fs._compare import (
    EntryRecord,
    Folder,
    entry_present,
    record_entry,
)
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._operation import AppliedOperation, operation_error
from winnow.fs._path_ops import path_exists
from winnow.fs._recovery import RecoveryReport
from winnow.fs.operation_log import OperationLog
from winnow.fs.operations import FileOperation


def apply_mkdir(
    *,
    path: Path,
    parents: bool,
    exist_ok: bool,
) -> AppliedOperation:
    """Create a directory and prepare rollback for created directories.

    Args:
        path: Directory path to create.
        parents: Whether missing parent directories should be created.
        exist_ok: Whether an existing directory should be accepted.

    Returns:
        Applied operation with its log entry and lifecycle hooks.

    Raises:
        FileSystemOperationError: When the directory cannot be created.
    """
    created: dict[Path, EntryRecord] = {}

    try:
        if path_exists(path):
            if exist_ok and path.is_dir():
                log = OperationLog(
                    operation=FileOperation.MKDIR,
                    destination=path,
                )
                return AppliedOperation(
                    log=log,
                    rollback=lambda _ledger: None,
                    commit=lambda: None,
                )
            raise FileExistsError(path)
        _create_directories(path=path, parents=parents, created=created)
    except OSError as error:
        failure = operation_error(
            operation=FileOperation.MKDIR,
            path=path,
            error=error,
        )
        _txn._run_cleanups(
            failure,
            [lambda: rollback_mkdir(created, ledger=RecoveryLedger())],
        )
        raise failure from error

    log = OperationLog(
        operation=FileOperation.MKDIR,
        destination=path,
        created_paths=tuple(created),
    )
    return AppliedOperation(
        log=log,
        rollback=lambda ledger: rollback_mkdir(created, ledger=ledger),
        commit=lambda: None,
    )


def rollback_mkdir(
    created: dict[Path, EntryRecord],
    *,
    ledger: RecoveryLedger,
) -> None:
    """Roll back directories created by a mkdir operation.

    Directories that are already gone are ignored. Nothing is removed when one
    of them, or the folder they were made in, is now something else. If that folder
    is replaced by a link between this check and the removal, an empty directory
    of the same name can be removed where the link leads, but never a file.

    Args:
        created: Directories created by the operation, top-down, with the
            evidence that identifies each.
        ledger: Paths that the whole rollback has to keep.

    Raises:
        FileSystemRecoveryError: When a directory could not be removed.
    """
    if not created:
        return
    # A link on the way may lead elsewhere by now.
    created = {r.folder[0][0] / p.name: r for p, r in created.items()}
    report = RecoveryReport(ledger=ledger)
    top = next(iter(created))
    changed = (
        path
        for path, record in created.items()
        if entry_present(path) and not ledger.is_same(path, record.identity)
    )
    if ledger.holds(top):
        report.add(f"kept {top} because it holds retained data", top)
    elif not ledger.is_folder(top, created[top].folder):
        report.add(f"the folder of {top} was moved or replaced", top)
    elif (path := next(changed, None)) is not None:
        # The folders inside it were replaced along with it, so one name is enough.
        report.add(f"left a changed entry in place at {path}", path)
    else:
        _remove_empty_directories(created, report=report)
    if report.problems:
        raise report.to_error(
            "could not fully roll back filesystem mkdir",
            operation="fs.mkdir.rollback",
            file_path=top,
        )


def _remove_empty_directories(
    paths: Collection[Path],
    *,
    report: RecoveryReport,
) -> None:
    """Remove nested directories, leaf first, up to the first that has to stay.

    Args:
        paths: Directories to remove, top-down. Missing ones are ignored.
        report: Report that receives the directory that could not be removed.
    """
    for path in reversed(list(paths)):
        try:
            path.rmdir()
        except FileNotFoundError:
            continue
        except OSError as error:
            report.add(f"could not remove {path}", path, error=error)
            return


def _create_directories(
    *,
    path: Path,
    parents: bool,
    created: dict[Path, EntryRecord],
) -> None:
    """Create a directory path and note the directories created.

    Args:
        path: Directory path to create.
        parents: Whether missing parent directories should be created.
        created: Receives each directory as soon as it is made, ordered from
            highest parent to leaf, with the evidence that identifies it.
    """
    folder: Folder | None = None
    for missing_path in _txn._missing_directories(path) if parents else [path]:
        missing_path.mkdir()
        created[missing_path] = record = record_entry(missing_path, folder=folder)
        folder = (
            (record.folder[0][0] / missing_path.name, record.identity),
            *record.folder,
        )
