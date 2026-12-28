"""Shared cleanup and tombstone-restore helpers.

These helpers used to live as diverging private copies in both
:mod:`winnow.fs.backup` and :mod:`winnow.fs.transaction`. They are kept in one
internal module so rollback and cleanup fixes land in a single place, with the
stricter error-aggregation semantics as the only behavior.
"""

from __future__ import annotations

import contextlib
import shutil
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from winnow.fs._compare import entry_folder, locate_entry
from winnow.fs._path_ops import path_exists, remove_path
from winnow.fs._recovery import RecoveryReport, restore_entry
from winnow.fs._set_aside import SetAsideEntries
from winnow.fs.errors import FileSystemOperationError

CleanupStep = Callable[[], object]
RemoveStep = Callable[[Path], None]


def cleanup_path(
    path: Path,
    *,
    remove: RemoveStep = remove_path,
) -> None:
    """Remove a path when it exists.

    Args:
        path: File, directory, or symlink path to remove.
        remove: Removal primitive to apply. Callers may pass their own
            module's binding so removal policy stays overridable per caller.
    """
    if path_exists(path):
        remove(path)


def cleanup_backups(
    backups: Sequence[Path],
    *,
    cleanup: RemoveStep = cleanup_path,
) -> None:
    """Remove persistent backups orphaned by a failed operation.

    Args:
        backups: Backup paths created before the operation failed.
        cleanup: Removal callable applied to each backup path. Callers may
            pass their own module's binding so removal stays patchable per
            caller.

    Raises:
        FileSystemOperationError: When any backup cannot be removed. Every
            backup is attempted before the aggregate error is raised.
    """
    errors: list[Exception] = []
    for backup in backups:
        try:
            cleanup(backup)
        except (OSError, shutil.Error) as cleanup_error:
            errors.append(cleanup_error)
    if not errors:
        return
    aggregate_error = FileSystemOperationError(
        "failed to clean up filesystem backups",
        operation="fs.backup.cleanup",
        details={"errors": [str(error) for error in errors]},
    )
    for secondary_error in errors[1:]:
        aggregate_error.add_note(f"backup cleanup failed: {secondary_error}")
    raise aggregate_error from errors[0]


def drop_empty_directories(directories: Iterable[Path]) -> None:
    """Remove directories that a failed operation created and left empty.

    A missing or an extra entry would make a folder look changed to the rollback
    of the step that moved it.

    Args:
        directories: Directories the failed operation created.
    """
    for directory in directories:
        with contextlib.suppress(OSError):
            directory.rmdir()


def commit_tombstones(
    set_aside: SetAsideEntries,
    *tombstones: Path | None,
) -> None:
    """Delete staging tombstones after a successful commit, wherever they are now.

    Args:
        set_aside: Index that knows where each tombstone is.
        *tombstones: Tombstone paths to discard; ``None`` entries are skipped.

    Raises:
        OSError: When any of them could not be removed. Every one is attempted, and
            the message names each that is left.
    """
    problems: list[str] = []
    for tombstone in tombstones:
        if tombstone is None:
            continue
        try:
            current = set_aside.locate(tombstone)
        except OSError as error:
            problems.append(str(error))
            continue
        try:
            if current is not None:
                remove_path(current)
        except (OSError, shutil.Error) as error:
            problems.append(f"could not remove {current}, which was set aside: {error}")
    if problems:
        raise OSError("; ".join(problems))


def restore_tombstone(
    *,
    tombstone: Path,
    destination: Path,
) -> None:
    """Restore a tombstoned destination if the tombstone was created.

    An entry that took the destination since is newer and stays. The tombstone
    then stays as well, and the error says where.

    Args:
        tombstone: Staged tombstone path holding the prior destination.
        destination: Destination path to restore the tombstone to.

    Raises:
        OSError: When the destination is occupied or the tombstone cannot be
            moved back.
    """
    if not path_exists(tombstone):
        return
    report = RecoveryReport()
    restore_entry(
        tombstone,
        locate_entry(destination),
        folder=entry_folder(destination),
        report=report,
    )
    if report.problems:
        kept = ", ".join(str(path) for path in report.retained)
        raise OSError(f"{'; '.join(report.problems)} (data is kept at {kept})")


def run_cleanups(
    error: BaseException,
    cleanups: Sequence[CleanupStep],
) -> None:
    """Run cleanup callables without masking the original operation error.

    Each callable is executed defensively so a cleanup failure never replaces
    the error that triggered the handler. Any cleanup failure is attached to
    ``error`` as a note for diagnostics, including nested notes raised by
    aggregating cleanups.

    Args:
        error: Operation error to annotate with cleanup failures.
        cleanups: Cleanup callables to execute in order.
    """
    for cleanup in cleanups:
        try:
            cleanup()
        except (OSError, shutil.Error, FileSystemOperationError) as cleanup_error:
            error.add_note(f"cleanup failed: {cleanup_error}")
            for note in getattr(cleanup_error, "__notes__", ()):
                error.add_note(f"cleanup detail: {note}")
