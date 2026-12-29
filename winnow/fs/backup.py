"""Backup helpers for destructive filesystem operations."""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from winnow.fs._cleanup import (
    CleanupStep,
    cleanup_path,
    drop_empty_directories,
    restore_tombstone,
    run_cleanups,
)
from winnow.fs._compare import FileEvidence, LeaveOut, file_evidence, locate_entry
from winnow.fs._path_ops import (
    copy_path,
    missing_directories,
    path_exists,
    remove_path,
    sync_path,
    temporary_path,
)
from winnow.fs.backup_options import BackupOptions
from winnow.fs.errors import FileSystemOperationError
from winnow.fs.operation_log import UndoEvidence


def create_backup(
    path: Path,
    *,
    options: BackupOptions | None = None,
    created_directories: list[Path] | None = None,
    leave_out: LeaveOut | None = None,
    undo: UndoEvidence | None = None,
) -> Path | None:
    """Create a persistent backup of an existing filesystem path.

    Args:
        path: File, directory, or symlink to back up.
        options: Backup behavior configuration.
        created_directories: Receives the default backup directory if this call
            creates it, so a caller that fails later can remove it again.
        undo: Receives evidence from the private copy before publication.
        leave_out: Picks the entries beneath a directory that are not backed up.

    Returns:
        Path to the backup with parent links resolved, or ``None`` when backups
        are disabled or the source path does not exist.
    """
    backup_options = options or BackupOptions()
    if not backup_options.enabled or not path_exists(path):
        return None

    backup_directory = backup_options.directory or path.parent / ".winnow-backups"
    _reject_nested_backup_directory(path=path, backup_directory=backup_directory)
    is_new = backup_options.directory is None and not path_exists(backup_directory)
    backup_directory.mkdir(parents=True, exist_ok=True)
    backup_path = _unique_backup_path(
        path=path,
        backup_directory=backup_directory,
        suffix=backup_options.suffix,
    )
    staging_path = backup_directory / f".{backup_path.name}.{uuid4().hex}.partial"
    try:
        copy_path(source=path, destination=staging_path, leave_out=leave_out)
        sync_path(staging_path)
        if undo is not None:
            undo.backup = file_evidence(staging_path)
        staging_path.replace(backup_path)
    except (OSError, shutil.Error) as error:
        run_cleanups(
            error,
            [lambda: cleanup_path(staging_path, remove=remove_path)],
        )
        if is_new:
            drop_empty_directories([backup_directory])
        raise
    if is_new and created_directories is not None:
        created_directories.append(backup_directory)
    # A step that is undone later may remove a link that this path goes through.
    return locate_entry(backup_path)


def stage_restore(backup: Path, staged: Path, expected: FileEvidence) -> FileEvidence:
    """Prepare a fresh copy for exclusive restoration, keeping the backup.

    Args:
        backup: Previously checked backup.
        staged: Private name beside the restoration target.
        expected: Evidence recorded when creating the backup.

    Returns:
        Evidence for the copy, which has its own identity.

    Raises:
        OSError: When the copy does not contain the recorded backup bytes.
    """
    copy_path(source=backup, destination=staged)
    sync_path(staged)
    copied = file_evidence(staged)
    if copied is None or copied.sha256 != expected.sha256:
        raise OSError(f"backup changed while restoring {backup}")
    return copied


def restore_backup(
    backup_path: Path,
    destination: Path,
) -> None:
    """Restore a backup to a destination path.

    Args:
        backup_path: Existing backup path to restore.
        destination: Destination path to replace with the backup contents.

    Raises:
        FileSystemOperationError: When the restore cannot be applied. The prior
            destination is preserved when restoration fails.
    """
    created_parent_dirs: list[Path] = []
    staging_path: Path | None = None
    tombstone: Path | None = None
    try:
        created_parent_dirs = _create_parent_directories(destination.parent)
        staging_path = temporary_path(destination)
        copy_path(source=backup_path, destination=staging_path)
        sync_path(staging_path)
        if path_exists(destination):
            tombstone = temporary_path(destination)
            destination.replace(tombstone)
        staging_path.replace(destination)
    except (OSError, shutil.Error) as error:
        operation_error = FileSystemOperationError(
            "failed to restore filesystem backup",
            operation="fs.restore",
            file_path=destination,
            details={"error": str(error)},
        )
        cleanups: list[CleanupStep] = []
        if staging_path is not None:
            staged = staging_path
            cleanups.append(lambda: cleanup_path(staged, remove=remove_path))
        if tombstone is not None:
            cleanups.append(
                lambda: restore_tombstone(
                    tombstone=tombstone,
                    destination=destination,
                )
            )
        cleanups.append(lambda: _cleanup_created_directories(created_parent_dirs))
        run_cleanups(operation_error, cleanups)
        raise operation_error from error
    if tombstone is not None and path_exists(tombstone):
        try:
            remove_path(tombstone)
        except (OSError, shutil.Error) as error:
            raise FileSystemOperationError(
                "failed to clean up restored filesystem backup",
                operation="fs.restore.cleanup",
                file_path=destination,
                details={
                    "error": str(error),
                    "restored": True,
                    "tombstone": str(tombstone),
                    "tombstone_remains": True,
                },
            ) from error


def _cleanup_created_directories(created_dirs: list[Path]) -> None:
    """Remove directories created for a failed restore, leaf first."""
    errors: list[OSError] = []
    for created_dir in reversed(created_dirs):
        try:
            created_dir.rmdir()
        except FileNotFoundError:
            continue
        except OSError as cleanup_error:
            errors.append(cleanup_error)
    if errors:
        for secondary_error in errors[1:]:
            errors[0].add_note(f"parent cleanup failed: {secondary_error}")
        raise errors[0]


def _create_parent_directories(parent: Path) -> list[Path]:
    """Create missing destination parents and return only newly created dirs."""
    created_dirs: list[Path] = []
    for missing_dir in missing_directories(parent):
        missing_dir.mkdir()
        created_dirs.append(missing_dir)
    return created_dirs


def _reject_nested_backup_directory(
    *,
    path: Path,
    backup_directory: Path,
) -> None:
    """Reject a backup directory located inside the source directory.

    Copying a directory into a backup location nested inside that directory would
    make ``copytree`` recurse into the backup it is creating.

    Raises:
        FileSystemOperationError: When the backup directory is inside the source.
    """
    if not path.is_dir() or path.is_symlink():
        return
    source_root = path.resolve()
    backup_root = backup_directory.resolve()
    if backup_root == source_root or backup_root.is_relative_to(source_root):
        raise FileSystemOperationError(
            "backup directory must not be nested inside the source path",
            operation="fs.backup",
            file_path=path,
            details={"backup_directory": str(backup_directory)},
        )


def _unique_backup_path(
    *,
    path: Path,
    backup_directory: Path,
    suffix: str,
) -> Path:
    """Return a backup path that does not already exist."""
    while True:
        candidate = backup_directory / f"{path.name}.{uuid4().hex}{suffix}"
        if not path_exists(candidate):
            return candidate
