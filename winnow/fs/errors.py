"""Filesystem-specific exceptions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path

from winnow.exceptions import WinnowError
from winnow.fs._compare import entry_present
from winnow.fs.operations import FileOperation


class FileSystemOperationError(WinnowError):
    """Raised when an atomic filesystem operation cannot be applied."""


class BackupRequiredError(FileSystemOperationError):
    """A reversible operation would discard an entry without a backup.

    Args:
        operation: Command operation that requires a backup.
        path: Entry that would be deleted or overwritten.
    """

    def __init__(self, operation: FileOperation, path: Path) -> None:
        message = (
            "To delete this entry, keep a backup for undo."
            if operation == FileOperation.DELETE
            else "To replace an existing entry, keep a backup or choose a free name."
        )
        super().__init__(message, operation=f"fs.{operation.value}", file_path=path)


class FileSystemRecoveryError(FileSystemOperationError):
    """Raised when restoring prior state would lose data, so it was left on disk.

    Args:
        message: Human-readable error description.
        operation: Name of the operation being recovered.
        file_path: Path the operation was applied to.
        retained_paths: Every path that still holds data to recover from.
        details: Additional structured metadata about the failure.
    """

    def __init__(
        self,
        message: str,
        *,
        operation: str | None = None,
        file_path: Path | None = None,
        retained_paths: Iterable[Path] = (),
        details: Mapping[str, object] | None = None,
    ) -> None:
        self.retained_paths = tuple(retained_paths)
        super().__init__(
            message,
            operation=operation,
            file_path=file_path,
            details={
                **(details or {}),
                "retained_paths": [str(path) for path in self.retained_paths],
            },
        )

    def drop_vanished_paths(self) -> None:
        """Stop naming paths known to be moved or removed by a later step."""
        self.retained_paths = tuple(
            path for path in self.retained_paths if entry_present(path)
        )
        self.context = replace(
            self.context,
            details={
                **self.context.details,
                "retained_paths": [str(path) for path in self.retained_paths],
            },
        )


class FileSystemRollbackError(WinnowError):
    """Raised when an explicit rollback cannot fully restore prior state."""
