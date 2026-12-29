"""Reversible filesystem commands for the winnow pipeline.

Each command wraps the atomic helpers in :mod:`winnow.fs` so file mutations stay
crash-safe and reversible. Commands implement the command pattern: :meth:`execute`
applies a change and records enough state to reverse it, while :meth:`undo`
restores the prior filesystem state. Commands serialize to and from plain dicts so
a saga can persist them in a transaction log and reconstruct them later.

The low-level atomic helpers allow irreversible changes. Commands now refuse
deletes and overwrites with backups disabled, even for previously stored
commands. A move or copy to a free name needs no backup and uses an exclusive
rename to protect late arrivals. Older logs remain readable, but undo cannot
recover discarded content or proceed without recorded evidence.

The base :class:`Command` owns the shared lifecycle (re-execution guards, error
wrapping, log bookkeeping) and derives serialization from dataclass fields, so
each concrete command only supplies its filesystem call and its reversal.
"""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import ClassVar

from winnow.exceptions import PipelineError
from winnow.fs import (
    BackupOptions,
    FileOperation,
    FileSystemTransaction,
    OperationLog,
    atomic_mkdir,
)
from winnow.fs._undo import undo_file
from winnow.fs.errors import (
    BackupRequiredError,
    FileSystemOperationError,
    FileSystemRecoveryError,
)
from winnow.fs.operation_log import UndoProgress
from winnow.pipeline._command_fields import (
    Decoder,
    decode_backup,
    decode_bool,
    decode_fields,
    decode_int,
    decode_path,
)
from winnow.pipeline.saga_schema import READABLE_ARGS_SCHEMA_VERSIONS

_FS_ERRORS = (FileSystemOperationError, OSError, shutil.Error)
_ENVELOPE_KEYS = frozenset({"command", "schema"})


class UndoConflictError(PipelineError):
    """The operation could not be reversed safely. Inspect the recovery paths."""

    progress: UndoProgress | None = None


@dataclass(slots=True)
class Command(ABC):
    """Abstract reversible filesystem command.

    Concrete commands mutate the filesystem through :mod:`winnow.fs` atomic
    helpers. A failed :meth:`execute` leaves the filesystem unchanged because the
    underlying helpers roll back partial work. A successful :meth:`execute` records
    the state required for :meth:`undo` to restore the prior filesystem contents.

    Subclasses implement :meth:`_apply` and :meth:`_revert`; the base class
    handles execution-state tracking, error wrapping, and dict serialization
    derived from the subclass's dataclass fields. Each subclass lists a decoder
    for every field in ``_decoders``; a field without one cannot be decoded.
    """

    command_name: ClassVar[str]
    _decoders: ClassVar[Mapping[str, Decoder]] = {}
    _execute_path_field: ClassVar[str] = "path"
    _undo_path_field: ClassVar[str] = "path"

    _log: OperationLog | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    _last_undo: OperationLog | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def execute(self) -> OperationLog:
        """Apply the command's filesystem mutation.

        Returns:
            Structured log entry describing the applied operation.

        Raises:
            PipelineError: When the mutation cannot be applied or has already run.
        """
        if self._log is not None:
            raise PipelineError(
                "command has already been executed",
                operation=f"pipeline.{self.command_name}.execute",
            )
        try:
            log = self._apply()
        except BackupRequiredError as error:
            raise PipelineError(
                error.message,
                operation=f"pipeline.{self.command_name}.execute",
                file_path=error.context.file_path,
            ) from error
        except _FS_ERRORS as error:
            raise _wrap_error(
                error,
                command=self.command_name,
                path=getattr(self, self._execute_path_field),
            ) from error
        self._log = log
        self._last_undo = None
        return log

    def undo(self) -> UndoProgress:
        """Reverse a previously executed command.

        Reversal needs recorded evidence and exclusive rename support.
        A conflict names all potential recovery paths. Keep
        them until the conflict is resolved. Retry with this command or its
        updated operation log to verify completed steps and finish the rest.

        Returns:
            The completed steps, including any verified on a retry.

        Raises:
            PipelineError: When the command has not run or cannot be reversed.
        """
        log = self._log or self._last_undo
        if log is None:
            raise PipelineError(
                "cannot undo a command that has not been executed",
                operation=f"pipeline.{self.command_name}.undo",
            )
        try:
            self._revert(log)
        except FileSystemRecoveryError as error:
            conflict = UndoConflictError(
                error.message,
                operation=f"pipeline.{self.command_name}.undo",
                file_path=error.context.file_path,
                details=error.context.details,
            )
            conflict.progress = log.progress
            raise conflict from error
        except _FS_ERRORS as error:
            raise _wrap_error(
                error,
                command=self.command_name,
                path=getattr(self, self._undo_path_field),
                undo=True,
            ) from error
        if log.progress is not None:
            self._last_undo = log
        self._log = None
        return log.progress or UndoProgress(complete=True)

    def to_dict(self) -> dict[str, object]:
        """Serialize the command to a JSON-friendly dict.

        Returns:
            Declarative command parameters keyed by ``command`` type name, with
            one entry per dataclass field in declaration order.
        """
        payload: dict[str, object] = {"command": self.command_name}
        for spec in fields(self):
            if not spec.init:
                continue
            value = getattr(self, spec.name)
            if isinstance(value, Path):
                payload[spec.name] = str(value)
            elif isinstance(value, BackupOptions):
                payload[spec.name] = _backup_to_dict(value)
            else:
                payload[spec.name] = value
        return payload

    @staticmethod
    def from_dict(data: Mapping[str, object]) -> Command:
        """Reconstruct a command from its serialized representation.

        Decoding is strict and touches no files. Two forms are readable, both
        with the same fields:

        - the plain :meth:`to_dict` result, which has no ``schema`` tag and is
          read as version 1;
        - a saga log record, which adds an integer ``schema`` tag.

        A field may be omitted only when its dataclass has a default for it.
        Values are never converted from another type, and unknown fields are
        refused rather than dropped.

        Args:
            data: Mapping produced by :meth:`to_dict`, optionally tagged.

        Returns:
            A fresh, unexecuted command instance.

        Raises:
            PipelineError: When the command type is missing or unknown, the
                schema version is unsupported, or a field is missing, unknown
                or malformed.
        """
        if not isinstance(data, Mapping):
            raise PipelineError(
                "serialized command is not a mapping",
                operation="pipeline.command.from_dict",
                details={"type": type(data).__name__},
            )
        name = data.get("command")
        if not isinstance(name, str):
            problem = "has an invalid" if "command" in data else "is missing a"
            raise PipelineError(
                f"serialized command {problem} 'command' type",
                operation="pipeline.command.from_dict",
                details={"data": dict(data)},
            )
        try:
            _check_schema(data)
            command_type = _COMMAND_REGISTRY.get(name)
            if command_type is None:
                raise PipelineError(
                    "unknown pipeline command type",
                    operation="pipeline.command.from_dict",
                    details={"command": name},
                )
            return command_type._from_dict(data)
        except ValueError as error:
            raise PipelineError(
                f"cannot decode serialized command '{name}': {error}",
                operation="pipeline.command.from_dict",
                details={"data": dict(data)},
            ) from error

    @classmethod
    def _from_dict(cls, data: Mapping[str, object]) -> Command:
        """Build a concrete command from its serialized fields.

        Raises:
            ValueError: When a field is missing, unknown or malformed.
        """
        payload = {
            key: value for key, value in data.items() if key not in _ENVELOPE_KEYS
        }
        return cls(**decode_fields(fields(cls), cls._decoders, payload))

    @abstractmethod
    def _apply(self) -> OperationLog:
        """Perform the filesystem mutation and return its operation log."""

    @abstractmethod
    def _revert(self, log: OperationLog) -> None:
        """Reverse the filesystem mutation recorded in ``log``."""


@dataclass(slots=True)
class _TransferCommand(Command):
    """Base for commands that transfer content from a source to a destination.

    Args:
        source: Existing path to transfer.
        destination: Destination path to create or replace.
        backup: Backup configuration used when overwriting the destination.
    """

    _execute_path_field: ClassVar[str] = "source"
    _undo_path_field: ClassVar[str] = "destination"
    _decoders: ClassVar[Mapping[str, Decoder]] = {
        "source": decode_path,
        "destination": decode_path,
        "backup": decode_backup,
    }

    source: Path
    destination: Path
    backup: bool | BackupOptions = True


@dataclass(slots=True)
class MoveFile(_TransferCommand):
    """Move a file, directory, or symlink to a new location.

    Undo supports regular files and symlinks. Folder undo is refused.

    Args:
        source: Existing path to move.
        destination: Destination path to create or replace.
        backup: Backup configuration used when overwriting the destination.
    """

    command_name: ClassVar[str] = "move_file"

    def _apply(self) -> OperationLog:
        """Move ``source`` onto ``destination``."""
        with FileSystemTransaction(backup=self.backup, record_undo=True) as transaction:
            return transaction.move(self.source, self.destination)

    def _revert(self, log: OperationLog) -> None:
        """Reverse only the recorded move."""
        undo_file(log, FileOperation.MOVE, self.source, self.destination)


@dataclass(slots=True)
class CopyFile(_TransferCommand):
    """Copy a file, directory, or symlink to a new location.

    Undo supports regular files and symlinks. Folder undo is refused.

    Args:
        source: Existing path to copy.
        destination: Destination path to create or replace.
        backup: Backup configuration used when overwriting the destination.
    """

    command_name: ClassVar[str] = "copy_file"

    def _apply(self) -> OperationLog:
        """Copy ``source`` onto ``destination``."""
        with FileSystemTransaction(backup=self.backup, record_undo=True) as transaction:
            return transaction.copy(self.source, self.destination)

    def _revert(self, log: OperationLog) -> None:
        """Reverse only the recorded copy."""
        undo_file(log, FileOperation.COPY, self.source, self.destination)


@dataclass(slots=True)
class DeleteFile(Command):
    """Delete a file, directory, or symlink, retaining a backup for undo.

    Undo supports regular files and symlinks. Folder undo is refused.

    Args:
        path: Existing path to delete.
        backup: Backup configuration. A backup is required for :meth:`execute`.
    """

    command_name: ClassVar[str] = "delete_file"
    _decoders: ClassVar[Mapping[str, Decoder]] = {
        "path": decode_path,
        "backup": decode_backup,
    }

    path: Path
    backup: bool | BackupOptions = True

    def _apply(self) -> OperationLog:
        """Delete ``path`` after staging a backup."""
        with FileSystemTransaction(backup=self.backup, record_undo=True) as transaction:
            return transaction.delete(self.path)

    def _revert(self, log: OperationLog) -> None:
        """Reverse only the recorded delete."""
        undo_file(log, FileOperation.DELETE, self.path)


@dataclass(slots=True)
class CreateDirectory(Command):
    """Create a directory, tracking created directories for undo.

    Args:
        path: Directory path to create.
        parents: Whether missing parent directories should be created.
        exist_ok: Whether an existing directory should be accepted.
    """

    command_name: ClassVar[str] = "create_directory"
    _decoders: ClassVar[Mapping[str, Decoder]] = {
        "path": decode_path,
        "parents": decode_bool,
        "exist_ok": decode_bool,
    }

    path: Path
    parents: bool = True
    exist_ok: bool = False

    def _apply(self) -> OperationLog:
        """Create ``path`` and record the directories that were created."""
        return atomic_mkdir(
            path=self.path,
            parents=self.parents,
            exist_ok=self.exist_ok,
        )

    def _revert(self, log: OperationLog) -> None:
        """Remove directories created by :meth:`execute`, leaf first.

        Raises:
            PipelineError: When a created directory is not empty and therefore
                cannot be safely removed.
        """
        for created in reversed(log.created_paths):
            if not created.is_dir():
                continue
            try:
                created.rmdir()
            except FileNotFoundError:
                continue
            except OSError as error:
                raise _wrap_error(
                    error,
                    command=self.command_name,
                    path=created,
                    undo=True,
                ) from error


def _backup_to_dict(backup: bool | BackupOptions) -> object:
    """Serialize a backup configuration to a JSON-friendly value."""
    if isinstance(backup, BackupOptions):
        return {
            "enabled": backup.enabled,
            "directory": (
                str(backup.directory) if backup.directory is not None else None
            ),
            "suffix": backup.suffix,
        }
    return backup


def _check_schema(data: Mapping[str, object]) -> None:
    """Refuse a payload tagged with a version this release cannot read.

    Raises:
        ValueError: When the tag is not an integer or not a readable version.
    """
    if "schema" not in data:
        return
    try:
        version = decode_int(data["schema"])
    except ValueError as error:
        raise ValueError(f"schema version: {error}") from error
    if version not in READABLE_ARGS_SCHEMA_VERSIONS:
        raise ValueError(f"unsupported schema version {version}")


def _wrap_error(
    error: Exception,
    *,
    command: str,
    path: Path,
    undo: bool = False,
) -> PipelineError:
    """Wrap a low-level filesystem error as a :class:`PipelineError`."""
    phase = "undo" if undo else "execute"
    return PipelineError(
        f"pipeline command {command} failed during {phase}",
        operation=f"pipeline.{command}.{phase}",
        file_path=path,
        details={"error": str(error)},
    )


_COMMAND_REGISTRY: dict[str, type[Command]] = {
    command.command_name: command
    for command in (MoveFile, CopyFile, DeleteFile, CreateDirectory)
}


__all__ = [
    "Command",
    "CopyFile",
    "CreateDirectory",
    "DeleteFile",
    "MoveFile",
    "UndoConflictError",
]
