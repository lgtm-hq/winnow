"""Structured log entries for filesystem operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum, auto
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import UUID, uuid4

from winnow.fs._compare import Content
from winnow.fs.operations import FileOperation, OperationStatus

if TYPE_CHECKING:
    from pydantic import TypeAdapter


@cache
def _log_adapter() -> TypeAdapter[OperationLog]:
    """Build the schema once, only when reading history."""
    from pydantic import TypeAdapter

    return TypeAdapter(OperationLog)


@dataclass(slots=True)
class UndoEvidence:
    """Content recorded while publishing files or links, independent of storage."""

    version: Literal[1]
    published: Content | None = None
    backup: Content | None = None
    overwritten: bool = False
    copied: bool = False
    spelling: bool | None = None


class UndoStep(StrEnum):
    """Filesystem effects in the order reported by an undo."""

    ORIGINAL_STAGED = auto()
    ORIGINAL_RESTORED = auto()
    COPY_HELD = auto()
    BACKUP_STAGED = auto()
    BACKUP_RESTORED = auto()
    COPY_REMOVED = auto()


@dataclass(frozen=True, slots=True)
class UndoProgress:
    """Verified steps of one reversal. The token locates its private names.

    A pending step may have changed disk without leaving a verifiable result.
    Only a verified final state is complete.
    """

    done: tuple[UndoStep, ...] = ()
    complete: bool = False
    token: UUID = field(default_factory=uuid4)
    pending: UndoStep | None = None

    def as_dict(self) -> dict[str, object]:
        """Keep the result independent of the saga storage format."""
        return {
            "done": [step.value for step in self.done],
            "complete": self.complete,
            "token": self.token.hex,
            "pending": self.pending.value if self.pending else None,
        }


@dataclass(slots=True)
class OperationLog:
    """Record of an applied filesystem operation.

    Args:
        operation: Operation type that was applied.
        source: Source path used by the operation, when applicable.
        destination: Destination path used by the operation, when applicable.
        backups: Persistent backup paths created for the operation.
        created_paths: Filesystem paths created or staged by the operation.
        status: Current lifecycle state of the operation.
        progress: Steps already performed by a file undo, if attempted.
        undo: Versioned evidence for a reversible file command.
        retained_paths: Paths that still hold data because rolling the operation
            back could not finish. Empty unless a rollback was incomplete.
    """

    operation: FileOperation
    source: Path | None = None
    destination: Path | None = None
    backups: tuple[Path, ...] = field(default_factory=tuple)
    created_paths: tuple[Path, ...] = field(default_factory=tuple)
    status: OperationStatus = OperationStatus.APPLIED
    retained_paths: tuple[Path, ...] = field(default_factory=tuple)
    undo: UndoEvidence | None = None
    progress: UndoProgress | None = None

    @staticmethod
    def from_dict(data: Mapping[str, object]) -> OperationLog:
        """Read history without granting undo authority to a legacy record."""
        log: OperationLog = _log_adapter().validate_python(dict(data), extra="forbid")
        return log

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation of the operation log.

        Returns:
            Operation metadata with paths represented as strings.
        """
        result: dict[str, object] = {
            "operation": self.operation.value,
            "status": self.status.value,
        }
        if self.source is not None:
            result["source"] = str(self.source)
        if self.destination is not None:
            result["destination"] = str(self.destination)
        if self.backups:
            result["backups"] = [str(path) for path in self.backups]
        if self.created_paths:
            result["created_paths"] = [str(path) for path in self.created_paths]
        if self.retained_paths:
            result["retained_paths"] = [str(path) for path in self.retained_paths]
        if self.undo is not None:
            result["undo"] = asdict(self.undo)
        if self.progress is not None:
            result["progress"] = self.progress.as_dict()
        return result
