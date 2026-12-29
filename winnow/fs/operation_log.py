"""Structured log entries for filesystem operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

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
        return result
