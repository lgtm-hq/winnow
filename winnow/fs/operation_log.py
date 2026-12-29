"""Structured log entries for filesystem operations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from winnow.fs._compare import FileEvidence, Identity, entry_identity, locate_entry
from winnow.fs.operations import FileOperation, OperationStatus

if TYPE_CHECKING:
    from pydantic import TypeAdapter


@cache
def _log_adapter() -> TypeAdapter[OperationLog]:
    """Build the schema once, only when reading history."""
    from pydantic import TypeAdapter

    return TypeAdapter(OperationLog)


def _json_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    """Emit identity tuples as arrays so a stored row equals its input."""
    return {
        key: list(value) if isinstance(value, tuple) else value for key, value in items
    }


@dataclass(slots=True)
class UndoEvidence:
    """Evidence captured before publication, never reconstructed from a later file."""

    version: Literal[1]
    source_parent: Identity | None
    destination_parent: Identity | None
    original: Identity | None
    published: FileEvidence | None = None
    backup: FileEvidence | None = None
    overwritten: bool = False

    @classmethod
    def begin(cls, source: Path, destination: Path | None = None) -> UndoEvidence:
        """Bind both parent folders and the source before applying the command."""
        return cls(
            version=1,
            source_parent=entry_identity(locate_entry(source).parent),
            destination_parent=(
                entry_identity(locate_entry(destination).parent)
                if destination
                else None
            ),
            original=entry_identity(source),
        )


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
        """Read current and legacy history without granting permission to undo it.

        Args:
            data: A JSON operation record.

        Returns:
            The decoded log. Legacy rows have no undo evidence.
        """
        log: OperationLog = _log_adapter().validate_json(
            json.dumps(dict(data)),
            strict=True,
            extra="forbid",
        )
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
            result["undo"] = asdict(self.undo, dict_factory=_json_fields)
        return result
