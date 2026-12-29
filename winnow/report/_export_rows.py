"""Row-insert helpers for :func:`winnow.report.export.export_run`.

Each helper issues its statements through the cursor of the caller's open
transaction and implements one slice of the export row mapping: the run row,
the media files, the duplicate groups with their member and best-file links,
and the filesystem operations.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from winnow.exceptions import ReportError
from winnow.models.media import MediaMetadata
from winnow.report._connection import MSG_NO_ROW_ID
from winnow.report.schema import TERMINAL_RUN_STATUSES

if TYPE_CHECKING:
    from winnow.report.export import RunExport

MSG_RUN_NOT_FOUND = "run to replace does not exist"
MSG_TIME_ORDER = "completion precedes run start"

_OPERATION = "export_run"
_CHUNK_SIZE = 500
_CREATION_DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

_SELECT_NOW = "SELECT strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_INSERT_RUN = (
    "INSERT INTO report_runs "
    "(id, root_path, status, started_at, completed_at, total_files, "
    "duplicate_count, notes) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?);"
)
_INSERT_MEDIA_FILE = (
    "INSERT INTO media_files (id, run_id, path, filename, media_type, size_bytes, "
    "content_hash, creation_date, quality_score, metadata) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"
)
_INSERT_GROUP = (
    "INSERT INTO duplicate_groups "
    "(id, run_id, group_number, media_type, file_count, target_path) "
    "VALUES (?, ?, ?, ?, ?, ?);"
)
_INSERT_OPERATION = (
    "INSERT INTO operations "
    "(run_id, media_file_id, operation, status, source, destination, id, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE(?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now')));"
)


def _format_creation_date(dt: datetime) -> str:
    """Render a datetime as the UTC ``creation_date`` column value.

    Args:
        dt: Datetime to format; naive values are treated as UTC.

    Returns:
        The datetime as ``YYYY-MM-DDTHH:MM:SSZ`` in UTC.
    """
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone(UTC).strftime(_CREATION_DATE_FORMAT)


def _metadata_json(metadata: MediaMetadata | None) -> str | None:
    """Serialize media metadata for the ``metadata`` column.

    Args:
        metadata: Extracted metadata, if any.

    Returns:
        Compact JSON without ``None`` fields, or ``None`` when absent.
    """
    if metadata is None:
        return None
    encoded: str = metadata.model_dump_json(exclude_none=True)
    return encoded


@dataclass
class _PreviousRows:
    """Keys and operation times that a cascade would otherwise discard."""

    files: dict[str, int] = field(default_factory=dict)
    groups: dict[int, int] = field(default_factory=dict)
    operations: list[sqlite3.Row] = field(default_factory=list)


def _format_run_time(value: datetime) -> str:
    """Return the aware instant in SQLite's UTC millisecond format."""
    return (
        value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    )


def _run_times(
    cursor: sqlite3.Cursor,
    export: RunExport,
    stored: sqlite3.Row | None,
) -> tuple[str, str | None]:
    """Resolve missing times once, preserving even a stored NULL completion."""
    start, end = export.started_at, export.completed_at
    if start is not None and end is not None:
        # Check actual instants before losing sub-millisecond precision.
        if end.astimezone(UTC) < start.astimezone(UTC):
            raise ReportError(MSG_TIME_ORDER, operation=_OPERATION)
        return _format_run_time(start), _format_run_time(end)

    started = stored["started_at"] if stored is not None else None
    if start is not None:
        started = _format_run_time(start)
    completed = None
    if end is not None:
        completed = _format_run_time(end)
    elif stored is not None and stored["status"] == export.status:
        completed = stored["completed_at"]
    elif export.status in TERMINAL_RUN_STATUSES:
        (completed,) = cursor.execute(_SELECT_NOW).fetchone()
        # A clock that was set back must not cost the finished run its report.
        started = started or completed
        completed = max(started, completed)
    if started is None:
        (started,) = cursor.execute(_SELECT_NOW).fetchone()
        # With only a finish given, the start is not later than that.
        started = min(started, completed or started)
    # Stored times stay as they are, also when a clock once ran backwards.
    supplied = start is not None or end is not None
    if supplied and completed is not None and completed < started:
        raise ReportError(MSG_TIME_ORDER, operation=_OPERATION)
    return started, completed


def _insert_run(
    cursor: sqlite3.Cursor,
    *,
    export: RunExport,
    run_id: int | None,
) -> tuple[int, _PreviousRows]:
    """Insert the ``report_runs`` row, replacing an existing run if asked.

    Args:
        cursor: Cursor bound to the open export transaction.
        export: Run facts to persist.
        run_id: Existing run to replace, or ``None`` to create a new run.

    Returns:
        The inserted run id and child keys from the previous export.

    Raises:
        ReportError: If ``run_id`` names a run that does not exist, or SQLite
            does not report a row id for the insert.
    """
    previous = _PreviousRows()
    stored = None
    if run_id is not None:
        stored = cursor.execute(
            "SELECT started_at, completed_at, status FROM report_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if stored is None:
            raise ReportError(
                MSG_RUN_NOT_FOUND,
                operation=_OPERATION,
                details={"run_id": run_id},
            )
    start, end = _run_times(cursor, export, stored)
    if run_id is not None:
        cursor.execute("SELECT path, id FROM media_files WHERE run_id = ?", (run_id,))
        previous.files = dict(cursor)
        cursor.execute(
            "SELECT group_number, id FROM duplicate_groups WHERE run_id = ?", (run_id,)
        )
        previous.groups = dict(cursor)
        previous.operations = cursor.execute(
            "SELECT run_id, media_file_id, operation, status, source, destination, "
            "id, created_at FROM operations WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()
        cursor.execute("DELETE FROM report_runs WHERE id = ?;", (run_id,))
    cursor.execute(
        _INSERT_RUN,
        (
            run_id,
            str(export.root_path),
            str(export.status),
            start,
            end,
            len(export.files),
            sum(len(group.files) for group in export.groups),
            export.notes,
        ),
    )
    inserted = cursor.lastrowid
    if inserted is None:
        raise ReportError(MSG_NO_ROW_ID, operation=_OPERATION)
    return inserted, previous


def _insert_media_files(
    cursor: sqlite3.Cursor,
    *,
    export: RunExport,
    run_id: int,
    previous: dict[str, int],
) -> dict[str, int]:
    """Insert every media file and return the path to row id map.

    Args:
        cursor: Cursor bound to the open export transaction.
        export: Run facts to persist.
        run_id: Identifier of the owning run.
        previous: File ids by path.

    Returns:
        Mapping from ``str(path)`` to the inserted ``media_files.id``.
    """
    rows = [
        (
            previous.get(str(media.path)),
            run_id,
            str(media.path),
            media.path.name,
            str(media.media_type),
            media.size_bytes,
            export.content_hashes.get(media.path),
            _format_creation_date(media.creation_date),
            export.quality_scores.get(media.path),
            _metadata_json(media.metadata),
        )
        for media in export.files
    ]
    for start in range(0, len(rows), _CHUNK_SIZE):
        cursor.executemany(_INSERT_MEDIA_FILE, rows[start : start + _CHUNK_SIZE])
    if len(previous) == len(rows) and all(row[0] is not None for row in rows):
        return previous
    cursor.execute("SELECT id, path FROM media_files WHERE run_id = ?;", (run_id,))
    return {row["path"]: row["id"] for row in cursor.fetchall()}


def _insert_groups(
    cursor: sqlite3.Cursor,
    *,
    export: RunExport,
    run_id: int,
    file_ids: Mapping[str, int],
    previous: Mapping[int, int],
) -> None:
    """Insert duplicate groups and link members and best files to them.

    Args:
        cursor: Cursor bound to the open export transaction.
        export: Run facts to persist.
        run_id: Identifier of the owning run.
        file_ids: Mapping from ``str(path)`` to ``media_files.id``.
        previous: Group ids by number.
    """
    for group in export.groups:
        target = None if group.target_path is None else str(group.target_path)
        cursor.execute(
            _INSERT_GROUP,
            (
                previous.get(group.group_number),
                run_id,
                group.group_number,
                str(group.media_type),
                len(group.files),
                target,
            ),
        )
        group_id = cursor.lastrowid
        cursor.executemany(
            "UPDATE media_files SET group_id = ? WHERE id = ?;",
            [(group_id, file_ids[str(member)]) for member in group.files],
        )
        members = {str(member) for member in group.files}
        best_file_id = file_ids[target] if target in members else None
        if best_file_id is not None:
            cursor.execute(
                "UPDATE duplicate_groups SET best_file_id = ? WHERE id = ?;",
                (best_file_id, group_id),
            )


def _insert_operations(
    cursor: sqlite3.Cursor,
    *,
    export: RunExport,
    run_id: int,
    file_ids: Mapping[str, int],
    previous: list[sqlite3.Row],
) -> None:
    """Insert filesystem operations, resolving each source to its file row.

    Args:
        cursor: Cursor bound to the open export transaction.
        export: Run facts to persist.
        run_id: Identifier of the owning run.
        file_ids: Mapping from ``str(path)`` to ``media_files.id``.
        previous: Stored operations in insertion order.
    """
    rows = [
        (
            run_id,
            None if log.source is None else file_ids.get(str(log.source)),
            str(log.operation),
            str(log.status),
            None if log.source is None else str(log.source),
            None if log.destination is None else str(log.destination),
        )
        for log in export.operations
    ]
    # Operations have no natural key. Reuse their ids and creation times
    # only when the ordered log matches in full, including repeated entries.
    same = len(rows) == len(previous) and all(
        row == old[:6] for row, old in zip(rows, previous, strict=True)
    )
    cursor.executemany(
        _INSERT_OPERATION,
        (
            row + (previous[i][6:] if same else (None, None))
            for i, row in enumerate(rows)
        ),
    )


__all__ = [
    "_format_creation_date",
    "_insert_groups",
    "_insert_media_files",
    "_insert_operations",
    "_insert_run",
    "_metadata_json",
]
