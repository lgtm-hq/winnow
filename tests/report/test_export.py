"""Tests for exporting a pipeline run into the report database."""

from __future__ import annotations

import json
import multiprocessing
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from multiprocessing.synchronize import Barrier
from pathlib import Path

import pytest
from assertpy import assert_that

from winnow.exceptions import ReportError
from winnow.fs.operation_log import OperationLog
from winnow.fs.operations import FileOperation
from winnow.models.duplicates import DuplicateGroup
from winnow.models.media import MediaFile, MediaMetadata, MediaType
from winnow.report import ReportDatabase, RunExport, RunStatus, export_run
from winnow.report import export as export_module
from winnow.report._export_rows import _format_creation_date, _metadata_json

ROOT = Path("/library")
TABLES = ("report_runs", "media_files", "duplicate_groups", "operations")
CREATED = datetime(2024, 3, 5, 10, 0, tzinfo=UTC)


def _media(name: str, *, metadata: MediaMetadata | None = None) -> MediaFile:
    """Build an image ``MediaFile`` under the test root.

    Args:
        name: Filename (with extension) of the media file.
        metadata: Optional extracted metadata.

    Returns:
        A populated media file.
    """
    return MediaFile(
        path=ROOT / name,
        media_type=MediaType.IMAGE,
        creation_date=CREATED,
        extension=Path(name).suffix,
        size_bytes=1024,
        metadata=metadata,
    )


def _row_counts(
    database: ReportDatabase,
    *,
    run_id: int | None = None,
) -> dict[str, int]:
    """Count rows per report table, optionally scoped to one run.

    Args:
        database: Connected report database.
        run_id: Restrict counts to this run when given.

    Returns:
        Mapping from table name to row count.
    """
    counts: dict[str, int] = {}
    for table in TABLES:
        if run_id is None:
            rows = database._query(
                f"SELECT COUNT(*) AS n FROM {table};",  # nosec B608 - fixed table names
            )
        else:
            column = "id" if table == "report_runs" else "run_id"
            rows = database._query(
                f"SELECT COUNT(*) AS n FROM {table} WHERE {column} = ?;",  # nosec B608 - fixed table names
                (run_id,),
            )
        counts[table] = rows[0]["n"]
    return counts


@pytest.fixture
def sample_export() -> RunExport:
    """Build a run with 5 files, 1 group of 2 and 2 operations.

    Returns:
        The sample run export.
    """
    files = [_media(f"IMG_{index:04d}.jpg") for index in range(1, 6)]
    group = DuplicateGroup(
        group_number=1,
        media_type=MediaType.IMAGE,
        files=[files[0].path, files[1].path],
        target_path=files[1].path,
    )
    operations = [
        OperationLog(
            operation=FileOperation.MOVE,
            source=files[0].path,
            destination=ROOT / "dupes" / "IMG_0001.jpg",
        ),
        OperationLog(
            operation=FileOperation.COPY,
            source=files[2].path,
            destination=ROOT / "sorted" / "IMG_0003.jpg",
        ),
    ]
    return RunExport(
        root_path=ROOT,
        files=files,
        groups=[group],
        operations=operations,
        notes="session-1",
        content_hashes={files[0].path: "abc123"},
        quality_scores={files[1].path: 0.75},
    )


def test_export_run_round_trip(
    report_db: ReportDatabase,
    sample_export: RunExport,
) -> None:
    """A full export links files, groups and operations to each other."""
    run_id = export_run(report_db, sample_export)

    run = report_db.get_run(run_id)
    assert_that(run).is_not_none()
    if run is None:
        pytest.fail("expected exported run to exist")
    assert_that(run.total_files).is_equal_to(5)
    assert_that(run.duplicate_count).is_equal_to(2)
    assert_that(run.status).is_equal_to(RunStatus.COMPLETED)
    assert_that(run.completed_at).is_not_none()
    assert_that(run.notes).is_equal_to("session-1")

    files = {record.path: record for record in report_db.list_media_files(run_id)}
    assert_that(files).is_length(5)
    (group,) = report_db.list_duplicate_groups(run_id)
    members = [files[str(path)] for path in sample_export.groups[0].files]
    assert_that([member.group_id for member in members]).is_equal_to(
        [group.id, group.id],
    )
    assert_that(files[str(ROOT / "IMG_0003.jpg")].group_id).is_none()
    assert_that(group.file_count).is_equal_to(2)
    assert_that(group.best_file_id).is_equal_to(files[str(ROOT / "IMG_0002.jpg")].id)
    assert_that(files[str(ROOT / "IMG_0001.jpg")].content_hash).is_equal_to("abc123")
    assert_that(files[str(ROOT / "IMG_0002.jpg")].quality_score).is_equal_to(0.75)

    operations = report_db.list_operations(run_id)
    assert_that(operations).is_length(2)
    for record in operations:
        assert_that(record.source).is_not_none()
        assert_that(record.media_file_id).is_equal_to(files[str(record.source)].id)


def test_export_run_is_idempotent_with_run_id(
    report_db: ReportDatabase,
    sample_export: RunExport,
) -> None:
    """Re-exporting under the same run id replaces rows without double-counting."""
    first_id = export_run(report_db, sample_export)
    before = _row_counts(report_db, run_id=first_id)

    second_id = export_run(report_db, sample_export, run_id=first_id)

    assert_that(second_id).is_equal_to(first_id)
    assert_that(_row_counts(report_db, run_id=first_id)).is_equal_to(before)
    assert_that(_row_counts(report_db)).is_equal_to(before)


def test_reexport_preserves_run_timestamps(report_db: ReportDatabase) -> None:
    """A later export must keep both times recorded by the first export."""
    now = "2024-03-05T10:00:00.123Z"
    report_db._require_connection().create_function("strftime", 2, lambda *_: now)
    export = RunExport(root_path=ROOT, files=())
    run_id = export_run(report_db, export)
    query = "SELECT started_at, completed_at FROM report_runs WHERE id = ?"
    before = tuple(report_db._query(query, (run_id,))[0])

    now = "2024-03-06T09:00:00.123Z"
    export_run(report_db, export, run_id=run_id)

    assert_that(tuple(report_db._query(query, (run_id,))[0])).is_equal_to(before)


def _snapshot(db: ReportDatabase) -> list[list[sqlite3.Row]]:
    """Read every column, including linked ids and operation timestamps."""
    return [
        db._query("SELECT * FROM report_runs ORDER BY id"),
        db._query("SELECT * FROM media_files ORDER BY id"),
        db._query("SELECT * FROM duplicate_groups ORDER BY id"),
        db._query("SELECT * FROM operations ORDER BY id"),
    ]


def test_reexport_preserves_every_run_column(
    report_db: ReportDatabase,
    sample_export: RunExport,
) -> None:
    """An identical replacement also keeps every dependent row intact."""
    now = "2024-03-05T10:00:00.123Z"
    report_db._require_connection().create_function("strftime", 2, lambda *_: now)
    run_id = export_run(report_db, sample_export)
    before = _snapshot(report_db)
    now = "2024-03-06T09:00:00.123Z"
    export_run(report_db, sample_export, run_id=run_id)
    assert_that(_snapshot(report_db)).is_equal_to(before)


def test_failed_reexport_restores_first_export(
    report_db: ReportDatabase,
    sample_export: RunExport,
) -> None:
    """An operation insert failure rolls back the replacement and its cascades."""
    run_id = export_run(report_db, sample_export)
    before = _snapshot(report_db)
    report_db._write(
        "CREATE TRIGGER fail BEFORE INSERT ON operations BEGIN "
        "SELECT RAISE(ABORT, 'injected'); END",
        (),
    )
    changed = replace(
        sample_export, started_at=CREATED, completed_at=CREATED, notes="new"
    )
    with pytest.raises(ReportError, match="write failed"):
        export_run(report_db, changed, run_id=run_id)
    assert_that(_snapshot(report_db)).is_equal_to(before)


def test_export_writes_given_timestamps(report_db: ReportDatabase) -> None:
    """Convert offsets before truncating, then round-trip the exact UTC text."""
    start = CREATED.replace(microsecond=123999)
    end = CREATED.replace(
        hour=16, microsecond=999999, tzinfo=timezone(timedelta(hours=5, minutes=30))
    )
    export = RunExport(root_path=ROOT, files=(), started_at=start, completed_at=end)
    run_id = export_run(report_db, export)
    (run,) = report_db.list_runs()
    assert_that(run.started_at).is_equal_to("2024-03-05T10:00:00.123Z")
    assert_that(run.completed_at).is_equal_to("2024-03-05T10:30:00.999Z")
    replay = replace(
        export,
        started_at=datetime.fromisoformat(run.started_at),
        completed_at=datetime.fromisoformat(str(run.completed_at)),
    )
    export_run(report_db, replay, run_id=run_id)
    assert_that(report_db.get_run(run_id)).is_equal_to(run)


@pytest.mark.parametrize("start", [True, False])
def test_naive_timestamp_rejected(report_db: ReportDatabase, start: bool) -> None:
    """Either naive timestamp is rejected before the first write."""
    naive = CREATED.replace(tzinfo=None)
    export = RunExport(
        root_path=ROOT,
        files=(),
        started_at=naive if start else None,
        completed_at=None if start else naive,
    )
    with pytest.raises(ReportError, match="timezone-aware") as exc:
        export_run(report_db, export)
    assert_that(exc.value.context.operation).is_equal_to("export_run")
    assert_that(report_db.list_runs()).is_empty()


def test_completion_before_start_rejected(report_db: ReportDatabase) -> None:
    """Reject reversed times even when either endpoint is inherited."""
    export = RunExport(
        root_path=ROOT, files=(), started_at=CREATED, completed_at=CREATED
    )
    run_id = export_run(report_db, export)
    before = _snapshot(report_db)
    for invalid in (
        replace(export, started_at=CREATED.replace(microsecond=1)),
        replace(export, started_at=None, completed_at=CREATED - timedelta(seconds=1)),
        replace(export, started_at=CREATED + timedelta(seconds=1), completed_at=None),
    ):
        with pytest.raises(ReportError, match="precedes"):
            export_run(report_db, invalid, run_id=run_id)
        assert_that(_snapshot(report_db)).is_equal_to(before)


def test_reexport_with_new_status_sets_completed_at(report_db: ReportDatabase) -> None:
    """Finishing records the transition time and reopening clears it."""
    now = "2024-03-05T10:01:00.000Z"
    report_db._require_connection().create_function("strftime", 2, lambda *_: now)
    running = RunExport(root_path=ROOT, files=(), status=RunStatus.RUNNING)
    run_id = export_run(report_db, replace(running, started_at=CREATED))
    for status in (RunStatus.COMPLETED, RunStatus.FAILED):
        export_run(report_db, replace(running, status=status), run_id=run_id)
        (run,) = report_db.list_runs()
        assert_that(run.completed_at).is_equal_to(now)
        now = "2024-03-05T10:02:00.000Z"
    export_run(report_db, running, run_id=run_id)
    (reopened,) = report_db.list_runs()
    assert_that(reopened.started_at).is_equal_to("2024-03-05T10:00:00.000Z")
    assert_that(reopened.completed_at).is_none()


def test_finish_without_a_start(report_db: ReportDatabase) -> None:
    """A caller may know only when an earlier run ended."""
    for status in (RunStatus.COMPLETED, RunStatus.RUNNING):
        export = RunExport(
            root_path=ROOT, files=(), completed_at=CREATED, status=status
        )
        run_id = export_run(report_db, export)
        (run,) = [run for run in report_db.list_runs() if run.id == run_id]
        assert_that(run.completed_at).is_equal_to("2024-03-05T10:00:00.000Z")
        assert_that(run.started_at).is_equal_to(run.completed_at)


def test_stored_times_in_the_wrong_order_are_kept(report_db: ReportDatabase) -> None:
    """An older run may have ended before it began. It can still be exported."""
    run_id = export_run(report_db, RunExport(root_path=ROOT, files=()))
    report_db._write(
        "UPDATE report_runs SET started_at = ?, completed_at = ? WHERE id = ?",
        ("2024-03-05T10:00:05.000Z", "2024-03-05T10:00:04.000Z", run_id),
    )
    before = _snapshot(report_db)
    export_run(report_db, RunExport(root_path=ROOT, files=()), run_id=run_id)
    assert_that(_snapshot(report_db)).is_equal_to(before)


def test_time_out_of_range_is_refused(report_db: ReportDatabase) -> None:
    """The first moment of the calendar does not exist in UTC further east."""
    first = datetime.min.replace(tzinfo=timezone(timedelta(hours=2)))
    with pytest.raises(ReportError, match="out of range"):
        export_run(report_db, RunExport(root_path=ROOT, files=(), started_at=first))
    assert_that(report_db.list_runs()).is_empty()


def test_changed_operation_gets_a_new_time(
    report_db: ReportDatabase, sample_export: RunExport
) -> None:
    """A list of the same length with other content is not the same list."""
    now = "2024-03-05T10:00:00.123Z"
    report_db._require_connection().create_function("strftime", 2, lambda *_: now)
    run_id = export_run(report_db, sample_export)
    first, *rest = sample_export.operations
    now = "2024-03-06T09:00:00.123Z"
    moved = replace(first, destination=Path("/elsewhere/photo.jpg"))
    changed = replace(sample_export, operations=[moved, *rest])
    export_run(report_db, changed, run_id=run_id)
    rows = report_db._query("SELECT created_at FROM operations")
    assert_that({row["created_at"] for row in rows}).is_equal_to({now})


def test_operations_point_at_files_added_later(
    report_db: ReportDatabase, sample_export: RunExport
) -> None:
    """A second export with other files links to the rows it has just written."""
    run_id = export_run(report_db, replace(sample_export, operations=[]))
    added = _media("added.jpg")
    moved = replace(sample_export.operations[0], source=added.path)
    changed = replace(
        sample_export, files=[*sample_export.files, added], operations=[moved]
    )
    export_run(report_db, changed, run_id=run_id)
    rows = report_db._query(
        "SELECT path FROM operations JOIN media_files "
        "ON media_files.id = operations.media_file_id"
    )
    assert_that([row["path"] for row in rows]).is_equal_to([str(added.path)])


def test_clock_set_back_during_a_run(report_db: ReportDatabase) -> None:
    """A finish taken from the clock is never earlier than the start."""
    now = "2024-03-05T09:59:00.000Z"
    report_db._require_connection().create_function("strftime", 2, lambda *_: now)
    export_run(report_db, RunExport(root_path=ROOT, files=(), started_at=CREATED))
    (run,) = report_db.list_runs()
    assert_that(run.completed_at).is_equal_to(run.started_at)
    assert_that(run.started_at).is_equal_to("2024-03-05T10:00:00.000Z")


def test_reexport_with_a_file_added_before_the_others(
    report_db: ReportDatabase, sample_export: RunExport
) -> None:
    """A new row must not take the number an old row is about to get back."""
    run_id = export_run(report_db, sample_export)
    old = {f.path: f.id for f in report_db.list_media_files(run_id)}
    files = [_media("new.jpg"), *sample_export.files]
    export_run(report_db, replace(sample_export, files=files), run_id=run_id)
    new = {f.path: f.id for f in report_db.list_media_files(run_id)}
    assert_that(new).is_length(len(old) + 1)
    assert_that({path: new[path] for path in old}).is_equal_to(old)


def test_existing_database_keeps_times(tmp_path: Path) -> None:
    """A pre-existing terminal row can even have an unknown completion."""
    path = tmp_path / "legacy.db"
    with ReportDatabase(path) as db:
        run_id = db.create_run(root_path=ROOT, status=RunStatus.COMPLETED)
        before = _snapshot(db)
    with ReportDatabase(path) as db:
        export_run(db, RunExport(root_path=ROOT, files=()), run_id=run_id)
        assert_that(_snapshot(db)).is_equal_to(before)


def _write_run(path: Path, run_id: int, hour: int, barrier: Barrier) -> None:
    """Start competing replacements using separate database connections."""
    with ReportDatabase(path) as db:
        instant = CREATED.replace(hour=hour)
        export = RunExport(
            root_path=ROOT,
            files=[_media(f"{hour}.jpg")],
            notes=str(hour),
            started_at=instant,
            completed_at=instant,
        )
        barrier.wait(timeout=30)
        export_run(db, export, run_id=run_id)


def test_concurrent_replacements(tmp_path: Path) -> None:
    """Both writers succeed and the final times and file belong to one writer."""
    path = tmp_path / "runs.db"
    with ReportDatabase(path) as db:
        run_id = db.create_run(root_path=ROOT)
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(2)
        writers = [
            ctx.Process(target=_write_run, args=(path, run_id, hour, barrier))
            for hour in (11, 12)
        ]
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(timeout=45)
            assert_that(writer.exitcode).is_equal_to(0)
        (run,) = db.list_runs()
        (file,) = db.list_media_files(run_id)
        assert_that(run.notes).is_in("11", "12")
        assert_that(file.filename).is_equal_to(f"{run.notes}.jpg")
        assert_that(run.started_at).is_equal_to(f"2024-03-05T{run.notes}:00:00.000Z")
        assert_that(run.completed_at).is_equal_to(run.started_at)


def test_export_run_with_unknown_run_id_raises_and_writes_nothing(
    report_db: ReportDatabase,
) -> None:
    """Replacing a run that does not exist is an error, not an insert."""
    export = RunExport(root_path=ROOT, files=[_media("a.jpg")])

    with pytest.raises(ReportError) as exc_info:
        export_run(report_db, export, run_id=999)

    assert_that(exc_info.value.message).is_equal_to("run to replace does not exist")
    assert_that(exc_info.value.context.details).is_equal_to({"run_id": 999})
    assert_that(_row_counts(report_db)).is_equal_to(dict.fromkeys(TABLES, 0))


def test_export_run_rolls_back_on_failure(
    report_db: ReportDatabase,
    sample_export: RunExport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure part-way through the export leaves every table empty."""

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected")

    monkeypatch.setattr(export_module, "_insert_operations", _boom)

    with pytest.raises(RuntimeError):
        export_run(report_db, sample_export)

    assert_that(_row_counts(report_db)).is_equal_to(dict.fromkeys(TABLES, 0))


def test_export_run_populates_fts_index(
    report_db: ReportDatabase,
    sample_export: RunExport,
) -> None:
    """Exported filenames are searchable through the FTS triggers."""
    run_id = export_run(report_db, sample_export)

    results = report_db.search_media_files("IMG_0001")

    assert_that(results).is_length(1)
    assert_that(results[0].run_id).is_equal_to(run_id)
    assert_that(results[0].filename).is_equal_to("IMG_0001.jpg")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime(2024, 3, 5, 10, 0, tzinfo=UTC), "2024-03-05T10:00:00Z"),
        (datetime(2024, 3, 5, 10, 0), "2024-03-05T10:00:00Z"),
        (
            datetime(2024, 3, 5, 12, 0, tzinfo=timezone(timedelta(hours=2))),
            "2024-03-05T10:00:00Z",
        ),
    ],
    ids=["aware_utc", "naive", "aware_offset"],
)
def test_format_creation_date(value: datetime, expected: str) -> None:
    """Creation dates are rendered as UTC ``YYYY-MM-DDTHH:MM:SSZ``."""
    assert_that(_format_creation_date(value)).is_equal_to(expected)


def test_creation_date_is_stored_in_contract_format(
    report_db: ReportDatabase,
) -> None:
    """Aware and naive datetimes store the same creation_date string."""
    aware = _media("aware.jpg")
    naive = _media("naive.jpg").model_copy(
        update={"creation_date": datetime(2024, 3, 5, 10, 0)},
    )

    run_id = export_run(report_db, RunExport(root_path=ROOT, files=[aware, naive]))

    stored = {r.filename: r.creation_date for r in report_db.list_media_files(run_id)}
    assert_that(stored).is_equal_to(
        {"aware.jpg": "2024-03-05T10:00:00Z", "naive.jpg": "2024-03-05T10:00:00Z"},
    )


def test_metadata_json_round_trip(report_db: ReportDatabase) -> None:
    """Metadata is stored as JSON without None fields and reads back equal."""
    metadata = MediaMetadata(width=640, height=480, image_format="JPEG")
    assert_that(_metadata_json(None)).is_none()

    run_id = export_run(
        report_db,
        RunExport(root_path=ROOT, files=[_media("meta.jpg", metadata=metadata)]),
    )

    (record,) = report_db.list_media_files(run_id)
    if record.metadata is None:
        pytest.fail("expected metadata to be stored")
    assert_that(json.loads(record.metadata)).is_equal_to(
        {"width": 640, "height": 480, "image_format": "JPEG"},
    )
    assert_that(MediaMetadata.model_validate_json(record.metadata)).is_equal_to(
        metadata,
    )


def test_duplicate_path_raises_and_writes_nothing(report_db: ReportDatabase) -> None:
    """Repeated file paths are rejected before anything is written."""
    export = RunExport(root_path=ROOT, files=[_media("a.jpg"), _media("a.jpg")])

    with pytest.raises(ReportError) as exc_info:
        export_run(report_db, export)

    assert_that(exc_info.value.message).is_equal_to("duplicate path in export")
    assert_that(exc_info.value.context.operation).is_equal_to("export_run")
    assert_that(_row_counts(report_db)).is_equal_to(dict.fromkeys(TABLES, 0))


def test_unknown_group_member_raises_and_writes_nothing(
    report_db: ReportDatabase,
) -> None:
    """Groups referencing paths outside ``files`` are rejected before writing."""
    group = DuplicateGroup(
        group_number=1,
        media_type=MediaType.IMAGE,
        files=[ROOT / "a.jpg", ROOT / "missing.jpg"],
    )
    export = RunExport(root_path=ROOT, files=[_media("a.jpg")], groups=[group])

    with pytest.raises(ReportError) as exc_info:
        export_run(report_db, export)

    assert_that(exc_info.value.context.operation).is_equal_to("export_run")
    assert_that(_row_counts(report_db)).is_equal_to(dict.fromkeys(TABLES, 0))


def test_member_in_two_groups_raises_and_writes_nothing(
    report_db: ReportDatabase,
) -> None:
    """A path that belongs to more than one group is rejected before writing."""
    files = [_media("a.jpg"), _media("b.jpg"), _media("c.jpg")]
    groups = [
        DuplicateGroup(
            group_number=1,
            media_type=MediaType.IMAGE,
            files=[files[0].path, files[1].path],
        ),
        DuplicateGroup(
            group_number=2,
            media_type=MediaType.IMAGE,
            files=[files[1].path, files[2].path],
        ),
    ]

    with pytest.raises(ReportError) as exc_info:
        export_run(report_db, RunExport(root_path=ROOT, files=files, groups=groups))

    assert_that(exc_info.value.message).is_equal_to(
        "duplicate group member appears in more than one group",
    )
    assert_that(exc_info.value.context.details).is_equal_to({"group_number": 2})
    assert_that(_row_counts(report_db)).is_equal_to(dict.fromkeys(TABLES, 0))


def test_repeated_member_within_group_raises(report_db: ReportDatabase) -> None:
    """A group listing the same path twice is rejected before writing."""
    files = [_media("a.jpg"), _media("b.jpg")]
    group = DuplicateGroup(
        group_number=1,
        media_type=MediaType.IMAGE,
        files=[files[0].path, files[0].path],
    )

    with pytest.raises(ReportError):
        export_run(report_db, RunExport(root_path=ROOT, files=files, groups=[group]))

    assert_that(_row_counts(report_db)).is_equal_to(dict.fromkeys(TABLES, 0))


def test_export_run_target_outside_group_has_no_best_file(
    report_db: ReportDatabase,
) -> None:
    """A target path that is not a member never becomes ``best_file_id``."""
    files = [_media("a.jpg"), _media("b.jpg"), _media("c.jpg")]
    group = DuplicateGroup(
        group_number=1,
        media_type=MediaType.IMAGE,
        files=[files[0].path, files[1].path],
        target_path=files[2].path,
    )

    run_id = export_run(
        report_db,
        RunExport(root_path=ROOT, files=files, groups=[group]),
    )

    (stored_group,) = report_db.list_duplicate_groups(run_id)
    assert_that(stored_group.best_file_id).is_none()
    assert_that(stored_group.target_path).is_equal_to(str(files[2].path))


def test_export_run_running_status_has_no_completed_at(
    report_db: ReportDatabase,
) -> None:
    """A nonterminal status leaves ``completed_at`` unset."""
    run_id = export_run(
        report_db,
        RunExport(root_path=ROOT, files=[_media("a.jpg")], status=RunStatus.RUNNING),
    )

    run = report_db.get_run(run_id)
    if run is None:
        pytest.fail("expected exported run to exist")
    assert_that(run.status).is_equal_to(RunStatus.RUNNING)
    assert_that(run.completed_at).is_none()


def test_export_run_group_without_target_has_no_best_file(
    report_db: ReportDatabase,
) -> None:
    """A group without a target path stores a NULL ``best_file_id``."""
    files = [_media("a.jpg"), _media("b.jpg")]
    group = DuplicateGroup(
        group_number=1,
        media_type=MediaType.IMAGE,
        files=[files[0].path, files[1].path],
    )
    operations = [OperationLog(operation=FileOperation.MKDIR, destination=ROOT / "x")]

    run_id = export_run(
        report_db,
        RunExport(root_path=ROOT, files=files, groups=[group], operations=operations),
    )

    (stored_group,) = report_db.list_duplicate_groups(run_id)
    assert_that(stored_group.best_file_id).is_none()
    (operation,) = report_db.list_operations(run_id)
    assert_that(operation.media_file_id).is_none()
    assert_that(operation.source).is_none()


def test_export_run_chunks_large_file_sets(report_db: ReportDatabase) -> None:
    """More files than one executemany chunk are all persisted."""
    files = [_media(f"IMG_{index:05d}.jpg") for index in range(1, 1202)]

    run_id = export_run(report_db, RunExport(root_path=ROOT, files=files))

    assert_that(report_db.list_media_files(run_id)).is_length(1201)
