"""Tests for the durable SQLite saga session log."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.script_runner import run_script
from winnow.exceptions import SagaError
from winnow.fs import FileOperation, OperationLog
from winnow.pipeline import (
    CommandStatus,
    MoveFile,
    SagaLog,
    SessionStatus,
)
from winnow.pipeline import _saga_store as saga_store
from winnow.pipeline.saga_schema import SCHEMA_VERSION
from winnow.storage import read_schema_version

DIGEST = "0" * 64
FUTURE = datetime.now(UTC) + timedelta(days=1)
PAST = datetime.now(UTC) - timedelta(days=1)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Return the database path used by the log fixtures.

    Args:
        tmp_path: Per-test scratch directory.

    Returns:
        Path to a not-yet-created ``s.db``.
    """
    return tmp_path / "s.db"


@pytest.fixture
def saga_log(db_path: Path) -> Iterator[SagaLog]:
    """Yield an open file-backed saga log.

    Args:
        db_path: Database path fixture.

    Yields:
        An open :class:`SagaLog`, closed on teardown.
    """
    log = SagaLog(db_path)
    try:
        yield log
    finally:
        log.close()


def _move(tmp_path: Path, name: str) -> MoveFile:
    """Build a move command between two paths under ``tmp_path``.

    Args:
        tmp_path: Directory to place the paths in.
        name: Base name of the source file.

    Returns:
        An unexecuted :class:`MoveFile`.
    """
    return MoveFile(source=tmp_path / name, destination=tmp_path / f"{name}.moved")


def _new_session(log: SagaLog, tmp_path: Path) -> str:
    """Create a session with placeholder paths.

    Args:
        log: Log to record the session in.
        tmp_path: Directory used for source and destination.

    Returns:
        The new session identifier.
    """
    return log.create_session(
        config_digest=DIGEST,
        source=tmp_path / "src",
        destination=tmp_path / "dst",
    )


def _finished_session(log: SagaLog, tmp_path: Path, status: SessionStatus) -> str:
    """Create a session and immediately finish it with ``status``.

    Args:
        log: Log to record the session in.
        tmp_path: Directory used for source and destination.
        status: Terminal status to apply.

    Returns:
        The session identifier.
    """
    session_id = _new_session(log, tmp_path)
    log.finish_session(session_id=session_id, status=status)
    return session_id


def test_open_creates_schema_tables(saga_log: SagaLog, db_path: Path) -> None:
    """Opening a fresh log creates the version, sessions and commands tables."""
    with closing(sqlite3.connect(db_path)) as raw:
        names = {
            row[0]
            for row in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        columns = [row[1] for row in raw.execute("PRAGMA table_info(commands)")]
        version = read_schema_version(raw)

    assert_that(names).contains("schema_version", "sessions", "commands")
    assert_that(columns).is_equal_to(
        [
            "seq",
            "session_id",
            "command_type",
            "args_json",
            "log_json",
            "status",
            "started_at",
            "completed_at",
        ],
    )
    assert_that(version).is_equal_to(SCHEMA_VERSION)


def test_open_rejects_newer_schema(db_path: Path) -> None:
    """A database written by a newer build is refused with a SagaError."""
    with closing(sqlite3.connect(db_path)) as raw:
        raw.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY)")
        raw.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION + 1,))
        raw.commit()

    with pytest.raises(SagaError) as error:
        SagaLog(db_path)

    assert_that(error.value.context.details).contains_entry(
        {"found": SCHEMA_VERSION + 1},
    )


def test_default_path_lives_under_user_data_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a path the log is ``sessions.db`` in the (created) data dir."""
    monkeypatch.setenv("WINNOW_DATA_DIR", str(tmp_path / "data"))

    with SagaLog() as log:
        path = log.path

    assert_that(path).is_equal_to(tmp_path / "data" / "sessions.db")
    assert_that((tmp_path / "data" / "sessions.db").is_file()).is_true()


def test_memory_log_round_trips(tmp_path: Path) -> None:
    """An in-memory log supports the full write/read cycle."""
    with SagaLog(":memory:") as log:
        session_id = _new_session(log, tmp_path)
        seq = log.append_command(session_id=session_id, command=_move(tmp_path, "a"))

        assert_that(log.path).is_equal_to(":memory:")
        assert_that(log.list_commands(session_id)).extracting("seq").contains(seq)


def test_session_id_format(saga_log: SagaLog, tmp_path: Path) -> None:
    """Session ids are a UTC timestamp and eight hex characters."""
    session_id = _new_session(saga_log, tmp_path)

    assert_that(session_id).matches(r"^\d{8}T\d{6}-[0-9a-f]{8}$")


def test_create_session_records_running_session(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """A new session is ``running`` with its inputs and no commands."""
    session_id = _new_session(saga_log, tmp_path)

    record = saga_log.get_session(session_id)

    assert_that(record).is_not_none()
    if record is None:
        pytest.fail("expected a session record")
    assert_that(record.status).is_equal_to(SessionStatus.RUNNING)
    assert_that(record.completed_at).is_none()
    assert_that(record.command_count).is_equal_to(0)
    assert_that(record.config_digest).is_equal_to(DIGEST)
    assert_that(record.source).is_equal_to(str(tmp_path / "src"))
    assert_that(record.destination).is_equal_to(str(tmp_path / "dst"))
    assert_that(record.started_at).matches(r"\+00:00$")


def test_get_session_unknown_returns_none(saga_log: SagaLog) -> None:
    """Looking up an unknown id yields ``None`` rather than raising."""
    assert_that(saga_log.get_session("missing")).is_none()


def test_append_and_mark_done_populate_command_records(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """Commands are stored ``in_progress`` and gain their log when done."""
    session_id = _new_session(saga_log, tmp_path)
    command = _move(tmp_path, "a")
    seq = saga_log.append_command(session_id=session_id, command=command)
    pending = saga_log.list_commands(session_id)[0]

    op_log = OperationLog(
        operation=FileOperation.MOVE,
        source=command.source,
        destination=command.destination,
    )
    saga_log.mark_done(seq=seq, log=op_log)
    done = saga_log.list_commands(session_id)[0]

    assert_that(pending.status).is_equal_to(CommandStatus.IN_PROGRESS)
    assert_that(pending.log).is_none()
    assert_that(pending.completed_at).is_none()
    assert_that(pending.command_type).is_equal_to("move_file")
    assert_that(pending.args).is_equal_to({**command.to_dict(), "schema": 1})
    assert_that(done.status).is_equal_to(CommandStatus.DONE)
    assert_that(done.log).is_equal_to(op_log.as_dict())
    assert_that(done.completed_at).is_not_none()
    assert_that(done.timestamp).is_equal_to(pending.timestamp)


def test_list_commands_orders_and_pages_by_seq(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """Commands come back in ``seq`` order and ``limit``/``offset`` page them."""
    session_id = _new_session(saga_log, tmp_path)
    seqs = [
        saga_log.append_command(session_id=session_id, command=_move(tmp_path, name))
        for name in ("a", "b", "c")
    ]

    all_records = saga_log.list_commands(session_id)
    page = saga_log.list_commands(session_id, limit=1, offset=1)
    tail = saga_log.list_commands(session_id, offset=2)
    session = saga_log.get_session(session_id)

    assert_that(all_records).extracting("seq").is_equal_to(seqs)
    assert_that(page).extracting("seq").is_equal_to([seqs[1]])
    assert_that(tail).extracting("seq").is_equal_to([seqs[2]])
    assert_that(session).is_not_none()
    assert_that(getattr(session, "command_count", None)).is_equal_to(3)


def test_mark_command_and_finish_session_update_status(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """Explicit status changes stamp ``completed_at`` on both tables."""
    session_id = _new_session(saga_log, tmp_path)
    seq = saga_log.append_command(session_id=session_id, command=_move(tmp_path, "a"))

    saga_log.mark_command(seq=seq, status=CommandStatus.FAILED)
    saga_log.finish_session(session_id=session_id, status=SessionStatus.FAILED)

    command = saga_log.list_commands(session_id)[0]
    session = saga_log.get_session(session_id)
    assert_that(command.status).is_equal_to(CommandStatus.FAILED)
    assert_that(command.completed_at).is_not_none()
    assert_that(getattr(session, "status", None)).is_equal_to(SessionStatus.FAILED)
    assert_that(getattr(session, "completed_at", None)).is_not_none()


def test_list_sessions_newest_first_with_limit(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """Sessions list newest first and honour ``limit``."""
    first = _new_session(saga_log, tmp_path)
    second = _new_session(saga_log, tmp_path)
    third = _new_session(saga_log, tmp_path)

    assert_that(saga_log.list_sessions()).extracting("session_id").is_equal_to(
        [third, second, first],
    )
    assert_that(saga_log.list_sessions(limit=1)).extracting(
        "session_id",
    ).is_equal_to([third])


def test_latest_completed_session_ignores_other_statuses(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """Only ``completed`` sessions qualify, newest completion first."""
    _finished_session(saga_log, tmp_path, SessionStatus.COMPLETED)
    completed = _finished_session(saga_log, tmp_path, SessionStatus.COMPLETED)
    _finished_session(saga_log, tmp_path, SessionStatus.ROLLED_BACK)
    _finished_session(saga_log, tmp_path, SessionStatus.INTERRUPTED)
    _new_session(saga_log, tmp_path)

    latest = saga_log.latest_completed_session()

    assert_that(getattr(latest, "session_id", None)).is_equal_to(completed)


def test_latest_completed_session_none_when_empty(saga_log: SagaLog) -> None:
    """An empty log has no latest completed session."""
    assert_that(saga_log.latest_completed_session()).is_none()


@pytest.mark.parametrize("child", [False, True], ids=["local", "process"])
def test_open_preserves_live_work(
    saga_log: SagaLog, db_path: Path, child: bool
) -> None:
    """A second writer must leave both records alone."""
    session_id = _new_session(saga_log, db_path.parent)
    saga_log.append_command(session_id=session_id, command=_move(db_path.parent, "a"))
    before = saga_log.list_sessions(), saga_log.list_commands(session_id)
    if child:
        run_script(
            [
                sys.executable,
                "-c",
                "import sys; from winnow.pipeline import SagaLog; "
                "SagaLog(sys.argv[1]).close()",
                str(db_path),
            ],
            cwd=Path.cwd(),
            env=os.environ,
            timeout=30,
            check=True,
        )
    else:
        SagaLog(db_path).close()
    assert_that(
        (saga_log.list_sessions(), saga_log.list_commands(session_id))
    ).is_equal_to(before)


@pytest.mark.parametrize("operation", ["mark_done", "mark_command", "finish_session"])
def test_missing_update_rolls_back(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing rows must roll back before the caller receives the error."""
    statements: list[str] = []
    connection = sqlite3.connect(":memory:", isolation_level=None)
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connection)
    with SagaLog(":memory:") as log:
        connection.set_trace_callback(statements.append)
        session = operation == "finish_session"
        message = "no such session" if session else "no such command"
        with pytest.raises(SagaError, match=message) as error:
            if session:
                log.finish_session(session_id="nope", status=SessionStatus.FAILED)
            elif operation == "mark_done":
                log.mark_done(seq=99999, log=OperationLog(FileOperation.MOVE))
            else:
                log.mark_command(seq=99999, status=CommandStatus.FAILED)
    assert_that(error.value.context.operation).is_equal_to(operation)
    assert_that(error.value.context.details).is_equal_to(
        {"session_id": "nope"} if session else {"seq": 99999}
    )
    assert_that(statements).contains("ROLLBACK;").does_not_contain("COMMIT;")


def _folder(folder: Path) -> dict[str, tuple[int, int, bytes]]:
    """Include the directory itself to catch side files that come and go.

    Of SQLite's shared index only the name counts: every reader leaves a mark in it.
    """
    return {
        str(path): (
            (0, 0, b"index")
            if path.name.endswith("-shm")
            else (
                path.stat().st_size,
                path.stat().st_mtime_ns,
                path.read_bytes() if path.is_file() else b"",
            )
        )
        for path in (folder, *folder.rglob("*"))
    }


def _check_readonly(path: Path, session_id: str) -> None:
    """Read the latest committed records and reject recovery without any writes."""
    before = _folder(path.parent)
    with SagaLog.open_readonly(path) as log:
        assert_that(log.path).is_equal_to(path)
        assert_that(log.list_sessions()).extracting("status").is_equal_to(
            [SessionStatus.RUNNING]
        )
        assert_that(log.list_commands(session_id)).extracting("status").is_equal_to(
            [CommandStatus.IN_PROGRESS]
        )
        with pytest.raises(SagaError):
            log.mark_interrupted()
    assert_that(_folder(path.parent)).is_equal_to(before)


@pytest.mark.parametrize("writable", [True, False], ids=["closed", "no-write"])
def test_readonly_closed(tmp_path: Path, writable: bool) -> None:
    """Read a checkpointed database even when side files cannot be created."""
    path = tmp_path / "a ?#%.db"
    with SagaLog(path) as log:
        session_id = _new_session(log, tmp_path)
        log.append_command(session_id=session_id, command=_move(tmp_path, "a"))
    if not writable:
        tmp_path.chmod(0o555)
    try:
        _check_readonly(path, session_id)
    finally:
        tmp_path.chmod(0o700)


def test_readonly_live_writer(saga_log: SagaLog, db_path: Path) -> None:
    """The reader sees committed WAL frames during another process's write."""
    session_id = _new_session(saga_log, db_path.parent)
    saga_log.append_command(session_id=session_id, command=_move(db_path.parent, "a"))
    with closing(sqlite3.connect(db_path)) as writer:
        writer.execute("PRAGMA cache_size=2")
        wal = Path(f"{db_path}-wal")
        committed = wal.stat().st_size
        writer.execute(
            "UPDATE commands SET status='failed', args_json=zeroblob(262144)"
        )
        assert_that(wal.stat().st_size).is_greater_than(committed)
        result = run_script(
            [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; "
                "from tests.pipeline.test_saga_log import _check_readonly; "
                "_check_readonly(Path(sys.argv[1]), sys.argv[2])",
                str(db_path),
                session_id,
            ],
            cwd=Path.cwd(),
            env=os.environ,
            timeout=30,
        )
    assert_that(result.returncode).described_as(result.stderr).is_zero()


@pytest.mark.parametrize("reason", ["missing", "foreign", "older", "newer"])
def test_readonly_refuses_incompatible(db_path: Path, reason: str) -> None:
    """The reason is available without parsing messages, even for absent parents."""
    folder = db_path.parent
    if reason == "missing":
        db_path = folder / "absent" / "log.db"
    else:
        with SagaLog(db_path):
            pass
        with closing(sqlite3.connect(db_path, isolation_level=None)) as raw:
            if reason == "foreign":
                raw.execute("DROP TABLE commands")
            else:
                version = SCHEMA_VERSION + (1 if reason == "newer" else -1)
                raw.execute("UPDATE schema_version SET version=?", (version,))
    before = _folder(folder)
    with pytest.raises(SagaError) as error:
        SagaLog.open_readonly(db_path)
    assert_that(error.value.context.details).contains_entry({"reason": reason})
    assert_that(_folder(folder)).is_equal_to(before)


@pytest.mark.parametrize(
    "reason", ["unreadable", "folder", "loop", "journal", "non-regular"]
)
def test_readonly_refuses_unsafe(db_path: Path, reason: str) -> None:
    """A log that cannot be read now is never called a foreign file."""
    with SagaLog(db_path):
        pass
    if reason == "unreadable":
        db_path.chmod(0)
        if os.access(db_path, os.R_OK):
            pytest.skip("this account may read everything")
    elif reason == "folder":
        db_path.parent.chmod(0)
        if os.access(db_path, os.R_OK):
            db_path.parent.chmod(0o700)
            pytest.skip("this account may read everything")
    elif reason == "loop":
        db_path.unlink()
        db_path.symlink_to(db_path)
    elif reason == "journal":
        Path(f"{db_path}-journal").write_bytes(b"x")
    else:
        db_path.unlink()
        db_path.mkdir()
    try:
        with pytest.raises(SagaError) as error:
            SagaLog.open_readonly(db_path)
    finally:
        db_path.parent.chmod(0o700)
    expected = "unreadable" if reason in ("folder", "loop") else reason
    assert_that(error.value.context.details).contains_entry({"reason": expected})


def test_readonly_wal_restart(saga_log: SagaLog, db_path: Path) -> None:
    """A new WAL generation ignores the previous generation's longer tail."""
    session_id = _new_session(saga_log, db_path.parent)
    with closing(sqlite3.connect(db_path)) as writer:
        writer.execute("PRAGMA wal_checkpoint(RESTART)").fetchall()
    saga_log.append_command(session_id=session_id, command=_move(db_path.parent, "a"))
    _check_readonly(db_path, session_id)


@pytest.mark.parametrize("damage", ["checksum", "truncated", "salt"])
def test_readonly_damaged_wal(db_path: Path, tmp_path: Path, damage: str) -> None:
    """A torn end shows what the next ordinary open would find, and no more."""
    with SagaLog(tmp_path / "source.db") as writer:
        first = _new_session(writer, tmp_path)
        _new_session(writer, tmp_path)
        db_path.write_bytes((tmp_path / "source.db").read_bytes())
        frames = bytearray((tmp_path / "source.db-wal").read_bytes())
    if damage == "checksum":
        frames[-1] ^= 1
    elif damage == "truncated":
        frames.pop()
    else:
        frames[32 + 12] ^= 1
    Path(f"{db_path}-wal").write_bytes(frames)
    before = _folder(tmp_path)
    if damage == "salt":
        # Not one entry of the log is valid, so nothing in it is a session log.
        with pytest.raises(SagaError, match="not a session log"):
            SagaLog.open_readonly(db_path)
    else:
        with SagaLog.open_readonly(db_path) as log:
            seen = log.list_sessions()
        assert_that([row.session_id for row in seen]).is_equal_to([first])
    assert_that(_folder(tmp_path)).is_equal_to(before)
    if damage != "salt":
        with SagaLog(db_path) as ordinary:
            assert_that(ordinary.list_sessions()).is_equal_to(seen)


def test_readonly_meets_a_new_writer(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A winnow that starts during the copy is read together with its rows."""
    with SagaLog(db_path) as log:
        _new_session(log, db_path.parent)
    stamp, calls = saga_store._stamp, 0
    writers: list[SagaLog] = []

    def arrive(path: Path) -> tuple[int, ...] | None:
        nonlocal calls
        calls += 1
        if calls == 5:  # after the first look at the four files and the read
            writers.append(SagaLog(db_path))
            _new_session(writers[0], db_path.parent)
        return stamp(path)

    monkeypatch.setattr(saga_store, "_stamp", arrive)
    with SagaLog.open_readonly(db_path) as log:
        assert_that(log.list_sessions()).is_length(2)
    writers[0].close()


def test_readonly_gives_up_on_a_changing_log(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never answer from a file that keeps changing without SQLite's index."""
    with SagaLog(db_path):
        pass
    stamp = saga_store._stamp

    def change(path: Path) -> tuple[int, ...] | None:
        os.utime(db_path, (1, db_path.stat().st_mtime + 5))
        return stamp(path)

    monkeypatch.setattr(saga_store, "_stamp", change)
    with pytest.raises(SagaError) as error:
        SagaLog.open_readonly(db_path)
    assert_that(error.value.context.details).contains_entry({"reason": "changing"})


def test_readonly_after_a_crash(db_path: Path) -> None:
    """Everything a killed winnow had committed is in the history."""
    script = (
        "import os, sys; from pathlib import Path; "
        "from winnow.pipeline import SagaLog; "
        "from tests.pipeline.test_saga_log import _new_session; "
        "log = SagaLog(sys.argv[1]); "
        "[_new_session(log, Path(sys.argv[1]).parent) for _ in range(60)]; "
        "os._exit(9)"
    )
    run_script(
        [sys.executable, "-c", script, str(db_path)],
        cwd=Path.cwd(),
        env=os.environ,
        timeout=30,
    )
    before = _folder(db_path.parent)
    assert_that(before).contains_key(f"{db_path}-wal")
    with SagaLog.open_readonly(db_path) as log:
        assert_that(log.list_sessions()).is_length(60)
    assert_that(_folder(db_path.parent)).is_equal_to(before)


_LOCKED_READ = """
import fcntl, os, sys
from winnow.exceptions import SagaError
from winnow.pipeline import SagaLog, _saga_store
_saga_store.CONNECT_TIMEOUT = 0.1
ready, done = os.pipe(), os.pipe()
if not os.fork():
    with open(sys.argv[1], "r+b") as file:
        fcntl.lockf(file, fcntl.LOCK_EX, 512, 0x40000000)
        os.write(ready[1], b"x")
        os.read(done[0], 1)
    os._exit(0)
os.read(ready[0], 1)
try:
    SagaLog.open_readonly(sys.argv[1])
except SagaError as error:
    print(error.context.details["reason"])
os.write(done[1], b"x")
os.wait()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX locks and fork")
def test_readonly_does_not_wait_forever(db_path: Path) -> None:
    """Another process with an exclusive lock ends in a refusal, not in a hang."""
    with SagaLog(db_path):
        index = Path(f"{db_path}-shm").read_bytes()
    Path(f"{db_path}-shm").write_bytes(index)
    result = run_script(
        [sys.executable, "-c", _LOCKED_READ, str(db_path)],
        cwd=Path.cwd(),
        env=os.environ,
        timeout=20,
    )
    assert_that(result.stdout.strip()).described_as(result.stderr).is_equal_to(
        "unreadable"
    )


def test_readonly_retries_when_the_writer_just_closed(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index can vanish between the look and the read."""
    writer = SagaLog(db_path)
    _new_session(writer, db_path.parent)
    load, calls = saga_store._load, 0

    def close_first(
        source: Path, connection: sqlite3.Connection, *, immutable: bool
    ) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            writer.close()
            raise sqlite3.OperationalError("unable to open database file")
        load(source, connection, immutable=immutable)

    monkeypatch.setattr(saga_store, "_load", close_first)
    with SagaLog.open_readonly(db_path) as log:
        assert_that(log.list_sessions()).is_length(1)
    assert_that(calls).is_equal_to(2)


def test_readonly_during_a_partial_checkpoint(saga_log: SagaLog, db_path: Path) -> None:
    """The main file can already name pages that only the WAL holds."""
    for _ in range(20):
        _new_session(saga_log, db_path.parent)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as pinned:
        pinned.execute("BEGIN")
        pinned.execute("SELECT count(*) FROM sessions").fetchone()
        for _ in range(200):
            _new_session(saga_log, db_path.parent)
        with closing(sqlite3.connect(db_path)) as other:
            other.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        before = _folder(db_path.parent)
        with SagaLog.open_readonly(db_path) as log:
            assert_that(log.list_sessions()).is_length(220)
        assert_that(_folder(db_path.parent)).is_equal_to(before)


def test_explicit_recovery_after_reopen(
    db_path: Path,
    tmp_path: Path,
) -> None:
    """A leftover running session and in-progress command become interrupted."""
    with SagaLog(db_path) as first:
        session_id = _new_session(first, tmp_path)
        first.append_command(session_id=session_id, command=_move(tmp_path, "a"))

    with SagaLog(db_path) as reopened:
        assert_that(reopened.mark_interrupted()).is_equal_to(2)
        session = reopened.get_session(session_id)
        command = reopened.list_commands(session_id)[0]
        again = reopened.mark_interrupted()

    assert_that(getattr(session, "status", None)).is_equal_to(
        SessionStatus.INTERRUPTED,
    )
    assert_that(getattr(session, "completed_at", None)).is_not_none()
    assert_that(command.status).is_equal_to(CommandStatus.INTERRUPTED)
    assert_that(again).is_equal_to(0)


def test_mark_interrupted_returns_rows_changed(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """One running session plus one in-progress command counts as two rows."""
    session_id = _new_session(saga_log, tmp_path)
    saga_log.append_command(session_id=session_id, command=_move(tmp_path, "a"))

    assert_that(saga_log.mark_interrupted()).is_equal_to(2)


def test_count_interrupted_respects_before(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """``before`` bounds the count by ``started_at``; naive datetimes are UTC."""
    _finished_session(saga_log, tmp_path, SessionStatus.INTERRUPTED)
    _finished_session(saga_log, tmp_path, SessionStatus.COMPLETED)

    assert_that(saga_log.count_interrupted()).is_equal_to(1)
    assert_that(saga_log.count_interrupted(before=FUTURE)).is_equal_to(1)
    assert_that(saga_log.count_interrupted(before=PAST)).is_equal_to(0)
    assert_that(
        saga_log.count_interrupted(before=FUTURE.replace(tzinfo=None)),
    ).is_equal_to(1)


def test_delete_sessions_keeps_interrupted_and_running_by_default(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """Finished sessions go; interrupted and running ones stay."""
    completed = _finished_session(saga_log, tmp_path, SessionStatus.COMPLETED)
    interrupted = _finished_session(saga_log, tmp_path, SessionStatus.INTERRUPTED)
    running = _new_session(saga_log, tmp_path)

    deleted = saga_log.delete_sessions(before=FUTURE)

    assert_that(deleted).is_equal_to(1)
    assert_that(saga_log.get_session(completed)).is_none()
    assert_that(saga_log.list_sessions()).extracting("session_id").contains_only(
        interrupted,
        running,
    )


def test_delete_sessions_include_interrupted_cascades_commands(
    saga_log: SagaLog,
    db_path: Path,
    tmp_path: Path,
) -> None:
    """Deleting an interrupted session removes its command rows too."""
    session_id = _new_session(saga_log, tmp_path)
    saga_log.append_command(session_id=session_id, command=_move(tmp_path, "a"))
    saga_log.finish_session(session_id=session_id, status=SessionStatus.INTERRUPTED)

    deleted = saga_log.delete_sessions(include_interrupted=True)

    with closing(sqlite3.connect(db_path)) as raw:
        remaining = raw.execute("SELECT COUNT(*) FROM commands").fetchone()[0]
    assert_that(deleted).is_equal_to(1)
    assert_that(saga_log.list_commands(session_id)).is_empty()
    assert_that(remaining).is_equal_to(0)


def test_delete_sessions_before_cutoff_keeps_newer(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """A cutoff in the past deletes nothing that started afterwards."""
    _finished_session(saga_log, tmp_path, SessionStatus.COMPLETED)

    assert_that(saga_log.delete_sessions(before=PAST)).is_equal_to(0)
    assert_that(saga_log.list_sessions()).is_length(1)


def test_write_while_locked_raises_saga_error(
    saga_log: SagaLog,
    db_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write blocked by another writer fails fast with the lock message."""
    monkeypatch.setattr(saga_store, "CONNECT_TIMEOUT", 0.1)
    other = SagaLog(db_path)
    holder = sqlite3.connect(db_path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        started = datetime.now(UTC)
        with pytest.raises(SagaError) as error:
            _new_session(other, tmp_path)
        elapsed = datetime.now(UTC) - started
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        other.close()

    assert_that(str(error.value)).contains(
        "another winnow session holds the transaction log",
    )
    assert_that(error.value.context.operation).is_equal_to(
        "saga_log.create_session",
    )
    assert_that(elapsed).is_less_than(timedelta(seconds=5))
    assert_that(_new_session(saga_log, tmp_path)).is_not_empty()


def test_failed_write_rolls_back_and_wraps(
    saga_log: SagaLog,
    tmp_path: Path,
) -> None:
    """A constraint violation is wrapped and leaves no partial row behind."""
    with pytest.raises(SagaError) as error:
        saga_log.append_command(session_id="ghost", command=_move(tmp_path, "a"))

    assert_that(error.value.context.operation).is_equal_to(
        "saga_log.append_command",
    )
    assert_that(error.value.__cause__).is_instance_of(sqlite3.Error)
    assert_that(saga_log.list_commands("ghost")).is_empty()


def test_non_sqlite_error_in_transaction_releases_write_lock(
    saga_log: SagaLog,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-``sqlite3`` exception inside a write rolls back and unlocks."""
    session_id = _new_session(saga_log, tmp_path)

    def _boom(*args: object, **kwargs: object) -> str:
        raise ValueError("boom")

    monkeypatch.setattr(json, "dumps", _boom)
    with pytest.raises(ValueError, match="boom"):
        saga_log.append_command(session_id=session_id, command=_move(tmp_path, "a"))
    monkeypatch.undo()

    connection = saga_log._store._connection  # noqa: SLF001
    assert_that(connection).is_not_none()
    if connection is None:  # pragma: no cover - guarded above
        pytest.fail("expected an open connection")
    assert_that(connection.in_transaction).is_false()
    assert_that(
        saga_log.append_command(session_id=session_id, command=_move(tmp_path, "b")),
    ).is_greater_than(0)


def test_context_manager_closes_log(db_path: Path, tmp_path: Path) -> None:
    """Leaving the ``with`` block closes the log; later use raises."""
    with SagaLog(db_path) as log:
        session_id = _new_session(log, tmp_path)

    with pytest.raises(SagaError) as error:
        log.get_session(session_id)

    assert_that(str(error.value)).contains("closed")
    assert_that(re.search(r"saga_log\.get_session", str(error.value))).is_not_none()
