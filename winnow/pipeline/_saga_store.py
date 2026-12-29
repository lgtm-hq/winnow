"""Connection ownership, schema provisioning and SQL plumbing for the saga log.

:class:`SagaStore` is the single :mod:`sqlite3` connection behind
:class:`winnow.pipeline.saga_log.SagaLog`. It knows how to open the database,
bring its schema current through :func:`winnow.storage.apply_schema`, run
writes inside ``BEGIN IMMEDIATE``, and map :mod:`sqlite3` failures onto
:class:`~winnow.exceptions.SagaError`; it knows nothing about sessions or
commands.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from winnow.config.defaults import user_data_dir
from winnow.exceptions import SagaError, StorageError
from winnow.pipeline.saga_rows import SELECT_COMMANDS, SELECT_SESSIONS
from winnow.pipeline.saga_schema import MIGRATIONS, SCHEMA_STATEMENTS, SCHEMA_VERSION
from winnow.storage import apply_schema

MEMORY_PATH = ":memory:"
DATABASE_NAME = "sessions.db"
CONNECT_TIMEOUT = 5.0
"""Seconds to wait for a locked database before giving up."""

MSG_LOCKED = "another winnow session holds the transaction log"
MSG_OPEN_FAILED = "could not open saga transaction log"
MSG_SCHEMA_FAILED = "could not provision saga transaction log schema"
MSG_WRITE_FAILED = "saga transaction log write failed"
MSG_QUERY_FAILED = "saga transaction log query failed"
MSG_CLOSED = "saga transaction log is closed"


class SagaStore:
    """Own the SQLite connection and statement helpers for the saga log.

    Args:
        path: Database file, ``":memory:"``, or ``None`` for
            ``user_data_dir() / "sessions.db"`` (parents created on demand).
        readonly: Inspect an existing file without writing or migrating.

    Raises:
        SagaError: If the database cannot be opened or its schema provisioned.
    """

    def __init__(
        self, path: Path | str | None = None, *, readonly: bool = False
    ) -> None:
        self.path: Path | str
        self._connection: sqlite3.Connection | None
        if readonly:
            self.path = (
                Path(path) if path is not None else user_data_dir() / DATABASE_NAME
            )
            self._connection = _open_readonly(self.path)
            return
        self.path = _resolve_path(path)
        self._connection = _open(self.path)
        try:
            self._initialize_schema()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Close the connection; later calls raise :class:`SagaError`."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @contextmanager
    def transaction(self, operation: str) -> Iterator[sqlite3.Connection]:
        """Run a write inside ``BEGIN IMMEDIATE ... COMMIT``.

        Args:
            operation: Calling method name, used for error context.

        Yields:
            The open connection with the write lock held.

        Raises:
            SagaError: ``MSG_LOCKED`` when another connection holds the write
                lock past :data:`CONNECT_TIMEOUT`; ``MSG_WRITE_FAILED`` for
                any other :class:`sqlite3.Error`. Any other exception raised
                inside the block propagates unchanged. The transaction is
                rolled back in every case so the write lock is released.
        """
        connection = self._require_connection(operation)
        try:
            connection.execute("BEGIN IMMEDIATE;")
            yield connection
            connection.execute("COMMIT;")
        except sqlite3.Error as error:
            _rollback(connection)
            raise _wrap_sqlite_error(error, operation=operation) from error
        except BaseException:
            _rollback(connection)
            raise

    def query(
        self,
        operation: str,
        sql: str,
        params: Sequence[object] = (),
    ) -> list[sqlite3.Row]:
        """Execute a read statement and fetch every row.

        Args:
            operation: Calling method name, used for error context.
            sql: Parameterized statement.
            params: Bound parameters.

        Returns:
            All rows produced by the statement.

        Raises:
            SagaError: If the statement fails.
        """
        connection = self._require_connection(operation)
        try:
            return connection.execute(sql, params).fetchall()
        except sqlite3.Error as error:
            raise SagaError(
                MSG_QUERY_FAILED,
                operation=f"saga_log.{operation}",
            ) from error

    def _require_connection(self, operation: str) -> sqlite3.Connection:
        """Return the open connection or fail.

        Args:
            operation: Calling method name, used for error context.

        Returns:
            The open connection.

        Raises:
            SagaError: If the store has been closed.
        """
        if self._connection is None:
            raise SagaError(MSG_CLOSED, operation=f"saga_log.{operation}")
        return self._connection

    def _initialize_schema(self) -> None:
        """Provision or migrate the schema through :func:`apply_schema`.

        Raises:
            SagaError: If provisioning fails.
        """
        connection = self._require_connection("__init__")
        try:
            apply_schema(
                connection,
                baseline=SCHEMA_STATEMENTS,
                migrations=MIGRATIONS,
                target_version=SCHEMA_VERSION,
            )
        except StorageError as error:
            raise SagaError(
                MSG_SCHEMA_FAILED,
                operation="saga_log.apply_schema",
                file_path=None if self.path == MEMORY_PATH else self.path,
                details=error.context.details,
            ) from error


_REFUSALS = {
    "missing": "there is no session log",
    "non-regular": "the session log is not an ordinary file",
    "unreadable": "the session log cannot be read",
    "journal": "the session log has an unfinished rollback journal",
    "changing": "the session log changed while it was copied, try again",
    "foreign": "the file is not a session log",
    "older": "the session log was written by an older winnow",
    "newer": "the session log was written by a newer winnow",
}
"""Reasons for refusing a read-only open, stable for callers, with their text."""
_SNAPSHOT_ATTEMPTS = 3


def _refusal(path: Path, reason: str, **details: object) -> SagaError:
    """Describe a read-only open failure without requiring message parsing."""
    return SagaError(
        _REFUSALS[reason],
        operation="saga_log.open_readonly",
        file_path=path,
        details={"reason": reason, **details},
    )


def _stamp(path: Path) -> tuple[int, ...] | None:
    """Detect replacement, checkpoint, truncation or append during a snapshot."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise _refusal(path, "non-regular")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot(path: Path, connection: sqlite3.Connection) -> None:
    """Load every committed row into memory without leaving a file behind.

    A log in use, or left by a crash, has its shared index beside it. SQLite then
    coordinates this reader with a writer, as for any other reader. Only that
    index records the visit.

    Without the index nobody has the log open, and an ordinary connection would
    create one. A closed log is complete in its main file, which SQLite can read as
    immutable. A writer that arrives meanwhile brings the index along, which starts
    another attempt. One that closes between the look and the read can leave this
    reader with an index of its own, which the next ordinary open removes.
    """
    # Path.resolve() raises RuntimeError for a link loop before Python 3.13.
    source = Path(os.path.realpath(path, strict=True))
    files = [Path(f"{source}{end}") for end in ("", "-wal", "-shm", "-journal")]
    for _ in range(_SNAPSHOT_ATTEMPTS):
        before = [*map(_stamp, files)]
        _, wal, index, journal = before
        if journal is not None:
            raise _refusal(path, "journal")
        if index is None and wal is not None and wal[2]:
            _copy_with_wal(files[0], files[1], connection)
        else:
            try:
                _load(source, connection, immutable=index is None)
            except sqlite3.OperationalError:
                if index is not None and _stamp(files[2]) is None:
                    continue  # The last writer closed the log just now.
                raise
            if index is not None:
                return
        if before == [*map(_stamp, files)]:
            return
    raise _refusal(path, "changing")


def _load(source: Path, connection: sqlite3.Connection, *, immutable: bool) -> None:
    """Copy all pages in one read transaction."""
    mode = "mode=ro&immutable=1" if immutable else "mode=ro"
    uri = f"{source.as_uri()}?{mode}"
    with closing(sqlite3.connect(uri, uri=True, timeout=CONNECT_TIMEOUT)) as log:
        # backup() alone waits for a lock without end. A read obeys the time limit.
        log.execute("BEGIN")
        log.execute("SELECT count(*) FROM sqlite_master").fetchone()
        log.backup(connection)


def _copy_with_wal(main: Path, wal: Path, connection: sqlite3.Connection) -> None:
    """Read a log that lost its index, as after a restore from a backup.

    SQLite has to rebuild the index to know which rows are committed, so it gets a
    private copy, removed at once.
    """
    with tempfile.TemporaryDirectory(prefix="winnow-log-") as folder:
        copy = Path(folder) / DATABASE_NAME
        shutil.copyfile(main, copy)
        with contextlib.suppress(FileNotFoundError):
            shutil.copyfile(wal, f"{copy}-wal")
        with closing(sqlite3.connect(copy)) as private:
            private.backup(connection)


def _open_readonly(path: Path) -> sqlite3.Connection:
    """Validate the snapshot against the history queries without migrating it."""
    connection = sqlite3.connect(MEMORY_PATH, isolation_level=None)
    connection.row_factory = sqlite3.Row
    tables = False
    try:
        connection.execute("PRAGMA trusted_schema=OFF")
        _snapshot(path, connection)
        tables = True
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA temp_store=MEMORY")
        version = connection.execute(
            "SELECT MAX(version) FROM schema_version"
        ).fetchone()[0]
        if version is None:
            version = 0
        if not isinstance(version, int):
            raise _refusal(path, "foreign")
        if version != SCHEMA_VERSION:
            reason = "older" if version < SCHEMA_VERSION else "newer"
            raise _refusal(path, reason, found=version, expected=SCHEMA_VERSION)
        connection.execute(SELECT_SESSIONS).close()
        connection.execute(SELECT_COMMANDS).close()
    except BaseException as error:
        connection.close()
        if isinstance(error, OSError):
            # exists() is also false where the folder may not be searched.
            gone = isinstance(error, FileNotFoundError) and not path.exists()
            raise _refusal(path, "missing" if gone else "unreadable") from error
        if isinstance(error, sqlite3.OperationalError) and not tables:
            # An access or disk error does not tell what kind of file it is.
            raise _refusal(path, "unreadable") from error
        if isinstance(error, (sqlite3.Error, ValueError)):
            raise _refusal(path, "foreign") from error
        raise
    return connection


def _resolve_path(path: Path | str | None) -> Path | str:
    """Normalize the constructor argument to a database location.

    Args:
        path: User-supplied path, ``":memory:"``, or ``None`` for the default.

    Returns:
        ``":memory:"`` or a :class:`Path`; the default's parent is created.
    """
    if path == MEMORY_PATH:
        return MEMORY_PATH
    if path is None:
        default = user_data_dir() / DATABASE_NAME
        default.parent.mkdir(parents=True, exist_ok=True)
        return default
    return Path(path)


def _open(path: Path | str) -> sqlite3.Connection:
    """Open the connection and apply the session pragmas.

    Args:
        path: Database location.

    Returns:
        Connection in autocommit mode with ``sqlite3.Row`` rows,
        ``foreign_keys=ON`` and (for files) ``journal_mode=WAL``.

    Raises:
        SagaError: If the database cannot be opened.
    """
    try:
        connection = sqlite3.connect(
            path if path == MEMORY_PATH else str(path),
            timeout=CONNECT_TIMEOUT,
            isolation_level=None,
        )
    except sqlite3.Error as error:
        raise SagaError(
            MSG_OPEN_FAILED,
            operation="saga_log.__init__",
            file_path=None if path == MEMORY_PATH else path,
        ) from error
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON;")
        if path != MEMORY_PATH:
            connection.execute("PRAGMA journal_mode = WAL;")
    except sqlite3.Error as error:
        connection.close()
        raise _wrap_sqlite_error(error, operation="__init__") from error
    return connection


def _rollback(connection: sqlite3.Connection) -> None:
    """Roll back the open transaction, if any, releasing the write lock.

    Args:
        connection: Connection whose transaction should be discarded.
    """
    if connection.in_transaction:
        connection.execute("ROLLBACK;")


def _wrap_sqlite_error(error: sqlite3.Error, *, operation: str) -> SagaError:
    """Map a :mod:`sqlite3` failure onto the :class:`SagaError` contract.

    Args:
        error: The underlying failure.
        operation: Calling method name, used for error context.

    Returns:
        ``MSG_LOCKED`` for lock contention, ``MSG_WRITE_FAILED`` otherwise.
    """
    if isinstance(error, sqlite3.OperationalError) and "locked" in str(error):
        return SagaError(MSG_LOCKED, operation=f"saga_log.{operation}")
    return SagaError(MSG_WRITE_FAILED, operation=f"saga_log.{operation}")


__all__ = [
    "CONNECT_TIMEOUT",
    "DATABASE_NAME",
    "MEMORY_PATH",
    "MSG_CLOSED",
    "MSG_LOCKED",
    "MSG_OPEN_FAILED",
    "MSG_QUERY_FAILED",
    "MSG_SCHEMA_FAILED",
    "MSG_WRITE_FAILED",
    "SagaStore",
]
