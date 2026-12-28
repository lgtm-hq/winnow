"""SQLite connection and query plumbing for the perceptual-hash cache.

This private module owns the low-level database concerns shared by
:class:`winnow.hash.cache.HashCache`: opening connections, creating the
schema, batching ``IN`` clauses under SQLite's variable limit, and fetching
rows. The public cache class in :mod:`winnow.hash.cache` composes these
helpers and keeps the hit/miss bookkeeping.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final

from winnow.exceptions import CacheError
from winnow.hash.cache_key import CacheKey
from winnow.models.config import CacheSettings

IN_MEMORY = ":memory:"

CACHE_DB_FILENAME: Final[str] = "cache.db"

# Keep parameter counts comfortably below SQLite's compiled variable limit
# (``SQLITE_MAX_VARIABLE_NUMBER``, historically 999) so batched IN clauses stay
# valid regardless of the linked SQLite build.
MAX_SQL_VARIABLES = 900

StoredRow = tuple[str, str, float, int, str]

SNAPSHOT_COLUMN: Final[str] = "snapshot_fingerprint"

SCHEMA = """
CREATE TABLE IF NOT EXISTS hash_cache (
    path TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    hash TEXT NOT NULL,
    snapshot_fingerprint TEXT,
    PRIMARY KEY (path, algorithm)
)
"""

# Databases made by version 0.39.0 and earlier lack the column. That version names
# its columns in every statement, so it still works on a database that has it; the
# rows it writes hold NULL here and are misses.
ADD_SNAPSHOT_COLUMN = "ALTER TABLE hash_cache ADD COLUMN snapshot_fingerprint TEXT"


def default_db_path(settings: CacheSettings | None = None) -> Path:
    """Return the on-disk location of the cache database for ``settings``.

    Args:
        settings: Cache settings whose ``directory`` hosts the database. When
            ``None``, the :class:`CacheSettings` defaults are used so the
            cache-directory default is defined exactly once.

    Returns:
        ``settings.directory / "cache.db"``.
    """
    return (settings or CacheSettings()).directory / CACHE_DB_FILENAME


def chunked(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    """Yield successive slices of ``items`` no longer than ``size``.

    Args:
        items: Sequence to split into batches.
        size: Maximum length of each yielded slice.

    Yields:
        Consecutive, non-overlapping slices covering ``items``.
    """
    for start in range(0, len(items), size):
        yield items[start : start + size]


def connect(*, db_path: Path, in_memory: bool) -> sqlite3.Connection:
    """Open a SQLite connection, creating parent directories as needed.

    On-disk databases are switched to WAL journaling so concurrent workers
    sharing the default database do not block one another; in-memory databases
    retain SQLite's default journal, where WAL does not apply.

    Args:
        db_path: Location of the on-disk database file. Ignored when
            ``in_memory`` is true, apart from error reporting.
        in_memory: Whether to open a transient in-memory database.

    Returns:
        An open SQLite connection.

    Raises:
        CacheError: If the database or its parent directory is unavailable.
    """
    target = IN_MEMORY if in_memory else str(db_path)
    connection: sqlite3.Connection | None = None
    try:
        if not in_memory:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(target)
        if not in_memory:
            connection.execute("PRAGMA journal_mode=WAL")
        # Damaged text must be a miss, not an error that ends a whole batch.
        connection.text_factory = _decode_text
        return connection
    except (OSError, sqlite3.Error) as exc:
        if connection is not None:
            connection.close()
        raise CacheError(
            "Unable to open hash cache database",
            operation="cache.connect",
            file_path=db_path,
        ) from exc


def _decode_text(raw: bytes) -> str:
    """Decode stored text, marking bytes that are not valid UTF-8.

    Args:
        raw: Bytes of a text value.

    Returns:
        The text; a marked digest is malformed and a marked path matches no file.
    """
    return raw.decode("utf-8", errors="replace")


def initialize_schema(
    *,
    connection: sqlite3.Connection,
    db_path: Path,
) -> None:
    """Create the cache table when it does not already exist.

    A table made by an older version is left as it is, so that looking at a
    database does not change it: see :func:`add_snapshot_column`.

    Args:
        connection: Open connection to run the schema statement on.
        db_path: Database location, used for error reporting.

    Raises:
        CacheError: If the schema cannot be created.
    """
    try:
        with connection:
            connection.execute(SCHEMA)
    except sqlite3.Error as exc:
        raise CacheError(
            "Unable to initialize hash cache schema",
            operation="cache.initialize",
            file_path=db_path,
        ) from exc


def add_snapshot_column(
    *,
    connection: sqlite3.Connection,
    db_path: Path,
) -> None:
    """Add the snapshot column to a table made by an older version.

    Existing rows are left as they are. Nothing else in the database is touched.

    Args:
        connection: Open connection to run the statement on.
        db_path: Database location, used for error reporting.

    Raises:
        CacheError: If the column cannot be added.
    """
    try:
        if _has_snapshot_column(connection):
            return
        with connection:
            # Another process may add it first, so look again under the lock.
            connection.execute("BEGIN IMMEDIATE")
            if not _has_snapshot_column(connection):
                connection.execute(ADD_SNAPSHOT_COLUMN)
    except sqlite3.Error as exc:
        raise CacheError(
            "Unable to upgrade hash cache schema",
            operation="cache.upgrade",
            file_path=db_path,
        ) from exc


def _has_snapshot_column(connection: sqlite3.Connection) -> bool:
    """Return whether the cache table can store snapshot fingerprints.

    Args:
        connection: Open connection to inspect.

    Returns:
        ``True`` when the column exists.
    """
    columns = connection.execute("PRAGMA table_info(hash_cache)").fetchall()
    return any(column[1] == SNAPSHOT_COLUMN for column in columns)


def fetch_rows_for_paths(
    *,
    connection: sqlite3.Connection,
    paths: set[str],
) -> dict[StoredRow, str]:
    """Fetch every usable row whose path is in ``paths``.

    Rows without a snapshot fingerprint, or whose digest is not text, are left out.

    Args:
        connection: Open connection to query.
        paths: Distinct path strings to fetch rows for.

    Returns:
        A mapping of each stored ``(path, algorithm, mtime, size, fingerprint)``
        to its digest.

    Raises:
        CacheError: If a batch lookup query fails.
    """
    stored: dict[StoredRow, str] = {}
    ordered = sorted(paths)
    try:
        for chunk in chunked(ordered, MAX_SQL_VARIABLES):
            placeholders = ", ".join("?" for _ in chunk)
            # The interpolated fragment is only "?" placeholder markers; all
            # values are bound as parameters, so injection is not possible.
            query = (
                "SELECT path, algorithm, mtime, size, snapshot_fingerprint, hash "
                "FROM hash_cache "
                "WHERE snapshot_fingerprint IS NOT NULL "
                f"AND path IN ({placeholders})"  # nosec B608
            )
            cursor = connection.execute(query, tuple(chunk))
            for *identity, digest in cursor.fetchall():
                if isinstance(digest, str):
                    path, algorithm, mtime, size, fingerprint = identity
                    stored[(path, algorithm, mtime, size, fingerprint)] = digest
    except sqlite3.Error as exc:
        raise CacheError(
            "Hash cache batch lookup failed",
            operation="cache.get_many",
        ) from exc
    return stored


def lookup_digest(
    *,
    connection: sqlite3.Connection,
    key: CacheKey,
) -> str | None:
    """Return the stored digest for a key, or ``None`` on a miss.

    Args:
        connection: Open connection to query.
        key: Cache key to resolve.

    Returns:
        The stored digest, or ``None`` when no valid entry exists.

    Raises:
        CacheError: If the lookup query fails.
    """
    try:
        cursor = connection.execute(
            "SELECT hash FROM hash_cache "
            "WHERE path = ? AND algorithm = ? AND mtime = ? AND size = ? "
            "AND snapshot_fingerprint = ?",
            (
                str(key.path),
                str(key.algorithm),
                key.mtime,
                key.size,
                # NULL equals nothing in SQL, so a key without a snapshot misses.
                key.fingerprint,
            ),
        )
        row = cursor.fetchone()
    except sqlite3.Error as exc:
        raise CacheError(
            "Hash cache lookup failed",
            operation="cache.get",
            file_path=key.path,
        ) from exc
    if row is None or not isinstance(row[0], str):
        return None
    return row[0]
