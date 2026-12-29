"""SQLite cache of perceptual hashes, checked for freshness by file metadata.

A row belongs to one path and one hasher. It is served only while the path, size,
modification time, change time, device, inode and (where Python reports it in
nanoseconds) creation time of the file are all what they were when it was hashed.
A row written before these were recorded is a miss and is replaced when the file is
hashed again. Stale rows for deleted files can be pruned on demand.

**A hit never authorizes a destructive action.** It says that the file looks
unchanged, not that its content is proven, and a perceptual hash does not identify
content in the first place. Before a file is moved, replaced or deleted because it
equals another one, the bytes of both have to be read and compared at that moment,
whether or not their hashes came from here.

What a lookup cannot notice, provided size and modification time are also as before:

- **Change time that did not move.** Linux and macOS set it on every write and give
  programs no call to choose it, but it moves in steps: a few milliseconds on some
  Linux kernels, one or two seconds on some older file systems. A second write in
  the same step, or one made after the clock was set back to the same moment, looks
  like no write.
- **No change time.** FAT and exFAT do not store one, and some network shares do not
  pass on the real one. On Windows Python reports the creation time in its place. An
  edit in place that restores the modification time goes unnoticed there. Replacing
  the file is noticed where that gives it another inode or creation time.
- **A folder swapped during the read.** The file is read by its resolved path. If a
  folder on that path is replaced while the file is read and put back before the
  second check, the hash may be that of another file.
- **Late or bypassed metadata.** A write through a memory map or by another computer
  on a network share may show up in the metadata later, and a write to the disk
  beneath the file system never does.

A missing creation time is recorded as missing, so it never causes a miss. The other
way round, some harmless events do: changing permissions, tags or hard links moves
the change time, and mounting a volume again may give it another device number or, on
some network shares, its files other inodes. These files are hashed once more.

On-disk databases are opened in write-ahead-logging (WAL) mode so the shared
default database (``cache.db`` under the :class:`CacheSettings` default
directory) tolerates concurrent readers and writers from parallel workers
without blocking readers on a writer. In-memory databases keep SQLite's
default in-memory journal, for which WAL is not applicable. Connection and
query plumbing lives in the private sibling module :mod:`winnow.hash._db`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from winnow.exceptions import CacheError
from winnow.hash import _db
from winnow.hash.cache_entry import CacheEntry
from winnow.hash.cache_key import CacheKey
from winnow.hash.cache_stats import CacheStats
from winnow.models.config import CacheSettings
from winnow.storage.paths import PathState, UnavailableLocation, classify_entries


@dataclass(frozen=True, slots=True)
class PrunePlan:
    """Distinct paths and affected cache rows from one scan."""

    missing_paths: tuple[str, ...]
    unavailable_paths: tuple[str, ...]
    unavailable_locations: tuple[UnavailableLocation, ...]
    missing_rows: int
    unavailable_rows: int


class HashCache:
    """Persistent perceptual-hash cache backed by SQLite.

    The database path is injectable so tests can use a temporary file or an
    in-memory database. Hard failures surface as :class:`CacheError`.

    Args:
        db_path: Location of the SQLite database. Defaults to ``cache.db``
            under the :class:`CacheSettings` default cache directory. Pass
            ``":memory:"`` for a transient in-memory database.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._in_memory = db_path == _db.IN_MEMORY
        if db_path is None:
            self._db_path: Path = _db.default_db_path()
        else:
            self._db_path = Path(db_path)
        self._hits = 0
        self._misses = 0
        self._has_snapshot_column = False
        self._connection = _db.connect(
            db_path=self._db_path,
            in_memory=self._in_memory,
        )
        _db.initialize_schema(
            connection=self._connection,
            db_path=self._db_path,
        )

    def _require_snapshot_column(self) -> None:
        """Bring a table of an older version up to date before its rows are used.

        Counting, pruning and clearing work on either version, so they leave the
        database as it is.

        Raises:
            CacheError: If the column cannot be added.
        """
        if not self._has_snapshot_column:
            _db.add_snapshot_column(
                connection=self._connection,
                db_path=self._db_path,
            )
            self._has_snapshot_column = True

    def get(self, key: CacheKey) -> str | None:
        """Look up the digest stored for a key, if the entry is still valid.

        A lookup misses when no row exists, when anything recorded about the
        file differs from the key, and when either has no snapshot. A digest is
        returned as it was stored; whether it suits the hasher is for the caller
        to check, as :func:`~winnow.hash.batch.hash_media_files` does.

        Args:
            key: Cache key naming the file state and the algorithm.

        Returns:
            The stored digest, or ``None`` on a miss.

        Raises:
            CacheError: If the lookup query fails.
        """
        self._require_snapshot_column()
        digest = _db.lookup_digest(connection=self._connection, key=key)
        if digest is None:
            self._misses += 1
        else:
            self._hits += 1
        return digest

    def get_many(self, keys: Iterable[CacheKey]) -> dict[CacheKey, str]:
        """Look up digests for several keys, recording hits and misses.

        Rows are fetched with batched ``SELECT ... WHERE path IN (...)`` queries
        (one per chunk of paths) rather than one query per key, then matched in
        memory on everything :meth:`get` compares, so both miss in the same
        cases.

        Args:
            keys: Cache keys to resolve.

        Returns:
            A mapping of each hitting key to its stored digest. Missing keys are
            omitted.

        Raises:
            CacheError: If any lookup query fails.
        """
        key_list = list(keys)
        if not key_list:
            return {}
        self._require_snapshot_column()
        paths = {str(key.path) for key in key_list}
        stored = _db.fetch_rows_for_paths(
            connection=self._connection,
            paths=paths,
        )
        results: dict[CacheKey, str] = {}
        for key in key_list:
            fingerprint = key.fingerprint
            digest: str | None = None
            if fingerprint is not None:
                row: _db.StoredRow = (
                    str(key.path),
                    str(key.algorithm),
                    key.mtime,
                    key.size,
                    fingerprint,
                )
                digest = stored.get(row)
            if digest is None:
                self._misses += 1
            else:
                self._hits += 1
                results[key] = digest
        return results

    def set(self, key: CacheKey, digest: str) -> None:
        """Store or replace the digest for a key.

        Because a file has one row per algorithm, writing a new key for the same
        ``(path, algorithm)`` overwrites any prior entry, invalidating stale
        metadata.

        Args:
            key: Cache key naming the file state and the algorithm.
            digest: Perceptual hash digest to persist.

        Raises:
            CacheError: If the write fails.
        """
        self.set_many([CacheEntry(key=key, digest=digest)])

    def set_many(self, entries: Iterable[CacheEntry]) -> None:
        """Store or replace digests for several entries in one transaction.

        Args:
            entries: Cache entries pairing keys with digests.

        Raises:
            CacheError: If the write fails.
        """
        rows = [
            (
                str(entry.key.path),
                str(entry.key.algorithm),
                entry.key.mtime,
                entry.key.size,
                entry.digest,
                entry.key.fingerprint,
            )
            for entry in entries
        ]
        if not rows:
            return
        self._require_snapshot_column()
        try:
            with self._connection:
                self._connection.executemany(
                    "INSERT OR REPLACE INTO hash_cache "
                    "(path, algorithm, mtime, size, hash, snapshot_fingerprint) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
        except sqlite3.Error as exc:
            raise CacheError(
                "Hash cache write failed",
                operation="cache.set",
                details={"entry_count": len(rows)},
            ) from exc

    def stale_paths(self) -> list[str]:
        """List distinct missing files in readable directories."""
        return list(self.prune_plan().missing_paths)

    def unavailable_roots(self) -> list[UnavailableLocation]:
        """List unavailable locations and their row counts."""
        return list(self.prune_plan().unavailable_locations)

    def prune_plan(self) -> PrunePlan:
        """Classify the cache without changing it.

        Returns:
            Paths and row counts for preview and confirmation.

        Raises:
            CacheError: If the scan query fails.
        """
        try:
            cursor = self._connection.execute(
                "SELECT CAST(path AS BLOB), COUNT(*) FROM hash_cache GROUP BY path",
            )
            # Preserve even invalid UTF-8 so distinct keys stay distinct on delete.
            counts = {raw.decode("utf-8", "surrogateescape"): n for raw, n in cursor}
        except sqlite3.Error as exc:
            raise CacheError(
                "Hash cache stale scan failed",
                operation="cache.stale_paths",
                file_path=self._db_path,
            ) from exc
        states, locations = classify_entries(row_counts=counts)
        missing = tuple(p for p in counts if states[p] is PathState.MISSING)
        unavailable = tuple(p for p in counts if states[p] is PathState.UNAVAILABLE)
        return PrunePlan(
            missing_paths=missing,
            unavailable_paths=unavailable,
            unavailable_locations=tuple(locations),
            missing_rows=sum(counts[p] for p in missing),
            unavailable_rows=sum(location.row_count for location in locations),
        )

    def prune_stale(self, paths: Sequence[str] | None = None) -> int:
        """Delete all algorithms for the selected paths in one transaction.

        Args:
            paths: Confirmed paths, or None to scan for missing files.

        Returns:
            The number of rows removed.

        Raises:
            CacheError: If the scan or deletion fails.
        """
        try:
            missing = self.stale_paths() if paths is None else paths
        except CacheError as exc:
            raise CacheError(
                "Hash cache prune failed",
                operation="cache.prune_stale",
                file_path=self._db_path,
            ) from exc
        if not missing:
            return 0
        try:
            deleted = 0
            with self._connection:
                for chunk in _db.chunked(missing, _db.MAX_SQL_VARIABLES):
                    placeholders = ", ".join("CAST(? AS TEXT)" for _ in chunk)
                    keys = tuple(p.encode("utf-8", "surrogateescape") for p in chunk)
                    # Only fixed placeholders are interpolated; values are bound.
                    query = (
                        "DELETE FROM hash_cache "
                        f"WHERE path IN ({placeholders})"  # nosec B608
                    )
                    result = self._connection.execute(query, keys)
                    deleted += result.rowcount
            return deleted
        except sqlite3.Error as exc:
            raise CacheError(
                "Hash cache prune failed",
                operation="cache.prune_stale",
                file_path=self._db_path,
            ) from exc

    def clear(self) -> None:
        """Remove every entry from the cache without resetting counters.

        Raises:
            CacheError: If the delete fails.
        """
        try:
            with self._connection:
                self._connection.execute("DELETE FROM hash_cache")
        except sqlite3.Error as exc:
            raise CacheError(
                "Hash cache clear failed",
                operation="cache.clear",
                file_path=self._db_path,
            ) from exc

    def stats(self) -> CacheStats:
        """Return current hit/miss counters, entry count, and database size.

        Returns:
            A snapshot of cache activity and on-disk size.

        Raises:
            CacheError: If the entry count query fails.
        """
        try:
            cursor = self._connection.execute(
                "SELECT COUNT(*) FROM hash_cache",
            )
            entry_count: int = cursor.fetchone()[0]
        except sqlite3.Error as exc:
            raise CacheError(
                "Hash cache stats query failed",
                operation="cache.stats",
                file_path=self._db_path,
            ) from exc
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            entry_count=entry_count,
            size_bytes=self._database_size_bytes(),
        )

    def _database_size_bytes(self) -> int:
        """Return the on-disk size of the database file in bytes.

        Returns:
            File size in bytes, or ``0`` for an in-memory or absent database.
        """
        if self._in_memory:
            return 0
        try:
            return self._db_path.stat().st_size
        except OSError:
            return 0

    def close(self) -> None:
        """Close the underlying database connection."""
        self._connection.close()

    def __enter__(self) -> Self:
        """Enter a context manager scope.

        Returns:
            This cache instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the connection when leaving a context manager scope."""
        self.close()


def open_hash_cache(
    settings: CacheSettings,
    *,
    directory: Path | None = None,
) -> HashCache | None:
    """Open the hash cache described by ``settings``.

    This is the single place that turns cache configuration into a
    :class:`HashCache`, so ``cache.enabled`` and ``cache.directory`` are
    honoured the same way by every command.

    Args:
        settings: Cache settings, typically ``config.cache``.
        directory: Cache directory override (the CLI's ``--cache-path``).
            When given it wins over ``settings.directory``.

    Returns:
        An open cache, or ``None`` when ``settings.enabled`` is false. The
        parent directory is created by :func:`winnow.hash._db.connect`.

    Raises:
        CacheError: If the database cannot be opened.
    """
    if not settings.enabled:
        return None
    if directory is not None:
        settings = CacheSettings.model_validate(
            {**settings.model_dump(), "directory": directory},
        )
    return HashCache(db_path=_db.default_db_path(settings))
