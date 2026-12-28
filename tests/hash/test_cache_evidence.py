"""The snapshot stored beside a hash, and databases made before it was stored."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from assertpy import assert_that

from winnow.exceptions import CacheError
from winnow.hash import CacheKey, HashCache, _db
from winnow.models.evidence import FileSnapshot

_ALGORITHM = "phash:8:orientation-v1"
_DIGEST = "phash:8:" + "0" * 16

# The statements of version 0.39.0, word for word.
_OLD_SCHEMA = """
CREATE TABLE IF NOT EXISTS hash_cache (
    path TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    hash TEXT NOT NULL,
    PRIMARY KEY (path, algorithm)
)
"""
_OLD_INSERT = (
    "INSERT OR REPLACE INTO hash_cache "
    "(path, algorithm, mtime, size, hash) "
    "VALUES (?, ?, ?, ?, ?)"
)
_OLD_GET = (
    "SELECT hash FROM hash_cache "
    "WHERE path = ? AND algorithm = ? AND mtime = ? AND size = ?"
)
_OLD_GET_MANY = (
    "SELECT path, algorithm, mtime, size, hash FROM hash_cache WHERE path IN (?)"
)


@pytest.fixture
def key(tmp_path: Path) -> CacheKey:
    """Return the key of a small file.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        Key with a snapshot.
    """
    path = tmp_path / "photo.jpg"
    path.write_bytes(b"pixels")
    return CacheKey.from_file(path, _ALGORITHM)


@pytest.fixture
def old_database(tmp_path: Path, key: CacheKey) -> Iterator[Path]:
    """Yield a database as version 0.39.0 left it, with one row for ``key``.

    Args:
        tmp_path: Pytest temporary directory.
        key: Key whose file the row belongs to.

    Yields:
        Path of the database.
    """
    path = tmp_path / "cache.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(_OLD_SCHEMA)
        connection.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, note TEXT)")
        connection.execute("INSERT INTO sessions VALUES ('s1', 'kept')")
        connection.execute(_OLD_INSERT, _old_row(key))
    yield path


def _old_row(key: CacheKey) -> tuple[str, str, float, int, str]:
    """Return the values version 0.39.0 stores for a key."""
    return (str(key.path), key.algorithm, key.mtime, key.size, _DIGEST)


def _current_snapshot(key: CacheKey) -> FileSnapshot:
    """Return the snapshot of a key's file as it is now."""
    return FileSnapshot.from_stat(key.path, key.path.stat())


def _look_up(cache: HashCache, key: CacheKey) -> list[str | None]:
    """Return what the single and the batch lookup find for a key."""
    return [cache.get(key), cache.get_many([key]).get(key)]


def test_key_records_the_whole_state_of_the_file(key: CacheKey) -> None:
    """A key made from a file holds the snapshot of exactly that file."""
    assert_that(key.snapshot).is_equal_to(_current_snapshot(key))
    assert_that(key.fingerprint).is_not_none()


@pytest.mark.parametrize(
    "field",
    ["size", "mtime_ns", "ctime_ns", "device", "inode", "birthtime_ns"],
)
def test_any_changed_snapshot_field_is_a_miss(key: CacheKey, field: str) -> None:
    """One nanosecond or one inode is enough, even if size and mtime look equal."""
    snapshot = _current_snapshot(key).model_copy(update={"birthtime_ns": 1})
    stored = replace(key, snapshot=snapshot)
    changed = snapshot.model_copy(update={field: getattr(snapshot, field) + 1})
    with HashCache(db_path=":memory:") as cache:
        cache.set(stored, _DIGEST)

        assert_that(_look_up(cache, stored)).is_equal_to([_DIGEST, _DIGEST])
        assert_that(_look_up(cache, replace(key, snapshot=changed))).is_equal_to(
            [None, None],
        )


def test_unknown_creation_time_does_not_prevent_a_hit(key: CacheKey) -> None:
    """A platform that reports no creation time still gets its hashes back."""
    snapshot = _current_snapshot(key).model_copy(update={"birthtime_ns": None})
    unknown = replace(key, snapshot=snapshot)
    with HashCache(db_path=":memory:") as cache:
        cache.set(unknown, _DIGEST)

        assert_that(_look_up(cache, unknown)).is_equal_to([_DIGEST, _DIGEST])


def test_key_without_a_snapshot_never_hits(key: CacheKey) -> None:
    """Nothing is served to or from a key that has no evidence."""
    bare = replace(key, snapshot=None)
    with HashCache(db_path=":memory:") as cache:
        cache.set(key, _DIGEST)
        assert_that(_look_up(cache, bare)).is_equal_to([None, None])

        cache.set(bare, _DIGEST)
        assert_that(_look_up(cache, bare)).is_equal_to([None, None])
        assert_that(_look_up(cache, key)).is_equal_to([None, None])


def test_row_whose_digest_is_not_text_is_a_miss(tmp_path: Path, key: CacheKey) -> None:
    """A damaged row does not stop the lookup of the others."""
    path = tmp_path / "cache.db"
    with HashCache(db_path=path) as cache:
        cache.set(key, _DIGEST)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE hash_cache SET hash = x'00ff'")

        assert_that(_look_up(cache, key)).is_equal_to([None, None])


def test_using_an_old_database_adds_one_column_and_keeps_every_row(
    old_database: Path,
    key: CacheKey,
) -> None:
    """The old row stays but is a miss until the file is hashed again."""
    for _ in range(2):
        with HashCache(db_path=old_database) as cache:
            assert_that(cache.stats().entry_count).is_equal_to(1)
            assert_that(_look_up(cache, key)).is_equal_to([None, None])

    with closing(sqlite3.connect(old_database)) as connection:
        rows = connection.execute("SELECT * FROM hash_cache").fetchall()
        sessions = connection.execute("SELECT * FROM sessions").fetchall()
    assert_that(rows).is_equal_to([(*_old_row(key), None)])
    assert_that(sessions).is_equal_to([("s1", "kept")])

    with HashCache(db_path=old_database) as cache:
        cache.set(key, _DIGEST)
        assert_that(_look_up(cache, key)).is_equal_to([_DIGEST, _DIGEST])
        assert_that(cache.stats().entry_count).is_equal_to(1)


def test_old_version_still_works_on_an_opened_database(
    old_database: Path,
    key: CacheKey,
) -> None:
    """0.39.0 reads new rows, and a row it writes is a miss for this version."""
    with HashCache(db_path=old_database) as cache:
        cache.set(key, _DIGEST)

        with closing(sqlite3.connect(old_database)) as connection, connection:
            connection.execute(_OLD_SCHEMA)
            identity = _old_row(key)[:-1]
            found = connection.execute(_OLD_GET, identity).fetchall()
            listed = connection.execute(_OLD_GET_MANY, (str(key.path),)).fetchall()
            connection.execute(_OLD_INSERT, _old_row(key))

        assert_that(found).is_equal_to([(_DIGEST,)])
        assert_that(listed).is_equal_to([_old_row(key)])
        assert_that(_look_up(cache, key)).is_equal_to([None, None])
        assert_that(cache.stats().entry_count).is_equal_to(1)


def test_column_added_by_another_process_meanwhile_is_accepted(
    old_database: Path,
    key: CacheKey,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two processes may open an old database at the same moment."""
    look = _db._has_snapshot_column
    looks: list[bool] = []

    def look_then_lose_the_race(connection: sqlite3.Connection) -> bool:
        """Let another process add the column right after the first look."""
        looks.append(look(connection))
        if len(looks) == 1:
            with closing(sqlite3.connect(old_database)) as other, other:
                other.execute(_db.ADD_SNAPSHOT_COLUMN)
        return looks[-1]

    monkeypatch.setattr(_db, "_has_snapshot_column", look_then_lose_the_race)
    with HashCache(db_path=old_database) as cache:
        assert_that(_look_up(cache, key)).is_equal_to([None, None])

    assert_that(looks).is_equal_to([False, True])


def test_database_that_cannot_get_the_column_raises_cache_error(
    tmp_path: Path,
    key: CacheKey,
) -> None:
    """A view in place of the table is reported, not worked around."""
    path = tmp_path / "cache.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE VIEW hash_cache AS SELECT 1 AS path")

    with HashCache(db_path=path) as cache, pytest.raises(CacheError) as excinfo:
        cache.get(key)

    assert_that(excinfo.value.context.operation).is_equal_to("cache.upgrade")


def test_counting_pruning_and_clearing_leave_an_old_table_as_it_is(
    old_database: Path,
) -> None:
    """Looking at the cache of an older version does not upgrade it."""
    with HashCache(db_path=old_database) as cache:
        assert_that(cache.stats().entry_count).is_equal_to(1)
        assert_that(cache.stale_paths()).is_empty()
        assert_that(cache.prune_stale()).is_equal_to(0)
        cache.clear()
        assert_that(cache.stats().entry_count).is_equal_to(0)

    with closing(sqlite3.connect(old_database)) as connection:
        assert_that(_db._has_snapshot_column(connection)).is_false()


def test_bytes_that_are_no_text_come_back_marked_as_damaged(
    tmp_path: Path, key: CacheKey
) -> None:
    """The batch then takes the row for a miss, and other rows are still found."""
    path = tmp_path / "cache.db"
    other = replace(key, algorithm="other")
    with HashCache(db_path=path) as cache:
        cache.set(key, _DIGEST)
        cache.set(other, _DIGEST)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(
                "UPDATE hash_cache SET hash = CAST(x'ff' AS TEXT) WHERE algorithm = ?",
                (key.algorithm,),
            )

        assert_that(_look_up(cache, key)).is_equal_to(["\ufffd", "\ufffd"])
        assert_that(_look_up(cache, other)).is_equal_to([_DIGEST, _DIGEST])


def test_key_of_a_symlink_loop_is_a_cache_error(tmp_path: Path) -> None:
    """Older versions of Python report a loop as a RuntimeError."""
    loop = tmp_path / "loop"
    loop.symlink_to(loop)

    with pytest.raises(CacheError):
        CacheKey.from_file(loop, _ALGORITHM)
