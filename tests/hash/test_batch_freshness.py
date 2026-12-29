"""A cached hash is served only for the file state and hasher it was made with."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import Image

from winnow.exceptions import CacheError, HashError
from winnow.hash import (
    CacheKey,
    CachePolicy,
    HashCache,
    ImageHasher,
    PerceptualHash,
    hash_media_files,
)
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaFile, MediaType

_FALLING = "0" * 16
_RISING = "f" * 16
_TICK_DEADLINE_SECONDS = 5.0
_DHASH = ImageHasher(algorithm=HashAlgorithm.DHASH)


class _InterruptedHasher:
    """dHash hasher during whose work something else happens to the file.

    Args:
        events: What happens after each read, in order; nothing afterwards.
    """

    algorithm = _DHASH.algorithm
    hash_size = _DHASH.hash_size
    cache_algorithm = _DHASH.cache_algorithm
    hash_profile_id = _DHASH.hash_profile_id
    hash_profile_version = _DHASH.hash_profile_version

    def __init__(self, *events: Callable[[], None]) -> None:
        self.calls = 0
        self._events = list(events)

    def hash_file(self, path: Path) -> PerceptualHash:
        """Hash the file, then let the next event happen.

        Args:
            path: File to hash.

        Returns:
            Hash of what the file held before the event.
        """
        self.calls += 1
        perceptual_hash = _DHASH.hash_file(path)
        if self._events:
            self._events.pop(0)()
        return perceptual_hash


def _write_gradient(path: Path, *, falling: bool) -> None:
    """Write a horizontal gradient BMP; both directions have the same size.

    Args:
        path: Destination file, rewritten in place when it exists.
        falling: Whether brightness falls from left to right.
    """
    row = bytes(range(0, 256, 4))
    image = Image.frombytes("L", (64, 64), (row[::-1] if falling else row) * 64)
    image.save(path, format="BMP")


def _rewrite_unnoticed(path: Path, *, falling: bool) -> None:
    """Rewrite a gradient with its size and modification time kept.

    The change time moves in steps of the kernel clock, so this waits until it
    has moved: a rewrite within one step is a documented limit, not this test.

    Args:
        path: File to rewrite in place.
        falling: Whether brightness falls from left to right.
    """
    before = path.stat()
    _write_gradient(path, falling=falling)
    deadline = time.monotonic() + _TICK_DEADLINE_SECONDS
    while True:
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        if after.st_ctime_ns != before.st_ctime_ns or time.monotonic() > deadline:
            break
    assert_that(after.st_size).is_equal_to(before.st_size)
    assert_that(after.st_mtime_ns).is_equal_to(before.st_mtime_ns)


@pytest.fixture
def gradient(tmp_path: Path) -> MediaFile:
    """Return a BMP whose brightness falls from left to right.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        Media file for the BMP.
    """
    path = tmp_path / "gradient.bmp"
    _write_gradient(path, falling=True)
    return MediaFile(
        path=path,
        media_type=MediaType.IMAGE,
        creation_date=datetime(2024, 1, 1, tzinfo=UTC),
        extension=path.suffix,
        size_bytes=path.stat().st_size,
    )


def test_same_size_rewrite_with_restored_mtime_is_hashed_again(
    gradient: MediaFile,
) -> None:
    """Equal size and modification time do not make another picture a hit."""
    hashers = {MediaType.IMAGE: ImageHasher(algorithm=HashAlgorithm.DHASH)}
    with HashCache(db_path=":memory:") as cache:
        first = hash_media_files([gradient], hashers=hashers, cache=cache).hashed[0]
        _rewrite_unnoticed(gradient.path, falling=False)
        second = hash_media_files([gradient], hashers=hashers, cache=cache).hashed[0]
        third = hash_media_files([gradient], hashers=hashers, cache=cache).hashed[0]

    digests = [run.perceptual_hash.digest for run in (first, second, third)]
    assert_that(digests).is_equal_to([_FALLING, _RISING, _RISING])
    assert_that([run.from_cache for run in (first, second, third)]).is_equal_to(
        [False, False, True],
    )


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param("ahash:8:0000000000000000", id="other_algorithm"),
        pytest.param("dhash:16:" + "0" * 64, id="other_hash_size"),
        pytest.param("dhash:8:00000000", id="digest_too_short"),
        pytest.param("dhash:8:" + "0" * 17, id="digest_too_long"),
        pytest.param("dhash:8:000000000000000g", id="not_hexadecimal"),
        pytest.param("dhash:8:", id="no_digest"),
        pytest.param("not-a-hash", id="malformed"),
        pytest.param("\ufffd", id="damaged_text"),
        pytest.param("", id="empty"),
    ],
)
def test_stored_hash_the_hasher_cannot_have_made_is_replaced(
    gradient: MediaFile,
    stored: str,
) -> None:
    """A row that does not fit the hasher is a miss, and the fresh hash replaces it."""
    hasher = ImageHasher(algorithm=HashAlgorithm.DHASH)
    fresh = hasher.hash_file(gradient.path)
    with HashCache(db_path=":memory:") as cache:
        key = CacheKey.from_file(gradient.path, hasher.cache_algorithm)
        cache.set(key, stored)

        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: hasher},
            cache=cache,
        ).hashed[0]
        row = cache.get(key)

    assert_that(result.from_cache).is_false()
    assert_that(result.perceptual_hash).is_equal_to(fresh)
    assert_that(row).is_equal_to(fresh.serialize())


def test_hash_with_an_odd_bit_count_is_served_from_cache(gradient: MediaFile) -> None:
    """A width that does not fill its last hexadecimal digit is not a mismatch."""
    hashers = {MediaType.IMAGE: ImageHasher(HashAlgorithm.DHASH, hash_size=5)}
    with HashCache(db_path=":memory:") as cache:
        runs = [
            hash_media_files([gradient], hashers=hashers, cache=cache).hashed[0]
            for _ in range(2)
        ]

    assert_that([run.from_cache for run in runs]).is_equal_to([False, True])
    assert_that(runs[1].perceptual_hash).is_equal_to(runs[0].perceptual_hash)


def test_file_replaced_by_an_equal_looking_one_is_hashed_again(
    gradient: MediaFile,
    tmp_path: Path,
) -> None:
    """Another file moved to the same path is a miss, whatever its times say."""
    before = gradient.path.stat()
    other = tmp_path / "other.bmp"
    _write_gradient(other, falling=False)
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    with HashCache(db_path=":memory:") as cache:
        hash_media_files([gradient], hashers={MediaType.IMAGE: _DHASH}, cache=cache)
        other.replace(gradient.path)
        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: _DHASH},
            cache=cache,
        ).hashed[0]

    assert_that(result.from_cache).is_false()
    assert_that(result.perceptual_hash.digest).is_equal_to(_RISING)


def test_file_changed_once_while_hashed_is_hashed_again(gradient: MediaFile) -> None:
    """The hash of the replaced content is dropped and the new one is stored."""
    hasher = _InterruptedHasher(
        lambda: _rewrite_unnoticed(gradient.path, falling=False),
    )
    hashers = {MediaType.IMAGE: hasher}
    with HashCache(db_path=":memory:") as cache:
        first = hash_media_files([gradient], hashers=hashers, cache=cache).hashed[0]
        second = hash_media_files([gradient], hashers=hashers, cache=cache).hashed[0]

    assert_that(first.perceptual_hash.digest).is_equal_to(_RISING)
    assert_that(second.perceptual_hash.digest).is_equal_to(_RISING)
    assert_that([first.from_cache, second.from_cache]).is_equal_to([False, True])
    assert_that(hasher.calls).is_equal_to(2)


@pytest.mark.parametrize("cached", [True, False], ids=["cache", "no_cache"])
def test_file_that_keeps_changing_fails_and_stores_nothing(
    gradient: MediaFile,
    cached: bool,
) -> None:
    """After a second change the file is a failure; other files are not affected."""
    hasher = _InterruptedHasher(
        lambda: _rewrite_unnoticed(gradient.path, falling=False),
        lambda: _rewrite_unnoticed(gradient.path, falling=True),
    )
    steady = gradient.path.with_name("steady.bmp")
    _write_gradient(steady, falling=True)
    files = [gradient, gradient.model_copy(update={"path": steady})]
    with HashCache(db_path=":memory:") as cache:
        result = hash_media_files(
            files,
            hashers={MediaType.IMAGE: hasher},
            cache=cache if cached else None,
        )
        entries = cache.stats().entry_count

    assert_that([item.media.path for item in result.hashed]).is_equal_to([steady])
    assert_that([item.path for item in result.failures]).is_equal_to([gradient.path])
    error = result.failures[0].error
    assert_that(error).is_instance_of(HashError)
    assert_that(error.context.details["changed"]).contains("ctime_ns")
    assert_that(entries).is_equal_to(1 if cached else 0)


def test_file_that_vanishes_while_hashed_fails(gradient: MediaFile) -> None:
    """A file that is gone after hashing is a failure and is not stored."""
    hasher = _InterruptedHasher(gradient.path.unlink)
    with HashCache(db_path=":memory:") as cache:
        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: hasher},
            cache=cache,
        )
        entries = cache.stats().entry_count

    assert_that(result.hashed).is_empty()
    assert_that(result.failures[0].error).is_instance_of(CacheError)
    assert_that(entries).is_equal_to(0)


def test_symlink_turned_to_another_file_while_hashed_is_hashed_again(
    gradient: MediaFile,
    tmp_path: Path,
) -> None:
    """The stored hash belongs to the file the link leads to in the end."""
    other = tmp_path / "other.bmp"
    _write_gradient(other, falling=False)
    link = tmp_path / "link.bmp"
    link.symlink_to(gradient.path)

    def turn() -> None:
        """Point the link at the other file."""
        link.unlink()
        link.symlink_to(other)

    with HashCache(db_path=":memory:") as cache:
        result = hash_media_files(
            [gradient.model_copy(update={"path": link})],
            hashers={MediaType.IMAGE: _InterruptedHasher(turn)},
            cache=cache,
        ).hashed[0]
        rows = [
            cache.get(CacheKey.from_file(path, _DHASH.cache_algorithm))
            for path in (gradient.path, other)
        ]

    assert_that(result.perceptual_hash.digest).is_equal_to(_RISING)
    assert_that(rows).is_equal_to([None, f"dhash:8:{_RISING}"])


def test_symlink_turned_away_and_back_does_not_mix_two_files(
    gradient: MediaFile,
    tmp_path: Path,
) -> None:
    """The file the key names is read, whatever the link does meanwhile."""
    other = tmp_path / "other.bmp"
    _write_gradient(other, falling=False)
    link = tmp_path / "link.bmp"
    link.symlink_to(gradient.path)

    class _TurningHasher(_InterruptedHasher):
        """Hasher that reads while the link leads to another file."""

        def hash_file(self, path: Path) -> PerceptualHash:
            """Hash the given path while the link is turned away."""
            link.unlink()
            link.symlink_to(other)
            try:
                return super().hash_file(path)
            finally:
                link.unlink()
                link.symlink_to(gradient.path)

    with HashCache(db_path=":memory:") as cache:
        result = hash_media_files(
            [gradient.model_copy(update={"path": link})],
            hashers={MediaType.IMAGE: _TurningHasher()},
            cache=cache,
        ).hashed[0]
        row = cache.get(CacheKey.from_file(gradient.path, _DHASH.cache_algorithm))

    assert_that(result.media.path).is_equal_to(link)
    assert_that(result.perceptual_hash.digest).is_equal_to(_FALLING)
    assert_that(row).is_equal_to(f"dhash:8:{_FALLING}")


def test_file_changed_while_the_list_is_still_being_made_is_hashed_again(
    gradient: MediaFile,
    tmp_path: Path,
) -> None:
    """Files are checked once the whole list is known, not one by one before."""
    second = tmp_path / "second.bmp"
    _write_gradient(second, falling=True)
    hashers = {MediaType.IMAGE: _DHASH}

    def slowly() -> Iterator[MediaFile]:
        """Yield two files and rewrite the first one in between."""
        yield gradient
        _rewrite_unnoticed(gradient.path, falling=False)
        yield gradient.model_copy(update={"path": second})

    with HashCache(db_path=":memory:") as cache:
        hash_media_files([gradient], hashers=hashers, cache=cache)
        result = hash_media_files(slowly(), hashers=hashers, cache=cache).hashed[0]

    assert_that(result.from_cache).is_false()
    assert_that(result.perceptual_hash.digest).is_equal_to(_RISING)


def test_bits_beyond_the_hash_size_are_a_miss(gradient: MediaFile) -> None:
    """25 bits fill 7 digits, but not every value of 7 digits."""
    hasher = ImageHasher(HashAlgorithm.DHASH, hash_size=5)
    with HashCache(db_path=":memory:") as cache:
        cache.set(
            CacheKey.from_file(gradient.path, hasher.cache_algorithm),
            "dhash:5:fffffff",
        )
        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: hasher},
            cache=cache,
        ).hashed[0]

    assert_that(result.from_cache).is_false()


def test_hasher_that_returns_another_algorithm_fails_and_replaces_nothing(
    gradient: MediaFile,
) -> None:
    """A hasher that breaks its own description cannot overwrite a good row."""

    class _WrongHasher(_InterruptedHasher):
        """Hasher that says dHash and returns aHash."""

        def hash_file(self, path: Path) -> PerceptualHash:
            """Hash the file with the wrong algorithm."""
            return ImageHasher(HashAlgorithm.AHASH).hash_file(path)

    with HashCache(db_path=":memory:") as cache:
        key = CacheKey.from_file(gradient.path, _DHASH.cache_algorithm)
        cache.set(key, f"dhash:8:{_FALLING}")
        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: _WrongHasher()},
            cache=cache,
            cache_policy=CachePolicy.REFRESH,
        )
        stored = cache.get(key)

    assert_that(result.hashed).is_empty()
    assert_that(result.failures[0].error).is_instance_of(HashError)
    assert_that(stored).is_equal_to(f"dhash:8:{_FALLING}")


@pytest.mark.parametrize(
    ("policy", "from_cache", "digest", "row"),
    [
        pytest.param(CachePolicy.USE, True, _RISING, _RISING, id="use"),
        pytest.param(CachePolicy.REFRESH, False, _FALLING, _FALLING, id="refresh"),
        pytest.param(CachePolicy.BYPASS, False, _FALLING, _RISING, id="bypass"),
    ],
)
def test_policy_decides_whether_the_cache_is_read_and_written(
    gradient: MediaFile,
    policy: CachePolicy,
    from_cache: bool,
    digest: str,
    row: str,
) -> None:
    """Only ``USE`` serves the stored hash, and only ``BYPASS`` leaves a wrong one."""
    with HashCache(db_path=":memory:") as cache:
        key = CacheKey.from_file(gradient.path, _DHASH.cache_algorithm)
        cache.set(key, f"dhash:8:{_RISING}")
        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: _DHASH},
            cache=cache,
            cache_policy=policy,
        ).hashed[0]
        stored = cache.get(key)

    assert_that(result.from_cache).is_equal_to(from_cache)
    assert_that(result.perceptual_hash.digest).is_equal_to(digest)
    assert_that(stored).is_equal_to(f"dhash:8:{row}")


def test_failed_refresh_keeps_the_stored_hash(gradient: MediaFile) -> None:
    """A refresh whose hashing fails replaces nothing."""
    gradient.path.write_bytes(b"not a picture")
    with HashCache(db_path=":memory:") as cache:
        key = CacheKey.from_file(gradient.path, _DHASH.cache_algorithm)
        cache.set(key, f"dhash:8:{_RISING}")
        result = hash_media_files(
            [gradient],
            hashers={MediaType.IMAGE: _DHASH},
            cache=cache,
            cache_policy=CachePolicy.REFRESH,
        )
        stored = cache.get(key)

    assert_that(result.failures).is_length(1)
    assert_that(stored).is_equal_to(f"dhash:8:{_RISING}")


@pytest.mark.parametrize("during", [False, True])
def test_batch_refuses_pipe(
    gradient: MediaFile, during: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pipe supplied directly or substituted after keying never reaches a reader."""

    def substitute(keys: object = None) -> dict[CacheKey, str]:
        gradient.path.unlink()
        os.mkfifo(gradient.path)
        return {}

    def guard(self: ImageHasher, path: Path) -> PerceptualHash:
        raise AssertionError("would block waiting for a writer")

    monkeypatch.setattr(ImageHasher, "hash_file", guard)
    with HashCache(db_path=":memory:") as cache:
        if during:
            monkeypatch.setattr(cache, "get_many", substitute)
        else:
            substitute()
        result = hash_media_files(
            [gradient], hashers={MediaType.IMAGE: _DHASH}, cache=cache
        )
    assert_that([f.path for f in result.failures]).is_equal_to([gradient.path])


def test_batch_reports_an_error_of_the_system(
    gradient: MediaFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One file that cannot be read does not stop the others."""
    path = gradient.path.with_name("other.png")
    path.write_bytes(gradient.path.read_bytes())
    other = gradient.model_copy(update={"path": path})
    original = ImageHasher.hash_file

    def fail(self: ImageHasher, path: Path) -> PerceptualHash:
        if path.name == gradient.path.name:
            raise OSError("disk trouble")
        return original(self, path)

    monkeypatch.setattr(ImageHasher, "hash_file", fail)
    result = hash_media_files([gradient, other], hashers={MediaType.IMAGE: _DHASH})
    assert_that(str(result.failures[0].error)).contains("disk trouble")
    assert_that([item.media.path for item in result.hashed]).is_equal_to([path])
