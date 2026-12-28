"""Cache-first batch hashing over any :class:`PerceptualHasher`.

:func:`hash_media_files` is the single building block shared by the ``scan``
workflow, the Deduplication pipeline step, and the API: it resolves cache
hits in one round-trip, hashes the misses concurrently, writes the new
digests back in one transaction, and returns results in input order.

A hash describes the file as it was when it was read. Neither a fresh hash nor a
cached one allows a file to be moved, replaced or deleted as a duplicate later on:
that takes a new comparison of the bytes (see :mod:`winnow.hash.cache`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from string import hexdigits
from typing import TYPE_CHECKING, Final

from loguru import logger

from winnow.exceptions import CacheError, HashError
from winnow.hash.cache_entry import CacheEntry
from winnow.hash.cache_key import CacheKey
from winnow.hash.cache_policy import CachePolicy
from winnow.hash.hash_failure import HashFailure
from winnow.hash.hashed_media import HashedMedia
from winnow.hash.image_hasher import PerceptualHash
from winnow.models.evidence import FileSnapshot

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from winnow.hash.cache import HashCache
    from winnow.hash.protocol import PerceptualHasher
    from winnow.models.media import MediaFile, MediaType

_OPERATION = "hash_media_files"
_BITS_PER_HEX_DIGIT: Final[int] = 4
_MAX_ATTEMPTS: Final[int] = 2
"""How often a file that changes while it is hashed is hashed before giving up."""


@dataclass(frozen=True, slots=True)
class BatchHashResult:
    """Outcome of one :func:`hash_media_files` call.

    Args:
        hashed: Successfully hashed files, in the order they were supplied.
        skipped: Paths whose media type had no hasher registered.
        failures: Files that could not be read or hashed, or that kept changing
            while they were hashed.
    """

    hashed: list[HashedMedia]
    skipped: list[Path]
    failures: list[HashFailure]


@dataclass(frozen=True, slots=True)
class _Job:
    """A file that has a hasher and a cache key, awaiting a digest.

    Args:
        index: Position of the file in the input sequence.
        media: The media file to hash.
        hasher: Hasher selected for ``media.media_type``.
        key: Cache key identifying the file for ``hasher``.
    """

    index: int
    media: MediaFile
    hasher: PerceptualHasher
    key: CacheKey


def _changes_since(job: _Job, key: CacheKey) -> tuple[str, ...]:
    """Name what changed about a file since its key was built.

    The path is followed as the hasher follows it, so a symlink that now leads to
    another file counts as a change too.

    Args:
        job: The file to check.
        key: Key built before the file was hashed.

    Returns:
        Names of the differing snapshot fields, empty when nothing changed.

    Raises:
        CacheError: If the file can no longer be inspected.
    """
    try:
        after = FileSnapshot.from_stat(key.path, job.media.path.stat())
    except OSError as exc:
        raise CacheError(
            "Unable to read file metadata after hashing",
            operation=_OPERATION,
            file_path=job.media.path,
        ) from exc
    if key.snapshot is None:
        return ("snapshot",)
    if after == key.snapshot:
        return ()
    return after.differences(key.snapshot) or ("birthtime_ns",)


def _hash_job(job: _Job) -> tuple[CacheKey, HashedMedia | HashFailure]:
    """Hash one cache miss, converting a per-file error into a failure.

    The file is inspected again after it was hashed. If it changed meanwhile, the
    hash may belong to either state or mix the two, so it is dropped and the file is
    hashed once more. The hasher reads the resolved path the key names: a symlink
    that is turned away and back cannot put another file's hash under it.

    Args:
        job: The file to hash.

    Returns:
        The key of the state that was hashed, with the hashed media, or with a
        failure when the hasher raised ``HashError``, the file disappeared, or it
        changed again during the second attempt.
    """
    path = job.media.path
    key = job.key
    changes: tuple[str, ...] = ()
    try:
        for attempt in range(_MAX_ATTEMPTS):
            if attempt:
                key = CacheKey.from_file(path, job.hasher.cache_algorithm)
            perceptual_hash = job.hasher.hash_file(key.path)
            if not _fits_hasher(perceptual_hash, job.hasher):
                raise HashError(
                    "hasher returned a hash that does not fit its own description",
                    operation=_OPERATION,
                    file_path=path,
                    details={"hash": perceptual_hash.serialize()},
                )
            changes = _changes_since(job, key)
            if not changes:
                return key, HashedMedia(
                    media=job.media,
                    perceptual_hash=perceptual_hash,
                    from_cache=False,
                    hash_profile_id=job.hasher.hash_profile_id,
                    hash_profile_version=job.hasher.hash_profile_version,
                )
            logger.debug("{} changed while it was hashed: {}", path, changes)
    except (HashError, CacheError) as exc:
        return key, HashFailure(path=path, error=exc)
    error = HashError(
        "file kept changing while it was being hashed",
        operation=_OPERATION,
        file_path=path,
        details={"attempts": _MAX_ATTEMPTS, "changed": list(changes)},
    )
    return key, HashFailure(path=path, error=error)


def _fits_hasher(perceptual_hash: PerceptualHash, hasher: PerceptualHasher) -> bool:
    """Return whether a hash is one that a hasher could have made.

    The hash profile needs no check here: it is part of the hasher's
    ``cache_algorithm``, which has to match as a whole for a row to be found.

    Args:
        perceptual_hash: Hash read from the cache, or returned by the hasher.
        hasher: Hasher selected for the file.

    Returns:
        ``True`` when the algorithm, the hash size and the digest width all fit,
        and no bit is set that a hash of this size does not have.
    """
    bits = hasher.hash_size**2
    width = (bits + _BITS_PER_HEX_DIGIT - 1) // _BITS_PER_HEX_DIGIT
    return (
        perceptual_hash.algorithm == hasher.algorithm
        and perceptual_hash.hash_size == hasher.hash_size
        and len(perceptual_hash.digest) == width
        and all(character in hexdigits for character in perceptual_hash.digest)
        and int(perceptual_hash.digest, 16).bit_length() <= bits
    )


def _from_cache(job: _Job, digest: str) -> HashedMedia | None:
    """Rebuild a hashed result from a cached serialized digest.

    Args:
        job: The file the digest belongs to.
        digest: Serialized :class:`PerceptualHash` read from the cache.

    Returns:
        The hashed media, or ``None`` when the stored digest is malformed or was
        not made by such a hasher, and the file must be hashed again.
    """
    try:
        perceptual_hash = PerceptualHash.deserialize(digest)
    except HashError as exc:
        logger.debug("discarding malformed cache row for {}: {}", job.media.path, exc)
        return None
    if not _fits_hasher(perceptual_hash, job.hasher):
        logger.debug("discarding incompatible cache row for {}", job.media.path)
        return None
    return HashedMedia(
        media=job.media,
        perceptual_hash=perceptual_hash,
        from_cache=True,
        hash_profile_id=job.hasher.hash_profile_id,
        hash_profile_version=job.hasher.hash_profile_version,
    )


def _prepare_jobs(
    files: Iterable[MediaFile],
    hashers: Mapping[MediaType, PerceptualHasher],
) -> tuple[list[_Job], list[Path], dict[int, HashFailure]]:
    """Pair each file with a hasher and cache key.

    Args:
        files: Media files to hash.
        hashers: Hasher to use per media type.

    Returns:
        The jobs to run, the skipped paths, and per-index failures for files
        whose cache key could not be built.
    """
    jobs: list[_Job] = []
    skipped: list[Path] = []
    failures: dict[int, HashFailure] = {}
    # Collect them all first: a slow generator must not leave time for a file to
    # change between the check of its state here and the lookup.
    for index, media in enumerate(list(files)):
        hasher = hashers.get(media.media_type)
        if hasher is None:
            skipped.append(media.path)
            continue
        try:
            key = CacheKey.from_file(media.path, hasher.cache_algorithm)
        except CacheError as exc:
            failures[index] = HashFailure(path=media.path, error=exc)
            continue
        jobs.append(_Job(index=index, media=media, hasher=hasher, key=key))
    return jobs, skipped, failures


def _hash_misses(
    misses: list[_Job],
    *,
    workers: int,
) -> list[tuple[CacheKey, HashedMedia | HashFailure]]:
    """Hash cache misses concurrently, preserving ``misses`` order.

    Args:
        misses: Jobs whose digest was not in the cache.
        workers: Thread pool size.

    Returns:
        The key and outcome of each job, aligned with ``misses``.
    """
    if not misses:
        return []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_hash_job, misses))


def hash_media_files(
    files: Iterable[MediaFile],
    *,
    hashers: Mapping[MediaType, PerceptualHasher],
    cache: HashCache | None = None,
    cache_policy: CachePolicy = CachePolicy.USE,
    workers: int = 1,
) -> BatchHashResult:
    """Hash media files cache-first, in parallel, preserving input order.

    Files whose ``media_type`` has no entry in ``hashers`` are reported as
    skipped. For the rest, cache keys are built from the file's metadata and
    the hasher's :attr:`~PerceptualHasher.cache_algorithm`; hits are resolved
    with one ``get_many`` call, misses are hashed in a thread pool, and the
    new digests are persisted with one ``set_many`` call. A cached digest
    that is malformed, or that has another algorithm or width than the hasher
    makes, is treated as a miss so its row is rewritten. A file that changes
    while it is hashed is hashed once more; if it changes again it fails and
    nothing is stored for it. A ``HashError`` or ``CacheError`` raised for a
    single file becomes a :class:`HashFailure` instead of aborting the batch.

    Args:
        files: Media files to hash.
        hashers: Hasher to use for each media type.
        cache: Hash cache to consult and populate; ``None`` disables caching.
        cache_policy: Whether to use the cache, to hash every file and store the
            results, or to leave the cache alone. Has no effect without a cache.
        workers: Number of threads used to hash cache misses.

    Returns:
        Hashed, skipped, and failed files. ``hashed`` follows input order.

    Raises:
        HashError: If ``workers`` is less than one.
        CacheError: If a whole-batch cache read or write fails.
    """
    if workers < 1:
        raise HashError(
            "workers must be at least 1",
            operation=_OPERATION,
            details={"workers": workers},
        )
    if cache_policy is CachePolicy.BYPASS:
        cache = None
    jobs, skipped, failures = _prepare_jobs(files, hashers)
    outcomes: dict[int, HashedMedia | HashFailure] = dict(failures)

    cached: dict[CacheKey, str] = {}
    if cache is not None and cache_policy is CachePolicy.USE:
        cached = cache.get_many(job.key for job in jobs)
    misses: list[_Job] = []
    for job in jobs:
        digest = cached.get(job.key)
        hit = _from_cache(job, digest) if digest is not None else None
        if hit is None:
            misses.append(job)
        else:
            outcomes[job.index] = hit

    fresh = _hash_misses(misses, workers=workers)
    for job, (_, outcome) in zip(misses, fresh, strict=True):
        outcomes[job.index] = outcome
    if cache is not None:
        cache.set_many(
            CacheEntry(key=key, digest=outcome.perceptual_hash.serialize())
            for key, outcome in fresh
            if isinstance(outcome, HashedMedia)
        )

    ordered = [outcomes[index] for index in sorted(outcomes)]
    return BatchHashResult(
        hashed=[item for item in ordered if isinstance(item, HashedMedia)],
        skipped=skipped,
        failures=[item for item in ordered if isinstance(item, HashFailure)],
    )
