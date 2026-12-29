"""Cache-first batch hashing over any :class:`PerceptualHasher`.

:func:`hash_media_files` is the single building block shared by the ``scan``
workflow, the Deduplication pipeline step, and the API: it resolves cache
hits in one round-trip, hashes the misses concurrently, writes the new
digests back in bounded transactions, and returns results in input order.

A hash describes the file as it was when it was read. Neither a fresh hash nor a
cached one allows a file to be moved, replaced or deleted as a duplicate later on:
that takes a new comparison of the bytes (see :mod:`winnow.hash.cache`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from string import hexdigits
from typing import TYPE_CHECKING, Final, Generic, Protocol, TypeVar, runtime_checkable

from loguru import logger

from winnow.exceptions import CacheError, HashError
from winnow.hash._colour import COLOUR_FALLBACK
from winnow.hash.cache_entry import CacheEntry
from winnow.hash.cache_key import CacheKey
from winnow.hash.cache_policy import CachePolicy
from winnow.hash.content_region import TILE_INDEX, CandidateHashes, SquareKey
from winnow.hash.hash_failure import HashFailure
from winnow.hash.hashed_media import HashableMedia, HashedMedia
from winnow.hash.image_hasher import ImageHasher, PerceptualHash
from winnow.hash.normalize import ORIENTATION_TRANSFORMS
from winnow.models.evidence import FileSnapshot

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from winnow.hash.cache import HashCache
    from winnow.hash.protocol import PerceptualHasher
    from winnow.models.media import MediaType

_Media = TypeVar("_Media", bound=HashableMedia)

_NO_REGION = "none"
"""Cache value of a picture without a content region, so it is not decoded again."""

_OPERATION = "hash_media_files"
_BITS_PER_HEX_DIGIT: Final[int] = 4
_HASH_CHUNK_SIZE: Final = 256
_MAX_ATTEMPTS: Final[int] = 2
"""How often a file that changes while it is hashed is hashed before giving up."""


@dataclass(frozen=True, slots=True)
class BatchHashResult(Generic[_Media]):
    """Outcome of one :func:`hash_media_files` call.

    Args:
        hashed: Successfully hashed files, in the order they were supplied.
        skipped: Paths whose media type had no hasher registered.
        failures: Files that could not be read or hashed, or that kept changing
            while they were hashed.
    """

    hashed: list[HashedMedia[_Media]]
    skipped: list[Path]
    failures: list[HashFailure]


@dataclass(frozen=True, slots=True)
class CandidateKeyOptions:
    """Which optional candidate keys to extract and cache per image.

    Attributes:
        orientations: Hashes of orientations 2..8.
        content_region: Hash of the picture without its plain border.
        tiles: Fixed tiles and the centred square for the 64-bit pHash profile.
    """

    orientations: bool = False
    content_region: bool = False
    tiles: bool = False


@runtime_checkable
class _OrientationHasher(Protocol):
    """Hasher capability for computing all eight orientations from one decode."""

    def orientation_cache_algorithm(self, orientation: int) -> str: ...
    def hash_file_orientations(self, path: Path) -> dict[int, PerceptualHash]: ...


@runtime_checkable
class _ContentRegionHasher(Protocol):
    """Hasher capability for computing border-trimmed content-region keys."""

    def content_region_cache_algorithm(self) -> str: ...
    def hash_file_candidate_keys(
        self, path: Path, *, include_orientations: bool = False
    ) -> CandidateHashes: ...


@runtime_checkable
class _TileHasher(Protocol):
    """Hasher capability for computing fixed upright sub-region tile keys."""

    def tile_cache_algorithm(self) -> str: ...
    def hash_file_candidate_keys(
        self,
        path: Path,
        *,
        include_orientations: bool = False,
        include_content_region: bool = True,
        include_tiles: bool = False,
    ) -> CandidateHashes: ...


def _orientation_keys(
    key: CacheKey, hasher: PerceptualHasher
) -> tuple[tuple[int, CacheKey], ...]:
    """Return ``(orientation, cache_key)`` pairs for orientations ``2..8``."""
    if not isinstance(hasher, _OrientationHasher):
        return ()
    return tuple(
        (ori, replace(key, algorithm=hasher.orientation_cache_algorithm(ori)))
        for ori in ORIENTATION_TRANSFORMS
    )


@dataclass(frozen=True, slots=True)
class _Job(Generic[_Media]):
    """A file that has a hasher and a cache key, awaiting a digest.

    Args:
        index: Position of the file in the input sequence.
        media: The media file to hash.
        hasher: Hasher selected for ``media.media_type``.
        key: Cache key identifying the file for ``hasher``.
        include_orientations: Whether to resolve and cache orientations 2..8.
        include_content_region: Whether to resolve and cache the content region.
        include_tiles: Whether to resolve and cache fixed sub-region tiles.
        previous: Complete v1 hit for this snapshot, missing only the square key.
    """

    index: int
    media: _Media
    hasher: PerceptualHasher
    key: CacheKey
    include_orientations: bool = False
    include_content_region: bool = False
    include_tiles: bool = False
    previous: HashedMedia[_Media] | None = None


def _tiles_in_order(
    tiles: Sequence[tuple[str, PerceptualHash]], path: Path
) -> tuple[tuple[str, PerceptualHash], ...]:
    """Validate tile names and return tiles in canonical ``TILE_INDEX`` order."""
    seen: dict[str, PerceptualHash] = {}
    for name, digest in tiles:
        if name not in TILE_INDEX or name in seen:
            raise HashError(
                "hasher returned invalid or duplicate tile hash",
                operation=_OPERATION,
                file_path=path,
                details={"tile": name},
            )
        seen[name] = digest
    return tuple((n, seen[n]) for n in sorted(seen, key=TILE_INDEX.__getitem__))


def _in_order(
    hashes: Mapping[int, PerceptualHash], path: Path, *, with_upright: bool = False
) -> tuple[tuple[int, PerceptualHash], ...]:
    """Return orientations 2..8 in the order their cache rows are written in."""
    wanted = (*((1,) if with_upright else ()), *ORIENTATION_TRANSFORMS)
    if not all(orientation in hashes for orientation in wanted):
        raise HashError(
            "hasher returned incomplete orientation hashes",
            operation=_OPERATION,
            file_path=path,
        )
    return tuple((o, hashes[o]) for o in ORIENTATION_TRANSFORMS)


def _changes_since(job: _Job[_Media], key: CacheKey) -> tuple[str, ...]:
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


def _compute_digests(job: _Job[_Media], key_path: Path, display_path: Path) -> tuple[
    PerceptualHash,
    tuple[tuple[int, PerceptualHash], ...],
    PerceptualHash | None,
    tuple[tuple[str, PerceptualHash], ...],
    SquareKey | None,
]:
    """Compute the requested digests for ``job`` in one decode."""
    oris: tuple[tuple[int, PerceptualHash], ...] = ()
    if job.previous is not None and isinstance(job.hasher, ImageHasher):
        old = job.previous
        return (
            old.perceptual_hash,
            old.orientation_hashes,
            old.content_region_hash,
            old.tile_hashes,
            job.hasher.hash_file_square(key_path),
        )
    square = None
    content: PerceptualHash | None = None
    tiles: tuple[tuple[str, PerceptualHash], ...] = ()
    if job.include_tiles and isinstance(job.hasher, _TileHasher):
        got = job.hasher.hash_file_candidate_keys(
            key_path,
            include_orientations=job.include_orientations,
            include_content_region=job.include_content_region,
            include_tiles=True,
        )
        upright = got.upright
        content = got.content_region if job.include_content_region else None
        square = got.square
        tiles = _tiles_in_order(got.tiles, display_path)
        if job.include_orientations:
            oris = _in_order(dict(got.orientations), display_path)
    elif job.include_content_region and isinstance(job.hasher, _ContentRegionHasher):
        got = job.hasher.hash_file_candidate_keys(
            key_path, include_orientations=job.include_orientations
        )
        upright, content = got.upright, got.content_region
        if job.include_orientations:
            oris = _in_order(dict(got.orientations), display_path)
    elif job.include_orientations and isinstance(job.hasher, _OrientationHasher):
        all_hashes = job.hasher.hash_file_orientations(key_path)
        oris = _in_order(all_hashes, display_path, with_upright=True)
        upright = all_hashes[1]
    else:
        upright = job.hasher.hash_file(key_path)
    return upright, oris, content, tiles, square


def _hash_job(job: _Job[_Media]) -> tuple[CacheKey, HashedMedia[_Media] | HashFailure]:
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
                job = replace(job, previous=None)
            # A queued path may now name a pipe. Check again on each retry.
            if not key.path.is_file():
                raise HashError(
                    "not a regular file", operation=_OPERATION, file_path=path
                )
            perceptual_hash, orientation_hashes, content_hash, tile_hashes, square = (
                _compute_digests(job, key.path, path)
            )
            all_digests = (
                perceptual_hash,
                *(h for _, h in orientation_hashes),
                *((content_hash,) if content_hash is not None else ()),
                *(h for _, h in tile_hashes),
                *((square.digest,) if square and square.digest else ()),
            )
            if not all(_fits_hasher(h, job.hasher) for h in all_digests):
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
                    orientation_hashes=orientation_hashes,
                    content_region_hash=content_hash,
                    tile_hashes=tile_hashes,
                    square=square,
                )
            logger.debug("{} changed while it was hashed: {}", path, changes)
    except OSError as exc:
        error = HashError(str(exc), operation=_OPERATION, file_path=path)
        return key, HashFailure(path=path, error=error)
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


def _from_cache(job: _Job[_Media], digest: str) -> HashedMedia[_Media] | None:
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


def _upright_row(perceptual_hash: PerceptualHash) -> str:
    """Keep a colour warning beside the hash, so that a later hit repeats it."""
    warning = perceptual_hash.colour_warning
    digest = perceptual_hash.serialize()
    return f"{digest}|{warning}" if warning else digest


def _from_upright_row(job: _Job[_Media], raw: str) -> HashedMedia[_Media] | None:
    """Read back what :func:`_upright_row` wrote, or miss on an unknown warning."""
    digest, separator, warning = raw.partition("|")
    if separator and warning != COLOUR_FALLBACK:
        return None
    hit = _from_cache(job, digest)
    if hit is None or not separator:
        return hit
    marked = replace(hit.perceptual_hash, colour_warning=warning)
    return replace(hit, perceptual_hash=marked)


def _attach_content(
    job: _Job[_Media], hit: HashedMedia[_Media], cached: Mapping[CacheKey, str]
) -> HashedMedia[_Media] | None:
    """Attach a cached content-region hash, or return ``None`` on a miss."""
    if not isinstance(job.hasher, _ContentRegionHasher):
        return hit
    ck = replace(job.key, algorithm=job.hasher.content_region_cache_algorithm())
    raw = cached.get(ck)
    if raw == _NO_REGION:
        return hit
    if raw is None or (c_hit := _from_cache(job, raw)) is None:
        return None
    return replace(hit, content_region_hash=c_hit.perceptual_hash)


def _unpack_tiles(
    job: _Job[_Media], raw: str
) -> tuple[tuple[str, PerceptualHash], ...] | None:
    """Read a packed row, or return ``None`` when it is cut short or damaged."""
    count, _, packed = raw.partition(":")
    items = packed.split(",")
    if count != str(len(items)):
        return None
    parsed: dict[str, PerceptualHash] = {}
    for item in items:
        name, _, digest = item.partition("=")
        hit = _from_cache(job, digest)
        if hit is None or name not in TILE_INDEX or name in parsed:
            return None
        parsed[name] = hit.perceptual_hash
    return tuple((n, parsed[n]) for n in sorted(parsed, key=TILE_INDEX.__getitem__))


def _attach_tiles(
    job: _Job[_Media], hit: HashedMedia[_Media], cached: Mapping[CacheKey, str]
) -> HashedMedia[_Media] | None:
    """Attach cached tile hashes from one packed row, or return ``None`` on a miss."""
    if not isinstance(job.hasher, _TileHasher):
        return hit
    raw = cached.get(replace(job.key, algorithm=job.hasher.tile_cache_algorithm()))
    if not raw:
        return None
    if isinstance(job.hasher, ImageHasher) and job.hasher.includes_square:
        # A v2 row also carries the displayed dimensions, even for flat pictures.
        size, _, rest = raw.partition("|")
        digest, _, raw = rest.partition("|")
        try:
            w, h = map(int, size.split("x"))
        except ValueError:
            return None
        parsed = _from_cache(job, digest) if digest else None
        square = SquareKey((w, h), parsed.perceptual_hash if parsed else None)
        if (
            min(w, h) <= 0
            or (digest and not parsed)
            or (square.box is None) != (parsed is None)
        ):
            return None
        hit = replace(hit, square=square)
    if raw == _NO_REGION:
        return hit
    tiles = _unpack_tiles(job, raw) if raw else None
    return None if tiles is None else replace(hit, tile_hashes=tiles)


def _from_cache_with_orientations(
    job: _Job[_Media],
    cached: Mapping[CacheKey, str],
) -> HashedMedia[_Media] | None:
    """Rebuild a cached result including orientations, region and tiles if asked."""
    raw = cached.get(job.key)
    hit = _from_upright_row(job, raw) if raw is not None else None
    if hit is None:
        return None
    warning = hit.perceptual_hash.colour_warning
    if job.include_orientations:
        oris: list[tuple[int, PerceptualHash]] = []
        for ori, ori_key in _orientation_keys(job.key, job.hasher):
            ori_raw = cached.get(ori_key)
            ori_hit = _from_cache(job, ori_raw) if ori_raw is not None else None
            if ori_hit is None:
                return None
            turned = replace(ori_hit.perceptual_hash, colour_warning=warning)
            oris.append((ori, turned))
        hit = replace(hit, orientation_hashes=tuple(oris))
    if (
        job.include_content_region
        and (hit := _attach_content(job, hit, cached)) is None
    ):
        return None
    return _attach_tiles(job, hit, cached) if job.include_tiles else hit


def _reuse_v1(
    misses: list[_Job[_Media]], cache: HashCache, cached: Mapping[CacheKey, str]
) -> None:
    """Look up older tiles in one batch only for otherwise cached pictures."""
    wanted = {
        index: replace(job.key, algorithm=f"{job.hasher.cache_algorithm}:tiles-v1")
        for index, job in enumerate(misses)
        if job.include_tiles
        and job.key in cached
        and isinstance(job.hasher, ImageHasher)
        and job.hasher.includes_square
        and replace(job.key, algorithm=job.hasher.tile_cache_algorithm()) not in cached
    }
    if not wanted:
        return
    rows = cache.get_many(list(wanted.values()))
    for index, key in wanted.items():
        job = misses[index]
        if (raw := rows.get(key)) is None:
            continue
        tiles = () if raw == _NO_REGION else _unpack_tiles(job, raw)
        hit = _from_cache_with_orientations(replace(job, include_tiles=False), cached)
        if tiles is not None and hit is not None:
            misses[index] = replace(job, previous=replace(hit, tile_hashes=tiles))


def _extra_entries(
    job: _Job[_Media], key: CacheKey, out: HashedMedia[_Media]
) -> tuple[CacheEntry, ...]:
    """Return optional content-region and packed-tile cache entries for ``job``."""
    entries: list[CacheEntry] = []
    if job.include_content_region and isinstance(job.hasher, _ContentRegionHasher):
        ck = replace(key, algorithm=job.hasher.content_region_cache_algorithm())
        ch = out.content_region_hash
        entries.append(
            CacheEntry(key=ck, digest=_NO_REGION if ch is None else ch.serialize())
        )
    if job.include_tiles and isinstance(job.hasher, _TileHasher):
        tk = replace(key, algorithm=job.hasher.tile_cache_algorithm())
        td = (
            _NO_REGION
            if not out.tile_hashes
            else f"{len(out.tile_hashes)}:"
            + ",".join(f"{n}={h.serialize()}" for n, h in out.tile_hashes)
        )
        if out.square:
            w, h = out.square.size
            digest = out.square.digest.serialize() if out.square.digest else ""
            td = f"{w}x{h}|{digest}|{td}"
        entries.append(CacheEntry(key=tk, digest=td))
    return tuple(entries)


def _prepare_jobs(
    files: Iterable[_Media],
    hashers: Mapping[MediaType, PerceptualHasher],
    *,
    include_orientations: bool = False,
    include_content_region: bool = False,
    include_tiles: bool = False,
) -> tuple[list[_Job[_Media]], list[Path], dict[int, HashFailure]]:
    """Pair each file with a hasher and cache key.

    Args:
        files: Media files to hash.
        hashers: Hasher to use per media type.
        include_orientations: Whether to also compute and cache orientations 2..8
            for hashers that support them.
        include_content_region: Whether to also compute and cache the content region.
        include_tiles: Whether to also compute and cache fixed sub-region tiles.

    Returns:
        The jobs to run, the skipped paths, and per-index failures for files
        whose cache key could not be built.
    """
    jobs: list[_Job[_Media]] = []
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
        with_ori = include_orientations and isinstance(hasher, _OrientationHasher)
        with_cr = include_content_region and isinstance(hasher, _ContentRegionHasher)
        with_t = include_tiles and isinstance(hasher, _TileHasher)
        jobs.append(_Job(index, media, hasher, key, with_ori, with_cr, with_t))
    return jobs, skipped, failures


def _hash_misses(
    misses: list[_Job[_Media]],
    outcomes: dict[int, HashedMedia[_Media] | HashFailure],
    cache: HashCache | None,
    workers: int,
) -> None:
    """Commit completed chunks and join only running jobs on interruption."""
    pool = ThreadPoolExecutor(workers) if workers > 1 and misses else None
    try:
        for start in range(0, len(misses), _HASH_CHUNK_SIZE):
            chunk = misses[start : start + _HASH_CHUNK_SIZE]
            fresh = list(pool.map(_hash_job, chunk) if pool else map(_hash_job, chunk))
            _store_chunk(chunk, fresh, outcomes, cache)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)


def _store_chunk(
    chunk: list[_Job[_Media]],
    fresh: list[tuple[CacheKey, HashedMedia[_Media] | HashFailure]],
    outcomes: dict[int, HashedMedia[_Media] | HashFailure],
    cache: HashCache | None,
) -> None:
    """Record each job's result and write successful digests together."""
    for job, (_, outcome) in zip(chunk, fresh, strict=True):
        outcomes[job.index] = outcome
    if cache is not None:
        cache.set_many(
            entry
            for job, (key, outcome) in zip(chunk, fresh, strict=True)
            if isinstance(outcome, HashedMedia)
            for entry in (
                CacheEntry(key=key, digest=_upright_row(outcome.perceptual_hash)),
                *(
                    CacheEntry(key=ori_key, digest=ori_hash.serialize())
                    for (_, ori_key), (_, ori_hash) in zip(
                        (
                            _orientation_keys(key, job.hasher)
                            if outcome.orientation_hashes
                            else ()
                        ),
                        outcome.orientation_hashes,
                        strict=True,
                    )
                ),
                *_extra_entries(job, key, outcome),
            )
        )


def hash_media_files(
    files: Iterable[_Media],
    *,
    hashers: Mapping[MediaType, PerceptualHasher],
    cache: HashCache | None = None,
    cache_policy: CachePolicy = CachePolicy.USE,
    workers: int = 1,
    include_orientations: bool = False,
    include_content_region: bool = False,
) -> BatchHashResult[_Media]:
    """Hash media files cache-first, in parallel, preserving input order.

    Files whose ``media_type`` has no entry in ``hashers`` are reported as
    skipped. For the rest, cache keys are built from the file's metadata and
    the hasher's :attr:`~PerceptualHasher.cache_algorithm`; hits are resolved
    with one ``get_many`` call, misses are hashed in a thread pool, and the
    new digests are persisted with one ``set_many`` call per chunk. A cached digest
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
        include_orientations: When ``True``, compute and cache the seven other
            whole-picture orientations from the same decode for hashers that
            support them.
        include_content_region: When ``True``, compute and cache the content region.

    Returns:
        Hashed, skipped, and failed files. ``hashed`` follows input order.

    Raises:
        HashError: If ``workers`` is less than one.
        CacheError: If a whole-batch cache read or write fails.
    """
    return hash_candidate_files(
        files,
        hashers=hashers,
        keys=CandidateKeyOptions(
            orientations=include_orientations,
            content_region=include_content_region,
        ),
        cache=cache,
        cache_policy=cache_policy,
        workers=workers,
    )


def hash_candidate_files(
    files: Iterable[_Media],
    *,
    hashers: Mapping[MediaType, PerceptualHasher],
    keys: CandidateKeyOptions,
    cache: HashCache | None = None,
    cache_policy: CachePolicy = CachePolicy.USE,
    workers: int = 1,
) -> BatchHashResult[_Media]:
    """Hash media files cache-first with the selected candidate keys."""
    if workers < 1:
        raise HashError(
            "workers must be at least 1",
            operation=_OPERATION,
            details={"workers": workers},
        )
    if cache_policy is CachePolicy.BYPASS:
        cache = None
    jobs, skipped, failures = _prepare_jobs(
        files,
        hashers,
        include_orientations=keys.orientations,
        include_content_region=keys.content_region,
        include_tiles=keys.tiles,
    )
    outcomes: dict[int, HashedMedia[_Media] | HashFailure] = dict(failures)

    cached: dict[CacheKey, str] = {}
    if cache is not None and cache_policy is CachePolicy.USE:
        cache_keys = [job.key for job in jobs]
        cache_keys.extend(
            ok
            for job in jobs
            if job.include_orientations
            for _, ok in _orientation_keys(job.key, job.hasher)
        )
        cache_keys.extend(
            replace(job.key, algorithm=job.hasher.content_region_cache_algorithm())
            for job in jobs
            if job.include_content_region
            and isinstance(job.hasher, _ContentRegionHasher)
        )
        cache_keys.extend(
            replace(job.key, algorithm=job.hasher.tile_cache_algorithm())
            for job in jobs
            if job.include_tiles and isinstance(job.hasher, _TileHasher)
        )
        cached = cache.get_many(cache_keys)
    misses: list[_Job[_Media]] = []
    for job in jobs:
        hit = _from_cache_with_orientations(job, cached) if cached else None
        if hit is None:
            misses.append(job)
        else:
            outcomes[job.index] = hit

    if cached and cache is not None and misses:
        _reuse_v1(misses, cache, cached)
    _hash_misses(misses, outcomes, cache, workers)
    ordered = [outcomes[index] for index in sorted(outcomes)]
    return BatchHashResult(
        hashed=[item for item in ordered if isinstance(item, HashedMedia)],
        skipped=skipped,
        failures=[item for item in ordered if isinstance(item, HashFailure)],
    )
