"""Perceptual-hash duplicate finder.

Groups media files whose perceptual hashes fall within a configurable Hamming
distance threshold. Grouping uses union-find so that transitively similar files
(``a ~ b`` and ``b ~ c``) collapse into a single :class:`DuplicateGroup` even when
``a`` and ``c`` are not directly within threshold, without inventing an ``a ~ c``
edge.

Hashes are only compared when they agree on media type, bit length, algorithm and
hash profile. Files that differ in any of these are kept apart, never rejected, so
one stray row cannot abort a run. A bare digest names no algorithm: it compares
with other bare digests only, unless the caller declares ``assume_algorithm``.
Files without a hash profile likewise compare only with each other.

A match says that two perceptual hashes are close, even at distance zero. It does
not say that the files hold the same bytes or the same picture.

Candidate pairs are streamed in bounded batches with a generalized pigeonhole band
index (no global ``seen`` set), keeping equal-hash and near-hash buckets lazy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path
from typing import Final, Literal, NamedTuple, Self, TypeVar

from winnow.dedup._band_index import candidate_pairs
from winnow.dedup._orientation_candidates import (
    EDGE_INFO,
    RegionKeys,
    decode_content_regions,
    decode_orientations,
    decode_squares,
    decode_tiles,
    iter_orientation_edges,
)
from winnow.dedup._union_find import UnionFind
from winnow.exceptions import DuplicateError, HashError
from winnow.hash.batch import BatchHashResult
from winnow.hash.content_region import SquareKey
from winnow.hash.digest import DecodedDigest, decode_digest
from winnow.hash.hashed_media import HashableMedia, HashedMedia
from winnow.hash.image_hasher import PERCEPTUAL_ALGORITHMS
from winnow.models.config import DEFAULT_HASH_DISTANCE_THRESHOLD, WinnowConfig
from winnow.models.duplicates import DuplicateGroup, DuplicatePair
from winnow.models.enums import HashAlgorithm
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import PairEvidence

_Media = TypeVar("_Media", bound=HashableMedia)
_EXPLICIT_OVERFLOW_FILES: Final = 128
"""At most 8,128 pairs can be named by default, even with a cap of one."""

DEFAULT_CANDIDATE_BATCH_SIZE: Final[int] = 1024
"""Default maximum number of pairs emitted per candidate batch."""


@dataclass(frozen=True, slots=True)
class HashedFile:
    """A media file paired with its perceptual hash.

    Attributes:
        path: Absolute or relative path to the media file.
        perceptual_hash: Perceptual hash of the file, either the bare hex
            digest or a ``PerceptualHash.serialize()`` string.
        media_type: Media type used to partition comparisons.
        hash_profile_id: Name of the preprocessing the hash was made with.
            Files compare only when id and version both match; ``None`` for
            both means a hash made without a declared profile.
        hash_profile_version: Version of that preprocessing.
        orientation_hashes: Optional ``(orientation, hash)`` pairs for EXIF
            orientations ``2..8`` under the same algorithm, width and hash
            profile as ``perceptual_hash``.
        content_region_hash: Optional upright hash of the border-trimmed content
            region under the same algorithm, width and hash profile.
        square: Optional square crop key or square target size.
        tile_hashes: Optional ``(tile_name, hash)`` pairs for upright fixed
            sub-region tiles under the same algorithm, width and hash profile.
    """

    path: Path
    perceptual_hash: str
    media_type: MediaType
    hash_profile_id: str | None = None
    hash_profile_version: int | None = None
    orientation_hashes: tuple[tuple[int, str], ...] = ()
    content_region_hash: str | None = None
    tile_hashes: tuple[tuple[str, str], ...] = ()
    square: SquareKey | None = None

    @classmethod
    def from_hashed_media(cls, item: HashedMedia[HashableMedia]) -> Self:
        """Build a :class:`HashedFile` from one :class:`HashedMedia` result."""
        oris = tuple((o, h.serialize()) for o, h in item.orientation_hashes)
        content = (
            None
            if item.content_region_hash is None
            else item.content_region_hash.serialize()
        )
        tiles = tuple((name, h.serialize()) for name, h in item.tile_hashes)
        return cls(
            path=item.media.path,
            perceptual_hash=item.perceptual_hash.serialize(),
            media_type=item.media.media_type,
            hash_profile_id=item.hash_profile_id,
            hash_profile_version=item.hash_profile_version,
            orientation_hashes=oris,
            content_region_hash=content,
            tile_hashes=tiles,
            square=item.square,
        )


@dataclass(frozen=True, slots=True)
class CandidatePair:
    """One proposed file pair within the hash threshold; carries no tier.

    ``orientation`` is the EXIF orientation ``1..8`` applied to ``path_a`` to
    align it with ``path_b`` (``1`` means upright). ``key`` names the winning
    candidate key (``"upright"``, ``"orientation"``, ``"content_region"``, ``"tile"``
    or ``"square"``). ``key_side`` names whose region or crop was compared
    (``"both"`` for the other keys), and ``key_tile`` names the winning tile
    when ``key == "tile"`` (``None`` otherwise). For a square, ``crop_box`` is
    the half-open pixel box on the displayed picture named by ``key_side``.
    """

    path_a: Path
    path_b: Path
    media_type: MediaType
    distance: int
    bit_length: int
    orientation: int = 1
    key: str = "upright"
    key_side: Literal["both", "a", "b"] = "both"
    key_tile: str | None = None
    crop_box: tuple[int, int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class CandidateBatch:
    """A bounded batch of candidates with explicit or counted cap overflow.

    Each untested pair contributes once to the total and once to each endpoint.
    Compact counts arrive with the last batch of each partition, which can
    contain no candidates. Consume the entire stream to collect them all.
    """

    candidates: tuple[CandidatePair, ...]
    untested: tuple[CandidatePair, ...] = ()
    overflow: tuple[tuple[Path, int], ...] = ()

    @property
    def untested_count(self) -> int:
        """Number of untested pairs, including those named explicitly."""
        return len(self.untested) + sum(n for _, n in self.overflow) // 2

    @property
    def untested_by_file(self) -> Counter[Path]:
        """Number of untested neighbours for each affected file."""
        counts = Counter(dict(self.overflow))
        for pair in self.untested:
            counts.update((pair.path_a, pair.path_b))
        return counts


PairVerifier = Callable[
    [Mapping[Path, FileSnapshot], Iterable[CandidateBatch]], Iterator[PairEvidence]
]
"""Scan adapter with the media profile and worker count already bound."""


class _PartitionKey(NamedTuple):
    """Everything two files must share before their hashes are compared."""

    media_type: MediaType
    bit_length: int
    algorithm: str | None
    hash_profile_id: str | None
    hash_profile_version: int | None


@dataclass(frozen=True, slots=True)
class _Edge:
    """A discovered duplicate relationship between two file indices."""

    index_a: int
    index_b: int
    similarity: float


class DuplicateFinder:
    """Group perceptually similar media files into duplicate groups.

    Args:
        threshold: Maximum Hamming distance (inclusive) for two hashes to be
            considered duplicates.

    Raises:
        DuplicateError: If ``threshold`` is negative.
    """

    __slots__ = ("threshold",)

    def __init__(
        self,
        *,
        threshold: int = DEFAULT_HASH_DISTANCE_THRESHOLD,
    ) -> None:
        if threshold < 0:
            raise DuplicateError(
                "duplicate distance threshold must be non-negative",
                operation="DuplicateFinder",
                details={"threshold": threshold},
            )
        self.threshold = threshold

    @classmethod
    def from_config(
        cls,
        config: WinnowConfig | None = None,
    ) -> Self:
        """Build a finder from a :class:`WinnowConfig`.

        Args:
            config: Configuration providing
                ``perceptual_hash_distance_threshold``. When ``None`` the same
                default the configuration uses,
                ``DEFAULT_HASH_DISTANCE_THRESHOLD``, applies.

        Returns:
            Configured duplicate finder.
        """
        threshold = (
            DEFAULT_HASH_DISTANCE_THRESHOLD
            if config is None
            else config.perceptual_hash_distance_threshold
        )
        return cls(threshold=threshold)

    def iter_candidate_batches(
        self,
        files: Iterable[HashedFile],
        *,
        assume_algorithm: HashAlgorithm | str | None = None,
        batch_size: int = DEFAULT_CANDIDATE_BATCH_SIZE,
        max_candidates_per_file: int | None = None,
        include_untested: bool | None = None,
        untested_by_file: Counter[Path] | None = None,
        members: Mapping[Path, tuple[Path, ...]] | None = None,
    ) -> Iterator[CandidateBatch]:
        """Stream equal-hash and near-hash file pairs in bounded batches.

        Args:
            files: Media files paired with their perceptual hashes.
            assume_algorithm: Algorithm declared for bare digests, if any.
            batch_size: Maximum total pairs per yielded batch.
            max_candidates_per_file: Optional inclusive per-file candidate cap.
            include_untested: Emit overflow pairs in ``batch.untested``. Defaults
                to true for up to 128 inputs. Both modes give ``untested_count``
                and ``untested_by_file`` without counting any pair twice.
            untested_by_file: Accumulate skipped neighbours as batches are
                consumed, even when streaming straight to a verifier. Half
                the sum gives the number of skipped pairs.
            members: Files represented by each path for counted overflow. This
                implies compact counts. The cap still bounds measurements.

        Yields:
            Bounded :class:`CandidateBatch` chunks.

        Raises:
            DuplicateError: On invalid options, duplicate paths, or bad hashes.
        """
        if batch_size < 1:
            raise DuplicateError(
                "candidate batch_size must be at least 1",
                operation="DuplicateFinder.iter_candidate_batches",
                details={"batch_size": batch_size},
            )
        if max_candidates_per_file is not None and max_candidates_per_file < 1:
            raise DuplicateError(
                "max_candidates_per_file must be at least 1",
                operation="DuplicateFinder.iter_candidate_batches",
                details={"max_candidates_per_file": max_candidates_per_file},
            )
        items, decoded, partitions = self._prepare(
            files,
            assume_algorithm=assume_algorithm,
        )
        orientations = decode_orientations(items, decoded, assume_algorithm)
        content_regions = decode_content_regions(items, decoded, assume_algorithm)
        tiles = decode_tiles(items, decoded, assume_algorithm)
        squares = decode_squares(items, decoded)
        regions = RegionKeys(content_regions, tiles, squares)
        closest_first = max_candidates_per_file is not None
        if members:
            include_untested = False
        elif include_untested is None:
            include_untested = len(items) <= _EXPLICIT_OVERFLOW_FILES
        for key in sorted(partitions, key=_partition_sort_key):
            indices = partitions[key]
            has_extra = (orientations or content_regions or tiles or squares) and any(
                i in orientations or i in content_regions or i in tiles or i in squares
                for i in indices
            )
            edges = (
                iter_orientation_edges(
                    decoded=decoded,
                    orientations=orientations,
                    indices=indices,
                    threshold=self.threshold,
                    closest_first=closest_first,
                    regions=regions,
                )
                if has_extra
                else self._iter_partition_edges(
                    decoded=decoded,
                    bit_length=key.bit_length,
                    indices=indices,
                    closest_first=closest_first,
                )
            )
            for batch in self._stream_partition(
                items=items,
                key=key,
                edges=edges,
                batch_size=batch_size,
                cap=max_candidates_per_file,
                include_untested=include_untested,
                members=members or {},
            ):
                if untested_by_file is not None:
                    untested_by_file.update(batch.untested_by_file)
                yield batch

    def find(
        self,
        files: Iterable[HashedFile],
        *,
        assume_algorithm: HashAlgorithm | str | None = None,
    ) -> list[DuplicateGroup]:
        """Group similar files into duplicate groups sorted by size.

        A group's pairs link equal hashes in a chain and each pair of near hash
        values once, between the first files that have them, not every close
        pair in the group; :meth:`iter_candidate_batches` gives those.

        Args:
            files: Media files paired with their perceptual hashes.
            assume_algorithm: Algorithm, or its name as in
                :class:`~winnow.hash.digest.DecodedDigest`, the caller knows
                every bare digest was made with. It applies to bare digests
                only and says nothing about their hash profile. When ``None``,
                bare digests compare only with each other.

        Returns:
            Duplicate groups (each with two or more members) ordered by member
            count descending, then by the lexicographically smallest path.

        Raises:
            DuplicateError: If a hash cannot be parsed, a path appears twice or
                ``assume_algorithm`` is not a perceptual hash algorithm.
        """
        items, decoded, partitions = self._prepare(
            files,
            assume_algorithm=assume_algorithm,
        )

        groups: list[DuplicateGroup] = []
        for key in sorted(partitions, key=_partition_sort_key):
            groups.extend(
                self._group_partition(
                    items=items,
                    decoded=decoded,
                    media_type=key.media_type,
                    bit_length=key.bit_length,
                    indices=partitions[key],
                ),
            )

        groups.sort(key=lambda group: (-len(group.files), _sort_key(group)))
        for number, group in enumerate(groups, start=1):
            group.group_number = number
        return groups

    def _prepare(
        self,
        files: Iterable[HashedFile],
        *,
        assume_algorithm: HashAlgorithm | str | None,
    ) -> tuple[
        list[HashedFile],
        list[DecodedDigest],
        dict[_PartitionKey, list[int]],
    ]:
        """Validate, sort by path, decode and partition input files."""
        _validate_assumed_algorithm(assume_algorithm)
        items = sorted(files, key=lambda item: item.path)
        self._reject_duplicate_paths(items)
        decoded = self._decode(items, assume_algorithm=assume_algorithm)
        return items, decoded, _partition(items=items, decoded=decoded)

    def _decode(
        self,
        items: list[HashedFile],
        *,
        assume_algorithm: HashAlgorithm | str | None,
    ) -> list[DecodedDigest]:
        """Decode every perceptual hash, keeping its algorithm.

        Args:
            items: Parsed input files.
            assume_algorithm: Algorithm to record for bare digests, if declared.

        Returns:
            Decoded digests aligned with ``items``.

        Raises:
            DuplicateError: If any perceptual hash cannot be parsed.
        """
        decoded: list[DecodedDigest] = []
        for item in items:
            try:
                digest = decode_digest(item.perceptual_hash)
            except HashError as error:
                raise DuplicateError(
                    "failed to parse perceptual hash",
                    operation="DuplicateFinder.find",
                    file_path=item.path,
                ) from error
            if digest.algorithm is None and assume_algorithm is not None:
                digest = replace(digest, algorithm=str(assume_algorithm))
            decoded.append(digest)
        return decoded

    def _iter_partition_edges(
        self,
        *,
        decoded: list[DecodedDigest],
        bit_length: int,
        indices: list[int],
        closest_first: bool = False,
    ) -> Iterator[tuple[int, int, int, int]]:
        """Yield canonical ``(left, right, distance, 1)`` pairs lazily, all upright.

        Args:
            decoded: Decoded hashes by file index.
            bit_length: Bit length shared by the partition.
            indices: File indices of the partition.
            closest_first: Search once per distance, so that a cap keeps the closest
                pairs. Sorting them instead would hold every pair in memory.

        Yields:
            Each pair once, equal hashes first, in an order that depends only on the
            files.
        """
        buckets = _build_buckets(decoded=decoded, indices=indices)
        ordered = sorted(buckets)
        for value in ordered:
            for left, right in combinations(buckets[value], 2):
                yield (left, right, 0, 1)
        largest = min(self.threshold, bit_length)
        for limit in range(1, largest + 1) if closest_first else (largest,):
            for val_a, val_b in candidate_pairs(
                values=ordered,
                bit_length=bit_length,
                threshold=limit,
            ):
                distance = (val_a ^ val_b).bit_count()
                if closest_first and distance < limit:
                    continue  # Given in an earlier round.
                for left, right in product(buckets[val_a], buckets[val_b]):
                    yield (min(left, right), max(left, right), distance, 1)

    def _stream_partition(
        self,
        *,
        items: list[HashedFile],
        key: _PartitionKey,
        edges: Iterator[tuple[int, int, int, int]],
        batch_size: int,
        cap: int | None,
        include_untested: bool,
        members: Mapping[Path, tuple[Path, ...]],
    ) -> Iterator[CandidateBatch]:
        """Yield bounded batches for one partition while tracking per-file caps."""
        counts = [0] * len(items) if cap is not None else []
        overflow: dict[int, int] = defaultdict(int)
        sizes = {path: len(group) for path, group in members.items()}
        kept: list[CandidatePair] = []
        untested: list[CandidatePair] = []
        media_type = key.media_type
        bit_length = key.bit_length
        for left, right, distance, code in edges:
            capped = cap is not None and (counts[left] >= cap or counts[right] >= cap)
            if capped and not include_untested:
                overflow[left] += sizes.get(items[right].path, 1)
                overflow[right] += sizes.get(items[left].path, 1)
                continue
            orientation, key_name, key_side, key_tile = EDGE_INFO[code]
            square = (
                items[left if key_side == "a" else right].square
                if key_name == "square"
                else None
            )
            pair = CandidatePair(
                crop_box=square.box if square else None,
                path_a=items[left].path,
                path_b=items[right].path,
                media_type=media_type,
                distance=distance,
                bit_length=bit_length,
                orientation=orientation,
                key=key_name,
                key_side=key_side,
                key_tile=key_tile,
            )
            if capped:
                untested.append(pair)
            else:
                if cap is not None:
                    counts[left] += 1
                    counts[right] += 1
                kept.append(pair)
            if len(kept) + len(untested) >= batch_size:
                yield CandidateBatch(candidates=tuple(kept), untested=tuple(untested))
                kept.clear()
                untested.clear()
        if kept or untested or overflow:
            yield CandidateBatch(
                candidates=tuple(kept),
                untested=tuple(untested),
                overflow=tuple(
                    (path, n)
                    for i, n in overflow.items()
                    for path in members.get(items[i].path, (items[i].path,))
                ),
            )

    def _group_partition(
        self,
        *,
        items: list[HashedFile],
        decoded: list[DecodedDigest],
        media_type: MediaType,
        bit_length: int,
        indices: list[int],
    ) -> list[DuplicateGroup]:
        """Group the files of a single partition.

        Args:
            items: All parsed input files.
            decoded: Decoded digests aligned with ``items``.
            media_type: Media type shared by every index in the partition.
            bit_length: Hash bit length shared by every index in the partition.
            indices: Global indices belonging to the partition.

        Returns:
            Duplicate groups discovered within the partition (unnumbered).
        """
        union_find = UnionFind(len(items))
        edges: list[_Edge] = []
        buckets = _build_buckets(decoded=decoded, indices=indices)
        _link_exact_duplicates(buckets=buckets, union_find=union_find, edges=edges)
        self._link_similar_hashes(
            buckets=buckets,
            bit_length=bit_length,
            union_find=union_find,
            edges=edges,
        )
        return _assemble_groups(
            items=items,
            media_type=media_type,
            indices=indices,
            union_find=union_find,
            edges=edges,
        )

    def _link_similar_hashes(
        self,
        *,
        buckets: dict[int, list[int]],
        bit_length: int,
        union_find: UnionFind,
        edges: list[_Edge],
    ) -> None:
        """Union bucket representatives within the distance threshold.

        Args:
            buckets: Mapping of hash value to member indices.
            bit_length: Hash bit length shared by every bucket.
            union_find: Disjoint-set structure to update in place.
            edges: Edge list to append near-match relationships to.
        """
        representatives = {value: members[0] for value, members in buckets.items()}
        candidates = candidate_pairs(
            values=list(representatives),
            bit_length=bit_length,
            threshold=self.threshold,
        )
        for value_a, value_b in candidates:
            distance = (value_a ^ value_b).bit_count()
            index_a = representatives[value_a]
            index_b = representatives[value_b]
            union_find.union(index_a, index_b)
            edges.append(
                _Edge(
                    index_a=index_a,
                    index_b=index_b,
                    similarity=_similarity(distance=distance, bit_length=bit_length),
                ),
            )

    @staticmethod
    def _reject_duplicate_paths(items: list[HashedFile]) -> None:
        """Ensure no file path appears more than once.

        Args:
            items: Parsed input files.

        Raises:
            DuplicateError: If a path is provided more than once.
        """
        seen: set[Path] = set()
        for item in items:
            if item.path in seen:
                raise DuplicateError(
                    "duplicate path provided to duplicate finder",
                    operation="DuplicateFinder.find",
                    file_path=item.path,
                )
            seen.add(item.path)


def hashed_files_from_batch(
    result: BatchHashResult[_Media] | Iterable[HashedMedia[_Media]],
) -> list[HashedFile]:
    """Convert :func:`~winnow.hash.batch.hash_media_files` output to ``HashedFile``s."""
    items = result.hashed if isinstance(result, BatchHashResult) else result
    return [HashedFile.from_hashed_media(item) for item in items]


def find_duplicates(
    files: Iterable[HashedFile],
    *,
    threshold: int = DEFAULT_HASH_DISTANCE_THRESHOLD,
    assume_algorithm: HashAlgorithm | str | None = None,
) -> list[DuplicateGroup]:
    """Group similar files using a one-off :class:`DuplicateFinder`.

    Args:
        files: Media files paired with their perceptual hashes.
        threshold: Maximum Hamming distance (inclusive) for a match.
        assume_algorithm: Algorithm the caller knows every bare digest was made
            with; see :meth:`DuplicateFinder.find`.

    Returns:
        Duplicate groups ordered by member count descending.
    """
    finder = DuplicateFinder(threshold=threshold)
    return finder.find(files, assume_algorithm=assume_algorithm)


def _validate_assumed_algorithm(algorithm: HashAlgorithm | str | None) -> None:
    """Reject a declaration that cannot describe a perceptual digest.

    Args:
        algorithm: Algorithm declared for bare digests, if any.

    Raises:
        DuplicateError: If ``algorithm`` is not a perceptual hash algorithm.
    """
    if algorithm is not None and algorithm not in PERCEPTUAL_ALGORITHMS:
        raise DuplicateError(
            "assume_algorithm is not a perceptual hash algorithm",
            operation="DuplicateFinder.find",
            details={
                "assume_algorithm": str(algorithm),
                "supported": sorted(member.value for member in PERCEPTUAL_ALGORITHMS),
            },
        )


def _partition(
    *,
    items: list[HashedFile],
    decoded: list[DecodedDigest],
) -> dict[_PartitionKey, list[int]]:
    """Partition indices so that only comparable hashes share a partition.

    Args:
        items: Parsed input files.
        decoded: Decoded digests aligned with ``items``.

    Returns:
        Mapping of partition key to item indices.
    """
    partitions: dict[_PartitionKey, list[int]] = defaultdict(list)
    for index, (item, digest) in enumerate(zip(items, decoded, strict=True)):
        key = _PartitionKey(
            media_type=item.media_type,
            bit_length=digest.bit_length,
            algorithm=digest.algorithm,
            hash_profile_id=item.hash_profile_id,
            hash_profile_version=item.hash_profile_version,
        )
        partitions[key].append(index)
    return partitions


def _partition_sort_key(key: _PartitionKey) -> tuple[str, int, str, str, int]:
    """Return a total deterministic sort key for ``_PartitionKey``."""
    return (
        key.media_type.value,
        key.bit_length,
        "" if key.algorithm is None else key.algorithm,
        "" if key.hash_profile_id is None else key.hash_profile_id,
        -1 if key.hash_profile_version is None else key.hash_profile_version,
    )


def _build_buckets(
    *,
    decoded: list[DecodedDigest],
    indices: list[int],
) -> dict[int, list[int]]:
    """Bucket partition indices by decoded hash value.

    Args:
        decoded: Decoded digests aligned with the inputs.
        indices: Global indices belonging to the partition.

    Returns:
        Mapping of decoded hash integer to the indices sharing that value.
    """
    buckets: dict[int, list[int]] = defaultdict(list)
    for index in indices:
        buckets[decoded[index].value].append(index)
    return buckets


def _link_exact_duplicates(
    *,
    buckets: dict[int, list[int]],
    union_find: UnionFind,
    edges: list[_Edge],
) -> None:
    """Union files with identical hashes and record exact-match edges.

    Args:
        buckets: Mapping of hash value to member indices.
        union_find: Disjoint-set structure to update in place.
        edges: Edge list to append exact-match relationships to.
    """
    for members in buckets.values():
        for previous, current in zip(members, members[1:], strict=False):
            union_find.union(previous, current)
            edges.append(_Edge(index_a=previous, index_b=current, similarity=1.0))


def _assemble_groups(
    *,
    items: list[HashedFile],
    media_type: MediaType,
    indices: list[int],
    union_find: UnionFind,
    edges: list[_Edge],
) -> list[DuplicateGroup]:
    """Build duplicate groups from union-find components and edges.

    Args:
        items: All parsed input files.
        media_type: Media type shared by every index in the partition.
        indices: Global indices belonging to the partition.
        union_find: Populated disjoint-set structure.
        edges: Discovered duplicate relationships.

    Returns:
        Duplicate groups with two or more members (unnumbered).
    """
    members_by_root: dict[int, list[int]] = defaultdict(list)
    for index in indices:
        members_by_root[union_find.find(index)].append(index)

    edges_by_root: dict[int, list[_Edge]] = defaultdict(list)
    for edge in edges:
        edges_by_root[union_find.find(edge.index_a)].append(edge)

    groups: list[DuplicateGroup] = []
    for root, members in members_by_root.items():
        if len(members) < 2:
            continue
        group = DuplicateGroup(group_number=1, media_type=media_type)
        for path in sorted(items[index].path for index in members):
            group.add_file(path)
        for edge in edges_by_root[root]:
            group.add_pair(
                DuplicatePair(
                    path_a=items[edge.index_a].path,
                    path_b=items[edge.index_b].path,
                    similarity=edge.similarity,
                ),
            )
        groups.append(group)
    return groups


def _similarity(*, distance: int, bit_length: int) -> float:
    """Convert a Hamming distance into a ``[0, 1]`` similarity score.

    Args:
        distance: Hamming distance between two hashes.
        bit_length: Bit length of the compared hashes.

    Returns:
        Similarity where ``1.0`` means identical and ``0.0`` fully different.
    """
    if bit_length <= 0:
        return 0.0
    return max(0.0, 1.0 - distance / bit_length)


def _sort_key(group: DuplicateGroup) -> str:
    """Return a deterministic secondary sort key for a group.

    Args:
        group: Duplicate group to derive a key from.

    Returns:
        The lexicographically smallest member path as a string.
    """
    return str(min(group.files)) if group.files else ""


__all__ = [
    "DEFAULT_CANDIDATE_BATCH_SIZE",
    "DEFAULT_HASH_DISTANCE_THRESHOLD",
    "CandidateBatch",
    "CandidatePair",
    "DuplicateFinder",
    "HashedFile",
    "PairVerifier",
    "find_duplicates",
    "hashed_files_from_batch",
]
