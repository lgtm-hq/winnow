"""Orientation-, content-region- and tile-aware candidate edge streaming.

Orientation and content-region hashes query the upright index. Tiles query the
upright and content-region hashes. Only the unique minimum ``(distance, code,
side)`` per pair emits an edge, using linear memory without a global seen set.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Final, Literal, Protocol

from winnow.dedup._band_index import BandIndex, candidate_pairs, tile_pairs
from winnow.exceptions import DuplicateError, HashError
from winnow.hash.content_region import TILE_INDEX, TILE_NAMES, SquareKey
from winnow.hash.digest import DecodedDigest, decode_digest
from winnow.hash.normalize import INVERSE_ORIENTATION, ORIENTATION_TRANSFORMS
from winnow.models.enums import HashAlgorithm

KeySide = Literal["both", "a", "b"]
_INV: Final[tuple[int, ...]] = tuple(INVERSE_ORIENTATION[o] for o in range(2, 9))
_CAP_BUFFER_MIN: Final[int] = 4096
_CAP_BUFFER_PER_FILE: Final[int] = 4
_CODE_CONTENT: Final[int] = 16
_CODE_CONTENT_BOTH: Final[int] = 18
_CODE_TILE_UP: Final[int] = 20
_CODE_TILE_CR: Final[int] = _CODE_TILE_UP + 2 * len(TILE_NAMES)
_CODE_SQUARE: Final = _CODE_TILE_CR + 2 * len(TILE_NAMES)
_SQUARE_LIMIT: Final = 4
_Tiles = dict[int, dict[int, int]]

EDGE_INFO: Final[dict[int, tuple[int, str, KeySide, str | None]]] = {
    1: (1, "upright", "both", None),
    _CODE_SQUARE: (1, "square", "a", None),
    _CODE_SQUARE + 1: (1, "square", "b", None),
    **{o: (o, "orientation", "both", None) for o in range(2, 9)},
    _CODE_CONTENT: (1, "content_region", "a", None),
    _CODE_CONTENT + 1: (1, "content_region", "b", None),
    _CODE_CONTENT_BOTH: (1, "content_region", "both", None),
    **{
        base + 2 * i + s: (1, "tile", "b" if s else "a", name)
        for base in (_CODE_TILE_UP, _CODE_TILE_CR)
        for i, name in enumerate(TILE_NAMES)
        for s in (0, 1)
    },
}


class _OrientedInput(Protocol):
    """Minimal ``HashedFile`` view needed to decode extra candidate keys."""

    @property
    def path(self) -> Path: ...
    @property
    def orientation_hashes(self) -> tuple[tuple[int, str], ...]: ...
    @property
    def content_region_hash(self) -> str | None: ...
    @property
    def tile_hashes(self) -> tuple[tuple[str, str], ...]: ...
    @property
    def square(self) -> SquareKey | None: ...


def _bad(
    msg: str, path: Path, ori: int | None = None, tile: object | None = None
) -> DuplicateError:
    """Build a ``DuplicateError`` for an invalid candidate key input."""
    details: dict[str, object] | None = (
        {"orientation": ori} if ori is not None else None
    )
    if tile is not None:
        details = {"tile": tile}
    op = "DuplicateFinder.iter_candidate_batches"
    return DuplicateError(msg, operation=op, file_path=path, details=details)


def decode_orientations(
    items: Sequence[_OrientedInput],
    decoded: Sequence[DecodedDigest],
    assume_algorithm: HashAlgorithm | str | None,
) -> dict[int, tuple[int | None, ...]]:
    """Decode and validate optional orientation hashes for all input files.

    A hash equal to the upright one is left out after the check: it is never closer,
    and upright wins a tie. A plain or symmetric picture may have none left.
    """
    out: dict[int, tuple[int | None, ...]] = {}
    assumed = None if assume_algorithm is None else str(assume_algorithm)
    for index, (item, upright) in enumerate(zip(items, decoded, strict=True)):
        if not item.orientation_hashes:
            continue
        slots: list[int | None] = [None] * 7
        given: set[int] = set()
        for ori, raw in item.orientation_hashes:
            if type(ori) is not int or ori not in ORIENTATION_TRANSFORMS:
                raise _bad("orientation must be between 2 and 8", item.path, ori)
            if ori in given:
                raise _bad("duplicate orientation hash for file", item.path, ori)
            try:
                digest = decode_digest(raw)
            except HashError as err:
                raise _bad("failed to parse orientation hash", item.path) from err
            alg = assumed if digest.algorithm is None else digest.algorithm
            if digest.bit_length != upright.bit_length or alg != upright.algorithm:
                raise _bad("orientation hash mismatches upright", item.path, ori)
            given.add(ori)
            if digest.value != upright.value:
                slots[ori - 2] = digest.value
        if any(value is not None for value in slots):
            out[index] = tuple(slots)
    return out


def decode_content_regions(
    items: Sequence[_OrientedInput],
    decoded: Sequence[DecodedDigest],
    assume_algorithm: HashAlgorithm | str | None,
) -> dict[int, int]:
    """Decode and validate optional content-region hashes for all input files."""
    out: dict[int, int] = {}
    assumed = None if assume_algorithm is None else str(assume_algorithm)
    for index, (item, upright) in enumerate(zip(items, decoded, strict=True)):
        if item.content_region_hash is None:
            continue
        try:
            digest = decode_digest(item.content_region_hash)
        except HashError as err:
            raise _bad("failed to parse content-region hash", item.path) from err
        alg = assumed if digest.algorithm is None else digest.algorithm
        if digest.bit_length != upright.bit_length or alg != upright.algorithm:
            raise _bad("content-region hash mismatches upright", item.path)
        out[index] = digest.value
    return out


def decode_squares(
    items: Sequence[_OrientedInput], decoded: Sequence[DecodedDigest]
) -> dict[int, int | None]:
    """Record square targets as None and non-square probes as 64-bit pHashes."""
    out: dict[int, int | None] = {}
    for idx, item in enumerate(items):
        square = item.square
        if square is None:
            continue
        upright, digest = decoded[idx], square.digest
        if upright.bit_length != 64 or upright.algorithm != HashAlgorithm.PHASH:
            raise _bad("square key requires a 64-bit pHash", item.path)
        if min(square.size) <= 0 or (square.box is None) != (digest is None):
            raise _bad("square key mismatches displayed size", item.path)
        if digest is None:
            out[idx] = None
            continue
        try:
            probe = decode_digest(digest.serialize())
        except HashError as err:
            raise _bad("invalid square hash", item.path) from err
        if probe.bit_length != 64 or probe.algorithm != upright.algorithm:
            raise _bad("square hash mismatches upright", item.path)
        out[idx] = probe.value
    return out


def decode_tiles(
    items: Sequence[_OrientedInput],
    decoded: Sequence[DecodedDigest],
    assume_algorithm: HashAlgorithm | str | None,
) -> _Tiles:
    """Validate tile identities and digests before streaming any candidates."""
    tiles: _Tiles = {}
    assumed = None if assume_algorithm is None else str(assume_algorithm)
    for index, (item, upright) in enumerate(zip(items, decoded, strict=True)):
        if not item.tile_hashes:
            continue
        row: dict[int, int] = {}
        for name, raw in item.tile_hashes:
            if not isinstance(name, str) or name not in TILE_INDEX:
                raise _bad("unknown tile name", item.path, tile=name)
            tid = TILE_INDEX[name]
            if tid in row:
                raise _bad("duplicate tile hash for file", item.path, tile=name)
            try:
                digest = decode_digest(raw)
            except HashError as err:
                raise _bad("failed to parse tile hash", item.path, tile=name) from err
            alg = assumed if digest.algorithm is None else digest.algorithm
            if digest.bit_length != upright.bit_length or alg != upright.algorithm:
                raise _bad("tile hash mismatches upright", item.path, tile=name)
            row[tid] = digest.value
        tiles[index] = row
    return tiles


@dataclass(frozen=True, slots=True)
class RegionKeys:
    """Upright region hashes keyed by file index across all partitions."""

    content: dict[int, int]
    tiles: _Tiles
    squares: dict[int, int | None]

    def square_buckets(
        self, indices: list[int], upright: list[int]
    ) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        """Group square targets and probes separately, without indexing tiles."""
        targets: dict[int, list[int]] = defaultdict(list)
        probes: dict[int, list[int]] = defaultdict(list)
        if self.squares:
            for idx in indices:
                if idx in self.squares and self.squares[idx] is None:
                    targets[upright[idx]].append(idx)
            if targets:
                for idx in indices:
                    if (value := self.squares.get(idx)) is not None:
                        probes[value].append(idx)
        return probes, targets


@dataclass(frozen=True, slots=True)
class _PartitionScan:
    """Prepared lookup tables for multi-key candidate search in one partition."""

    upright: list[int]
    orientations: dict[int, tuple[int | None, ...]]
    u_buckets: dict[int, list[int]]
    u_ordered: list[int]
    q_buckets: dict[int, int | list[int]]
    q_ordered: list[int]
    bit_length: int
    content: dict[int, int]
    c_buckets: dict[int, list[int]]
    c_ordered: list[int]
    tiles: _Tiles
    t_buckets: dict[int, int | list[int]]
    t_values: list[int]
    squares: dict[int, int | None]
    square_probes: dict[int, list[int]]
    square_targets: dict[int, list[int]]

    def _square_edges(
        self, threshold: int, exact_distance: int | None = None
    ) -> Iterator[tuple[int, int, int, int]]:
        """Join centred crops only to square upright hashes, inside the usual cap."""
        if not self.square_probes or not self.square_targets:
            return
        if exact_distance is not None and exact_distance > _SQUARE_LIMIT:
            return
        probes, targets = self.square_probes, self.square_targets
        hits = (
            tile_pairs(list(probes), list(targets), 64, min(threshold, _SQUARE_LIMIT))
            if threshold
            else ((v, v) for v in targets if v in probes)
        )
        for query, target in hits:
            dist = (query ^ target).bit_count()
            if (dist == 0) != (threshold == 0) or (
                exact_distance is not None and dist != exact_distance
            ):
                continue
            for src, dst in product(probes[query], self.square_targets[target]):
                left, right = (src, dst) if src < dst else (dst, src)
                code = _CODE_SQUARE + int(src > dst)
                if self.is_best(left, right, dist, code, 0):
                    yield left, right, dist, code

    def _better_square(self, left: int, right: int, dist: int) -> bool:
        """Earlier keys win ties. A square outside its own limit never competes."""
        if left not in self.squares or right not in self.squares:
            return False
        src, dst = (left, right) if self.squares[right] is None else (right, left)
        probe = self.squares[src]
        return (
            probe is not None
            and self.squares[dst] is None
            and (probe ^ self.upright[dst]).bit_count() <= min(dist - 1, _SQUARE_LIMIT)
        )

    def _better_content(self, left: int, right: int, key: tuple[int, int, int]) -> bool:
        """Return whether a content-region comparison beats ``key``."""
        u_l, u_r = self.upright[left], self.upright[right]
        c_l, c_r = self.content.get(left), self.content.get(right)
        return (
            (c_l is not None and ((c_l ^ u_r).bit_count(), _CODE_CONTENT, 0) < key)
            or (c_r is not None and ((c_r ^ u_l).bit_count(), _CODE_CONTENT, 1) < key)
            or (
                c_l is not None
                and c_r is not None
                and ((c_l ^ c_r).bit_count(), _CODE_CONTENT_BOTH, 0) < key
            )
        )

    def _better_tile_side(
        self, src: int, other: int, side: int, key: tuple[int, int, int]
    ) -> bool:
        """Return whether any tile of ``src`` vs ``other`` beats ``key``."""
        row = self.tiles.get(src)
        if not row:
            return False
        upright, content = self.upright[other], self.content.get(other)
        for tid, value in row.items():
            rank = 2 * tid + side
            if ((value ^ upright).bit_count(), _CODE_TILE_UP + rank, 0) < key:
                return True
            if (
                content is not None
                and ((value ^ content).bit_count(), _CODE_TILE_CR + rank, 0) < key
            ):
                return True
        return False

    def is_best(self, left: int, right: int, dist: int, ori: int, side: int) -> bool:
        """Return whether ``(dist, ori, side)`` is the unique winning proposal."""
        if dist == 0 and ori == 1:
            return True
        u_l, u_r = self.upright[left], self.upright[right]
        l_o, r_o = self.orientations.get(left), self.orientations.get(right)
        key = (dist, ori, side)
        if ((u_l ^ u_r).bit_count(), 1, 0) < key:
            return False
        if l_o and any(
            v is not None and ((v ^ u_r).bit_count(), o, 0) < key
            for o, v in enumerate(l_o, start=2)
        ):
            return False
        if r_o and any(
            v is not None and ((v ^ u_l).bit_count(), m, 1) < key
            for m, v in zip(_INV, r_o, strict=True)
        ):
            return False
        if (self.content and self._better_content(left, right, key)) or (
            dist and self.square_probes and self._better_square(left, right, dist)
        ):
            return False
        return (
            not self.t_values
            or (dist == 0 and ori < _CODE_TILE_UP)
            or not (
                self._better_tile_side(left, right, 0, key)
                or self._better_tile_side(right, left, 1, key)
            )
        )

    def iter_query_hits(
        self, entries: int | list[int], targets: list[int], dist: int
    ) -> Iterator[tuple[int, int, int, int]]:
        """Yield winning edges from one ``(query_bucket, upright_bucket)`` match."""
        for packed in (entries,) if isinstance(entries, int) else entries:
            src, code = packed >> 5, packed & 31
            for dst in targets:
                if src == dst:
                    continue
                left, right, side = (src, dst, 0) if src < dst else (dst, src, 1)
                if code == _CODE_CONTENT:
                    if self.is_best(left, right, dist, _CODE_CONTENT, side):
                        yield (left, right, dist, _CODE_CONTENT + side)
                else:
                    mapped = code if side == 0 else INVERSE_ORIENTATION[code]
                    if self.is_best(left, right, dist, mapped, side):
                        yield (left, right, dist, mapped)

    def _tile_hits(
        self, value: int, targets: list[int], dist: int, base: int
    ) -> Iterator[tuple[int, int, int, int]]:
        """Emit only the closest key, breaking tile ties by target, tile, then side."""
        entries, upright = self.t_buckets[value], self.upright
        for packed in (entries,) if isinstance(entries, int) else entries:
            src, tid = divmod(packed, len(TILE_NAMES))
            for dst in targets:
                # Equal upright hashes pair at distance 0, which no tile can beat.
                if upright[src] == upright[dst]:
                    continue
                left, right = (src, dst) if src < dst else (dst, src)
                code = base + 2 * tid + int(src > dst)
                if self.is_best(left, right, dist, code, 0):
                    yield left, right, dist, code

    def _tile_edges(
        self, threshold: int, exact_distance: int | None = None
    ) -> Iterator[tuple[int, int, int, int]]:
        """Compare tiles only to the upright and trimmed picture, never to tiles."""
        for ordered, buckets, base in (
            (self.u_ordered, self.u_buckets, _CODE_TILE_UP),
            (self.c_ordered, self.c_buckets, _CODE_TILE_CR),
        ):
            if not ordered:
                continue
            if threshold == 0:
                for value in ordered:
                    if value in self.t_buckets:
                        yield from self._tile_hits(value, buckets[value], 0, base)
                continue
            for query, target in tile_pairs(
                self.t_values, ordered, self.bit_length, threshold
            ):
                dist = (query ^ target).bit_count()
                if dist and (exact_distance is None or dist == exact_distance):
                    yield from self._tile_hits(query, buckets[target], dist, base)

    def iter_exact(self) -> Iterator[tuple[int, int, int, int]]:
        """Yield all distance-0 pairs via direct dict lookups."""
        for val in self.u_ordered:
            for left, right in combinations(self.u_buckets[val], 2):
                yield (left, right, 0, 1)
        for q_val in self.q_ordered:
            targets = self.u_buckets.get(q_val)
            if targets is not None:
                yield from self.iter_query_hits(self.q_buckets[q_val], targets, 0)
        for c_val in self.c_ordered:
            for left, right in combinations(self.c_buckets[c_val], 2):
                if self.is_best(left, right, 0, _CODE_CONTENT_BOTH, 0):
                    yield (left, right, 0, _CODE_CONTENT_BOTH)
        if self.t_values:
            yield from self._tile_edges(0)
        yield from self._square_edges(0)

    def _iter_content_near(
        self, threshold: int, exact_distance: int | None
    ) -> Iterator[tuple[int, int, int, int]]:
        """Yield winning near content-region vs content-region edges."""
        for a, b in candidate_pairs(
            values=self.c_ordered, bit_length=self.bit_length, threshold=threshold
        ):
            dist = (a ^ b).bit_count()
            if exact_distance is not None and dist != exact_distance:
                continue
            for left, right in product(self.c_buckets[a], self.c_buckets[b]):
                if left > right:
                    left, right = right, left
                if self.is_best(left, right, dist, _CODE_CONTENT_BOTH, 0):
                    yield (left, right, dist, _CODE_CONTENT_BOTH)

    def iter_near(
        self, threshold: int, exact_distance: int | None = None
    ) -> Iterator[tuple[int, int, int, int]]:
        """Yield winning near edges (distance ``1..threshold``) for one scan."""
        for a, b in candidate_pairs(
            values=self.u_ordered, bit_length=self.bit_length, threshold=threshold
        ):
            dist = (a ^ b).bit_count()
            if exact_distance is not None and dist != exact_distance:
                continue
            for left, right in product(self.u_buckets[a], self.u_buckets[b]):
                if left > right:
                    left, right = right, left
                if self.is_best(left, right, dist, 1, 0):
                    yield (left, right, dist, 1)
        if self.c_ordered:
            yield from self._iter_content_near(threshold, exact_distance)
        if self.q_ordered:
            yield from self._iter_queries_near(threshold, exact_distance)
        if self.t_values:
            yield from self._tile_edges(threshold, exact_distance)
        yield from self._square_edges(threshold, exact_distance)

    def _iter_queries_near(
        self, threshold: int, exact_distance: int | None
    ) -> Iterator[tuple[int, int, int, int]]:
        """Keep the original order of orientation and content-region proposals."""
        index = BandIndex(
            values=self.u_ordered,
            bit_length=self.bit_length,
            threshold=threshold,
            query_count=len(self.q_ordered),
        )
        for q_val, u_val in index.query_many(self.q_ordered):
            dist = (q_val ^ u_val).bit_count()
            if dist == 0 or (exact_distance is not None and dist != exact_distance):
                continue
            yield from self.iter_query_hits(
                self.q_buckets[q_val], self.u_buckets[u_val], dist
            )


def _iter_ordered_near(
    scan: _PartitionScan, largest: int, file_count: int
) -> Iterator[tuple[int, int, int, int]]:
    """Stream distances ``1..largest`` in order with an ``O(N)`` buffer ceiling."""
    budget = max(_CAP_BUFFER_MIN, _CAP_BUFFER_PER_FILE * file_count)
    by_dist: list[list[tuple[int, int, int, int]]] = [[] for _ in range(largest + 1)]
    max_buf, buffered = largest, 0
    for edge in scan.iter_near(largest):
        dist = edge[2]
        if dist == 1:
            yield edge
        elif dist <= max_buf:
            by_dist[dist].append(edge)
            buffered += 1
            while buffered > budget and max_buf >= 2:
                buffered -= len(by_dist[max_buf])
                by_dist[max_buf].clear()
                max_buf -= 1
    for dist in range(2, max_buf + 1):
        yield from by_dist[dist]
        by_dist[dist].clear()
    for limit in range(max_buf + 1, largest + 1):
        yield from scan.iter_near(limit, exact_distance=limit)


def _add_q(q_buckets: dict[int, int | list[int]], val: int, packed: int) -> None:
    """Append one packed query entry to ``q_buckets[val]`` compactly."""
    cur = q_buckets.get(val)
    if cur is None:
        q_buckets[val] = packed
    elif isinstance(cur, int):
        q_buckets[val] = [cur, packed]
    else:
        cur.append(packed)


def _tile_buckets(
    indices: list[int], tiles: _Tiles, upright: list[int], content: dict[int, int]
) -> dict[int, int | list[int]]:
    """Pack file and tile positions in canonical order, dropping redundant probes."""
    buckets: dict[int, int | list[int]] = {}
    for idx in indices:
        if idx not in tiles:
            continue
        # Upright and content win ties, followed by tiles in profile order.
        seen = {upright[idx], content.get(idx)}
        for tid, value in sorted(tiles[idx].items()):
            if value not in seen:
                _add_q(buckets, value, idx * len(TILE_NAMES) + tid)
                seen.add(value)
    return buckets


def iter_orientation_edges(
    *,
    decoded: Sequence[DecodedDigest],
    orientations: dict[int, tuple[int | None, ...]],
    indices: list[int],
    threshold: int,
    closest_first: bool,
    regions: RegionKeys,
) -> Iterator[tuple[int, int, int, int]]:
    """Stream canonical ``(left, right, distance, edge_code)`` pairs lazily."""
    if len(indices) < 2:
        return
    bit_length = decoded[indices[0]].bit_length
    upright = [digest.value for digest in decoded]
    u_buckets: dict[int, list[int]] = defaultdict(list)
    q_buckets: dict[int, int | list[int]] = {}
    c_buckets: dict[int, list[int]] = defaultdict(list)
    eff_c: dict[int, int] = {}
    tiles = regions.tiles
    for idx in indices:
        u_buckets[upright[idx]].append(idx)
        row = orientations.get(idx)
        if row is not None:
            for ori, val in enumerate(row, start=2):
                if val is None or val == upright[idx]:
                    continue  # As close as the upright hash, which wins a tie.
                _add_q(q_buckets, val, (idx << 5) | ori)
        c_val = regions.content.get(idx)
        if c_val is not None and c_val != upright[idx]:
            eff_c[idx] = c_val
            c_buckets[c_val].append(idx)
            _add_q(q_buckets, c_val, (idx << 5) | _CODE_CONTENT)
    t_buckets = _tile_buckets(indices, tiles, upright, eff_c) if tiles else {}
    scan = _PartitionScan(
        upright,
        orientations,
        u_buckets,
        sorted(u_buckets),
        q_buckets,
        sorted(q_buckets),
        bit_length,
        eff_c,
        c_buckets,
        sorted(c_buckets),
        tiles,
        t_buckets,
        list(t_buckets),
        regions.squares,
        *regions.square_buckets(indices, upright),
    )
    yield from scan.iter_exact()
    largest = min(threshold, bit_length)
    if largest > 0:
        if not closest_first or largest == 1:
            yield from scan.iter_near(largest)
        else:
            yield from _iter_ordered_near(scan, largest, len(indices))


__all__ = [
    "EDGE_INFO",
    "KeySide",
    "decode_content_regions",
    "decode_orientations",
    "RegionKeys",
    "decode_squares",
    "decode_tiles",
    "iter_orientation_edges",
]
