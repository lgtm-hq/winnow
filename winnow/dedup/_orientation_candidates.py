"""Orientation-aware candidate edge streaming for :mod:`winnow.dedup.finder`.

Queries an upright-only :class:`~winnow.dedup._band_index.BandIndex` with each
file's optional EXIF ``2..8`` hashes (and optional border-trimmed content-region
hash). Only the unique minimum ``(distance, edge_code, side)`` across a pair's
comparisons emits it, avoiding duplicates in ``O(N)`` memory with no global
``seen`` set.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Final, Literal, Protocol

from winnow.dedup._band_index import BandIndex, candidate_pairs
from winnow.exceptions import DuplicateError, HashError
from winnow.hash.digest import DecodedDigest, decode_digest
from winnow.hash.normalize import INVERSE_ORIENTATION, ORIENTATION_TRANSFORMS
from winnow.models.enums import HashAlgorithm

KeySide = Literal["both", "a", "b"]
_INV: Final[tuple[int, ...]] = tuple(INVERSE_ORIENTATION[o] for o in range(2, 9))
_CAP_BUFFER_MIN: Final[int] = 4096
_CAP_BUFFER_PER_FILE: Final[int] = 4
_CODE_CONTENT: Final[int] = 16
_CODE_CONTENT_BOTH: Final[int] = 18

EDGE_INFO: Final[dict[int, tuple[int, str, KeySide]]] = {
    1: (1, "upright", "both"),
    **{o: (o, "orientation", "both") for o in range(2, 9)},
    _CODE_CONTENT: (1, "content_region", "a"),
    _CODE_CONTENT + 1: (1, "content_region", "b"),
    _CODE_CONTENT_BOTH: (1, "content_region", "both"),
}


class _OrientedInput(Protocol):
    """Minimal ``HashedFile`` view needed to decode orientation hashes."""

    @property
    def path(self) -> Path: ...
    @property
    def orientation_hashes(self) -> tuple[tuple[int, str], ...]: ...
    @property
    def content_region_hash(self) -> str | None: ...


def _bad(msg: str, path: Path, ori: int | None = None) -> DuplicateError:
    """Build a ``DuplicateError`` for an invalid orientation hash input."""
    return DuplicateError(
        msg,
        operation="DuplicateFinder.iter_candidate_batches",
        file_path=path,
        details=None if ori is None else {"orientation": ori},
    )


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


@dataclass(frozen=True, slots=True)
class _PartitionScan:
    """Prepared lookup tables for orientation-aware search in one partition."""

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
        return not self.content or not self._better_content(left, right, key)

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

    def iter_exact(self) -> Iterator[tuple[int, int, int, int]]:
        """Yield all distance-0 pairs via direct dict lookups (no BandIndex)."""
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
        if not self.q_ordered:
            return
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


def iter_orientation_edges(
    *,
    decoded: Sequence[DecodedDigest],
    orientations: dict[int, tuple[int | None, ...]],
    bit_length: int,
    indices: list[int],
    threshold: int,
    closest_first: bool,
    content_regions: dict[int, int] | None = None,
) -> Iterator[tuple[int, int, int, int]]:
    """Stream canonical ``(left, right, distance, edge_code)`` pairs lazily."""
    if len(indices) < 2:
        return
    upright = [digest.value for digest in decoded]
    u_buckets: dict[int, list[int]] = defaultdict(list)
    q_buckets: dict[int, int | list[int]] = {}
    c_buckets: dict[int, list[int]] = defaultdict(list)
    eff_c: dict[int, int] = {}
    for idx in indices:
        u_buckets[upright[idx]].append(idx)
        row = orientations.get(idx)
        if row is not None:
            for ori, val in enumerate(row, start=2):
                if val is None or val == upright[idx]:
                    continue  # As close as the upright hash, which wins a tie.
                _add_q(q_buckets, val, (idx << 5) | ori)
        c_val = None if content_regions is None else content_regions.get(idx)
        if c_val is not None and c_val != upright[idx]:
            eff_c[idx] = c_val
            c_buckets[c_val].append(idx)
            _add_q(q_buckets, c_val, (idx << 5) | _CODE_CONTENT)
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
    "iter_orientation_edges",
]
