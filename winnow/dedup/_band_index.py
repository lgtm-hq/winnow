"""Generalized pigeonhole band index for Hamming-distance candidate search.

Private helper for :mod:`winnow.dedup.finder`: splits equal-width hashes into
``m`` contiguous bit bands. Writing ``threshold = m * q + r`` (``0 <= r < m``),
any two hashes within ``threshold`` bits differ by at most ``q`` bits in one of
the first ``r + 1`` bands or at most ``q - 1`` bits in one of the rest. Scanning
one band at a time and rejecting pairs matched by an earlier band guarantees
exact recall with no global ``seen`` set.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from itertools import combinations
from typing import Any, Final, NamedTuple

import numpy as np

_MAX_SUB_RADIUS: Final[int] = 2
_HIT_COST_WEIGHT: Final[float] = 2.5
_MAX_DENSE_BITS: Final[int] = 64
_MAX_DENSE_WIDTH: Final[int] = 22
_MAX_PAIR_CHUNK: Final[int] = 262_144


class _BandSpec(NamedTuple):
    """Bit slice and search radius of one band."""

    start: int
    width: int
    mask: int
    radius: int


def _flip_masks(width: int, radius: int) -> tuple[int, ...]:
    """Return non-zero XOR masks of weight ``1 .. radius`` on ``width`` bits."""
    masks: list[int] = []
    if radius >= 1:
        masks.extend(1 << bit for bit in range(width))
    if radius >= _MAX_SUB_RADIUS:
        for first in range(width):
            for second in range(first + 1, width):
                masks.append((1 << first) | (1 << second))
    return tuple(masks)


def _plan_bands(
    *,
    bit_length: int,
    threshold: int,
    item_count: int,
) -> tuple[_BandSpec, ...]:
    """Choose band widths and radii with exact pigeonhole coverage."""
    max_bands = min(bit_length, threshold + 1)
    best_bands: tuple[_BandSpec, ...] = ()
    best_cost = math.inf
    for count in range(1, max_bands + 1):
        quotient, remainder = divmod(threshold, count)
        if quotient > _MAX_SUB_RADIUS:
            continue
        base_width, width_rem = divmod(bit_length, count)
        bands: list[_BandSpec] = []
        cost = 0.0
        start = 0
        for index in range(count):
            width = base_width + (1 if index < width_rem else 0)
            radius = quotient if index <= remainder else quotient - 1
            probes = sum(math.comb(width, flips) for flips in range(radius + 1))
            hits = math.ldexp(float(item_count), -width)
            cost += probes * (1 + _HIT_COST_WEIGHT * hits)
            bands.append(_BandSpec(start, width, (1 << width) - 1, radius))
            start += width
        if cost < best_cost:
            best_cost = cost
            best_bands = tuple(bands)
    return best_bands


def _matched_prior_band(diff: int, prior: Sequence[_BandSpec]) -> bool:
    """Return whether ``diff`` already fell within an earlier band's radius."""
    return any(
        ((diff >> band.start) & band.mask).bit_count() <= band.radius for band in prior
    )


def _scan_neighbors(
    *,
    buckets: dict[int, list[int]],
    flips: tuple[int, ...],
    prior: Sequence[_BandSpec],
    threshold: int,
) -> Iterator[tuple[int, int]]:
    """Yield within-threshold pairs across neighboring band buckets."""
    for sub, members in buckets.items():
        for flip in flips:
            other_sub = sub ^ flip
            if other_sub <= sub:
                continue
            other = buckets.get(other_sub)
            if other is None:
                continue
            for left in members:
                for right in other:
                    diff = left ^ right
                    if diff.bit_count() <= threshold and (
                        not prior or not _matched_prior_band(diff, prior)
                    ):
                        yield (left, right)


def candidate_pairs(
    *,
    values: list[int],
    bit_length: int,
    threshold: int,
) -> Iterator[tuple[int, int]]:
    """Yield every distinct hash pair within ``threshold`` bits, once each.

    Args:
        values: Distinct decoded hash values.
        bit_length: Bit length shared by every value.
        threshold: Maximum Hamming distance (inclusive) for a match.

    Yields:
        Distinct ``(value_a, value_b)`` pairs within ``threshold`` bits.
    """
    if threshold <= 0 or len(values) < 2:
        return
    if threshold >= bit_length:
        yield from combinations(values, 2)
        return
    bands = _plan_bands(
        bit_length=bit_length,
        threshold=threshold,
        item_count=len(values),
    )
    prior: list[_BandSpec] = []
    for band in bands:
        buckets: dict[int, list[int]] = defaultdict(list)
        for value in values:
            buckets[(value >> band.start) & band.mask].append(value)
        for members in buckets.values():
            if len(members) > 1:
                for left, right in combinations(members, 2):
                    diff = left ^ right
                    if diff.bit_count() <= threshold and (
                        not prior or not _matched_prior_band(diff, prior)
                    ):
                        yield (left, right)
        if band.radius > 0:
            yield from _scan_neighbors(
                buckets=buckets,
                flips=_flip_masks(band.width, band.radius),
                prior=prior,
                threshold=threshold,
            )
        prior.append(band)


def _slice_pairs(
    targets: Any, queries: Any, starts: Any, lengths: Any
) -> Iterator[tuple[Any, Any]]:
    """Expand matching query slices without materializing a whole bucket product."""
    nonempty = np.flatnonzero(lengths)
    if not nonempty.size:
        return
    sizes = lengths[nonempty]
    ends = np.cumsum(sizes, dtype=np.int64)
    # Slice i begins at starts[i] in queries and ends[i] - sizes[i] in the
    # flattened product. Map just one chunk of product positions back at a time.
    offsets = starts[nonempty] - (ends - sizes)
    for first in range(0, int(ends[-1]), _MAX_PAIR_CHUNK):
        positions = np.arange(first, min(first + _MAX_PAIR_CHUNK, int(ends[-1])))
        rows = np.searchsorted(ends, positions, side="right")
        yield queries[positions + offsets[rows]], targets[nonempty[rows]]


def _join_dense_band(
    queries: Any,
    targets: Any,
    band: _BandSpec,
    prior: Sequence[_BandSpec],
    threshold: int,
) -> Iterator[tuple[int, int]]:
    """Group queries by band, then probe whole arrays of target keys per flip."""
    query_bands = ((queries >> band.start) & band.mask).astype(np.int32)
    ordered = queries[np.argsort(query_bands, kind="stable")]
    counts = np.bincount(query_bands, minlength=band.mask + 1)
    offsets = np.empty(counts.size + 1, dtype=np.intp)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    del counts
    target_bands = ((targets >> band.start) & band.mask).astype(np.int32)
    for flip in (0, *_flip_masks(band.width, band.radius)):
        lookup = target_bands ^ flip
        starts = offsets[lookup]
        lengths = offsets[lookup + 1] - starts
        for query, target in _slice_pairs(targets, ordered, starts, lengths):
            diff = query ^ target
            keep = np.flatnonzero(np.bitwise_count(diff) <= threshold)
            for earlier in prior:
                if not keep.size:
                    break
                sub = (diff[keep] >> earlier.start) & earlier.mask
                keep = keep[np.bitwise_count(sub) > earlier.radius]
            if keep.size:
                yield from zip(query[keep].tolist(), target[keep].tolist(), strict=True)


def tile_pairs(
    queries: Sequence[int], targets: Sequence[int], bit_length: int, threshold: int
) -> Iterator[tuple[int, int]]:
    """Join distinct tiles to distinct targets once per pair, in bounded chunks."""
    # Match the pair count of an equally sized self-join when planning bands.
    count = math.isqrt(len(queries) * len(targets))
    bands: tuple[_BandSpec, ...] = ()
    if 0 < threshold < bit_length <= _MAX_DENSE_BITS:
        bands = _plan_bands(
            bit_length=bit_length, threshold=threshold, item_count=count
        )
    max_slots = max(65536, 16 * len(queries))
    if not bands or any(
        b.width > _MAX_DENSE_WIDTH or b.mask >= max_slots for b in bands
    ):
        index = BandIndex(
            values=targets,
            bit_length=bit_length,
            threshold=threshold,
            query_count=len(queries),
        )
        yield from index.query_many(queries)
        return
    q = np.asarray(queries, dtype=np.uint64)
    t = np.asarray(targets, dtype=np.uint64)
    for i, band in enumerate(bands):
        yield from _join_dense_band(q, t, band, bands[:i], threshold)


class BandIndex:
    """Exact Hamming-ball index over distinct equal-width digests.

    ``query_count``, the number of questions to come, helps to choose the bands.
    """

    __slots__ = (
        "_bands",
        "_flips",
        "_tables",
        "_value_set",
        "_values",
        "bit_length",
        "threshold",
    )

    def __init__(
        self,
        *,
        values: Sequence[int],
        bit_length: int,
        threshold: int,
        query_count: int = 0,
    ) -> None:
        self.bit_length = bit_length
        self.threshold = threshold
        unique = tuple(sorted(set(values)))
        self._values = unique
        self._value_set: frozenset[int] = (
            frozenset(unique) if unique and threshold == 0 else frozenset()
        )
        if not unique or threshold <= 0 or threshold >= bit_length:
            self._bands: tuple[_BandSpec, ...] = ()
            self._flips: tuple[tuple[int, ...], ...] = ()
            self._tables: tuple[dict[int, list[int]], ...] = ()
            return
        self._bands = _plan_bands(
            bit_length=bit_length,
            threshold=threshold,
            item_count=max(len(unique), query_count),
        )
        self._flips = tuple((0, *_flip_masks(b.width, b.radius)) for b in self._bands)
        tables: list[dict[int, list[int]]] = []
        for band in self._bands:
            buckets: dict[int, list[int]] = defaultdict(list)
            for value in unique:
                buckets[(value >> band.start) & band.mask].append(value)
            tables.append(dict(buckets))
        self._tables = tuple(tables)

    def __len__(self) -> int:
        """Return the number of distinct indexed digests."""
        return len(self._values)

    def query(self, value: int) -> tuple[int, ...]:
        """Return every indexed value within ``threshold`` bits of ``value``."""
        threshold = self.threshold
        if not self._values or threshold < 0:
            return ()
        if threshold == 0:
            return (value,) if value in self._value_set else ()
        if threshold >= self.bit_length:
            return self._values
        found: set[int] = set()
        found_add = found.add
        for band, flips, buckets in zip(
            self._bands, self._flips, self._tables, strict=True
        ):
            sub, buckets_get = (value >> band.start) & band.mask, buckets.get
            for flip in flips:
                bucket = buckets_get(sub ^ flip)
                if bucket is not None:
                    for candidate in bucket:
                        if (candidate ^ value).bit_count() <= threshold:
                            found_add(candidate)
        return tuple(sorted(found)) if len(found) > 1 else tuple(found)

    def _join_band(
        self,
        band: _BandSpec,
        flips: tuple[int, ...],
        u_buckets: dict[int, list[int]],
        queries: Sequence[int],
        prior: Sequence[_BandSpec],
    ) -> Iterator[tuple[int, int]]:
        """Yield within-threshold ``(query, indexed)`` pairs for one band."""
        q_buckets: dict[int, list[int]] = defaultdict(list)
        for query in queries:
            q_buckets[(query >> band.start) & band.mask].append(query)
        q_get, threshold = q_buckets.get, self.threshold
        for sub, u_members in u_buckets.items():
            for flip in flips:
                q_members = q_get(sub ^ flip)
                if q_members is None:
                    continue
                for indexed in u_members:
                    for query in q_members:
                        diff = indexed ^ query
                        if diff.bit_count() <= threshold and (
                            not prior or not _matched_prior_band(diff, prior)
                        ):
                            yield (query, indexed)

    def query_many(self, queries: Sequence[int]) -> Iterator[tuple[int, int]]:
        """Yield every ``(query, indexed)`` pair within ``threshold``, once each."""
        threshold = self.threshold
        if not self._values or not queries or threshold < 0:
            return
        unique_queries = tuple(sorted(set(queries)))
        if (
            threshold == 0
            or threshold >= self.bit_length
            or len(unique_queries) < len(self._values)
        ):
            for query in unique_queries:
                for indexed in self.query(query):
                    yield (query, indexed)
            return
        prior: list[_BandSpec] = []
        for band, flips, u_buckets in zip(
            self._bands, self._flips, self._tables, strict=True
        ):
            yield from self._join_band(band, flips, u_buckets, unique_queries, prior)
            prior.append(band)


__all__ = ["BandIndex", "candidate_pairs", "tile_pairs"]
