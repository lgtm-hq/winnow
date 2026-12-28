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
from typing import Final, NamedTuple

_MAX_SUB_RADIUS: Final[int] = 2
_HIT_COST_WEIGHT: Final[float] = 2.5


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


__all__ = ["candidate_pairs"]
