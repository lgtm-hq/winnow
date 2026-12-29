"""Tests for orientation-aware candidate pair enumeration."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

from scripts.relationship_cases import PINNED
from scripts.relationship_rows import _TURNS
from tests.relationship_support import GeneratedCases
from winnow.dedup import (
    CandidatePair,
    DuplicateFinder,
    HashedFile,
    hashed_files_from_batch,
)
from winnow.dedup._band_index import BandIndex
from winnow.exceptions import DuplicateError
from winnow.hash import INVERSE_ORIENTATION, ImageHasher, decode_digest
from winnow.hash.batch import hash_media_files
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaFile, MediaType

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _run(
    finder: DuplicateFinder, files: list[HashedFile], **kwargs: Any
) -> tuple[list[CandidatePair], list[CandidatePair]]:
    """Run ``iter_candidate_batches`` and flatten kept and untested pairs."""
    bs = list(finder.iter_candidate_batches(files, **kwargs))
    return [p for b in bs for p in b.candidates], [p for b in bs for p in b.untested]


def _f16(name: str, up: int, oris: dict[int, int] | None = None) -> HashedFile:
    """Build a 16-bit image ``HashedFile`` with optional orientation hashes."""
    t = tuple((o, f"phash:4:{v:04x}") for o, v in sorted((oris or {}).items()))
    return HashedFile(Path(name), f"phash:4:{up:04x}", MediaType.IMAGE, None, None, t)


def _exhaustive(
    files: list[HashedFile], threshold: int
) -> dict[tuple[Path, Path], tuple[int, int]]:
    """Compute exact winning ``(distance, orientation)`` for every close pair."""
    ordered = sorted(files, key=lambda x: x.path)
    up = [decode_digest(x.perceptual_hash).value for x in ordered]
    oris = [
        {o: decode_digest(r).value for o, r in x.orientation_hashes} for x in ordered
    ]
    out: dict[tuple[Path, Path], tuple[int, int]] = {}
    for a, b in combinations(range(len(ordered)), 2):
        best = min(
            [
                ((up[a] ^ up[b]).bit_count(), 1),
                *(((v ^ up[b]).bit_count(), o) for o, v in oris[a].items()),
                *(
                    ((v ^ up[a]).bit_count(), INVERSE_ORIENTATION[o])
                    for o, v in oris[b].items()
                ),
            ]
        )
        if best[0] <= threshold:
            out[(ordered[a].path, ordered[b].path)] = best
    return out


def _make_dataset(kind: str) -> list[HashedFile]:
    """Build 16-bit fixtures covering random, clusters, symmetry and equal hashes."""
    rng = random.Random(sum(ord(c) for c in kind))  # nosec B311 - deterministic
    r = rng.getrandbits
    if kind == "random":
        return [
            _f16(f"/r{i:02d}", r(16), {o: r(16) for o in range(2, 9)} if i % 4 else {})
            for i in range(18)
        ]
    if kind == "cluster":
        b = 0xA55A
        return [
            _f16(f"/c{i:02d}", b ^ r(5), {o: b ^ o * 3 ^ r(5) for o in range(2, 9)})
            for i in range(14)
        ]
    if kind == "symmetric":
        vals = (0x1234, 0x1234, 0x1235, 0x1237, 0xFF00)
        return [
            _f16(f"/s{i}", v, dict.fromkeys(range(2, 9), v)) for i, v in enumerate(vals)
        ]
    return [
        _f16("/e0", 0x0000, {2: 0xFFFF, 6: 0x0F0F, 8: 0x00FF}),
        _f16("/e1", 0x0000, {2: 0xFFFF, 6: 0x0F0F, 8: 0x00FF}),
        _f16("/e2", 0x00FF, {2: 0x00FF, 6: 0x0000, 8: 0x0F0F}),
        _f16("/e3", 0x00FF, {3: 0x00FE, 6: 0x0000}),
        _f16("/e4", 0x0F0F, {}),
    ]


def _oriented_pair(
    cases: GeneratedCases, case_id: str
) -> tuple[Path, list[HashedFile]]:
    """Hash one relationship case with orientations and convert to ``HashedFile``."""
    _, src, drv = cases.files(case_id)
    media = [
        MediaFile(
            path=p,
            media_type=MediaType.IMAGE,
            size_bytes=p.stat().st_size,
            creation_date=_NOW,
            extension=p.suffix.lstrip("."),
        )
        for p in (src, drv)
    ]
    batch = hash_media_files(
        media, hashers={MediaType.IMAGE: ImageHasher()}, include_orientations=True
    )
    out = hashed_files_from_batch(batch)
    assert_that(out).is_equal_to(hashed_files_from_batch(batch.hashed))
    return src, out


@pytest.mark.parametrize(
    ("case_id", "expected_ori"),
    [
        pytest.param(f"{PINNED}/untagged-rotate-90", 8, id="pinned-r90"),
        pytest.param("family-1/orientation-6-png", 1, id="upright-exif6"),
        *(
            pytest.param(
                f"family-1/untagged-{n.lower().replace('_', '-')}", o, id=f"ori-{o}"
            )
            for o, n in _TURNS.items()
        ),
    ],
)
def test_untagged_rotation_is_proposed_as_candidate(
    relationship_cases: GeneratedCases, case_id: str, expected_ori: int
) -> None:
    """All 8 orientations of #406 are proposed at distance 0 in both path orders."""
    src, files = _oriented_pair(relationship_cases, case_id)
    finder = DuplicateFinder(threshold=8)
    kept, untested = _run(finder, files)
    assert_that(untested).is_empty()
    assert_that([(p.distance, p.orientation) for p in kept]).is_equal_to(
        [(0, expected_ori)]
    )
    swapped = [replace(x, path=Path("/z" if x.path == src else "/a")) for x in files]
    rev, _ = _run(finder, swapped)
    assert_that([(p.distance, p.orientation) for p in rev]).is_equal_to(
        [(0, INVERSE_ORIENTATION[expected_ori])]
    )


@pytest.mark.parametrize("kind", ["random", "cluster", "symmetric", "equal"])
@pytest.mark.parametrize("threshold", [0, 1, 4, 8, 16])
@pytest.mark.parametrize("cap", [None, 1, 3])
def test_orientation_candidates_match_exhaustive(
    kind: str, threshold: int, cap: int | None
) -> None:
    """Indexed search equals brute force with zero misses, duplicates or drift."""
    files, finder = _make_dataset(kind), DuplicateFinder(threshold=threshold)
    batches = list(
        finder.iter_candidate_batches(files, batch_size=3, max_candidates_per_file=cap)
    )
    kept = [p for b in batches for p in b.candidates]
    untested = [p for b in batches for p in b.untested]
    all_pairs = kept + untested
    got = {(p.path_a, p.path_b): (p.distance, p.orientation) for p in all_pairs}
    assert_that(all_pairs).is_length(len(got))
    assert_that(got).is_equal_to(_exhaustive(files, threshold))
    if cap is not None:
        counts: dict[Path, int] = {}
        for p in kept:
            counts[p.path_a] = counts.get(p.path_a, 0) + 1
            counts[p.path_b] = counts.get(p.path_b, 0) + 1
        assert_that(max(counts.values(), default=0)).is_less_than_or_equal_to(cap)
        one_by_one = finder.iter_candidate_batches(
            files, batch_size=1, max_candidates_per_file=cap
        )
        dists = [p.distance for b in one_by_one for p in (*b.candidates, *b.untested)]
        assert_that(dists).is_equal_to(sorted(dists))
    rev = _run(finder, list(reversed(files)), batch_size=3, max_candidates_per_file=cap)
    assert_that(rev).is_equal_to((kept, untested))


def test_tie_breaking_direction_and_upright_only_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closest wins; ties pick upright then lowest ori; BandIndex indexes upright."""
    indexed: list[set[int]] = []
    real_init = BandIndex.__init__

    def _spy(self: BandIndex, *args: Any, **kwargs: Any) -> None:
        indexed.append(set(kwargs["values"]))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr("winnow.dedup._orientation_candidates.BandIndex.__init__", _spy)
    cases = [
        ([_f16("/a", 0x0000, {4: 0x001C}), _f16("/b", 0x001F)], (2, 4)),
        ([_f16("/a", 0x0000, {2: 0x0000}), _f16("/b", 0x0003)], (2, 1)),
        ([_f16("/a", 0x0000, {5: 0x00FE, 3: 0x00FE}), _f16("/b", 0x00FF)], (1, 3)),
        ([_f16("/a", 0x00FF), _f16("/b", 0x0000, {6: 0x00FE})], (1, 8)),
        ([_f16("/a", 0x00FF, {8: 0x0007}), _f16("/b", 0x0000, {6: 0x00FE})], (1, 8)),
    ]
    finder = DuplicateFinder(threshold=6)
    for pair_files, want in cases:
        indexed.clear()
        kept, _ = _run(finder, pair_files)
        assert_that([(p.distance, p.orientation) for p in kept]).is_equal_to([want])
        uprights = {decode_digest(f.perceptual_hash).value for f in pair_files}
        assert_that(all(v <= uprights for v in indexed)).is_true()
        differs = any(
            value != file.perceptual_hash
            for file in pair_files
            for _, value in file.orientation_hashes
        )
        assert_that(bool(indexed)).is_equal_to(differs)
    indexed.clear()
    _run(finder, [_f16("/a", 0x0000), _f16("/b", 0x0001)])
    assert_that(indexed).is_empty()


def test_cap_buffer_overflow_fallback_matches_unthrottled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflowing the O(N) cap buffer keeps exact pairs, order and determinism."""
    files, finder = _make_dataset("cluster"), DuplicateFinder(threshold=6)
    want_k, want_u = _run(finder, files, max_candidates_per_file=2)
    monkeypatch.setattr("winnow.dedup._orientation_candidates._CAP_BUFFER_MIN", 2)
    monkeypatch.setattr("winnow.dedup._orientation_candidates._CAP_BUFFER_PER_FILE", 0)
    got_k, got_u = _run(finder, files, max_candidates_per_file=2)
    assert_that(len(got_k) + len(got_u)).is_equal_to(len(want_k) + len(want_u))
    assert_that(set(got_k + got_u)).is_equal_to(set(want_k + want_u))
    assert_that(
        _run(finder, list(reversed(files)), max_candidates_per_file=2)
    ).is_equal_to((got_k, got_u))
    one = finder.iter_candidate_batches(files, batch_size=1, max_candidates_per_file=2)
    dists = [p.distance for b in one for p in (*b.candidates, *b.untested)]
    assert_that(dists).is_equal_to(sorted(dists))


def test_orientation_validation_helper_and_find_unchanged(
    relationship_cases: GeneratedCases,
) -> None:
    """Bad orientation inputs raise; helper preserves fields; find() stays upright."""
    _, from_batch = _oriented_pair(relationship_cases, f"{PINNED}/untagged-rotate-90")
    assert_that(from_batch[0].orientation_hashes).is_length(7)
    assert_that(DuplicateFinder(threshold=8).find(from_batch)).is_empty()

    bare = [
        HashedFile(Path("/a"), "0000", MediaType.IMAGE, None, None, ((8, "ffff"),)),
        HashedFile(Path("/b"), "phash:4:ffff", MediaType.IMAGE),
    ]
    kept, _ = _run(
        DuplicateFinder(threshold=0), bare, assume_algorithm=HashAlgorithm.PHASH
    )
    assert_that([(p.distance, p.orientation) for p in kept]).is_equal_to([(0, 8)])

    h0, finder = "phash:4:0000", DuplicateFinder(threshold=4)
    bad_one: list[tuple[Any, str]] = [
        (1, h0),
        (9, h0),
        (True, h0),
        (2.0, h0),
        (2, "bad"),
        (2, "ahash:4:0000"),
        (2, "phash:8:" + "0" * 16),
    ]
    for bad in [*((x,) for x in bad_one), ((2, h0), (2, "phash:4:0001"))]:
        item = HashedFile(Path("/x.jpg"), h0, MediaType.IMAGE, None, None, bad)
        with pytest.raises(DuplicateError) as exc:
            _run(finder, [item])
        assert_that(exc.value.context.file_path).is_equal_to(Path("/x.jpg"))
