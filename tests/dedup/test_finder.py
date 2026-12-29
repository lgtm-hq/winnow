"""Tests for the perceptual-hash duplicate finder."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.media.detect_support import cpu_seconds
from winnow.dedup._band_index import candidate_pairs
from winnow.dedup.finder import (
    DEFAULT_HASH_DISTANCE_THRESHOLD,
    CandidateBatch,
    CandidatePair,
    DuplicateFinder,
    HashedFile,
    find_duplicates,
)
from winnow.exceptions import DuplicateError, HashError
from winnow.hash import PerceptualHash, decode_digest
from winnow.models.config import WinnowConfig
from winnow.models.duplicates import DuplicateGroup
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaType

_ONES = "f" * 16
_NEAR_ONES = "f" * 15 + "e"


def _image(path: str, perceptual_hash: str) -> HashedFile:
    """Build an image ``HashedFile`` for tests.

    Args:
        path: File path string.
        perceptual_hash: Perceptual hash string.

    Returns:
        Image hashed-file input.
    """
    return HashedFile(
        path=Path(path),
        perceptual_hash=perceptual_hash,
        media_type=MediaType.IMAGE,
    )


def test_exact_duplicates_group_with_full_similarity() -> None:
    """Files sharing an identical hash form one group with similarity 1.0."""
    groups = find_duplicates(
        [
            _image("/a.jpg", "ff00"),
            _image("/b.jpg", "ff00"),
            _image("/c.jpg", "0000"),
        ],
        threshold=0,
    )

    assert_that(groups).is_length(1)
    group = groups[0]
    assert_that(group.files).contains_only(Path("/a.jpg"), Path("/b.jpg"))
    assert_that(group.pairs).is_length(1)
    assert_that(group.pairs[0].similarity).is_equal_to(1.0)


def test_near_duplicates_within_threshold_group_together() -> None:
    """Hashes within the threshold group and expose a computed similarity."""
    groups = find_duplicates(
        [
            _image("/a.jpg", "ff00"),
            _image("/b.jpg", "ff01"),
        ],
        threshold=2,
    )

    assert_that(groups).is_length(1)
    group = groups[0]
    assert_that(group.files).contains_only(Path("/a.jpg"), Path("/b.jpg"))
    assert_that(group.pairs[0].similarity).is_close_to(1.0 - 1.0 / 16.0, 1e-9)


def test_transitive_closure_merges_indirect_matches() -> None:
    """Chained near-matches collapse into a single group via union-find."""
    groups = find_duplicates(
        [
            _image("/a.jpg", "f0"),
            _image("/b.jpg", "f1"),
            _image("/c.jpg", "f3"),
        ],
        threshold=1,
    )

    assert_that(groups).is_length(1)
    assert_that(groups[0].files).contains_only(
        Path("/a.jpg"),
        Path("/b.jpg"),
        Path("/c.jpg"),
    )


def test_files_beyond_threshold_are_not_grouped() -> None:
    """Distant hashes never join a group and singletons are dropped."""
    groups = find_duplicates(
        [
            _image("/a.jpg", "ff00"),
            _image("/b.jpg", "00ff"),
        ],
        threshold=4,
    )

    assert_that(groups).is_empty()


def test_threshold_boundary_is_inclusive() -> None:
    """A distance equal to the threshold counts as a duplicate."""
    grouped = find_duplicates(
        [_image("/a.jpg", "f0"), _image("/b.jpg", "f3")],
        threshold=2,
    )
    not_grouped = find_duplicates(
        [_image("/a.jpg", "f0"), _image("/b.jpg", "f7")],
        threshold=2,
    )

    assert_that(grouped).is_length(1)
    assert_that(not_grouped).is_empty()


def test_groups_are_sorted_by_member_count_descending() -> None:
    """Larger groups sort first and receive lower group numbers."""
    groups = find_duplicates(
        [
            _image("/big1.jpg", "00"),
            _image("/big2.jpg", "00"),
            _image("/big3.jpg", "00"),
            _image("/small1.jpg", "ff"),
            _image("/small2.jpg", "ff"),
        ],
        threshold=0,
    )

    assert_that(groups).is_length(2)
    assert_that(groups[0].files).is_length(3)
    assert_that(groups[0].group_number).is_equal_to(1)
    assert_that(groups[1].files).is_length(2)
    assert_that(groups[1].group_number).is_equal_to(2)


def test_different_media_types_do_not_group() -> None:
    """Identical hashes across media types stay in separate partitions."""
    groups = find_duplicates(
        [
            HashedFile(Path("/a.jpg"), "ff00", MediaType.IMAGE),
            HashedFile(Path("/a.mp4"), "ff00", MediaType.VIDEO),
        ],
        threshold=0,
    )

    assert_that(groups).is_empty()


def test_different_bit_lengths_are_not_compared() -> None:
    """Hashes of different widths never match, avoiding meaningless distances."""
    groups = find_duplicates(
        [
            _image("/short.jpg", "00"),
            _image("/long.jpg", "0000"),
        ],
        threshold=64,
    )

    assert_that(groups).is_empty()


def test_group_media_type_matches_partition() -> None:
    """A group carries the media type of its members."""
    groups = find_duplicates(
        [
            HashedFile(Path("/a.mp4"), "ff00", MediaType.VIDEO),
            HashedFile(Path("/b.mp4"), "ff00", MediaType.VIDEO),
        ],
        threshold=0,
    )

    assert_that(groups[0].media_type).is_equal_to(MediaType.VIDEO)


def test_from_config_uses_configured_threshold() -> None:
    """The finder reads its threshold from a provided config."""
    config = WinnowConfig(perceptual_hash_distance_threshold=1)
    finder = DuplicateFinder.from_config(config)

    assert_that(finder.threshold).is_equal_to(1)
    groups = finder.find([_image("/a.jpg", "f0"), _image("/b.jpg", "f3")])
    assert_that(groups).is_empty()


def test_from_config_defaults_without_config() -> None:
    """A missing config falls back to the module default threshold."""
    finder = DuplicateFinder.from_config()

    assert_that(finder.threshold).is_equal_to(DEFAULT_HASH_DISTANCE_THRESHOLD)


def test_library_and_config_default_thresholds_agree() -> None:
    """A bare finder and a default-configured finder group files alike."""
    configured = DuplicateFinder.from_config(WinnowConfig())

    assert_that(configured.threshold).is_equal_to(8)
    assert_that(DuplicateFinder().threshold).is_equal_to(configured.threshold)


def test_duplicate_path_input_is_rejected() -> None:
    """Providing the same path twice raises a duplicate error."""
    with pytest.raises(DuplicateError, match="duplicate path"):
        find_duplicates(
            [_image("/a.jpg", "00"), _image("/a.jpg", "01")],
            threshold=1,
        )


def test_invalid_hash_reports_offending_path() -> None:
    """An unparseable hash raises an error carrying the file path."""
    with pytest.raises(DuplicateError) as error:
        find_duplicates([_image("/bad.jpg", "xyz")])

    assert_that(str(error.value.context.file_path)).is_equal_to("/bad.jpg")
    assert_that(error.value.__cause__).is_instance_of(HashError)


def _grouped_names(groups: list[DuplicateGroup]) -> list[list[str]]:
    """Reduce groups to sorted lists of member file names.

    Args:
        groups: Duplicate groups returned by the finder.

    Returns:
        One sorted name list per group, itself sorted.
    """
    return sorted(sorted(path.name for path in group.files) for group in groups)


def test_serialized_hashes_do_not_group_with_bare_digests() -> None:
    """``serialize()`` strings group together; an equal bare digest stays out."""
    digest = "8000000000000000"
    serialized = PerceptualHash(
        algorithm=HashAlgorithm.PHASH,
        hash_size=8,
        digest=digest,
    ).serialize()

    groups = find_duplicates(
        [
            _image("a", serialized),
            _image("b", serialized),
            _image("c", digest),
        ],
        threshold=0,
    )

    assert_that(_grouped_names(groups)).is_equal_to([["a", "b"]])


@pytest.mark.parametrize("threshold", [0, 2, 64])
@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_bare_digest_does_not_bridge_algorithms(
    order: tuple[int, ...],
    threshold: int,
) -> None:
    """An equal bare digest joins neither named algorithm, in any input order."""
    files = [
        _image("a", f"ahash:8:{_ONES}"),
        _image("b", _ONES),
        _image("c", f"phash:8:{_ONES}"),
    ]

    groups = find_duplicates(
        [files[index] for index in order],
        threshold=threshold,
    )

    assert_that(groups).is_empty()


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
@pytest.mark.parametrize(
    ("right", "threshold"),
    [
        (f"phash:8:{_ONES}", 0),
        (f"phash:8:{_ONES}", 2),
        (f"phash:8:{_NEAR_ONES}", 2),
        (f"dhash:8:{_ONES}", 0),
        (f"whash:8:{_ONES}", 0),
    ],
    ids=["equal", "equal_near", "near", "dhash", "whash"],
)
def test_different_algorithms_do_not_group(
    right: str,
    threshold: int,
    reverse: bool,
) -> None:
    """Digests naming different algorithms are skipped, not grouped or raised."""
    files = [_image("a", f"ahash:8:{_ONES}"), _image("b", right)]
    if reverse:
        files.reverse()

    assert_that(find_duplicates(files, threshold=threshold)).is_empty()


@pytest.mark.parametrize("order", list(permutations(range(4))))
def test_stray_algorithm_leaves_valid_group_intact(order: tuple[int, ...]) -> None:
    """Same-algorithm files still group when another algorithm is mixed in."""
    files = [
        _image("a", f"phash:8:{_ONES}"),
        _image("b", f"phash:8:{_NEAR_ONES}"),
        _image("c", f"ahash:8:{_ONES}"),
        _image("d", _ONES),
    ]

    groups = find_duplicates([files[index] for index in order], threshold=1)

    assert_that(_grouped_names(groups)).is_equal_to([["a", "b"]])
    assert_that(groups[0].pairs).is_length(1)
    assert_that(groups[0].pairs[0].similarity).is_close_to(1.0 - 1.0 / 64.0, 1e-9)


def test_each_algorithm_forms_its_own_group() -> None:
    """Equal digests split into one group per algorithm, bare digests included."""
    groups = find_duplicates(
        [
            _image(f"{prefix}{number}", f"{serialized}{_ONES}")
            for number in (1, 2)
            for prefix, serialized in (("a", "ahash:8:"), ("b", ""), ("p", "phash:8:"))
        ],
        threshold=0,
    )

    assert_that(_grouped_names(groups)).is_equal_to(
        [["a1", "a2"], ["b1", "b2"], ["p1", "p2"]],
    )


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        (None, [["b", "c"]]),
        (HashAlgorithm.AHASH, [["a", "b", "c"]]),
        (HashAlgorithm.PHASH, [["b", "c", "p"]]),
        (HashAlgorithm.DHASH, [["b", "c"]]),
    ],
    ids=["undeclared", "ahash", "phash", "dhash"],
)
@pytest.mark.parametrize("order", list(permutations(range(4))))
def test_assume_algorithm_places_bare_digests(
    order: tuple[int, ...],
    algorithm: HashAlgorithm | None,
    expected: list[list[str]],
) -> None:
    """A declared algorithm lets bare digests join that algorithm only."""
    files = [
        _image("a", f"ahash:8:{_ONES}"),
        _image("b", _ONES),
        _image("c", f"0x{_ONES}"),
        _image("p", f"phash:8:{_ONES}"),
    ]

    groups = DuplicateFinder(threshold=0).find(
        [files[index] for index in order],
        assume_algorithm=algorithm,
    )

    assert_that(_grouped_names(groups)).is_equal_to(expected)


def test_find_duplicates_forwards_assume_algorithm() -> None:
    """The one-off helper accepts the same declaration as the finder."""
    groups = find_duplicates(
        [_image("a", f"phash:8:{_ONES}"), _image("b", _ONES)],
        threshold=0,
        assume_algorithm=HashAlgorithm.PHASH,
    )

    assert_that(_grouped_names(groups)).is_equal_to([["a", "b"]])


def test_assume_algorithm_accepts_the_name_of_a_decoded_digest() -> None:
    """The plain name in ``DecodedDigest.algorithm`` works like the enum member."""
    name = decode_digest(f"phash:8:{_ONES}").algorithm

    groups = find_duplicates(
        [_image("a", f"phash:8:{_ONES}"), _image("b", _ONES)],
        assume_algorithm=name,
    )

    assert_that(_grouped_names(groups)).is_equal_to([["a", "b"]])


@pytest.mark.parametrize(
    "algorithm",
    [HashAlgorithm.MD5, HashAlgorithm.SHA256, "unknown"],
)
def test_assume_algorithm_rejects_other_algorithms(
    algorithm: HashAlgorithm | str,
) -> None:
    """Only a perceptual hash algorithm can describe a perceptual digest."""
    with pytest.raises(DuplicateError, match="not a perceptual hash algorithm"):
        find_duplicates([_image("a", _ONES)], assume_algorithm=algorithm)


@pytest.mark.parametrize("media_type", [MediaType.IMAGE, MediaType.VIDEO])
@pytest.mark.parametrize(
    ("bridge", "other"),
    [
        ((None, None), ("orientation", 2)),
        (("orientation", 2), (None, None)),
        (("frames-1fps", 1), ("frames-5fps", 1)),
    ],
    ids=["legacy_bridge", "legacy_end", "sampling"],
)
@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_different_hash_profiles_do_not_bridge(
    order: tuple[int, ...],
    bridge: tuple[str | None, int | None],
    other: tuple[str | None, int | None],
    media_type: MediaType,
) -> None:
    """Equal digests of one algorithm stay apart across three hash profiles."""
    profiles = [("orientation", 1), bridge, other]
    files = [
        HashedFile(
            path=Path(name),
            perceptual_hash=f"phash:8:{_ONES}",
            media_type=media_type,
            hash_profile_id=profile_id,
            hash_profile_version=profile_version,
        )
        for name, (profile_id, profile_version) in zip("abc", profiles, strict=True)
    ]

    groups = find_duplicates([files[index] for index in order], threshold=2)

    assert_that(groups).is_empty()


def test_assume_algorithm_does_not_declare_a_profile() -> None:
    """A bare legacy digest joins legacy rows only, never a declared profile."""
    declared = HashedFile(
        path=Path("declared"),
        perceptual_hash=f"phash:8:{_ONES}",
        media_type=MediaType.IMAGE,
        hash_profile_id="orientation",
        hash_profile_version=1,
    )

    groups = find_duplicates(
        [declared, _image("legacy", f"phash:8:{_ONES}"), _image("bare", _ONES)],
        threshold=0,
        assume_algorithm=HashAlgorithm.PHASH,
    )

    assert_that(_grouped_names(groups)).is_equal_to([["bare", "legacy"]])


@pytest.mark.parametrize("media_type", [MediaType.IMAGE, MediaType.VIDEO])
def test_same_algorithm_width_and_profile_group(media_type: MediaType) -> None:
    """Files that agree on the whole comparison key keep their near match."""
    groups = find_duplicates(
        [
            HashedFile(
                path=Path(name),
                perceptual_hash=f"phash:8:{digest}",
                media_type=media_type,
                hash_profile_id="orientation",
                hash_profile_version=1,
            )
            for name, digest in (("a", _ONES), ("b", _NEAR_ONES))
        ],
        threshold=1,
    )

    assert_that(_grouped_names(groups)).is_equal_to([["a", "b"]])
    assert_that(groups[0].media_type).is_equal_to(media_type)


def test_same_algorithm_with_different_widths_does_not_group() -> None:
    """One algorithm at two hash sizes is never compared."""
    groups = find_duplicates(
        [_image("a", "phash:8:" + "0" * 16), _image("b", "phash:16:" + "0" * 64)],
        threshold=64,
    )

    assert_that(groups).is_empty()


def test_negative_threshold_is_rejected() -> None:
    """A negative threshold is invalid."""
    with pytest.raises(DuplicateError, match="non-negative"):
        DuplicateFinder(threshold=-1)


def test_empty_input_returns_no_groups() -> None:
    """An empty input yields no duplicate groups."""
    assert_that(find_duplicates([])).is_empty()


def test_scales_to_many_files_without_explosion() -> None:
    """Thousands of distinct hashes group quickly via the band index."""
    rng = random.Random(1337)  # nosec B311 - deterministic test fixture data
    hashes: set[int] = set()
    while len(hashes) < 2_000:
        hashes.add(rng.getrandbits(64))
    files = [
        _image(f"/uniq_{index}.jpg", f"{value:016x}")
        for index, value in enumerate(sorted(hashes))
    ]
    files.extend(_image(f"/dup_{index}.jpg", "f" * 16) for index in range(1_000))

    groups, elapsed = cpu_seconds(lambda: find_duplicates(files, threshold=5))

    assert_that(groups).is_length(1)
    assert_that(groups[0].files).is_length(1_000)
    assert_that(elapsed).is_less_than(5.0)


def test_band_index_finds_every_brute_force_near_match() -> None:
    """The banded candidate index misses no pair a brute-force scan finds."""
    rng = random.Random(99)  # nosec B311 - deterministic test fixture data
    base = rng.getrandbits(64)
    values = {base}
    while len(values) < 60:
        flipped = base
        for bit in rng.sample(range(64), rng.randint(1, 12)):
            flipped ^= 1 << bit
        values.add(flipped)
    threshold = 8
    ordered = sorted(values)
    path_by_value = {
        value: Path(f"/img_{index}.jpg") for index, value in enumerate(ordered)
    }
    expected = {
        frozenset({path_by_value[value_a], path_by_value[value_b]})
        for value_a, value_b in combinations(ordered, 2)
        if (value_a ^ value_b).bit_count() <= threshold
    }

    groups = find_duplicates(
        [_image(str(path_by_value[value]), f"{value:016x}") for value in ordered],
        threshold=threshold,
    )

    found = {
        frozenset({pair.path_a, pair.path_b})
        for group in groups
        for pair in group.pairs
    }
    assert_that(found).contains(*expected)


def test_equal_hash_bucket_preserves_all_verified_pairs() -> None:
    """Three files with one equal digest retain all three pair claims."""
    digest = f"phash:8:{_ONES}"
    files = [_image(f"/{name}.jpg", digest) for name in "abc"]

    kept, _ = _collect(list(DuplicateFinder(threshold=0).iter_candidate_batches(files)))

    assert_that({(pair.path_a, pair.path_b) for pair in kept}).is_equal_to(
        {
            (Path("/a.jpg"), Path("/b.jpg")),
            (Path("/a.jpg"), Path("/c.jpg")),
            (Path("/b.jpg"), Path("/c.jpg")),
        },
    )


def test_chain_does_not_invent_endpoint_edge() -> None:
    """A 0/255/65535 chain at threshold 8 keeps a-b and b-c with no a-c edge."""
    groups = find_duplicates(
        [
            _image("/a.jpg", f"{0:016x}"),
            _image("/b.jpg", f"{255:016x}"),
            _image("/c.jpg", f"{65535:016x}"),
        ],
        threshold=8,
    )

    assert_that(groups).is_length(1)
    assert_that(groups[0].files).contains_only(
        Path("/a.jpg"),
        Path("/b.jpg"),
        Path("/c.jpg"),
    )
    pairs = {(pair.path_a, pair.path_b) for pair in groups[0].pairs}
    assert_that(pairs).is_equal_to(
        {(Path("/a.jpg"), Path("/b.jpg")), (Path("/b.jpg"), Path("/c.jpg"))},
    )


def test_near_buckets_with_multiple_files_emit_all_cross_pairs() -> None:
    """Multiple files in two near buckets retain all six actual pairs."""
    hashes = {"a1": "0000", "a2": "0000", "b1": "0001", "b2": "0001"}
    files = [_image(f"/{name}.jpg", value) for name, value in hashes.items()]

    kept, _ = _collect(list(DuplicateFinder(threshold=1).iter_candidate_batches(files)))

    assert_that({(pair.path_a, pair.path_b) for pair in kept}).is_length(6)
    assert_that([pair.distance for pair in kept]).is_equal_to([0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize(
    ("bit_length", "threshold"),
    [
        pytest.param(16, 0, id="w16-t0"),
        pytest.param(16, 4, id="w16-t4"),
        pytest.param(16, 15, id="w16-near-width"),
        pytest.param(16, 16, id="w16-full"),
        pytest.param(17, 1, id="w17-uneven-t1"),
        pytest.param(17, 5, id="w17-uneven-t5"),
        pytest.param(17, 16, id="w17-uneven-near-width"),
        pytest.param(23, 8, id="w23-uneven-t8"),
        pytest.param(23, 22, id="w23-uneven-near-width"),
        pytest.param(64, 0, id="w64-t0"),
        pytest.param(64, 8, id="w64-t8"),
        pytest.param(64, 63, id="w64-near-width"),
    ],
)
def test_band_index_matches_exhaustive_across_widths_and_thresholds(
    bit_length: int,
    threshold: int,
) -> None:
    """Planned-band candidate_pairs equals brute force with zero duplicates."""
    rng = random.Random(bit_length * 100 + threshold)  # nosec B311 - fixture data
    base = rng.getrandbits(bit_length)
    values = {base}
    while len(values) < 40:
        flipped = base
        flips = rng.randint(1, min(bit_length, max(1, threshold + 3)))
        for bit in rng.sample(range(bit_length), flips):
            flipped ^= 1 << bit
        values.add(flipped)
    ordered = sorted(values)
    expected = {
        frozenset((left, right))
        for left, right in combinations(ordered, 2)
        if (left ^ right).bit_count() <= threshold
    }

    got_list = list(
        candidate_pairs(values=ordered, bit_length=bit_length, threshold=threshold),
    )
    got = {frozenset(pair) for pair in got_list}

    assert_that(got_list).is_length(len(got))
    assert_that(got).is_equal_to(expected)


def _collect(
    batches: list[CandidateBatch],
) -> tuple[list[CandidatePair], list[CandidatePair]]:
    """Flatten candidate batches into candidate and untested lists."""
    kept = [pair for batch in batches for pair in batch.candidates]
    untested = [pair for batch in batches for pair in batch.untested]
    return kept, untested


@pytest.mark.parametrize("threshold", [0, 1, 4, 8])
def test_candidates_are_independent_of_input_order_and_workers(threshold: int) -> None:
    """Permuting inputs or running across worker threads yields identical pairs."""
    digests = [0x0000, 0x0000, 0x0001, 0x000F, 0x00FF]
    files = [
        _image(f"/f{index}.jpg", f"phash:4:{value:04x}")
        for index, value in enumerate(digests)
    ]
    expected = {
        (min(files[i].path, files[j].path), max(files[i].path, files[j].path))
        for i, j in combinations(range(len(files)), 2)
        if (digests[i] ^ digests[j]).bit_count() <= threshold
    }
    finder = DuplicateFinder(threshold=threshold)
    baseline = _collect(list(finder.iter_candidate_batches(files, batch_size=2)))
    assert_that({(p.path_a, p.path_b) for p in baseline[0]}).is_equal_to(expected)
    assert_that(baseline[1]).is_empty()

    orders = [
        [files[idx] for idx in order] for order in permutations(range(len(files)))
    ]
    for ordered in orders:
        assert_that(
            _collect(list(finder.iter_candidate_batches(ordered, batch_size=2))),
        ).is_equal_to(baseline)
    assert_that(finder.find(orders[-1])).is_equal_to(finder.find(files))

    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(
            pool.map(
                lambda seq: _collect(
                    list(finder.iter_candidate_batches(seq, batch_size=2)),
                ),
                orders[:16],
            ),
        )
    assert_that(all(result == baseline for result in parallel)).is_true()


def test_candidate_cap_streams_untested_overflow_in_bounded_batches() -> None:
    """Pairs beyond max_candidates_per_file appear in untested, never dropped."""
    digest = f"phash:8:{_ONES}"
    files = [_image(f"/p{index}.jpg", digest) for index in range(5)]
    finder = DuplicateFinder(threshold=0)

    batches = list(
        finder.iter_candidate_batches(
            files,
            batch_size=2,
            max_candidates_per_file=2,
        ),
    )
    assert_that(
        all(len(b.candidates) + len(b.untested) <= 2 for b in batches),
    ).is_true()
    kept, untested = _collect(batches)
    rev_kept, rev_untested = _collect(
        list(
            finder.iter_candidate_batches(
                list(reversed(files)),
                batch_size=2,
                max_candidates_per_file=2,
            ),
        ),
    )

    assert_that((kept, untested)).is_equal_to((rev_kept, rev_untested))
    assert_that(len(kept) + len(untested)).is_equal_to(10)
    assert_that(untested).is_not_empty()
    counts: dict[Path, int] = {}
    for pair in kept:
        counts[pair.path_a] = counts.get(pair.path_a, 0) + 1
        counts[pair.path_b] = counts.get(pair.path_b, 0) + 1
    assert_that(max(counts.values())).is_less_than_or_equal_to(2)

    with pytest.raises(DuplicateError, match="batch_size"):
        list(finder.iter_candidate_batches(files, batch_size=0))
    with pytest.raises(DuplicateError, match="max_candidates_per_file"):
        list(finder.iter_candidate_batches(files, max_candidates_per_file=0))


@pytest.mark.parametrize("cap", [None, 1])
def test_near_pairs_are_not_collected_before_the_first_batch(
    monkeypatch: pytest.MonkeyPatch,
    cap: int | None,
) -> None:
    """The first batch comes after the first near pair, however many follow."""
    given = 0

    def _counted(**options: Any) -> Iterator[tuple[int, int]]:
        """Count the pairs that the finder has asked for."""
        nonlocal given
        for pair in candidate_pairs(**options):
            given += 1
            yield pair

    monkeypatch.setattr("winnow.dedup.finder.candidate_pairs", _counted)
    files = [_image(f"/p{bit:02d}.jpg", f"phash:8:{1 << bit:016x}") for bit in range(9)]

    batches = DuplicateFinder(threshold=2).iter_candidate_batches(
        files,
        batch_size=1,
        max_candidates_per_file=cap,
    )

    assert_that(next(batches).candidates).is_length(1)
    assert_that(given).is_equal_to(1)


def test_a_cap_keeps_the_closest_pairs() -> None:
    """Near pairs come by distance, so the cap leaves the farthest untested."""
    files = [
        _image("/a.jpg", "phash:8:0000000000000000"),
        _image("/b.jpg", "phash:8:000000000000000f"),
        _image("/c.jpg", "phash:8:8000000000000000"),
    ]

    kept, untested = _collect(
        list(
            DuplicateFinder(threshold=8).iter_candidate_batches(
                files,
                max_candidates_per_file=1,
            ),
        ),
    )

    assert_that([(p.path_a.name, p.path_b.name, p.distance) for p in kept]).is_equal_to(
        [("a.jpg", "c.jpg", 1)],
    )
    assert_that([p.distance for p in untested]).is_equal_to([4, 5])


def test_a_hash_of_a_thousand_bits_is_compared() -> None:
    """The planning does not overflow for the widest hashes."""
    files = [_image(f"/{bit}.jpg", f"phash:32:{bit:0256x}") for bit in (0, 1)]

    groups = DuplicateFinder(threshold=1).find(files)

    assert_that(_grouped_names(groups)).is_equal_to([["0.jpg", "1.jpg"]])


def test_large_bucket_counts_instead_of_building_skipped_pairs() -> None:
    """A thousand equal hashes leave nearly half a million pairs over the cap."""
    files = [_image(str(i), _ONES) for i in range(1000)]
    batches = list(
        DuplicateFinder().iter_candidate_batches(files, max_candidates_per_file=50)
    )
    assert_that(sum(len(b.candidates) for b in batches)).is_equal_to(24690)
    assert_that(sum(b.untested_count for b in batches)).is_equal_to(474810)
    assert_that(any(b.untested for b in batches)).is_false()
    assert_that(batches[-1].untested_by_file).is_length(len(files))


@settings(max_examples=12, derandomize=True)
@given(rng=st.randoms(use_true_random=True))
def test_counted_overflow_is_complete_in_any_order(rng: random.Random) -> None:
    """Compare shuffled, capped streams with all pairs and explicit overflow."""
    files = [_image(str(i), f"{rng.randrange(64):04x}") for i in range(48)]
    finder = DuplicateFinder(threshold=rng.randrange(5))
    cap = rng.randint(1, 5)
    all_pairs, _ = _collect(list(finder.iter_candidate_batches(files)))
    explicit = list(
        finder.iter_candidate_batches(
            files, max_candidates_per_file=cap, include_untested=True
        )
    )
    kept, skipped = _collect(explicit)
    assert_that(set(kept + skipped)).is_equal_to(set(all_pairs))
    rng.shuffle(files)
    batches = list(
        finder.iter_candidate_batches(
            files, max_candidates_per_file=cap, include_untested=False, batch_size=3
        )
    )
    assert_that(_collect(batches)).is_equal_to((kept, []))
    assert_that(len(kept) + sum(b.untested_count for b in batches)).is_equal_to(
        len(all_pairs)
    )
    expected = Counter(p for pair in skipped for p in (pair.path_a, pair.path_b))
    actual: Counter[Path] = Counter()
    for batch in batches:
        actual.update(batch.untested_by_file)
    assert_that(actual).is_equal_to(expected)
