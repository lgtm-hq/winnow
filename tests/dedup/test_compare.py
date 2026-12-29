"""The image comparator as injected into a scan."""

from __future__ import annotations

from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from assertpy import assert_that
from PIL import Image

from scripts.relationship_cases import _family_picture
from tests.hash.test_colour import _export, _p3
from winnow._image_open import open_image_file
from winnow.dedup import DuplicateFinder, HashedFile, compare, verify_image_pair
from winnow.dedup.finder import CandidateBatch, CandidatePair, PairVerifier
from winnow.hash import hash_open_image
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import (
    ComparisonStatus,
    PairEvidence,
    RelationReason,
    RelationTier,
)


def _scan(
    paths: list[Path], workers: int = 1, cap: int | None = None
) -> list[PairEvidence]:
    """Force even unrelated images into the same candidate bucket."""
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    comparators: dict[MediaType, PairVerifier] = {
        MediaType.IMAGE: partial(compare.compare_images, workers=workers)
    }
    hashed = [HashedFile(p, "0" * 16, MediaType.IMAGE) for p in paths]
    batches = DuplicateFinder().iter_candidate_batches(
        hashed, max_candidates_per_file=cap
    )
    return list(comparators[MediaType.IMAGE](files, batches))


def test_equal_hash_bucket_preserves_every_occurrence(tmp_path: Path) -> None:
    """Three copies, a metadata edit and a turned image have ten real edges."""
    paths = [tmp_path / f"{i}.jpg" for i in range(5)]
    source = _family_picture(1)
    for path in paths[:3]:
        source.save(path)
    source.save(paths[3], comment="changed")
    source.transpose(Image.Transpose.ROTATE_90).save(paths[4])
    with (
        patch.object(compare, "open_image_file", wraps=open_image_file) as read,
        patch.object(compare, "verify_image_pair", wraps=verify_image_pair) as check,
    ):
        pairs = _scan(paths, workers=4)
    assert_that(read.call_count).is_equal_to(3)
    assert_that(check.call_count).is_equal_to(2)
    assert_that(pairs).is_equal_to(_scan(paths[::-1]))
    assert_that({(p.a, p.b) for p in pairs}).is_length(10)
    assert_that(Counter(p.tier for p in pairs)).is_equal_to(
        {
            RelationTier.IDENTICAL_BYTES: 3,
            RelationTier.IDENTICAL_CONTENT: 3,
            RelationTier.SAME_PICTURE: 4,
        }
    )
    for pair in pairs:
        assert_that(
            PairEvidence.model_validate_json(pair.model_dump_json())
        ).is_equal_to(pair)


def test_wide_colours_are_converted_only_for_an_export(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The verifier still sees each file's own profile and reports a bad one."""
    paths = [tmp_path / name for name in ("a.png", "b.png", "c.png", "d.png")]
    wide = _family_picture(1)
    wide.save(paths[0], icc_profile=_p3())
    wide.save(paths[1], icc_profile=_p3(), compress_level=1)
    _export(wide).save(paths[2])
    _export(wide).save(paths[3], icc_profile=b"bad")
    found = {}
    for pair in _scan(paths):
        sides = (pair.snapshots_a, pair.snapshots_b)
        # Which file comes first depends on its fingerprint.
        names = [Path(s.before.path).stem for s in sides if s and s.before]
        found["".join(sorted(names))] = pair, "ab"[names.index(max(names))]
    assert_that(found["ab"][0].tier).is_equal_to(RelationTier.IDENTICAL_CONTENT)
    for key in ("ac", "bc", "ad"):
        assert_that(found[key][0].tier).is_equal_to(RelationTier.SAME_PICTURE)
        assert_that(found[key][0].unchanged).is_true()
    assert_that(found["ac"][0].warnings).is_empty()
    damaged, side = found["ad"]
    assert_that(damaged.warnings).is_equal_to(
        (f"{side}_colour_profile_treated_as_srgb",)
    )
    # The records say it. A line for each pair would flood the terminal.
    assert_that(capfd.readouterr().err).does_not_contain("colour profile")


def test_cap_skips_reads_and_copies_skip_decodes(tmp_path: Path) -> None:
    """Even a skipped byte copy has its own explicit record."""
    paths = [tmp_path / f"{i}.jpg" for i in range(3)]
    for p in paths:
        _family_picture(1).save(p)
    with (
        patch.object(compare, "ThreadPoolExecutor", side_effect=AssertionError),
        patch.object(compare, "open_image_file", side_effect=AssertionError),
    ):
        pairs = _scan(paths, cap=1)
    assert_that([pair.reason for pair in pairs]).is_equal_to(
        [None, RelationReason.CANDIDATE_CAP, RelationReason.CANDIDATE_CAP]
    )
    assert_that(pairs[0].tier).is_equal_to(RelationTier.IDENTICAL_BYTES)
    assert_that(pairs[1].status).is_equal_to(ComparisonStatus.UNTESTED)


def test_failed_files_do_not_stop_the_batch(tmp_path: Path) -> None:
    """A broken file, an animation and an oversized still are inconclusive."""
    a, b, bad, large, gif = paths = [tmp_path / str(i) for i in range(5)]
    _family_picture(1).save(a, "PNG")
    b.write_bytes(a.read_bytes())
    bad.write_bytes(b"not an image")
    Image.new("RGB", (800, 800)).save(large, "PNG")
    first = Image.new("RGB", (40, 40))
    first.save(
        gif, "GIF", save_all=True, append_images=[Image.new("RGB", (40, 40), "red")]
    )
    with patch.object(Image, "MAX_IMAGE_PIXELS", 310000):
        pairs = _scan(paths[::-1], workers=2)
    assert_that(Counter(p.status for p in pairs)).is_equal_to(
        {ComparisonStatus.MATCH: 1, ComparisonStatus.INCONCLUSIVE: 9}
    )
    assert_that({p.reason for p in pairs}).is_equal_to(
        {None, RelationReason.INCOMPLETE, RelationReason.UNSUPPORTED}
    )


def test_change_during_verification_voids_the_result(tmp_path: Path) -> None:
    """A change after decoding still invalidates the pair before publication."""
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    for path, q in [(a, 90), (b, 80)]:
        _family_picture(1).save(path, quality=q)

    def change(*args: Any, **kwargs: Any) -> PairEvidence:
        result = verify_image_pair(*args, **kwargs)
        a.write_bytes(b.read_bytes())
        return result

    with patch.object(compare, "verify_image_pair", change):
        (pair,) = _scan([a, b])
    assert_that(pair.reason).is_equal_to(RelationReason.FILE_CHANGED)
    assert_that(pair.tier).is_none()


def test_rediscovered_file_and_occurrence_cap(tmp_path: Path) -> None:
    """A stale entry cannot borrow a result and a marker affects only its file."""
    a, b, c, d = paths = [tmp_path / f"{i}.jpg" for i in range(4)]
    for p in paths:
        _family_picture(1).save(p, quality=80 if p == d else 90)
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    a.unlink()
    a.write_bytes(b.read_bytes())
    hints = tuple(CandidatePair(p, d, MediaType.IMAGE, 0, 64) for p in [a, b, c])
    pairs = list(
        compare.compare_images(files, [CandidateBatch(hints)], screen_captures={b})
    )
    assert_that([p.reason for p in pairs]).is_equal_to(
        [RelationReason.FILE_CHANGED, RelationReason.SCREEN_CAPTURE, None]
    )
    assert_that(pairs[-1].tier).is_equal_to(RelationTier.SAME_PICTURE)


def test_interrupt_closes_pool(tmp_path: Path) -> None:
    """An interrupt reaches the caller after workers join."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for i, p in enumerate((a, b), 1):
        _family_picture(i).save(p)
    with (
        patch.object(compare, "open_image_file", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _scan([a, b], workers=2)


def test_eviction_keeps_digests_and_measurements(tmp_path: Path) -> None:
    """No retained pixels means reloading the source but hashing it only once."""
    a, b, c, d = paths = [tmp_path / f"{i}.jpg" for i in range(4)]
    for p, q in zip(paths, [90, 90, 70, 50], strict=True):
        _family_picture(1).save(p, quality=q)
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    batches = [
        CandidateBatch((CandidatePair(x, y, MediaType.IMAGE, 0, 64),))
        for x, y in [(a, c), (a, d), (b, c)]
    ]
    with (
        patch.object(compare, "open_image_file", wraps=open_image_file) as read,
        patch.object(compare, "hash_open_image", wraps=hash_open_image) as hashed,
        patch.object(compare, "verify_image_pair", wraps=verify_image_pair) as check,
    ):
        pairs = list(compare.compare_images(files, batches, cache_bytes=0))
    assert_that(pairs).is_length(3)
    assert_that((read.call_count, hashed.call_count, check.call_count)).is_equal_to(
        (4, 3, 2)
    )
