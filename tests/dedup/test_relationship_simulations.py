"""The strictest comparison against simulated copies and their measured pixels."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import Image, ImageChops, ImageOps

from scripts.relationship_cases import _icc_profile, _p3
from scripts.relationship_rows import ROWS, SIMULATIONS, T1, T2, T3, T4, Case
from tests.dedup.test_tiers import _capture, _date
from tests.hash.test_colour import _export
from tests.relationship_support import GeneratedCases, case_params
from winnow.dedup.align import coverage_tolerance
from winnow.dedup.compare import compare_images
from winnow.dedup.finder import CandidateBatch, CandidatePair
from winnow.dedup.measure import CHANGED_AREA_TOLERANCE
from winnow.dedup.tiers import related_date
from winnow.dedup.verify import DEFAULT_COMPARISON_PROFILE as PROFILE
from winnow.media.registry import detect_media_type
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import (
    Measurement,
    PairEvidence,
    RelationReason,
    RelationTier,
)

_CONTROLS = ("byte-copy", "png-metadata-stripped", "trim-control")
_REUSED = [
    r
    for r in ROWS
    if r.name in _CONTROLS
    or r.name.endswith("-screenshot")
    or r.expected.bounds
    or (r.truth.tone and r.expected == T3)
]
_OTHER = "family-1/other-window-family-2"


def _samples(c: Case, src: Path, dst: Path) -> tuple[Image.Image, Image.Image]:
    """Check decoded samples, colour, orientation and recipe geometry before judging."""
    with Image.open(src) as original, Image.open(dst) as copy:
        first, second = ImageOps.exif_transpose(original), ImageOps.exif_transpose(copy)
        tags = copy.getexif()
        assert_that(tags.get(274)).is_equal_to(c.orientation_tag)
        icc = copy.info.get("icc_profile")
        if c.metadata in ("none", "screen"):
            assert_that((bool(tags), icc)).is_equal_to((False, None))
            assert_that("Software" in copy.info).is_equal_to(c.metadata == "screen")
        if c.metadata == "export":
            assert_that(tags.get_ifd(34853)).is_empty()
            assert_that(tags.get_ifd(34665)[36867]).starts_with("2020")
            assert_that(tags).contains_key(40094)
            assert_that(icc).is_equal_to(
                _icc_profile() if ("srgb",) in c.recipe else _p3()
            )
        if c.name.startswith(("heic-", "jpg-")) and not c.name.endswith("-forward"):
            camera = original.getexif()
            assert_that(camera.get_ifd(34853)).is_not_empty()
            assert_that(camera.get_ifd(34665)).contains_key(36867, 36881)
            assert_that(camera[271]).is_equal_to(
                "Example Optics" if c.requires else "Imaginary Mobile"
            )
            orientation = original.info.get("original_orientation") or camera[274]
            assert_that(orientation).is_equal_to(
                6 if c.name.endswith(("upright", "sideways")) else 1
            )
            assert_that(first.info["icc_profile"]).is_equal_to(_p3())
        if c.name == "brightness-map":
            assert_that(getattr(original, "n_frames", 1)).is_equal_to(2)
            original.seek(1)
            assert_that((original.mode, original.size)).is_equal_to(("L", (64, 48)))
        if c.metadata == "icc":
            assert_that(bool(tags)).is_false()
            assert_that(icc).is_equal_to(first.info["icc_profile"])
        if c.recipe[0][0] == "rewrite":
            assert_that(
                src.read_bytes().replace(original.info["exif"], copy.info["exif"])
            ).is_equal_to(dst.read_bytes())
    same = first.size == second.size and first.tobytes() == second.tobytes()
    if same:
        assert_that(src.read_bytes() == dst.read_bytes()).is_equal_to(c.expected == T1)
    assert_that(same).is_equal_to(c.expected in (T1, T2) or c.name == "brightness-map")
    if c.expected == T2:
        assert_that(icc).is_equal_to(first.info.get("icc_profile"))
    return first, second


def _jpeg(image: Image.Image, quality: int, subsampling: int) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=subsampling)
    with Image.open(buffer) as decoded:
        return decoded.copy()


def _pixels(c: Case, src: Path, dst: Path) -> tuple[float, float]:
    first, second = _samples(c, src, dst)
    if c.name.startswith("other-window"):
        assert_that(ImageChops.difference(first, second).getbbox()).is_equal_to(
            (360, 104, 1320, 824)
        )
    elif c.name in ("covered", "phone-status"):
        phone = c.name == "phone-status"
        size = (1170, 878) if phone else (960, 720)
        box = (0, 827, 1170, 1705) if phone else (360, 104, 1200, 824)
        strip = (0, 0, 1170, 64) if phone else (1200, 104, 1320, 824)
        level = 60 if phone else 32
        assert_that(second.crop(strip).getextrema()).is_equal_to(((level, level),) * 3)
        shown = second.crop(box)
        scaled = first.resize(size, Image.Resampling.LANCZOS)
        assert_that(shown.tobytes()).is_equal_to(
            scaled.crop((0, 0, *shown.size)).tobytes()
        )
        assert_that(c.truth.coverage_source).is_equal_to(shown.width / size[0])
        assert_that(c.truth.coverage_derived).is_equal_to(
            shown.width * shown.height / (second.width * second.height)
        )
    elif c.name not in {r.name for r in _REUSED}:
        expected = first
        if ("srgb",) in c.recipe or c.name.endswith("-twice"):
            expected = _export(first)
        if c.truth.tone:
            gains = {"balance": (0.8, 1, 1.2), "levels": (0.7,) * 3}
            curve = [
                round(i * g) for g in gains[str(c.truth.tone[0])] for i in range(256)
            ]
            expected = expected.point(curve)
        if c.recipe[0][0] == "crop":
            x, y, r, b = map(int, c.recipe[0][1:])
            expected = expected.crop((x, y, r, b))
        m = c.truth.transform or pytest.fail("missing transform")
        size = (round(expected.width * m.scale_x), round(expected.height * m.scale_y))
        assert_that(second.size).is_equal_to(size)
        assert_that(c.truth.coverage_source).is_close_to(
            expected.width * expected.height / (first.width * first.height), 1e-9
        )
        if c.name.endswith("-twice"):
            expected = _jpeg(
                expected.resize((320, 240), Image.Resampling.LANCZOS), 50, 2
            )
        expected = expected.resize(size, Image.Resampling.LANCZOS)
        if c.recipe[-1][0] == "jpeg" or c.name.endswith("-twice"):
            q, sub = (50, 2) if c.metadata == "none" else map(int, c.recipe[-1][1:])
            expected = _jpeg(expected, q, sub)
        diff = ImageChops.difference(expected, second)
        if c.truth.changed_box:
            assert_that(diff.getbbox()).is_equal_to(c.truth.changed_box)
            changed = first.width * first.height - diff.convert("L").histogram()[0]
            assert_that(changed).is_equal_to(
                round(c.truth.changed_area * first.width * first.height)
            )
        else:
            assert_that(diff.getbbox()).is_none()
    return coverage_tolerance(*first.size), coverage_tolerance(*second.size)


def _pair(src: Path, dst: Path) -> PairEvidence:
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in (src, dst)}
    candidate = CandidatePair(src, dst, MediaType.IMAGE, 0, 64)
    (pair,) = compare_images(files, [CandidateBatch((candidate,))], profile=PROFILE)
    return pair


def _without_measurements(c: Case, pair: PairEvidence) -> bool:
    """Check the two window rows whose answer cannot be measured."""
    if c.name.startswith("other-window"):
        # The same window around another picture may look alike, never the same.
        assert_that(pair.tier).is_in(None, RelationTier.SIMILAR)
        if pair.tier is None:
            assert_that(pair.reason).is_equal_to(RelationReason.NO_SHARED_REGION)
        return True
    if c.name == "covered":
        # A known miss of #405: 840x720 pixels are visible and not found. Once they
        # are, this fails: take ``tracked_by`` off the row and drop this block.
        assert_that((c.expected, c.tracked_by)).is_equal_to((T4, 405))
        assert_that((pair.tier, pair.reason)).is_equal_to(
            (None, RelationReason.NO_SHARED_REGION)
        )
        return True
    return False


@pytest.mark.parametrize("case_id", [*case_params((*SIMULATIONS, *_REUSED)), _OTHER])
def test_simulated_pair(relationship_cases: GeneratedCases, case_id: str) -> None:
    """Each point must land on its side of the inclusive bounds in both orders."""
    c, src, dst = relationship_cases.files(case_id)
    ta, tb = _pixels(c, src, dst)
    assert_that({detect_media_type(p) for p in (src, dst)}).is_equal_to(
        {MediaType.IMAGE}
    )
    pair = _pair(src, dst)
    assert_that(_pair(dst, src)).is_equal_to(pair)
    if _without_measurements(c, pair):
        return
    a, b = c.truth.coverage_source, c.truth.coverage_derived
    side = pair.snapshots_a or pytest.fail("missing endpoint")
    reverse = Path(side.before.path) == dst
    if reverse:
        a, b, ta, tb = b, a, tb, ta
    failed = None
    if a < PROFILE.min_coverage:
        failed = Measurement.COVERAGE_A
    elif b < PROFILE.min_coverage:
        failed = Measurement.COVERAGE_B
    elif c.truth.changed_area > PROFILE.max_changed_area:
        failed = Measurement.CHANGED_AREA
    expected = (T4 if failed else T3) if c.expected.bounds else c.expected
    assert_that((pair.tier, pair.reason, pair.failed_measurement)).is_equal_to(
        (expected.tier, None, failed)
    )
    if c.name in ("byte-copy", "png-metadata-stripped", "stripped-resave"):
        dated = _capture(_date(2019))
        x, y = dated, dated if expected == T1 else _capture(None)
        date = related_date(
            pair, capture_a=y if reverse else x, capture_b=x if reverse else y
        )
        assert_that(date and date.kind).is_equal_to(
            {T1: None, T2: "known", T3: "hint"}[expected]
        )
        assert_that(c.preferred).is_equal_to(None if expected == T1 else "source")
    if c.name == "brightness-map":
        assert_that(pair.unchanged).is_false()
    if expected in (T3, T4):
        m = pair.measurements or pytest.fail("missing measurements")
        assert_that(m.coverage_a).is_close_to(a, ta)
        assert_that(m.coverage_b).is_close_to(b, tb)
        assert_that(m.changed_area).is_close_to(
            c.truth.changed_area, CHANGED_AREA_TOLERANCE
        )
        if c.truth.transform and m.transform:
            turn = c.truth.transform.orientation
            turn = {6: 8, 8: 6}.get(turn, turn) if reverse else turn
            assert_that(m.transform.orientation).is_equal_to(turn)
