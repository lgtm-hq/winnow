"""One visual verdict per pair, from generated pictures and recorded truth (#405)."""

from __future__ import annotations

from io import BytesIO
from itertools import combinations
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from assertpy import assert_that
from PIL import Image, ImageDraw, ImageFont

from scripts.relationship_cases import _family_picture, _levels
from scripts.relationship_rows import ROWS
from tests.relation_support import FIRST, SECOND, A, B, snapshots
from tests.relationship_support import GeneratedCases
from winnow import dedup
from winnow.dedup import align_picture_pair, measure, verify
from winnow.dedup.align import (
    axis_scale_tolerance,
    coverage_tolerance,
    invert_transform,
)
from winnow.dedup.measure import (
    CHANGED_AREA_TOLERANCE,
    DEFAULT_TONE_CURVE_POINTS,
    measure_picture_pair,
)
from winnow.hash import (
    HASH_PROFILE_ID,
    HASH_PROFILE_VERSION,
    ImageHasher,
    normalize_orientation,
)
from winnow.models.relations import (
    ComparisonStatus,
    EndpointSnapshots,
    Measurement,
    PairEvidence,
    RelationReason,
    RelationTier,
)


def _displayed(path: Path) -> Image.Image:
    """Load a case exactly as the orientation hash sees it."""
    with Image.open(path) as image:
        return normalize_orientation(image).image


def _verify(first: Image.Image, second: Image.Image) -> PairEvidence:
    """Check that the evidence belongs to the two snapshots in either call order."""
    pair = dedup.verify_image_pair(
        first, second, snapshots_first=FIRST, snapshots_second=SECOND
    )
    reverse = dedup.verify_image_pair(
        second, first, snapshots_first=SECOND, snapshots_second=FIRST
    )
    assert_that(reverse).is_equal_to(pair)
    assert_that((pair.a, pair.b)).is_equal_to((A, B))
    assert_that((pair.snapshots_a, pair.snapshots_b)).is_equal_to((FIRST, SECOND))
    profile = dedup.DEFAULT_COMPARISON_PROFILE
    assert_that(pair.bounds).is_equal_to(profile.bounds())
    assert_that((pair.profile_id, pair.profile_version)).is_equal_to(
        (profile.id, profile.version)
    )
    assert_that(PairEvidence.model_validate_json(pair.model_dump_json())).is_equal_to(
        pair
    )
    return pair


def _case(cases: GeneratedCases, cid: str) -> PairEvidence:
    """Verify one named row of the generator."""
    case, source, derived = cases.files(cid)
    first, second = _displayed(source), _displayed(derived)
    pair = _verify(first, second)
    truth, m = case.truth, pair.measurements
    if truth.transform and truth.structure != 0:
        if m is None or m.transform is None or m.tone_map is None:
            raise AssertionError("missing alignment or tone map")
        assert_that(m.coverage_a).is_close_to(
            truth.coverage_source, coverage_tolerance(*first.size)
        )
        assert_that(m.coverage_b).is_close_to(
            truth.coverage_derived, coverage_tolerance(*second.size)
        )
        assert_that(m.changed_area).is_close_to(
            truth.changed_area, CHANGED_AREA_TOLERANCE
        )
    return pair


def test_different_text_pages_are_not_copies(
    relationship_cases: GeneratedCases,
) -> None:
    """The receipt and boarding pass share paper and layout alone."""
    pair = _case(relationship_cases, "pages/other-text")
    assert_that(pair.status).is_equal_to(ComparisonStatus.NO_MATCH)
    assert_that(pair.tier).is_none()


def test_slight_crop_is_found_and_measured(relationship_cases: GeneratedCases) -> None:
    """A 5% crop on each edge keeps 81% of the source."""
    pair = _case(relationship_cases, "issue-403/crop-5-percent-every-edge")
    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(pair.failed_measurement).is_equal_to(Measurement.COVERAGE_A)


def test_letterboxed_screenshot_is_similar_not_missed(
    relationship_cases: GeneratedCases,
) -> None:
    """Black bars reduce the coverage of the screenshot."""
    pair = _case(relationship_cases, "issue-403/phone-screenshot")
    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(pair.failed_measurement).is_equal_to(Measurement.COVERAGE_B)


def test_painted_patch_is_not_same_picture(relationship_cases: GeneratedCases) -> None:
    """The 60x40 rectangle survives tone fitting and is located within four pixels."""
    pair = _case(relationship_cases, "issue-403/red-patch")
    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(pair.failed_measurement).is_equal_to(Measurement.CHANGED_AREA)
    assert_that(pair.colours_changed).is_true()
    if pair.measurements is None:
        raise AssertionError("missing patch measurements")
    (box,) = pair.measurements.changed_boxes
    for actual, expected in zip(box, (290, 220, 350, 260), strict=True):
        assert_that(actual).is_close_to(expected, 4)


def test_equal_hash_bucket_preserves_all_verified_pairs() -> None:
    """Even identical pHashes give no positive visual tier to solid colours."""
    images = [Image.new("RGB", (640, 480), c) for c in ("red", "blue", "white")]
    assert_that({ImageHasher().hash(image).digest for image in images}).is_length(1)
    endpoints = [FIRST, SECOND, snapshots("three.jpg")]
    pairs = set()
    for (first, s1), (second, s2) in combinations(
        zip(images, endpoints, strict=True), 2
    ):
        pair = dedup.verify_image_pair(
            first, second, snapshots_first=s1, snapshots_second=s2
        )
        assert_that(pair.status).is_equal_to(ComparisonStatus.INCONCLUSIVE)
        assert_that(pair.tier).is_none()
        assert_that(pair.colours_changed).is_none()
        pairs.add((pair.a, pair.b))
    assert_that(pairs).is_equal_to(
        set(combinations(sorted(s.fingerprint for s in endpoints), 2))
    )


def test_equal_hash_still_checks_colour() -> None:
    """An isoluminant object replacement must be judged from its residual."""
    original = _family_picture(1)
    original.paste((255, 0, 0), (290, 220, 350, 260))
    edited = original.copy()
    edited.paste((0, 130, 0), (290, 220, 350, 260))
    hasher = ImageHasher()
    assert_that(hasher.hash(original)).is_equal_to(hasher.hash(edited))
    pair = _verify(original, edited)
    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(pair.colours_changed).is_true()


def test_local_edit_on_unique_colours_survives_tone_fit() -> None:
    """Red and green encode x and y, blue separates the two ranges of x."""
    y, x = np.mgrid[:240, :320]
    rgb = np.stack((x % 256, y, (x // 256) * 120 + (x ^ y) % 50), -1)
    original = Image.fromarray(rgb.astype("u1"))
    edited = original.copy()
    edited.paste((255, 20, 20), (130, 100, 190, 140))
    pair = _verify(original, edited)
    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(pair.failed_measurement).is_equal_to(Measurement.CHANGED_AREA)


@pytest.mark.parametrize(
    "name",
    [
        "exposure-0.7",
        "exposure-1.3",
        "exposure-2.0",
        "contrast-1.4",
        "greyscale",
        "sepia",
    ],
)
def test_retone_keeps_tier_and_flags_colours(
    relationship_cases: GeneratedCases, name: str
) -> None:
    """One global map explains the copy while the unmapped change stays visible."""
    pair = _case(relationship_cases, f"issue-403/{name}")
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.colours_changed).is_true()


def test_recoloured_object_cannot_be_presented_as_unchanged() -> None:
    """A tone curve can absorb the one bright object that changed colour."""
    first = _levels(_family_picture(1), 0.7, 0)
    first.paste((245, 245, 245), (214, 160, 320, 240))
    second = first.copy()
    second.paste((245, 245, 184), (214, 160, 320, 240))
    pair = _verify(first, second)
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.colours_changed).is_true()
    if pair.measurements is None or pair.measurements.changed_area_unmapped is None:
        raise AssertionError("missing unmapped area")
    profile = dedup.DEFAULT_COMPARISON_PROFILE.model_copy(
        update={
            "id": "test",
            "version": 5,
            "max_changed_area": pair.measurements.changed_area_unmapped,
            "calibration_version": "test-calibration",
        }
    )
    at_bound = dedup.verify_image_pair(
        first, second, snapshots_first=FIRST, snapshots_second=SECOND, profile=profile
    )
    assert_that(at_bound.colours_changed).is_true()
    assert_that((pair.unchanged, at_bound.unchanged)).is_equal_to((False, False))
    assert_that(at_bound.bounds).is_equal_to(profile.bounds())
    assert_that((at_bound.profile_id, at_bound.profile_version)).is_equal_to(
        ("test", 5)
    )
    assert_that(at_bound.calibration_version).is_equal_to("test-calibration")


def _drawing(word: str, ink: str, shapes: str = "chocolate") -> Image.Image:
    """Draw shapes and a word on a transparent ground."""
    image = Image.new("RGBA", (640, 480), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for i in range(6):
        draw.ellipse((40 + i * 95, 40 + i * 20, 110 + i * 95, 120 + i * 30), shapes)
    draw.text((180, 330), word, font=ImageFont.load_default(size=80), fill=ink)
    return image


@pytest.mark.parametrize("ink", ["white", "black", "blue"])
def test_marks_on_a_transparent_ground_are_seen(ink: str) -> None:
    """White on transparent vanishes on white paper, black on black."""
    sale = _drawing("SALE", ink)
    assert_that(_verify(sale, _drawing("OPEN", ink)).unchanged).is_false()
    assert_that(_verify(sale, _drawing("SALE", ink)).unchanged).is_true()


def test_a_cutout_is_not_the_same_on_a_white_card() -> None:
    """Transparent and white look alike on white paper only."""
    cutout = _drawing("SALE", "black")
    card = Image.new("RGBA", cutout.size, "white")
    assert_that(
        _verify(cutout, Image.alpha_composite(card, cutout)).unchanged
    ).is_false()


@pytest.mark.parametrize(("ink", "shapes"), [("white", "black"), ("black", "white")])
def test_a_word_is_seen_when_the_rest_vanishes_with_the_ground(
    ink: str, shapes: str
) -> None:
    """One picture is flat on the ground that shows the word in the other."""
    marked, plain = _drawing("SALE", ink, shapes), _drawing("", ink, shapes)
    assert_that(_verify(marked, plain).unchanged).is_false()
    card = Image.new("RGBA", plain.size, ink)
    assert_that(_verify(plain, Image.alpha_composite(card, plain)).unchanged).is_false()
    assert_that(_verify(plain, plain.copy()).unchanged).is_true()


def test_an_opaque_picture_with_an_alpha_channel_is_measured_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second ground costs a second measurement, and shows nothing here."""
    calls: list[int] = []

    def count(*args: Any, **options: Any) -> Any:
        calls.append(1)
        return measure_picture_pair(*args, **options)

    monkeypatch.setattr(verify, "measure_picture_pair", count)
    picture = _family_picture(1).convert("RGBA")
    pair = dedup.verify_image_pair(
        picture, picture.copy(), snapshots_first=FIRST, snapshots_second=SECOND
    )
    assert_that(pair.unchanged).is_true()
    assert_that(calls).is_length(1)


@pytest.mark.parametrize("rows", [18, 10, 4, 1])
def test_a_strip_cut_off_or_added_is_a_change(rows: int) -> None:
    """The strip may hold the only date or price, though the rest is the same."""
    whole = _family_picture(1)
    cut = whole.crop((0, 0, whole.width, whole.height - rows))
    pair = _verify(whole, cut)
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.unchanged).is_false()
    if pair.measurements is None:
        raise AssertionError("missing geometry")
    assert_that(pair.measurements.frame_match).is_none()
    assert_that(pair.measurements.corner_error_px).is_close_to(rows, 0.1)
    if rows == 1:
        assert_that(_verify(cut, whole).unchanged).is_false()


def test_a_changed_file_says_nothing_about_colours() -> None:
    """Measurements of a file that changed do not stand."""
    pair = _verify(_family_picture(1), _family_picture(1))
    assert_that(pair.colours_changed).is_false()
    void = pair.model_copy(
        update={
            "status": ComparisonStatus.INCONCLUSIVE,
            "tier": None,
            "reason": RelationReason.FILE_CHANGED,
        }
    )
    assert_that(void.colours_changed).is_none()
    assert_that(void.unchanged).is_false()


def test_one_ground_is_enough_when_the_other_is_flat() -> None:
    """A purely white drawing shows on black only."""
    image = _drawing("SALE", "white")
    white = Image.new("RGBA", image.size, "white")
    white.putalpha(image.getchannel("A"))
    assert_that(_verify(white, white.copy()).unchanged).is_true()


def test_more_than_one_frame_is_not_judged_by_the_first(tmp_path: Path) -> None:
    """Equal first frames say nothing about the rest."""
    frames = [_family_picture(1), _family_picture(2), _family_picture(3)]
    paths = []
    for name, order in (("a.tif", (0, 1)), ("b.tif", (0, 2))):
        first, rest = (frames[i] for i in order)
        first.save(tmp_path / name, save_all=True, append_images=[rest])
        paths.append(tmp_path / name)
    with Image.open(paths[0]) as one, Image.open(paths[1]) as two:
        pair = _verify(one, two)
    assert_that(pair.status).is_equal_to(ComparisonStatus.INCONCLUSIVE)
    assert_that(pair.reason).is_equal_to(RelationReason.UNSUPPORTED)
    assert_that(pair.unchanged).is_false()


@pytest.mark.parametrize("name", ["border-20px", "window-screenshot"])
def test_surround_reduces_coverage(
    relationship_cases: GeneratedCases, name: str
) -> None:
    """Verify the shared picture inside a larger canvas."""
    pair = _case(relationship_cases, f"issue-403/{name}")
    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(pair.failed_measurement).is_equal_to(Measurement.COVERAGE_B)
    assert_that(pair.colours_changed).is_false()


@pytest.mark.parametrize("name", ["crop-5-percent-every-edge", "untagged-rotate-90"])
def test_measurements_mirror_when_endpoint_order_changes(
    relationship_cases: GeneratedCases, name: str
) -> None:
    """Assign the same pixels to opposite endpoint IDs to check both mappings."""
    _, src, dst = relationship_cases.files(f"issue-403/{name}")
    a, b = _displayed(src), _displayed(dst)
    forward, reverse = _verify(a, b), _verify(b, a)
    assert_that(forward.tier).is_equal_to(reverse.tier)
    f, r = forward.measurements, reverse.measurements
    if (
        not f
        or not r
        or not f.transform
        or not r.transform
        or not f.tone_map
        or not r.tone_map
    ):
        raise AssertionError("expected measurements in both directions")
    assert_that((f.coverage_a, f.coverage_b)).is_equal_to((r.coverage_b, r.coverage_a))
    assert_that((f.changed_area, f.changed_area_unmapped)).is_equal_to(
        (r.changed_area, r.changed_area_unmapped)
    )
    assert_that(f.tone_map.source).is_not_equal_to(r.tone_map.source)
    expected = invert_transform(f.transform, a.size, b.size)
    assert_that(r.transform.orientation).is_equal_to(expected.orientation)
    for attr in ("scale_x", "scale_y", "translate_x", "translate_y"):
        assert_that(getattr(r.transform, attr)).is_close_to(
            getattr(expected, attr), 1e-9
        )


def test_completed_negative_has_no_tier(relationship_cases: GeneratedCases) -> None:
    """Two unrelated subjects give a completed negative."""
    pair = _case(relationship_cases, "family-1/unrelated-to-family-2")
    assert_that(pair.status).is_equal_to(ComparisonStatus.NO_MATCH)
    assert_that(pair.reason).is_equal_to(RelationReason.NO_SHARED_REGION)
    assert_that(pair.tier).is_none()
    assert_that(pair.colours_changed).is_none()


def test_unchecked_and_changed_snapshots_prevent_a_verdict() -> None:
    """Reject self-comparisons and avoid measuring a stale pair."""
    picture = _family_picture(1)
    for after, reason in (
        (None, RelationReason.INCOMPLETE),
        (FIRST.before, RelationReason.FILE_CHANGED),
    ):
        side = EndpointSnapshots(before=SECOND.before, after=after)
        pair = dedup.verify_image_pair(
            picture, picture, snapshots_first=FIRST, snapshots_second=side
        )
        assert_that(pair.status).is_equal_to(ComparisonStatus.INCONCLUSIVE)
        assert_that(pair.reason).is_equal_to(reason)
        assert_that(pair.measurements).is_none()
        assert_that(pair.colours_changed).is_none()
    with pytest.raises(ValueError, match="distinct"):
        dedup.verify_image_pair(
            picture, picture, snapshots_first=FIRST, snapshots_second=FIRST
        )


def test_strictest_profile_from_generated_controls(
    relationship_cases: GeneratedCases,
) -> None:
    """Recompute all four bounds from the original #406 calibration rows."""
    cases = relationship_cases
    profile = dedup.DEFAULT_COMPARISON_PROFILE
    assert_that((profile.hash_profile_id, profile.hash_profile_version)).is_equal_to(
        (HASH_PROFILE_ID, HASH_PROFILE_VERSION)
    )
    assert_that(profile.tone_curve_points).is_equal_to(DEFAULT_TONE_CURVE_POINTS)
    trim, source, _ = cases.files("family-1/trim-control")
    size = _displayed(source).size
    coverage = trim.truth.coverage_source - coverage_tolerance(*size)
    assert_that(profile.min_coverage).is_equal_to(coverage)
    assert_that(_case(cases, trim.case_id).tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(profile.max_changed_area).is_equal_to(trim.truth.changed_area)
    assert_that(profile.max_axis_stretch).is_equal_to(1 + axis_scale_tolerance(*size))
    stretched = _case(cases, "family-1/stretched-control")
    assert_that(stretched.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(stretched.failed_measurement).is_equal_to(Measurement.AXIS_SCALE_RATIO)

    controls = {"trim-control", "stretched-control", "flattened-control"}
    flat, positives = [], []
    baseline = {row.name for row in ROWS}
    for case in (c for c in cases.manifest.cases if c.name in baseline):
        if case.name == "flattened-control":
            # A constant image retains zero edges. Alignment cannot measure
            # a shared region on it, so use the generator's recorded truth.
            _, _, image = cases.files(case.case_id)
            assert_that(_displayed(image).getcolors(1)).is_length(1)
            if case.truth.structure != 0.0:
                raise AssertionError("flat control should retain no edges")
            flat.append(case.truth.structure)
            result = _case(cases, case.case_id)
            assert_that(result.status).is_equal_to(ComparisonStatus.INCONCLUSIVE)
        elif case.expected.tier is RelationTier.SAME_PICTURE and case.recipe[0][0] in (
            "jpeg",
            "webp",
            "heic",
            "resize",
        ):
            controls.add(case.name)
            if case.unavailable:
                continue
            result = _case(cases, case.case_id)
            assert_that(result.tier).is_equal_to(RelationTier.SAME_PICTURE)
            assert_that(result.colours_changed).is_false()
            if (
                not result.measurements
                or result.measurements.structure_retained is None
            ):
                raise AssertionError("positive missing structure")
            positives.append(result.measurements.structure_retained)
    assert_that(set(profile.control_rows)).is_equal_to(controls)
    assert_that(max(flat)).is_less_than(min(positives))
    # Float32 edge sums differ slightly across vector instruction sets.
    assert_that(profile.min_structure).is_close_to(
        (max(flat) + min(positives)) / 2, 1e-6
    )


def test_preserving_shape_cannot_hide_a_cut() -> None:
    """A missing rim or a strip stretched back to size moves the corners."""
    whole = _family_picture(1)
    rim = whole.crop((1, 1, 639, 479))
    stretched = whole.crop((0, 0, 640, 478)).resize(whole.size)
    for cut in (rim, stretched):
        assert_that(_verify(whole, cut).unchanged).is_false()
    turned = whole.resize((305, 229)).transpose(Image.Transpose.ROTATE_90)
    assert_that(_verify(whole, turned).unchanged).is_true()


def test_sky_jpeg_keeps_the_frame() -> None:
    """The fit can drift in a clear sky even when the frame is unchanged."""
    rng = np.random.default_rng(6)
    g = np.linspace(0, 1, 480)[:, None, None]
    sky = (1 - g) * [90, 140, 220] + g * [225, 215, 205]
    image = Image.fromarray(np.broadcast_to(sky, (480, 640, 3)).astype("u1"))
    draw = ImageDraw.Draw(image)
    hills = [(x * 640 / 12, 480 * (0.75 + 0.15 * rng.random())) for x in range(13)]
    draw.polygon([(0, 480), *hills, (640, 480)], fill=(40, 60, 40))
    for _ in range(12):
        x, y = rng.random() * 640, 480 * (0.8 + 0.2 * rng.random())
        colour = tuple(rng.integers(256, size=3).tolist())
        draw.rectangle((x, y, x + 9.6, y + 19.2), fill=colour)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=40)
    with Image.open(buf) as saved:
        pair = _verify(image, saved.convert("RGB"))
    assert_that(pair.unchanged).is_true()
    assert_that(pair.measurements).has_frame_match("full_frame")


def test_rounded_export_keeps_the_frame() -> None:
    """Rounding the height to a multiple of eight need not lose any rows."""
    source = _family_picture(1).resize((1279, 853), Image.Resampling.LANCZOS)
    copy = source.resize((640, 424), Image.Resampling.LANCZOS)
    assert_that(_verify(source, copy).unchanged).is_true()
    tiny = _verify(source, source.resize((120, 80)))
    assert_that(tiny.measurements).has_frame_match("corners")


def test_missing_text_in_a_plain_margin() -> None:
    """A date in the top margin can fall entirely outside the fitted overlap."""
    sheet = Image.new("RGB", (1280, 960), "white")
    sheet.paste(_family_picture(1), (320, 240))
    ImageDraw.Draw(sheet).text((50, 0), "12 Dec 2025", fill="black")
    pair = _verify(sheet, sheet.crop((0, 13, 1280, 960)))
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.measurements).has_covered_without_changes(True)
    assert_that(pair.unchanged).is_false()


def test_full_frame_never_realigns() -> None:
    """A second shift on either grid could hide the missing strip again."""
    a = _family_picture(1)
    b = a.copy()
    ImageDraw.Draw(b).rectangle((95, 95, 150, 150), "black")
    fit = align_picture_pair(a, a)
    with (
        patch.object(measure, "_changed_regions", return_value=(0, [])),
        patch.object(measure, "_refine_target", side_effect=AssertionError),
        patch.object(measure, "_local_shift", side_effect=AssertionError),
        patch.object(measure, "_strokes", wraps=measure._strokes) as strokes,
    ):
        measure._measure_ordered(a, b, fit, points=17, swapped=False, full=True)
    assert_that(strokes.called).is_true()


def test_full_frame_must_be_clean_before_mapping() -> None:
    """A passing tier alone cannot rescue a frame on either grid."""
    a = _family_picture(1)
    clean = measure_picture_pair(a, a).model_copy(update={"frame_match": None})
    marked = clean.model_copy(update={"changed_area_unmapped": 0.1})
    for steps in ([marked], [clean, marked]):
        with patch.object(measure, "_measure_ordered", side_effect=steps):
            result = measure_picture_pair(a, a, bounds=dedup.DEFAULT_COMPARISON_PROFILE)
        assert_that(result.frame_match).is_none()


def test_black_paper_can_lose_the_frame() -> None:
    """Equal areas and verdicts must keep the less certain frame."""
    page = _drawing("SALE", "white")
    white = measure_picture_pair(_family_picture(1), _family_picture(1))
    black = white.model_copy(update={"frame_match": None})
    with patch.object(verify, "measure_picture_pair", side_effect=[white, black]):
        pair = dedup.verify_image_pair(
            page, page, snapshots_first=FIRST, snapshots_second=SECOND
        )
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.unchanged).is_false()
