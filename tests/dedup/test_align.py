"""Tests for coarse-to-fine picture-pair alignment (#405)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from assertpy import assert_that
from PIL import Image, ImageDraw, ImageOps

from scripts.relationship_cases import PINNED, _family_picture, _pinned_picture
from tests.relationship_support import GeneratedCases, case_params
from winnow.dedup import align as al
from winnow.dedup._align_search import opaque_8bit
from winnow.models.relations import PictureTransform

_NEGATIVES = ("family-1/unrelated-to-family-2", "pages/other-text")
_SYM_NAMES = (
    "lossy-jpeg untagged-flip-left-right untagged-rotate-180 untagged-flip-top-bottom "
    "untagged-transpose untagged-rotate-270 untagged-transverse untagged-rotate-90 "
    "thumbnail exposure-2.0 sepia crop-10-percent-every-edge border-20px "
    "phone-screenshot window-screenshot red-patch stretched-control"
).split()


def _displayed(path: Path) -> Image.Image:
    """Decode a still picture and turn it to its displayed orientation."""
    with Image.open(path) as opened:
        opened.load()
        return ImageOps.exif_transpose(opened)


@pytest.mark.parametrize(
    "case_id", [*case_params(), *case_params(family=PINNED), *_NEGATIVES]
)
def test_alignment_matches_generated_truth_within_tolerance(
    relationship_cases: GeneratedCases, case_id: str
) -> None:
    """Every generated variant aligns to its recorded truth within pixel tolerance."""
    case, source, derived = relationship_cases.files(case_id)
    first, second = _displayed(source), _displayed(derived)
    res, truth = al.align_picture_pair(first, second), case.truth
    if truth.transform is None:
        assert_that(res).is_equal_to(al.AlignmentResult(True, False))
        return
    if truth.structure == 0.0:
        exp = al.AlignmentResult(False, False, flat_sides=(False, True))
        assert_that(res).is_equal_to(exp)
        return
    assert_that((res.complete, res.shared_region)).is_equal_to((True, True))
    tr_g, ca, cb, asr = (
        res.transform,
        res.coverage_a,
        res.coverage_b,
        res.axis_scale_ratio,
    )
    if tr_g is None or ca is None or cb is None or asr is None:
        raise AssertionError("expected alignment measurements")
    tr = truth.transform
    assert_that(tr_g.orientation).is_equal_to(tr.orientation)
    tx_e = abs(tr_g.translate_x - tr.translate_x) / max(1.0, tr.scale_x)
    ty_e = abs(tr_g.translate_y - tr.translate_y) / max(1.0, tr.scale_y)
    assert_that(max(tx_e, ty_e)).is_less_than_or_equal_to(al.ALIGNMENT_TOLERANCE_PX)
    assert_that(ca).is_close_to(
        truth.coverage_source, al.coverage_tolerance(*first.size)
    )
    assert_that(cb).is_close_to(
        truth.coverage_derived, al.coverage_tolerance(*second.size)
    )
    sm = (min(first.width, second.width), min(first.height, second.height))
    exp_asr = max(tr.scale_x, tr.scale_y) / min(tr.scale_x, tr.scale_y)
    assert_that(asr).is_close_to(exp_asr, al.axis_scale_tolerance(*sm))


@pytest.mark.parametrize("name", _SYM_NAMES)
def test_alignment_is_symmetric_in_both_argument_orders(
    relationship_cases: GeneratedCases, name: str
) -> None:
    """Swapping the pair mirrors the transform and coverages identically."""
    _, source, derived = relationship_cases.files(f"family-1/{name}")
    first, second = _displayed(source), _displayed(derived)
    fwd = al.align_picture_pair(first, second)
    rev = al.align_picture_pair(second, first)
    if fwd.transform is None or rev.transform is None:
        raise AssertionError("expected transforms in both orders")
    inv = al.invert_transform(fwd.transform, first.size, second.size)
    same = (fwd.shared_region, fwd.axis_scale_ratio, fwd.coverage_b, fwd.coverage_a)
    got = (rev.shared_region, rev.axis_scale_ratio, rev.coverage_a, rev.coverage_b)
    assert_that(got).is_equal_to(same)
    assert_that(rev.transform.orientation).is_equal_to(inv.orientation)
    for attr in ("scale_x", "scale_y", "translate_x", "translate_y"):
        assert_that(getattr(rev.transform, attr)).is_close_to(getattr(inv, attr), 1e-9)


def test_flat_and_different_text_traps_never_get_a_shared_region() -> None:
    """Solid/near-flat surfaces report incomplete; different text shares nothing."""
    red = Image.new("RGB", (300, 200), (220, 20, 20))
    blue = Image.new("RGB", (300, 200), (20, 20, 220))
    near_flat = Image.new("RGB", (300, 200), (120, 120, 120))
    near_flat.putpixel((50, 50), (121, 120, 120))
    for pair in ((red, blue), (red, red), (near_flat, near_flat)):
        assert_that(al.align_picture_pair(*pair)).is_equal_to(
            al.AlignmentResult(False, False, flat_sides=(True, True))
        )
    pa = Image.new("RGB", (600, 400), (225, 236, 248))
    pb = Image.new("RGB", (600, 400), (225, 236, 248))
    ImageDraw.Draw(pa).text((60, 60), "Invoice #1042\nTotal 84.50", fill=(15, 15, 15))
    ImageDraw.Draw(pb).text((60, 60), "Meeting Notes\nFriday 14:00", fill=(15, 15, 15))
    fwd, rev = al.align_picture_pair(pa, pb), al.align_picture_pair(pb, pa)
    assert_that((fwd.complete, fwd.shared_region)).is_equal_to((True, False))
    assert_that(rev).is_equal_to(fwd)


def test_alignment_is_deterministic_and_rejects_empty_images(
    relationship_cases: GeneratedCases,
) -> None:
    """Repeated calls give identical results; zero-area images raise ValueError."""
    _, source, derived = relationship_cases.files("family-1/window-screenshot")
    first, second = _displayed(source), _displayed(derived)
    assert_that(al.align_picture_pair(first, second)).is_equal_to(
        al.align_picture_pair(first, second)
    )
    with pytest.raises(ValueError, match="positive"):
        al.align_picture_pair(Image.new("RGB", (0, 10)), first)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_invert_transform_round_trips_all_orientations(orientation: int) -> None:
    """Inverting twice restores the transform identically for every orientation."""
    sa, sb = (640, 480), (900, 700)
    fwd = PictureTransform(
        orientation=orientation,
        scale_x=1.25,
        scale_y=0.8,
        translate_x=32.0,
        translate_y=-16.0,
    )
    again = al.invert_transform(al.invert_transform(fwd, sa, sb), sb, sa)
    assert_that(again.orientation).is_equal_to(fwd.orientation)
    for attr in ("scale_x", "scale_y", "translate_x", "translate_y"):
        ok = math.isclose(getattr(again, attr), getattr(fwd, attr), abs_tol=1e-9)
        assert_that(ok).is_true()


@pytest.mark.parametrize(
    ("box", "size"),
    [((64, 48, 576, 432), (640, 480)), ((80, 60, 560, 420), (320, 240))],
)
def test_a_resized_crop_is_not_mistaken_for_a_small_other_part(
    box: tuple[int, int, int, int], size: tuple[int, int]
) -> None:
    """The issue's picture against its resized middle gives the true geometry."""
    picture = _pinned_picture()
    result = al.align_picture_pair(picture, picture.crop(box).resize(size))
    transform = result.transform
    if transform is None:
        raise AssertionError("no match")
    scale = size[0] / (box[2] - box[0])
    assert_that(transform.orientation).is_equal_to(1)
    assert_that(transform.scale_x).is_close_to(scale, 0.01)
    assert_that(transform.translate_x).is_close_to(-box[0] * scale, 2)
    assert_that(transform.translate_y).is_close_to(-box[1] * scale, 2)
    assert_that(result.coverage_a).is_close_to((box[2] - box[0]) ** 2 / 640**2, 0.02)


@pytest.mark.parametrize("side", [384, 320])
def test_16_bit_greyscale_matches_its_8_bit_copy(side: int) -> None:
    """High values are scaled down, not cut off at white."""
    grey = _family_picture(1).convert("L").crop((0, 0, side, side))
    deep = Image.fromarray(np.asarray(grey).astype(np.uint16) * 257)
    for other in (deep.copy(), grey):
        assert_that(al.align_picture_pair(deep, other).coverage_a).is_close_to(1, 0.01)


def test_dark_16_bit_greyscale_keeps_its_levels() -> None:
    """Dark 12-bit/10-bit pictures stored in 16-bit greyscale shift by their peak."""
    grey = _family_picture(1).convert("L").crop((0, 0, 320, 320))
    for scale in (16, 4):
        dark = Image.fromarray(np.asarray(grey, dtype=np.uint16) * scale)
        res = al.align_picture_pair(dark, grey)
        assert_that((res.complete, res.shared_region)).is_equal_to((True, True))
        assert_that(res.coverage_a).is_close_to(1.0, 0.01)
    assert_that(int(np.asarray(opaque_8bit(dark)).max())).is_greater_than(127)


def test_hidden_pixels_are_not_a_match() -> None:
    """A fully transparent copy shows nothing, whatever colours it hides."""
    hidden = _family_picture(1).convert("RGBA")
    hidden.putalpha(0)
    result = al.align_picture_pair(_family_picture(1), hidden)
    assert_that((result.complete, result.shared_region)).is_equal_to((False, False))
    assert_that(result.flat_sides).is_equal_to((False, True))


def test_a_long_strip_is_reported_as_not_measured() -> None:
    """A strip too narrow for the search is never called a different picture."""
    picture = _family_picture(1)
    result = al.align_picture_pair(picture, picture.resize((640, 32)))
    assert_that((result.complete, result.shared_region)).is_equal_to((False, False))
