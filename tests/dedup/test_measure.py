"""Tests for aligned picture-pair tone, change and structure measurement (#405)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from assertpy import assert_that
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

from scripts.relationship_cases import PINNED, _family_picture, _levels
from tests.relationship_support import GeneratedCases, case_params
from winnow.dedup.align import invert_transform
from winnow.dedup.measure import CHANGED_AREA_TOLERANCE, measure_picture_pair
from winnow.models.relations import PictureMeasurements

_NEG = ("family-1/unrelated-to-family-2", "pages/other-text")
_SYM = (
    "lossy-jpeg untagged-rotate-90 untagged-transpose thumbnail exposure-2.0 "
    "sepia crop-10-percent-every-edge border-20px red-patch"
).split()
_m = measure_picture_pair


def _disp(path: Path) -> Image.Image:
    """Decode a still picture and turn it to its displayed orientation."""
    with Image.open(path) as im:
        im.load()
        return ImageOps.exif_transpose(im)


def _jpeg(im: Image.Image, q: int = 80) -> Image.Image:
    """Encode and decode ``im`` as 4:2:0 JPEG in memory."""
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q, subsampling=2)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _page(lines: list[str]) -> Image.Image:
    """Draw an 800x1000 framed document page with bitmap text."""
    pg = Image.new("RGB", (800, 1000), "white")
    dr, ft = ImageDraw.Draw(pg), ImageFont.load_default_imagefont()
    dr.rectangle((40, 40, 760, 960), outline=(180, 180, 180), width=2)
    dr.line((40, 100, 760, 100), fill=(180, 180, 180), width=2)
    dr.text((60, 62), "INVOICE DOCUMENT - STANDARD TEMPLATE", font=ft, fill="black")
    for idx, ln in enumerate(lines):
        dr.text((60, 125 + idx * 32), ln, font=ft, fill="black")
    return pg


@pytest.mark.parametrize("cid", [*case_params(), *case_params(family=PINNED), *_NEG])
def test_measurements_match_generated_truth(
    relationship_cases: GeneratedCases, cid: str
) -> None:
    """Every generated variant yields the expected change, box, tone and structure."""
    case, src, dst = relationship_cases.files(cid)
    got, tr = _m(_disp(src), _disp(dst)), case.truth
    if tr.transform is None or tr.structure == 0.0:
        assert_that((got.complete, got.shared_region)).is_equal_to(
            (tr.transform is None, False)
        )
        return
    assert_that((got.complete, got.shared_region)).is_equal_to((True, True))
    assert_that(got.tone_map).is_not_none()
    assert_that(got.structure_retained).is_greater_than(0.75)
    if tr.changed_box is None:
        assert_that((got.changed_area, got.changed_boxes)).is_equal_to((0.0, ()))
        return
    assert_that(got.changed_area).is_close_to(tr.changed_area, CHANGED_AREA_TOLERANCE)
    assert_that(got.changed_boxes).is_length(1)
    d = [abs(a - b) for a, b in zip(got.changed_boxes[0], tr.changed_box, strict=True)]
    assert_that(max(d)).is_less_than_or_equal_to(4)


def test_text_pages_separate_true_copies_from_changed_words() -> None:
    """Pages of one layout stay clean on copies and flag 1/some/all changed words."""
    base = [f"Item {i:02d}: Supply alpha-{i:02d} P:{10+i*3:02d}.50" for i in range(22)]
    pa = _page(base)
    cps = (_jpeg(pa, 80), _jpeg(pa, 50), _jpeg(_levels(pa, 0.85, 0), 50))
    for cp in (*cps, pa.resize((600, 750))):
        assert_that(_m(pa, cp).changed_area).is_equal_to(0.0)
    w1, n1, sm = list(base), list(base), list(base)
    w1[10] = w1[10].replace("alpha-10", "omega-99")
    n1[5] = n1[5].replace("25.50", "89.95")
    for k in (3, 10, 17):
        sm[k] = f"Item {k:02d}: Revised beta-{k:02d} P:99.00"
    ad = [f"Code {i:02d}: Other zeta-{i:02d} T:{88-i*2:02d}.75" for i in range(22)]
    res = [_m(pa, o) for o in (_page(n1), _jpeg(_page(w1), 80), _page(sm), _page(ad))]
    for item in res:
        assert_that(item.changed_area).is_greater_than(0.0)
        assert_that(item.changed_boxes).is_not_empty()
    assert_that(res[1].changed_area).is_less_than(res[2].changed_area)
    assert_that(res[2].changed_area).is_less_than(res[3].changed_area)


def test_sparse_ink_and_clipped_highlights_survive_the_fit() -> None:
    """Sparse pages retain black ink, and clipping does not create false edits."""
    page = _page(["Total 23.00"])
    result = _m(page, _jpeg(_levels(page, 0.85, 0), 50))
    assert_that(result.changed_area).is_equal_to(0.0)
    if result.tone_map is None:
        raise AssertionError("missing tone map")
    for curve in result.tone_map.curves:
        assert_that(curve[-1] - curve[0]).is_close_to(1.0, 0.1)
    src = _family_picture(9)
    for copy in (_levels(src, 2, 0), ImageChops.offset(src, 1, 1)):
        assert_that(_m(src, copy).changed_area).is_equal_to(0.0)


def test_brightening_fits_from_the_side_that_kept_its_highlights() -> None:
    """A small bright part that turns white is lost detail, not an edit."""
    pixels = np.asarray(_levels(_family_picture(9), 0.7, 0)).astype(np.int32)
    part = pixels.shape[1] // 10
    ramp = np.linspace(200, 255, len(pixels))[:, None, None]
    pixels[:, :part] = ramp + (pixels[:, :part] - 90) // 8
    src = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
    assert_that(_m(src, _levels(src, 1.25, 0)).changed_area).is_equal_to(0.0)


@pytest.mark.parametrize("tint", [(1, 1, 0.75), (1, 0.7, 0.7), (0.8, 0.8, 0.8)])
def test_recolouring_the_brightest_object_shows_without_the_map(
    tint: tuple[float, float, float],
) -> None:
    """The end of a curve can bend to one object, so the raw picture decides."""
    pixels = np.asarray(_levels(_family_picture(1), 0.7, 0)).copy()
    height, width = pixels.shape[:2]
    pixels[height // 3 : height // 2, width // 3 : width // 2] = 245
    edited = pixels.astype(np.float32)
    edited[height // 3 : height // 2, width // 3 : width // 2] *= tint
    src = Image.fromarray(pixels)
    got = _m(src, _jpeg(Image.fromarray(edited.astype(np.uint8)), 85))
    assert_that(got.changed_area_unmapped).is_greater_than(0.01)
    copy = _m(src, _jpeg(src, 85))
    assert_that((copy.changed_area, copy.changed_area_unmapped)).is_equal_to((0.0, 0.0))


@pytest.mark.parametrize("quality", [50, 90])
def test_a_spot_with_another_hue_shows_without_the_map(quality: int) -> None:
    """A shift of hue at the same brightness is small per pixel, but coherent."""
    src = _family_picture(5)
    spot = np.asarray(src).astype(np.int32)
    height, width = spot.shape[:2]
    part = (slice(height // 3, height // 2), slice(width // 3, width // 2))
    spot[part] += (-20, 10, 0)
    edited = Image.fromarray(spot.clip(0, 255).astype(np.uint8))
    assert_that(_m(src, _jpeg(edited, 90)).changed_area_unmapped).is_greater_than(0.0)
    copy = _m(src, _jpeg(src, quality))
    assert_that(copy.changed_area_unmapped).is_equal_to(0.0)


def test_a_tint_that_lifts_black_is_no_edit() -> None:
    """Sepia turns black into brown, which needs an offset beside the matrix."""
    src = _family_picture(9)
    tint = ImageOps.colorize(src.convert("L"), (60, 30, 10), (255, 240, 200))
    assert_that(_m(src, tint).changed_area).is_equal_to(0.0)


def test_unrelated_thumbnail_sharing_only_a_horizon() -> None:
    """A shared horizon alone cannot verify a thumbnail against a large picture."""

    def landscape(seed: int, size: tuple[int, int], horizon: int) -> Image.Image:
        sky = Image.new("RGB", size, (120, 170, 230))
        sky.paste((40, 65, 20), (0, horizon, *size))
        return Image.blend(sky, _family_picture(seed).resize(size), 0.25)

    small, large = landscape(2, (128, 128), 64), landscape(22, (1600, 1200), 510)
    assert_that(_m(small, large).complete).is_false()


def test_different_photos_in_equal_borders_are_clearly_changed() -> None:
    """Identical 20px and 80px white borders cannot hide different inner photos."""
    s1 = ImageOps.expand(_family_picture(1).resize((160, 120)), 20, "white")
    s2 = ImageOps.expand(_family_picture(2).resize((160, 120)), 20, "white")
    assert_that(_m(s1, s2).changed_area).is_greater_than(0.8)
    g = np.linspace(0.85, 0.25, 600, dtype=np.float32)[:, None, None] * 255.0

    def framed(seed: int) -> Image.Image:
        arr = np.asarray(_family_picture(seed).resize((800, 600)), dtype=np.float32)
        im = Image.fromarray(np.clip(0.55 * arr + 0.45 * g, 0, 255).astype("u1"))
        return ImageOps.expand(im, 80, "white")

    b1, b2 = framed(10), framed(11)
    assert_that(_m(b1, b2).changed_area).is_greater_than(0.5)
    assert_that(_m(b1, _jpeg(b1, 80)).changed_area).is_equal_to(0.0)


def test_12mp_60x40_patch_and_unique_colour_edit() -> None:
    """A 60x40 patch in 12MP and an edit on unique colours stay clearly visible."""
    big = _family_picture(1).resize((4000, 3000), Image.Resampling.BICUBIC)
    dr, rng = ImageDraw.Draw(big), np.random.default_rng(101)
    for _ in range(120):
        x, y = int(rng.integers(0, 3800)), int(rng.integers(0, 2800))
        w, h = int(rng.integers(40, 260)), int(rng.integers(40, 260))
        col = tuple(int(v) for v in rng.integers(0, 256, 3))
        dr.rectangle((x, y, x + w, y + h), fill=col)
    assert_that(_m(big, _jpeg(big, 80)).changed_area).is_equal_to(0.0)
    pt = big.copy()
    pt.paste((255, 0, 0), (1970, 1480, 2030, 1520))
    got = _m(big, pt)
    assert_that(got.changed_area).is_greater_than(0.0001)
    assert_that(got.changed_boxes).is_length(1)
    lx, ty, rx, by = got.changed_boxes[0]
    assert_that((lx <= 1975, rx >= 2025, ty <= 1485, by >= 1515)).is_equal_to(
        (True,) * 4
    )
    ys, xs = np.mgrid[0:240, 0:320]
    b_ch = (((xs // 256) * 2 + (ys // 256)) * 60 + ((xs ^ ys) % 50)).astype("u1")
    arr = np.stack(((xs % 256).astype("u1"), (ys % 256).astype("u1"), b_ch), -1)
    uq, ed = Image.fromarray(arr), Image.fromarray(arr)
    ed.paste((255, 20, 20), (130, 100, 190, 140))
    u_res = _m(uq, ed)
    assert_that(u_res.changed_area).is_greater_than(0.02)
    assert_that(u_res.changed_boxes).is_length(1)


def test_smooth_skies_small_thumbnails_and_washed_out_controls() -> None:
    """Skies/1D thumbnails report not-enough-info; unrelated match is changed."""
    ys, xs = np.mgrid[0:480, 0:640]
    r0, g0, b0 = 30 + 170 * ys / 479, 90 + 135 * ys / 479, 190 + 60 * ys / 479
    sky = Image.fromarray(np.stack((r0, g0, b0), -1).astype("u1"))
    c = np.stack((r0 + 20 * np.sin(xs / 60), g0 + 18 * np.cos(ys / 50), b0), -1)
    gradient = Image.fromarray(c.clip(0, 255).astype("u1"))
    assert_that(_m(sky, gradient).complete).is_false()
    assert_that(_m(gradient, gradient).complete).is_false()
    big = _family_picture(9).resize((1600, 1200), Image.Resampling.BICUBIC)
    hz = Image.new("RGB", (128, 128), (120, 160, 210))
    ImageDraw.Draw(hz).rectangle((0, 64, 128, 128), fill=(40, 50, 60))
    rh = _m(hz.filter(ImageFilter.GaussianBlur(6)), big)
    assert_that((rh.complete, rh.shared_region)).is_equal_to((False, False))
    sub = big.crop((400, 300, 900, 800)).resize((128, 128))
    mix = Image.blend(sub, _family_picture(2).resize((128, 128)), 0.4)
    assert_that(_m(mix, big).changed_area).is_greater_than(0.1)
    f1 = _family_picture(1)
    assert_that(_m(f1, _levels(f1, 0.05, 120)).structure_retained).is_less_than(0.3)


@pytest.mark.parametrize("name", _SYM)
def test_measurements_are_symmetric_in_both_orders(
    relationship_cases: GeneratedCases, name: str
) -> None:
    """Swapping the pair mirrors transform, coverage, tone source and changed boxes."""
    _, src, dst = relationship_cases.files(f"family-1/{name}")
    a, b = _disp(src), _disp(dst)
    fwd, rev = _m(a, b), _m(b, a)
    same = (fwd.changed_area, fwd.structure_retained, fwd.coverage_b, fwd.coverage_a)
    got = (rev.changed_area, rev.structure_retained, rev.coverage_a, rev.coverage_b)
    assert_that(got).is_equal_to(same)
    ft, rt, ftr, rtr = fwd.tone_map, rev.tone_map, fwd.transform, rev.transform
    if ft is None or rt is None or ftr is None or rtr is None:
        raise AssertionError("expected completed measurements")
    assert_that((rt.source != ft.source, rt.curves == ft.curves)).is_equal_to(
        (True, True)
    )
    assert_that(len(rev.changed_boxes)).is_equal_to(len(fwd.changed_boxes))
    inv = invert_transform(ftr, a.size, b.size)
    assert_that(rtr.orientation).is_equal_to(inv.orientation)


def test_determinism_immutability_json_and_validation() -> None:
    """Calls are deterministic, keep inputs intact, serialize and validate arguments."""
    src = _family_picture(1)
    ed = src.copy()
    ed.paste((255, 0, 0), (360, 150, 420, 190))
    rot = ed.transpose(Image.Transpose.ROTATE_90)
    sa, sb = src.tobytes(), rot.tobytes()
    first = _m(src, rot, tone_curve_points=2)
    assert_that(first).is_equal_to(_m(src, rot, tone_curve_points=2))
    assert_that((src.tobytes(), rot.tobytes())).is_equal_to((sa, sb))
    js = first.model_dump_json()
    assert_that(PictureMeasurements.model_validate_json(js)).is_equal_to(first)
    assert_that(first.changed_boxes).is_length(1)
    assert_that(first.changed_boxes[0][0]).is_close_to(150, 4)
    rev = _m(rot, src)
    assert_that(rev.changed_boxes).is_length(1)
    box = (360, 150, 420, 190)
    d = [abs(a - b) for a, b in zip(rev.changed_boxes[0], box, strict=True)]
    assert_that(max(d)).is_less_than_or_equal_to(4)
    assert_that(_m(src, src.resize((640, 32))).complete).is_false()
    with pytest.raises(ValueError, match="positive"):
        _m(Image.new("RGB", (0, 10)), src)
    for points in (1, 257):
        with pytest.raises(ValueError, match="tone_curve_points"):
            _m(src, src, tone_curve_points=points)


def test_coloured_stamp_survives_on_a_monochrome_page() -> None:
    """A colour found only in the added stamp must not be fitted to white."""

    def document(rows: int) -> Image.Image:
        pg = Image.new("RGB", (1000, 1400), "white")
        draw, font = ImageDraw.Draw(pg), ImageFont.load_default(20)
        for i in range(rows):
            line = f"Item {i:02d}  Supply alpha-{i:02d}   Amount 1{i:02d}3.50 EUR"
            draw.text((100, 116 + 36 * i), line, "black", font)
        return pg

    dense = document(30)
    shifted = ImageOps.expand(dense, 3, "white").crop((0, 0, *dense.size))
    assert_that(_m(dense, _jpeg(shifted, 85)).changed_area).is_equal_to(0.0)
    page = document(24)
    for colour in ("red", "cyan", "yellow", "black", "blue"):
        edit = page.copy()
        ImageDraw.Draw(edit).text(
            (300, 1100), "PAID", colour, ImageFont.load_default(150)
        )
        result = _m(page, edit)
        assert_that(result.changed_area).is_greater_than(0.01)
        assert_that(min(b[1] for b in result.changed_boxes)).is_greater_than(1100)
    ivory = page.point(
        [round(v * k / 255) for k in (244, 240, 228) for v in range(256)]
    )
    edit = ivory.copy()
    ImageDraw.Draw(edit).text((300, 1100), "PAID", "cyan", ImageFont.load_default(150))
    assert_that(_m(ivory, _jpeg(edit, 40)).changed_area).is_greater_than(0.0)
    for size in (150, 250):
        edit = _levels(page, 0.9, 0)
        ImageDraw.Draw(edit).text(
            (300, 1100), "PAID", "red", ImageFont.load_default(size)
        )
        assert_that(_m(page, edit).changed_area).is_greater_than(0.0)


def test_coherent_edits_survive_noise_rejection() -> None:
    """A subtle shift across a region and a faint watermark are real changes."""
    src = _family_picture(1)
    for delta in ((25, 25, 25), (40, 0, -40)):
        pixels = np.asarray(src, dtype=int)
        pixels[:, :320] += delta
        edit = Image.fromarray(pixels.clip(0, 255).astype("u1"))
        assert_that(_m(src, edit).changed_area).is_greater_than(0.3)
    mask = Image.new("L", src.size)
    ImageDraw.Draw(mask).text((96, 192), "SAMPLE", 25, ImageFont.load_default(115))
    edit = src.copy()
    edit.paste("white", (0, 0), mask)
    assert_that(_m(src, edit).changed_area).is_greater_than(0.0)


def test_rim_and_isoluminant_patch() -> None:
    """Check the very edge and a change visible only in chroma."""
    src = _family_picture(1)
    edit = src.copy()
    edit.paste("red", (0, 0, 640, 2))
    rim = _m(src, edit)
    assert_that(rim.changed_area).is_greater_than(0.001)
    assert_that(rim.changed_boxes[0][3]).is_less_than_or_equal_to(4)
    pixels = np.asarray(src, dtype=int)
    pixels[:, -16:] += (40, 0, -40)
    strip = Image.fromarray(pixels.clip(0, 255).astype("u1"))
    assert_that(_m(src, strip).changed_area).is_greater_than(0.0)
    src.paste((76, 76, 76), (0, 0, 64, 64))
    edit = src.copy()
    edit.paste("red", (28, 28, 34, 34))
    assert_that(_m(src, edit).changed_area).is_greater_than(0.0)


def test_toned_copy_with_a_local_outlier() -> None:
    """Even a large patch must leave the global fit accurate elsewhere."""
    src = _family_picture(1)
    edit = _levels(src, 0.7, 0)
    edit.paste("blue", (30, 30, 280, 155))
    result = _m(src, edit)
    assert_that(result.changed_area).is_close_to(0.102, 0.01)
    if result.tone_map is None:
        raise AssertionError("missing tone map")
    assert_that(result.tone_map.fit_error).is_less_than(0.003)


def test_coarse_residual_ignores_recompression_and_global_colour() -> None:
    """Compression, resizing, clipped brightness and warm contrast leave no edits."""
    src = _family_picture(9)
    warm = [
        round(((v - 128) * 1.2 + 128) * k) for k in (1.05, 1, 0.88) for v in range(256)
    ]
    for copy in (
        _jpeg(src, 50),
        _jpeg(src.resize((160, 120)), 70),
        src.point(warm),
        *(_levels(src, gain, 0) for gain in (0.6, 1.25, 1.6)),
    ):
        assert_that(_m(src, copy).changed_area).is_equal_to(0.0)
    framed = ImageOps.expand(src, 130, "white")
    assert_that(_m(framed, ImageOps.grayscale(framed)).changed_area).is_equal_to(0.0)
