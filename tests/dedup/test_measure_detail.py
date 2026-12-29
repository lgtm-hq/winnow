"""Small changes on receipts and high-resolution scans."""

from __future__ import annotations

import io
from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pytest
from assertpy import assert_that
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from scripts.relationship_cases import _family_picture, _page
from winnow.dedup import measure
from winnow.dedup.measure import measure_picture_pair


def _invoice(digit: int, size: int = 32) -> Image.Image:
    """Render a scanned page with a single variable amount."""
    page = Image.new("RGB", (2480, 3508), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size)
    for i in range(30):
        amount = digit if i == 5 else 1
        line = f"Item {i:02d}  Supply alpha-{i:02d}   Amount {amount}{i:02d}3.50 EUR"
        draw.text((248, 292 + i * int(size * 1.8)), line, font=font, fill="black")
    return page


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    """Recompress and decode in memory."""
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@pytest.mark.parametrize(
    ("a_digit", "b_digit", "size", "quality"),
    [(8, 9, 32, None), (5, 6, 24, 50), (1, 7, 42, 95)],
    ids=["scan", "small-low-quality", "large-high-quality"],
)
def test_changed_digit_in_a_scan(
    a_digit: int, b_digit: int, size: int, quality: int | None
) -> None:
    """Both orders locate the changed amount in the sixth row of a scan."""
    a, b = _invoice(a_digit, size), _invoice(b_digit, size)
    if quality:
        a, b = _jpeg(a, quality), _jpeg(b, quality)
    result = measure_picture_pair(a, b)
    reverse = measure_picture_pair(b, a)
    assert_that(result.changed_area).is_greater_than(0)
    assert_that(result.changed_area_unmapped).is_greater_than(0)
    assert_that(result.changed_boxes).is_not_empty()
    assert_that(reverse.changed_area).is_equal_to(result.changed_area)
    assert_that(reverse.changed_area_unmapped).is_equal_to(result.changed_area_unmapped)
    assert_that(reverse.changed_boxes).is_equal_to(result.changed_boxes)
    y = 292 + 5 * int(size * 1.8)
    for _, top, _, bottom in result.changed_boxes:
        assert_that(top).is_between(y, y + size)
        assert_that(bottom).is_between(y, y + size + 2)


@pytest.mark.parametrize("size", [24, 32, 42])
def test_digit_strokes_survive_recompression(size: int) -> None:
    """Exercise all 45 pairs on grid-aligned patches without 45 full decodes."""
    # Keep both the JPEG and 4x4 component grids in phase with the full page.
    x, y = {24: (608, 480), 32: (720, 544), 42: (880, 640)}[size]
    core = (0, 0, 144, 112)
    digits = [_invoice(i, size).crop((x, y, x + 144, y + 112)) for i in range(10)]
    for quality in (50, 75, 95):
        patches = [np.asarray(_jpeg(p, quality).convert("L")) for p in digits]
        for a, b in combinations(patches, 2):
            count, boxes = measure._strokes(a, b, core)
            assert_that(count).is_greater_than_or_equal_to(10)
            assert_that(boxes).is_not_empty()


def test_detail_at_tile_corner_counts_once() -> None:
    """The halo supplies support across four tiles without inflating the area."""
    a = Image.new("RGB", (1100, 1100), "white")
    b = a.copy()
    b.paste("black", (510, 510, 514, 514))
    box = (0.0, 0.0, 1100.0, 1100.0)
    mapping = [np.tile(np.linspace(0, 1, 17), (3, 1)), np.eye(3), np.zeros(3)]
    count, raw, boxes = measure._detail_changes(a, b, box, box, a.size, mapping)
    expected, _ = measure._strokes(
        np.asarray(a.convert("L")), np.asarray(b.convert("L")), (0, 0, 1100, 1100)
    )
    assert_that(expected).is_greater_than(0)
    assert_that((count, raw)).is_equal_to((expected, expected))
    assert_that(boxes).is_length(4)
    for x, y, right, bottom in boxes:
        assert_that(x).is_between(509, 512)
        assert_that(y).is_between(509, 512)
        assert_that(right).is_between(512, 515)
        assert_that(bottom).is_between(512, 515)


def test_scan_copies_remain_clean() -> None:
    """The second pass tolerates compression, shrinkage and an odd crop."""
    a = _invoice(1)
    for copy in (
        _jpeg(_jpeg(a, 95), 40),
        a.resize((1240, 1754)),
        a.resize((826, 1169)),
        a.crop((13, 29, 2433, 3473)),
        a.transpose(Image.Transpose.ROTATE_90),
    ):
        result = measure_picture_pair(a, copy)
        assert_that((result.changed_area, result.changed_area_unmapped)).is_equal_to(
            (0.0, 0.0)
        )
        assert_that(result.changed_boxes).is_empty()


def test_sharpening_and_integer_shift_preserve_detail() -> None:
    """Sharp edges in the generated image remain clean in both comparisons."""
    a = _family_picture(9).resize((4000, 3000))
    for b in (a.filter(ImageFilter.UnsharpMask()), ImageChops.offset(a, 1, 1)):
        got = measure_picture_pair(a, b)
        assert_that((got.changed_area, got.changed_area_unmapped)).is_equal_to((0, 0))
    patch = np.asarray(_invoice(8).crop((320, 320, 864, 864)).convert("L"))
    assert_that(
        measure._local_shift(patch, np.roll(patch, (4, -3), (0, 1)))
    ).is_equal_to((4, -3))


def test_check_every_size_but_skip_after_a_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a small, unscaled pair needs the separate stroke test."""
    detail = Mock(wraps=measure._detail_changes)
    monkeypatch.setattr(measure, "_detail_changes", detail)
    large = _family_picture(9).resize((2048, 1536))
    small = large.resize((1024, 768))
    assert_that(measure_picture_pair(small, large).changed_area).is_equal_to(0.0)
    detail.assert_called_once()
    edited = large.copy()
    edited.paste("red", (700, 500, 800, 600))
    assert_that(measure_picture_pair(large, edited).changed_area).is_greater_than(0)
    detail.assert_called_once()


@pytest.mark.parametrize("total", ["13.00", "12.80"])
def test_single_digit_on_receipt(total: str) -> None:
    """The two-line receipt must retain even one changed digit."""
    a, b = (_page("Receipt", "Total " + value) for value in ("12.00", total))
    result = measure_picture_pair(a, b)
    assert_that(result.changed_area).is_greater_than(0)
    assert_that(result.changed_area_unmapped).is_greater_than(0)
    assert_that(result.changed_boxes).is_not_empty()


def _small_page(width: int, height: int, digit: int) -> Image.Image:
    """Place a small total at the foot of a generated invoice."""
    page = Image.new("RGB", (width, height), "white")
    draw, font = ImageDraw.Draw(page), ImageFont.load_default(13)
    for i in range(int(height * 0.8 / (13 * 1.6))):
        line = (
            f"Item {i:02d}  widget part {i*7919%997:03d}   "
            f"qty {i%7+1}   {i*37%90+10}.50"
        )
        draw.text((width * 0.08, height * 0.06 + i * 13 * 1.6), line, "black", font)
    draw.text((width * 0.08, height * 0.9), f"Total 1{digit}00.00", "black", font)
    return page


@pytest.mark.parametrize(
    ("width", "height"), [(794, 1123), (827, 1169)], ids=["96dpi", "100dpi"]
)
def test_small_total_on_a4(width: int, height: int) -> None:
    """The amount 1200.00 becoming 1300.00 is an edit on a low-resolution scan."""
    a, b = (_small_page(width, height, d) for d in (2, 3))
    result = measure_picture_pair(a, b)
    assert_that(result.changed_area).is_greater_than(0)
    assert_that(result.changed_area_unmapped).is_greater_than(0)
    assert_that(result.changed_boxes[0][1]).is_close_to(height * 0.9, 14)


@pytest.mark.parametrize("ink", ["black", "#787878", "blue"])
def test_minimum_text_size(ink: str) -> None:
    """All pairs of 12 px digits survive even JPEG 50 in all three inks."""
    patches = []
    for digit in range(10):
        patch = Image.new("RGB", (128, 48), "white")
        ImageDraw.Draw(patch).text(
            (16, 16), f"Total 1{digit}00.00", ink, ImageFont.load_default(12)
        )
        patches.append(patch)
    for quality in (None, 95, 85, 75, 50):
        images = [_jpeg(p, quality) if quality else p for p in patches]
        lumas = [np.asarray(p.convert("L")) for p in images]
        for a, b in combinations(lumas, 2):
            count, boxes = measure._strokes(a, b, (0, 0, 128, 48), finer=False)
            assert_that(count).is_greater_than_or_equal_to(3)
            assert_that(boxes).is_not_empty()


def test_noise_around_thin_strokes_is_not_a_new_digit() -> None:
    """Sparse receipts, fine lines and resampled text keep zero area."""
    receipt = _page("Receipt", "Total 12.00")
    invoice = _small_page(800, 1000, 2)
    draw = ImageDraw.Draw(invoice)
    for y in range(30, 950, 46):
        draw.line((15, y, 770, y), fill="black")
    for a, b in (
        (receipt, _jpeg(receipt, 50)),
        (receipt, ImageChops.offset(receipt, 1, 1)),
        (receipt, receipt.resize((640, 800)).resize(receipt.size)),
        (invoice, _jpeg(_jpeg(invoice, 85), 50)),
    ):
        result = measure_picture_pair(a, b)
        assert_that((result.changed_area, result.changed_area_unmapped)).is_equal_to(
            (0.0, 0.0)
        )
        assert_that(result.changed_boxes).is_empty()


@pytest.mark.parametrize("rows", [1, 4, 12, 40, 48])
def test_changed_rows_do_not_mask_each_other(rows: int) -> None:
    """Changing amounts on as many as all 48 rows still locates every edit."""
    a, b = Image.new("RGB", (800, 1000), "white"), Image.new(
        "RGB", (800, 1000), "white"
    )
    font = ImageFont.load_default(12)
    for page, digit in ((a, 2), (b, 3)):
        draw = ImageDraw.Draw(page)
        for i in range(48):
            y = 20 + i * 20
            draw.text(
                (60, y), f"Item {i:02d} widget part {i*7919%997:03d}", "black", font
            )
            draw.text((420, y), f"1{digit if i < rows else 2}.50", "black", font)
    result = measure_picture_pair(a, b)
    assert_that(result.changed_area).is_greater_than(0)
    assert_that(result.changed_area_unmapped).is_greater_than(0)
    for i in range(rows):
        y = 20 + i * 20
        assert_that(any(y <= box[1] < y + 14 for box in result.changed_boxes)).is_true()


def test_serif_digit_with_a_different_advance() -> None:
    """A proportional digit can shift the rest of the amount by one pixel."""
    a = _small_page(800, 1000, 0)
    b = a.copy()
    # Pillow bundles Courier Bold, a slab serif. Offset the suffix explicitly
    # to simulate the different widths of proportional zero and six.
    for page, digit, advance in ((a, "0", 0), (b, "6", 1)):
        line = Image.new("RGB", (56, 12), "white")
        draw = ImageDraw.Draw(line)
        font = ImageFont.load_default_imagefont()
        draw.text((0, 0), "1" + digit, "black", font)
        draw.text((12 + advance, 0), "00.00", "black", font)
        page.paste(line.resize((112, 24)), (300, 900))
    result = measure_picture_pair(a, b)
    assert_that(result.changed_area).is_greater_than(0)
    assert_that(result.changed_area_unmapped).is_greater_than(0)


@pytest.mark.parametrize("blur", [0.0, 0.5])
def test_specked_crop_preserves_details(blur: float) -> None:
    """A small scale error must not turn specks into new marks near a crop edge."""
    a = _invoice(2, 42)
    draw, rng = ImageDraw.Draw(a), np.random.default_rng(1)
    for _ in range(80):
        x, y = int(rng.integers(a.width)), int(rng.integers(a.height))
        k = int(rng.integers(0, 3))
        draw.ellipse((x, y, x + k, y + k), fill="#333")
    if blur:
        a = a.filter(ImageFilter.GaussianBlur(blur))
    b = _jpeg(a.crop((7, 5, a.width - 9, a.height - 11)), 85)
    for first, second in ((a, b), (b, a)):
        result = measure_picture_pair(first, second)
        assert_that((result.changed_area, result.changed_area_unmapped)).is_equal_to(
            (0.0, 0.0)
        )
        assert_that(result.changed_boxes).is_empty()


def test_isolated_stroke_contrast_boundary() -> None:
    """A short stroke needs more than 70 levels against a clean background."""
    a = np.full((32, 32), 255, dtype="u1")
    for contrast in (70, 71):
        b = a.copy()
        b[14:18, 14:18] -= contrast
        count, _ = measure._strokes(a, b, (0, 0, 32, 32), finer=False)
        assert_that(count).is_equal_to(0 if contrast == 70 else 16)


@pytest.mark.parametrize(
    ("noise", "finer", "limit"),
    [(2, False, 70), (6, False, 96), (20, False, 208), (20, True, 102)],
    ids=["floor", "sixteen-times", "cap", "broad"],
)
def test_noise_limits(noise: int, finer: bool, limit: int) -> None:
    """Noise on shared edges raises the limit up to a cap. Broad strokes keep 102."""
    a = np.full((64, 64), 255, dtype="u1")
    a[:, :24:4] = a[:, 1:24:4] = 100
    b = a.copy()
    b[:, :24] -= noise
    for contrast in (limit, limit + 1):
        b[30:36, 40:46] = 255 - contrast
        count, _ = measure._strokes(a, b, (0, 0, 64, 64), finer=finer)
        assert_that(count > 0).is_equal_to(contrast > limit)


def test_crop_with_a_slightly_smaller_scale() -> None:
    """A whole-pixel shift may not replace a real scale of 0.2 percent less."""
    a = _small_page(827, 1169, 3)
    b = a.crop((0, 40, 827, 1169)).resize((826, 1127), Image.Resampling.LANCZOS)
    result = measure_picture_pair(a, b)
    assert_that((result.changed_area, result.changed_area_unmapped)).is_equal_to(
        (0.0, 0.0)
    )


def test_luma_seed_boundary() -> None:
    """A thin stripe straddles the 0.18 seed after the 3x3 binomial blur."""
    a = np.full((32, 32, 3), 160, dtype="f4")
    # The opposite shoulders keep the 5x5 response below its own seed.
    for shoulder in (47, 46):
        b = a.copy()
        b[15:18] += shoulder
        b[16] -= shoulder + 138
        count, _ = measure._changed_regions(a / 255, b / 255)
        assert_that(count > 0).is_equal_to(shoulder == 46)


@pytest.mark.parametrize("shift", [1, 2])
def test_local_speck_registration(shift: int) -> None:
    """A speck can drift a pixel or two even after aligning the nearby text."""
    a = _small_page(1600, 2000, 0)
    b = a.copy()
    for page, offset in ((a, 0), (b, shift)):
        page.paste("#333", (400 + offset, 215, 403 + offset, 218))
    # Exercise the fine grid directly too. On a smaller page a two-pixel
    # displacement can already trigger the first pass.
    patches = [np.asarray(p.crop((320, 160, 480, 320)).convert("L")) for p in (a, b)]
    assert_that(measure._strokes(patches[0], patches[1], (0, 0, 160, 160))).is_equal_to(
        (0, [])
    )
    result = measure_picture_pair(a, b)
    assert_that((result.changed_area, result.changed_area_unmapped)).is_equal_to(
        (0.0, 0.0)
    )
