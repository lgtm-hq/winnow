"""The generated copies are what their recipes say (#406).

Nothing here uses a comparator, a tier function or a perceptual hash: the files are
opened with Pillow and checked against the geometry in the manifest.
"""

from __future__ import annotations

import hashlib
import sys
from math import prod
from pathlib import Path
from typing import Final

import pytest
from assertpy import assert_that
from PIL import ExifTags, Image, ImageChops, ImageOps, ImageStat

from scripts import relationship_cases as generator
from scripts.relationship_rows import Expected, Step
from tests.relationship_support import GeneratedCases, case_params
from winnow._image_open import _load_heif_decoder
from winnow.models.relations import ComparisonStatus, RelationTier

_HERE: Final = generator.Capabilities.detect()
_PIXELS: Final = {
    "issue-403/source.png": "9793bf4c097f327c85b413a22f4d1f49",
    "family-1/source.png": "2c77294ceda0ed4dc580eea6c7cd5362",
    "family-2/source.png": "39f60f72db49d81280e709d89431ecb0",
}
"""BLAKE2 digest of what each source shows, the same on every platform."""

_NOISE: Final = 70
"""Mean change that shows an edit in a 16-pixel block of a lossy or resized copy.
Encoding reaches about 40 here, and the red patch 118 or more."""

_NUDGE: Final = 3
"""Pixels by which a wrong place in the manifest would be noticed at least."""

_PAIRS: Final = ("family-1/unrelated-to-family-2", "pages/other-text")
"""Two drawn pictures each; neither is made from the other."""

_EXACT: Final = (RelationTier.IDENTICAL_BYTES, RelationTier.IDENTICAL_CONTENT)


def _displayed(path: Path) -> Image.Image:
    """Decode a still picture and turn it the way a viewer shows it."""
    with Image.open(path) as opened:
        assert_that(getattr(opened, "n_frames", 1)).is_equal_to(1)
        assert_that(opened.mode).is_equal_to("RGB")
        opened.load()
        return ImageOps.exif_transpose(opened)


def _difference(first: Image.Image, second: Image.Image) -> float:
    """Return the mean absolute difference of two pictures, from 0 to 255."""
    means = ImageStat.Stat(ImageChops.difference(first, second)).mean
    return float(sum(means) / len(means))


def test_manifest_is_reproducible(relationship_cases: GeneratedCases) -> None:
    """Another process plans the manifest that was written.

    Args:
        relationship_cases: The generated pictures.
    """
    again = generator.plan_relationship_cases(
        capabilities=_HERE,
    )

    assert_that(again).is_equal_to(relationship_cases.manifest)
    assert_that({case.case_id for case in again.cases}).is_length(len(again.cases))


@pytest.mark.parametrize("path", _PIXELS)
def test_sources_look_the_same_on_every_platform(
    relationship_cases: GeneratedCases,
    path: str,
) -> None:
    """The drawn samples do not depend on the platform.

    Args:
        relationship_cases: The generated pictures.
        path: The source.
    """
    picture = _displayed(relationship_cases.directory / path)

    digest = hashlib.blake2b(picture.tobytes(), digest_size=16).hexdigest()
    assert_that(digest).is_equal_to(_PIXELS[path])


def _fixed(tier: RelationTier) -> Expected:
    """Expect one tier: a match has one, and nothing else does."""
    return Expected(status=ComparisonStatus.MATCH, tier=tier)


@pytest.mark.parametrize("case_id", [*case_params(), *_PAIRS])
def test_expectation_follows_from_the_files_and_the_geometry(
    relationship_cases: GeneratedCases,
    case_id: str,
) -> None:
    """The published rule gives the row's answer, from files and checked geometry.

    Coverage above 0.95 or below 0.6 is clear of any sensible bound. In between, and
    for a changed area, only a profile can tell.

    Args:
        relationship_cases: The generated pictures.
        case_id: The case.
    """
    case, source, derived = relationship_cases.files(case_id)
    first, second = _displayed(source), _displayed(derived)
    same_samples = (first.size, first.tobytes()) == (second.size, second.tobytes())
    same_icc = first.info.get("icc_profile") == second.info.get("icc_profile")
    truth, mapped = case.truth, case.truth.transform
    coverage = min(truth.coverage_source, truth.coverage_derived)
    by_coverage = Expected(bounds=("min_coverage",), never=_EXACT)
    not_a_copy = Expected(never=(*_EXACT, RelationTier.SAME_PICTURE))

    with Image.open(derived) as opened:
        tag = opened.getexif().get(0x0112)
    assert_that(tag).is_equal_to(case.orientation_tag)
    if mapped is None:
        corners = [(x, y) for x in range(0, 640, 80) for y in range(0, 480, 80)]
        blocks = [(x, y, x + 80, y + 80) for x, y in corners]
        nearest = min(_difference(first.crop(b), second.crop(b)) for b in blocks)
        nothing = Expected(status=ComparisonStatus.NO_MATCH, never=tuple(RelationTier))
        assert_that([truth.coverage_source, truth.coverage_derived]).is_equal_to(
            [0, 0],
        )
        assert_that(same_samples).is_false()
        allowed = [nothing if nearest > 20 else not_a_copy]
    elif source.read_bytes() == derived.read_bytes():
        allowed = [_fixed(RelationTier.IDENTICAL_BYTES)]
    elif same_samples and same_icc:
        allowed = [_fixed(RelationTier.IDENTICAL_CONTENT)]
    elif truth.structure == 0:
        allowed = [not_a_copy]
    elif coverage < 0.6 or not 0.99 < mapped.scale_x / mapped.scale_y < 1.01:
        allowed = [_fixed(RelationTier.SIMILAR)]
    elif truth.changed_area:
        allowed = [Expected(bounds=("max_changed_area",), never=_EXACT)]
    else:
        allowed = [by_coverage] if coverage < 1 else []
        allowed += [_fixed(RelationTier.SAME_PICTURE)] if coverage > 0.95 else []
    assert_that(allowed).contains(case.expected)


@pytest.mark.parametrize("case_id", case_params())
def test_metadata_is_kept_or_dropped_as_recorded(
    relationship_cases: GeneratedCases,
    case_id: str,
) -> None:
    """The source is a camera picture; the copy has what the manifest says.

    Args:
        relationship_cases: The generated pictures.
        case_id: The case.
    """
    case, source, derived = relationship_cases.files(case_id)
    found = []
    for path in (source, derived):
        with Image.open(path) as opened:
            exif = opened.getexif()
            camera = {
                **{tag: exif.get(tag) for tag in (0x010F, 0x0110)},
                **exif.get_ifd(ExifTags.IFD.Exif),
                **exif.get_ifd(ExifTags.IFD.GPSInfo),
            }
            values = {tag: str(value) for tag, value in camera.items() if value}
            found.append((values, exif.get(0x0112), opened.info.get("icc_profile")))
    (camera, turned, icc), (kept, tag, kept_icc) = found

    assert_that(camera).contains_key(0x010F, 0x0110, 0x9003, 0x9011, 1, 2, 3, 4)
    assert_that(turned).is_equal_to(1)
    assert_that(icc).is_not_none()
    assert_that(kept).is_equal_to(camera if case.metadata == "kept" else {})
    assert_that(tag).is_equal_to(case.orientation_tag)
    if case.truth.transform and case.truth.transform.orientation != 1:
        assert_that(tag).described_as("a turned copy without a tag").is_none()
    assert_that(kept_icc).is_equal_to(None if case.metadata == "none" else icc)


def _recoloured(step: Step, colour: bytes) -> tuple[float, ...]:
    """Work out what a tone step makes of a colour, without asking the generator."""
    red, green, blue = colour
    if step[0] == "fill":
        return tuple(float(value) for value in step[1:4])
    if step[0] == "levels":
        gain, offset = float(step[1]), float(step[2])
        new = [value * gain + offset for value in colour]
    elif step[0] == "greyscale":
        new = [0.299 * red + 0.587 * green + 0.114 * blue] * 3
    else:
        assert_that(step).is_equal_to(("sepia",))
        new = [
            0.393 * red + 0.769 * green + 0.189 * blue,
            0.349 * red + 0.686 * green + 0.168 * blue,
            0.272 * red + 0.534 * green + 0.131 * blue,
        ]
    return tuple(min(255.0, max(0.0, value)) for value in new)


@pytest.mark.parametrize("case_id", case_params())
def test_truth_describes_the_pictures(
    relationship_cases: GeneratedCases,
    case_id: str,
) -> None:
    """Placement, coverage, tone and changed area are measured again from the pixels.

    Args:
        relationship_cases: The generated pictures.
        case_id: The case.
    """
    case, source, derived = relationship_cases.files(case_id)
    first, second = _displayed(source), _displayed(derived)
    truth, tone = case.truth, case.truth.tone
    mapped = truth.transform or pytest.fail("a copy has a transform")
    first.getexif()[0x0112] = mapped.orientation
    turned = ImageOps.exif_transpose(first)
    size = (round(turned.width * mapped.scale_x), round(turned.height * mapped.scale_y))
    left, top = int(mapped.translate_x), int(mapped.translate_y)
    x, y = max(left, 0), max(top, 0)
    right, bottom = min(left + size[0], second.width), min(top + size[1], second.height)
    area = (right - x) * (bottom - y)
    placed = turned if size == turned.size else turned.resize(size)
    wanted = placed.crop((x - left, y - top, right - left, bottom - top))
    shown = second.crop((x, y, right, bottom))
    difference = ImageChops.difference(wanted, shown)
    lossless = size == turned.size and derived.suffix in (".png", ".tiff")

    assert_that(truth.coverage_source).is_close_to(area / prod(size), 1e-9)
    assert_that(truth.coverage_derived).is_close_to(area / prod(second.size), 1e-9)
    changed, box = 0, None
    if tone is not None:
        old, new = wanted.tobytes(), shown.tobytes()
        colours = {(old[i : i + 3], new[i : i + 3]) for i in range(0, len(old), 3)}
        worst = max(
            abs(meant - found)
            for before, after in colours
            for meant, found in zip(_recoloured(tone, before), after, strict=True)
        )
        assert_that(worst).is_less_than_or_equal_to(1.5)  # Sepia rounds three times.
    elif lossless:
        red, green, blue = difference.split()
        strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        changed, box = area - strongest.histogram()[0], difference.getbbox()
    else:
        blocks = (shown.width // 16, shown.height // 16)
        coarse = difference.resize(blocks, Image.Resampling.BOX)
        assert_that(max(coarse.tobytes())).is_less_than(_NOISE)
    assert_that(truth.changed_area).is_equal_to(changed / area)
    assert_that(truth.changed_box).is_equal_to(box)
    flat = max(ImageStat.Stat(shown).stddev) == 0
    assert_that(truth.structure).is_equal_to(0.0 if flat else None)
    if tone is None:
        for shift in ((_NUDGE, 0), (-_NUDGE, 0), (0, _NUDGE), (0, -_NUDGE)):
            nudged = _difference(wanted, ImageChops.offset(shown, *shift))
            assert_that(nudged).is_greater_than(1.5 * _difference(wanted, shown))


def test_missing_formats_are_reported_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine without the encoders plans every case, and says which it cannot make.

    Args:
        monkeypatch: Makes ``pillow-heif`` impossible to import.
    """
    monkeypatch.setitem(sys.modules, "pillow_heif", None)

    cases = generator.plan_relationship_cases(
        capabilities=generator.Capabilities(heic=False, webp=False),
    ).cases

    absent = {case.derived for case in cases if case.unavailable}
    needed = {case.derived for case in cases if case.requires}
    assert_that(absent).is_equal_to(needed).is_length(14)


@pytest.mark.parametrize(
    "limits",
    [
        generator.Limits(max_bytes=1000),
        generator.Limits(max_seconds=0),
        generator.Limits(max_pixels=1000),
    ],
    ids=["bytes", "seconds", "pixels"],
)
def test_generation_stops_at_a_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limits: generator.Limits,
) -> None:
    """Each limit ends the generation, which prepared its own HEIC encoder.

    Args:
        tmp_path: Receives what was written before.
        monkeypatch: Takes the HEIC encoder away, as in a fresh process.
        limits: The limits, one of them far too low.
    """
    monkeypatch.delitem(Image.SAVE, "HEIF", raising=False)
    _load_heif_decoder.cache_clear()

    with pytest.raises(generator.CaseLimitError):
        generator.generate_relationship_cases(
            tmp_path,
            capabilities=_HERE,
            limits=limits,
        )

    assert_that("HEIF" in Image.SAVE).is_equal_to(_HERE.heic)


def test_generation_refuses_a_used_directory_and_a_used_seed(tmp_path: Path) -> None:
    """Existing files are left alone, and a family is never its own negative.

    Args:
        tmp_path: A directory that is not empty.
    """
    (tmp_path / "mine.txt").write_text("keep")

    with pytest.raises(ValueError, match="empty"):
        generator.generate_relationship_cases(tmp_path, capabilities=_HERE)
    with pytest.raises(ValueError, match="seed"):
        generator.plan_relationship_cases(capabilities=_HERE, seeds=(2,))
    assert_that([path.name for path in tmp_path.iterdir()]).is_equal_to(["mine.txt"])
