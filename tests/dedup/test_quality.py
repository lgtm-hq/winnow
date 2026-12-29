"""Tests for the duplicate quality comparator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import Image, ImageCms, ImageOps

from tests.dedup.test_compare import _scan
from tests.hash.orientation_support import upright_picture
from tests.media.readers.test_exif import _rational
from winnow._image_open import register_heif_decoder
from winnow.dedup import suggest_best
from winnow.dedup.quality import (
    QualityComparator,
    QualityWeights,
)
from winnow.exceptions import DuplicateError
from winnow.media.evidence import collect_evidence
from winnow.media.readers import ExifReader
from winnow.models import CopyEvidence
from winnow.models.duplicates import DuplicateGroup
from winnow.models.evidence import snapshot_fingerprint
from winnow.models.media import MediaFile, MediaMetadata, MediaType

_CREATED = datetime(2021, 6, 1, 12, 0, 0)


def _media(
    path: str,
    *,
    width: int | None = None,
    height: int | None = None,
    size_bytes: int = 0,
    bitrate: int | None = None,
    media_type: MediaType = MediaType.IMAGE,
    image_format: str | None = None,
) -> MediaFile:
    """Build a ``MediaFile`` for comparator tests.

    Args:
        path: File path string.
        width: Optional pixel width.
        height: Optional pixel height.
        size_bytes: File size in bytes.
        bitrate: Optional media bitrate.
        media_type: Media type of the file.
        image_format: Optional image format label.

    Returns:
        A media file with the requested metadata.
    """
    return MediaFile(
        path=Path(path),
        media_type=media_type,
        creation_date=_CREATED,
        extension=Path(path).suffix.lstrip("."),
        size_bytes=size_bytes,
        metadata=MediaMetadata(
            width=width,
            height=height,
            bitrate=bitrate,
            image_format=image_format,
        ),
    )


def test_rank_orders_higher_quality_first() -> None:
    """A larger, higher-resolution copy ranks ahead of a smaller one."""
    comparator = QualityComparator(compute_sharpness=False)

    ranked = comparator.rank(
        [
            _media("/low.jpg", width=100, height=100, size_bytes=1_000),
            _media("/high.jpg", width=1_000, height=1_000, size_bytes=50_000),
        ],
    )

    assert_that([item.media.path for item in ranked]).is_equal_to(
        [Path("/high.jpg"), Path("/low.jpg")],
    )
    assert_that([item.rank for item in ranked]).is_equal_to([1, 2])


def test_weights_select_the_favored_dimension() -> None:
    """Weighting a single dimension makes it decide the ranking."""
    sharp_resolution = _media("/res.jpg", width=4_000, height=3_000, size_bytes=10)
    big_file = _media("/size.jpg", width=10, height=10, size_bytes=9_000_000)

    resolution_first = QualityComparator(
        weights=QualityWeights(resolution=1, file_size=0, sharpness=0, bitrate=0),
        compute_sharpness=False,
    ).select_best([sharp_resolution, big_file])
    size_first = QualityComparator(
        weights=QualityWeights(resolution=0, file_size=1, sharpness=0, bitrate=0),
        compute_sharpness=False,
    ).select_best([sharp_resolution, big_file])

    assert_that(resolution_first.path).is_equal_to(Path("/res.jpg"))
    assert_that(size_first.path).is_equal_to(Path("/size.jpg"))


def test_composite_score_is_normalized_between_zero_and_one() -> None:
    """The best copy scores 1.0 when it maximizes every weighted dimension."""
    comparator = QualityComparator(
        weights=QualityWeights(resolution=1, file_size=1, sharpness=0, bitrate=1),
        compute_sharpness=False,
    )

    ranked = comparator.rank(
        [
            _media("/best.jpg", width=100, height=100, size_bytes=100, bitrate=100),
            _media("/worst.jpg", width=10, height=10, size_bytes=10, bitrate=10),
        ],
    )

    assert_that(ranked[0].score.composite_score).is_equal_to(1.0)
    assert_that(ranked[1].score.composite_score).is_greater_than(0.0)
    assert_that(ranked[1].score.composite_score).is_less_than(1.0)


def test_score_populates_quality_fields_from_metadata() -> None:
    """A computed score mirrors resolution and metadata from the media file."""
    comparator = QualityComparator(compute_sharpness=False)

    ranked = comparator.rank(
        [_media("/only.jpg", width=800, height=600, image_format="JPEG")],
    )
    score = ranked[0].score

    assert_that(score.resolution).is_equal_to(480_000)
    assert_that(score.width).is_equal_to(800)
    assert_that(score.height).is_equal_to(600)
    assert_that(score.image_format).is_equal_to("JPEG")
    assert_that(score.creation_date).is_equal_to(_CREATED)


def test_injected_sharpness_provider_influences_ranking() -> None:
    """A sharper image outranks a blurrier one when only sharpness is weighted."""
    sharpness_by_path = {Path("/sharp.jpg"): 900.0, Path("/blurry.jpg"): 5.0}
    comparator = QualityComparator(
        weights=QualityWeights(resolution=0, file_size=0, sharpness=1, bitrate=0),
        sharpness_provider=lambda path: sharpness_by_path[path],
    )

    best = comparator.select_best(
        [
            _media("/sharp.jpg", width=100, height=100),
            _media("/blurry.jpg", width=100, height=100),
        ],
    )

    assert_that(best.path).is_equal_to(Path("/sharp.jpg"))


def test_sharpness_ignored_for_non_image_media() -> None:
    """Non-image media never invoke the sharpness provider."""

    def _fail(path: Path) -> float | None:
        raise AssertionError(f"sharpness should not be measured for {path}")

    comparator = QualityComparator(sharpness_provider=_fail)

    ranked = comparator.rank(
        [_media("/clip.mp4", size_bytes=10, media_type=MediaType.VIDEO)],
    )

    assert_that(ranked[0].score.quality_metric).is_equal_to(0.0)


def test_rank_group_sets_target_path_and_ranks_members() -> None:
    """Ranking a group marks the best copy as the target path."""
    comparator = QualityComparator(compute_sharpness=False)
    low = _media("/low.jpg", width=100, height=100, size_bytes=1_000)
    high = _media("/high.jpg", width=900, height=900, size_bytes=90_000)
    group = DuplicateGroup(group_number=1, media_type=MediaType.IMAGE)
    group.add_file(low.path)
    group.add_file(high.path)

    ranked = comparator.rank_group(
        group,
        {low.path: low, high.path: high},
    )

    assert_that(group.target_path).is_equal_to(Path("/high.jpg"))
    assert_that(ranked[0].media.path).is_equal_to(Path("/high.jpg"))


def test_rank_group_can_skip_target_path_assignment() -> None:
    """Target-path assignment is optional."""
    comparator = QualityComparator(compute_sharpness=False)
    media = _media("/a.jpg", width=10, height=10)
    other = _media("/b.jpg", width=20, height=20)
    group = DuplicateGroup(group_number=1, media_type=MediaType.IMAGE)
    group.add_file(media.path)
    group.add_file(other.path)

    comparator.rank_group(
        group,
        {media.path: media, other.path: other},
        set_target_path=False,
    )

    assert_that(group.target_path).is_none()


def test_rank_group_rejects_missing_media() -> None:
    """A group member without a media file raises an error."""
    comparator = QualityComparator(compute_sharpness=False)
    group = DuplicateGroup(group_number=1, media_type=MediaType.IMAGE)
    group.add_file(Path("/missing.jpg"))
    group.add_file(Path("/present.jpg"))
    present = _media("/present.jpg", width=10, height=10)

    with pytest.raises(DuplicateError, match="missing media file"):
        comparator.rank_group(group, {present.path: present})


def test_rank_group_rejects_empty_group() -> None:
    """An empty duplicate group cannot be ranked."""
    comparator = QualityComparator(compute_sharpness=False)
    group = DuplicateGroup(group_number=1, media_type=MediaType.IMAGE)

    with pytest.raises(DuplicateError, match="empty duplicate group"):
        comparator.rank_group(group, {})


def test_rank_rejects_empty_input() -> None:
    """Ranking an empty set of media files raises an error."""
    comparator = QualityComparator(compute_sharpness=False)

    with pytest.raises(DuplicateError, match="empty set"):
        comparator.rank([])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"resolution": -1.0}, "non-negative"),
        (
            {"resolution": 0.0, "file_size": 0.0, "sharpness": 0.0, "bitrate": 0.0},
            "must be positive",
        ),
    ],
    ids=["negative", "all_zero"],
)
def test_invalid_weights_are_rejected(
    kwargs: dict[str, float],
    match: str,
) -> None:
    """Weight validation happens on construction of ``QualityWeights``."""
    with pytest.raises(DuplicateError, match=match):
        QualityWeights(**kwargs)


@pytest.mark.parametrize("case", "upscale message noisy lossless".split())
def test_upscaled_stripped_copy_never_beats_original(tmp_path: Path, case: str) -> None:
    """The camera and date survive on the source despite larger or sharper copies."""
    src, dst = tmp_path / "source.jpg", tmp_path / "export"
    upright_picture().save(src, quality=85, exif=_tags("Canon", "EOS"))
    with Image.open(src) as im:
        im.info.clear()
        if case == "lossless":
            im.save(dst, "PNG")
        elif case == "message":
            im.resize((320, 240)).save(dst, "JPEG", quality=50)
        else:
            large = im.resize((1280, 960), Image.Resampling.BICUBIC)
            if case == "noisy":
                for x in range(0, 1280, 8):
                    large.putpixel((x, x % 960), (0, 0, 0))
            large.save(dst, "JPEG", quality=98)
    assert_that(_check([src, dst], True, "camera")).is_equal_to(3)


def _tags(make: str, model: str) -> Image.Exif:
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = make, model
    exif[0x8769] = {0x9003: "2019:07:04 10:10:10"}
    return exif


def _check(paths: list[Path], keep: bool, why: str, *, tie: bool = False) -> int:
    data = [collect_evidence(p, readers=[ExifReader()]) for p in paths]
    ids = [str(snapshot_fingerprint(e.snapshot)) for e in data]
    reads = [CopyEvidence(evidence=e, metadata_read=True) for e in data]
    d = suggest_best(ids, relations=_scan(paths), observations=reads)
    expected = (ids[0],) if keep else ()
    assert_that(d.preferred_ids).is_equal_to(tuple(sorted(ids)) if tie else expected)
    if keep:
        assert_that(d.rule_results[0].rule).is_equal_to("provenance")
    assert_that(" ".join(r.reason for r in d.rule_results).lower()).contains(why)
    return len(d.observation_ids)


@pytest.mark.parametrize(
    "case", "edit software date heic gps alpha half-alpha profile black white".split()
)
def test_export(tmp_path: Path, case: str) -> None:
    """An editor can add data to a derivative without making it preferable."""
    register_heif_decoder()
    src, dst = tmp_path / "source", tmp_path / "export"
    exif = _tags("Fable", "One")
    if case == "gps":
        clock = tuple(_rational(i, 1) for i in [8, 10, 10])
        exif[0x8825] = {29: "2019:07:04", 7: clock}
    tags = b"" if case == "date" else exif.tobytes()
    upright_picture().save(src, "HEIF" if case == "heic" else "JPEG", exif=tags)
    with Image.open(src) as im:
        out = im.copy() if case in ("alpha", "gps", "heic") else im.resize((320, 240))
    out.info.clear()
    keep = case in ("heic", "gps", "software")
    if keep:
        exif = Image.Exif()
    why = "camera"
    if case == "date":
        del exif[0x010F], exif[0x0110]
        why = "smaller"
    elif case in ("edit", "software"):
        exif[0x0131], why = "Editor", "software"
    elif "alpha" in case:
        out.putalpha(255)
        why = "alpha"
    elif case == "profile":
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        out.info["icc_profile"], why = profile.tobytes(), "icc"
    elif case in ("black", "white"):
        out, why = ImageOps.expand(out, (0, 24), case), "only similar"
    fmt = "JPEG" if case == "heic" else "PNG"
    out.save(dst, fmt, exif=exif.tobytes() if exif else b"")
    count = _check([src, dst], keep, why, tie=case == "alpha")
    if case == "gps":
        assert_that(count).is_equal_to(4)
    if case == "edit":
        third = tmp_path / "third.png"
        out.save(third)
        _check([src, dst, third], False, why)


@pytest.mark.parametrize("tag", ["date", "identifier", "camera"])
@pytest.mark.parametrize("scale", [1, 2])
def test_added_tag(tmp_path: Path, tag: str, scale: int) -> None:
    """Adding isolated metadata cannot make a same-size or enlarged copy win."""
    src, dst = tmp_path / "source.jpg", tmp_path / "export.png"
    upright_picture().save(src)
    tags = _tags("Fable", "One")
    if tag == "date":
        del tags[0x010F], tags[0x0110]
    elif tag == "identifier":
        tags = Image.Exif()
        tags[0x8769] = {0xA420: "a" * 32}
    else:
        del tags[0x8769]
    with Image.open(src) as im:
        im.resize((640 * scale, 480 * scale)).save(dst, exif=tags)
    _check([src, dst], False, "more metadata")


@pytest.mark.parametrize("case", ["icc", "alpha", "crop"])
def test_stripped_export(tmp_path: Path, case: str) -> None:
    """An export descriptor does not block the camera source, a crop does."""
    src, dst = tmp_path / "camera.jpg", tmp_path / "copy.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    upright_picture().save(src, exif=_tags("Fable", "One"), icc_profile=profile)
    paths = [src, dst]
    with Image.open(src) as im:
        im.info.clear()
        if case == "alpha":
            im.putalpha(255)
        im.save(dst)
        if case == "crop":
            paths.append(tmp_path / "crop.png")
            im.crop((100, 50, 580, 420)).save(paths[-1])
    _check(paths, case != "crop", "only similar" if case == "crop" else case)
