"""Tests for orientation normalization before images are compared."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Final

import pytest
from assertpy import assert_that
from loguru import logger
from PIL import ExifTags, Image, ImageChops, ImageOps, PngImagePlugin

from tests.hash.orientation_support import (
    ORIENTATION_TAG,
    orientation_exif,
    store_with_orientation,
    upright_picture,
)
from winnow.hash import ImageHasher, OrientationStatus, normalize_orientation
from winnow.media.image import heif_encoding_supported

_ORIENTATIONS: Final[range] = range(1, 9)
_LOSSY_MEAN_ERROR: Final[float] = 6.0
_needs_heif_encoder = pytest.mark.skipif(
    not heif_encoding_supported(),
    reason="pillow-heif HEIF encoder unavailable",
)


def _mean_error(first: Image.Image, second: Image.Image) -> float:
    """Return the mean absolute sample difference of two same-sized pictures.

    Args:
        first: First picture.
        second: Second picture.

    Returns:
        Mean difference per RGB sample, 0 to 255.
    """
    assert_that(first.size).is_equal_to(second.size)
    difference = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
    histogram = difference.histogram()
    total = sum(count * (index % 256) for index, count in enumerate(histogram))
    mean: float = total / (first.width * first.height * 3)
    return mean


def _open_normalized(path: Path) -> tuple[Image.Image, OrientationStatus]:
    """Normalize the picture stored at ``path``.

    Args:
        path: Image file.

    Returns:
        The displayed picture and the orientation status.
    """
    with Image.open(path) as image:
        result = normalize_orientation(image)
    return result.image, result.orientation


def _add_container_rotation(path: Path) -> None:
    """Make a pillow-heif file declare a 90 degree clockwise ``irot``.

    The encoder writes no rotation property, unlike a phone. The colour property is
    overwritten in place, so no offset in the file moves, and is then listed last
    because properties apply in order.

    Args:
        path: HEIC file written by pillow-heif.
    """
    data = bytearray(path.read_bytes())
    colour = data.index(b"colr") - 4
    (size,) = struct.unpack_from(">I", data, colour)
    data[colour : colour + size] = struct.pack(">I4sB", size, b"irot", 3).ljust(
        size,
        b"\x00",
    )
    # After "ipma": version and flags (4), entry count (4), item id (2), then the
    # number of properties and one byte for each. Colour is the second property.
    count = data.index(b"ipma") + 14
    listed = slice(count + 1, count + 1 + data[count])
    others = data[listed].replace(b"\x02", b"")
    assert_that(others).is_length(data[count] - 1)
    data[listed] = others + b"\x82"
    path.write_bytes(data)


@pytest.mark.parametrize("orientation", _ORIENTATIONS)
def test_every_orientation_normalizes_to_the_upright_pixels(
    tmp_path: Path,
    orientation: int,
) -> None:
    """All eight transforms give the upright pixels and hash distance zero."""
    upright = upright_picture()
    path = tmp_path / "stored.png"
    store_with_orientation(upright, orientation).save(
        path,
        exif=orientation_exif(orientation),
    )
    hasher = ImageHasher()

    displayed, status = _open_normalized(path)

    assert_that(displayed.size).is_equal_to(upright.size)
    assert_that(displayed.tobytes()).is_equal_to(upright.tobytes())
    assert_that(status.value).is_equal_to(f"applied:{orientation}")
    assert_that(hasher.hash_file(path)).is_equal_to(hasher.hash(upright))


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw"])
@pytest.mark.parametrize("orientation", _ORIENTATIONS)
def test_every_orientation_is_applied_once_to_a_tiff(
    tmp_path: Path,
    orientation: int,
    compression: str,
) -> None:
    """A TIFF is turned by its reader, mirrored forms included, and not again."""
    upright = upright_picture()
    path = tmp_path / "stored.tiff"
    store_with_orientation(upright, orientation).save(
        path,
        exif=orientation_exif(orientation),
        compression=compression,
    )

    displayed, _ = _open_normalized(path)

    assert_that(displayed.size).is_equal_to(upright.size)
    assert_that(displayed.tobytes()).is_equal_to(upright.tobytes())


@pytest.mark.parametrize("orientation", range(2, 9))
def test_changing_only_the_tag_changes_the_picture(
    tmp_path: Path,
    orientation: int,
) -> None:
    """The same stored pixels under another tag are a different picture."""
    upright = upright_picture()
    path = tmp_path / "retagged.png"
    upright.save(path, exif=orientation_exif(orientation))
    hasher = ImageHasher()

    displayed, _ = _open_normalized(path)

    assert_that(
        (displayed.size, displayed.tobytes()),
    ).is_not_equal_to((upright.size, upright.tobytes()))
    assert_that(
        hasher.hash_file(path).distance(hasher.hash(upright)),
    ).is_greater_than(0)


@pytest.mark.parametrize(
    ("suffix", "options"),
    [
        pytest.param(".jpg", {"quality": 95}, id="jpeg"),
        pytest.param(".png", {}, id="png_exif_chunk"),
        pytest.param(".tiff", {}, id="tiff"),
        pytest.param(".tiff", {"compression": "tiff_lzw"}, id="tiff_lzw"),
        pytest.param(".webp", {"quality": 95}, id="webp"),
    ],
)
def test_exif_orientation_is_applied_once_per_format(
    tmp_path: Path,
    suffix: str,
    options: dict[str, str | int],
) -> None:
    """The tagged file shows the same picture as the upright file."""
    upright = tmp_path / f"upright{suffix}"
    stored = tmp_path / f"stored{suffix}"
    upright_picture().save(upright, None, **options)
    store_with_orientation(upright_picture(), 6).save(
        stored,
        None,
        exif=orientation_exif(6),
        **options,
    )
    hasher = ImageHasher()

    first, _ = _open_normalized(upright)
    second, _ = _open_normalized(stored)

    assert_that(_mean_error(first, second)).is_less_than(_LOSSY_MEAN_ERROR)
    assert_that(_mean_error(first, upright_picture())).is_less_than(_LOSSY_MEAN_ERROR)
    assert_that(
        hasher.hash_file(upright).distance(hasher.hash_file(stored)),
    ).is_equal_to(0)


@_needs_heif_encoder
def test_heic_container_rotation_is_not_repeated_from_exif(tmp_path: Path) -> None:
    """A HEIC with ``irot`` and a matching EXIF tag is turned once, not twice."""
    upright = tmp_path / "upright.heic"
    stored = tmp_path / "stored.heic"
    upright_picture().save(upright, quality=95)
    store_with_orientation(upright_picture(), 6).save(
        stored,
        exif=orientation_exif(6),
        quality=95,
    )
    _add_container_rotation(stored)
    hasher = ImageHasher()

    displayed, _ = _open_normalized(stored)

    assert_that(_mean_error(displayed, upright_picture())).is_less_than(
        _LOSSY_MEAN_ERROR,
    )
    assert_that(
        hasher.hash_file(upright).distance(hasher.hash_file(stored)),
    ).is_equal_to(0)


@_needs_heif_encoder
def test_heic_exif_tag_without_container_rotation_is_ignored(tmp_path: Path) -> None:
    """HEIF displays by its container, so an EXIF tag alone turns nothing."""
    stored_pixels = store_with_orientation(upright_picture(), 6)
    path = tmp_path / "tag-only.heic"
    stored_pixels.save(path, exif=orientation_exif(6), quality=95)

    displayed, _ = _open_normalized(path)

    assert_that(_mean_error(displayed, stored_pixels)).is_less_than(_LOSSY_MEAN_ERROR)


def test_baked_rotation_matches_the_tagged_original(tmp_path: Path) -> None:
    """An export with rotated pixels and no tag matches the tagged original."""
    original = tmp_path / "original.jpg"
    store_with_orientation(upright_picture(), 6).save(
        original,
        exif=orientation_exif(6),
        quality=95,
    )
    export = tmp_path / "export.jpg"
    with Image.open(original) as image:
        image.transpose(Image.Transpose.ROTATE_270).save(export, quality=85, exif=b"")
    hasher = ImageHasher()

    _, status = _open_normalized(export)

    assert_that(status).is_equal_to(OrientationStatus.ABSENT)
    assert_that(
        hasher.hash_file(original).distance(hasher.hash_file(export)),
    ).is_equal_to(0)


@pytest.mark.parametrize("value", [0, 9, 65535], ids=["zero", "nine", "max"])
def test_invalid_orientation_warns_and_keeps_stored_pixels(
    tmp_path: Path,
    value: int,
) -> None:
    """A value outside 1 to 8 is recorded, logged with its file and not applied."""
    picture = upright_picture()
    path = tmp_path / "invalid.png"
    picture.save(path, exif=orientation_exif(value))
    messages: list[str] = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")

    try:
        displayed, status = _open_normalized(path)
    finally:
        logger.remove(sink)

    assert_that(status).is_equal_to(OrientationStatus.INVALID)
    assert_that(displayed.tobytes()).is_equal_to(picture.tobytes())
    assert_that(messages).is_length(1)
    assert_that(messages[0]).contains(str(value), "invalid.png")


@pytest.mark.parametrize(
    "exif",
    [b"Exif\x00\x00not a TIFF header", b"Exif\x00\x00MM"],
    ids=["bad_header", "truncated_header"],
)
def test_unreadable_exif_still_hashes_the_stored_pixels(exif: bytes) -> None:
    """Damaged EXIF is an invalid orientation, not a failed hash."""
    picture = upright_picture()
    damaged = picture.copy()
    damaged.info["exif"] = exif

    status = normalize_orientation(damaged).orientation

    assert_that(status).is_equal_to(OrientationStatus.INVALID)
    assert_that(ImageHasher().hash(damaged)).is_equal_to(ImageHasher().hash(picture))


def test_unreadable_exif_is_reported_every_time() -> None:
    """A failed read is not remembered as a picture without EXIF."""
    damaged = upright_picture()
    damaged.info["exif"] = b"Exif\x00\x00MM"

    statuses = [normalize_orientation(damaged).orientation for _ in range(2)]

    assert_that(statuses).is_equal_to([OrientationStatus.INVALID] * 2)


def test_truncated_exif_in_a_jpeg_is_reported(tmp_path: Path) -> None:
    """A JPEG whose EXIF stops inside its header is invalid, not untagged."""
    path = tmp_path / "damaged.jpg"
    upright_picture().save(path, exif=b"Exif\x00\x00MM")

    _, status = _open_normalized(path)

    assert_that(status).is_equal_to(OrientationStatus.INVALID)


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp"])
@pytest.mark.parametrize(
    "attribute",
    ['"60"', "'6'", '"6"'],
    ids=["two_digits", "single_quotes", "double_quotes"],
)
def test_orientation_only_in_xmp_is_ignored(
    tmp_path: Path,
    suffix: str,
    attribute: str,
) -> None:
    """XMP never turns a picture, however the attribute is written."""
    path = tmp_path / f"xmp{suffix}"
    xmp = f"<x tiff:Orientation={attribute}/>".encode()
    if suffix == ".png":
        chunks = PngImagePlugin.PngInfo()
        chunks.add_itxt("XML:com.adobe.xmp", xmp.decode())
        upright_picture().save(path, pnginfo=chunks)
    else:
        upright_picture().save(path, quality=95, xmp=xmp)
    with Image.open(path) as image:
        assert_that(image.info.keys() & {"xmp", "XML:com.adobe.xmp"}).is_not_empty()

    displayed, status = _open_normalized(path)

    assert_that(status).is_equal_to(OrientationStatus.ABSENT)
    assert_that(_mean_error(displayed, upright_picture())).is_less_than(
        _LOSSY_MEAN_ERROR,
    )


def test_unwritable_exif_entry_does_not_stop_the_rotation() -> None:
    """An entry Pillow cannot write back does not matter to the pixels."""
    exif = orientation_exif(6)
    exif[ExifTags.Base.ResolutionUnit] = 2
    broken = bytearray(exif.tobytes())
    entry = broken.index(struct.pack(">HH", ExifTags.Base.ResolutionUnit, 3))
    struct.pack_into(">H", broken, entry + 2, 2)
    stored = store_with_orientation(upright_picture(), 6)
    stored.info["exif"] = bytes(broken)
    with pytest.raises(struct.error):
        ImageOps.exif_transpose(stored)

    result = normalize_orientation(stored)

    assert_that(result.orientation).is_equal_to(OrientationStatus.APPLIED_6)
    assert_that(result.image.tobytes()).is_equal_to(upright_picture().tobytes())


def test_picture_without_a_tag_is_copied_unchanged() -> None:
    """An absent tag is recorded as absent and the result is independent."""
    picture = upright_picture()

    result = normalize_orientation(picture)

    assert_that(result.orientation).is_equal_to(OrientationStatus.ABSENT)
    assert_that(result.image).is_not_same_as(picture)
    assert_that(result.image.tobytes()).is_equal_to(picture.tobytes())


@pytest.mark.parametrize("orientation", _ORIENTATIONS)
def test_normalizing_twice_changes_nothing(orientation: int) -> None:
    """The result has no orientation left to apply, in EXIF or in XMP."""
    stored = store_with_orientation(upright_picture(), orientation)
    stored.info["exif"] = orientation_exif(orientation).tobytes()
    stored.info["xmp"] = f'<x tiff:Orientation="{orientation}"/>'.encode()

    once = normalize_orientation(stored).image
    twice = normalize_orientation(once)

    assert_that(twice.orientation).is_equal_to(OrientationStatus.ABSENT)
    assert_that(twice.image.size).is_equal_to(once.size)
    assert_that(twice.image.tobytes()).is_equal_to(once.tobytes())


@pytest.mark.parametrize("mode", ["1", "L", "P", "RGBA", "I;16", "F"])
def test_samples_keep_their_mode_and_values(mode: str) -> None:
    """Pixels are moved without a colour or depth conversion."""
    upright = Image.linear_gradient("L").resize((40, 30)).convert(mode)
    stored = store_with_orientation(upright, 6)
    stored.info["exif"] = orientation_exif(6).tobytes()

    result = normalize_orientation(stored).image

    assert_that(result.mode).is_equal_to(mode)
    assert_that(result.tobytes()).is_equal_to(upright.tobytes())
    assert_that(result.getpalette()).is_equal_to(upright.getpalette())


def test_hash_and_hash_file_agree_on_a_tagged_picture(tmp_path: Path) -> None:
    """An opened picture and its path give the same hash."""
    path = tmp_path / "stored.jpg"
    store_with_orientation(upright_picture(), 8).save(path, exif=orientation_exif(8))
    hasher = ImageHasher()

    with Image.open(path) as image:
        from_memory = hasher.hash(image)

    assert_that(from_memory).is_equal_to(hasher.hash_file(path))


def test_source_file_and_image_are_left_unchanged(tmp_path: Path) -> None:
    """Hashing changes neither the file nor the image object or its EXIF."""
    path = tmp_path / "stored.png"
    store_with_orientation(upright_picture(), 6).save(path, exif=orientation_exif(6))
    content, modified = path.read_bytes(), path.stat().st_mtime_ns

    with Image.open(path) as image:
        image.load()
        pixels, exif, info = image.tobytes(), dict(image.getexif()), dict(image.info)
        ImageHasher().hash(image)

        assert_that(image.size).is_equal_to((480, 640))
        assert_that(image.tobytes()).is_equal_to(pixels)
        assert_that(dict(image.getexif())).is_equal_to(exif)
        assert_that(exif[ORIENTATION_TAG]).is_equal_to(6)
        assert_that(image.info).is_equal_to(info)

    ImageHasher().hash_file(path)
    assert_that(path.read_bytes()).is_equal_to(content)
    assert_that(path.stat().st_mtime_ns).is_equal_to(modified)
    assert_that(list(tmp_path.iterdir())).is_equal_to([path])
