"""Turn a decoded image the way a viewer shows it before it is compared.

A camera often stores rotated pixels and an EXIF Orientation tag that says how to
display them. Two copies of one picture only compare equal when both are brought
to the displayed orientation first. Comparison needs full colour detail to locate
edits, while hashing can reduce before conversion because it samples a small grid.

The preprocessing is versioned: :data:`HASH_PROFILE_ID` and
:data:`HASH_PROFILE_VERSION` are its one definition. Raise the version whenever
:func:`normalize_orientation` changes what it does to pixels, so that hashes made
before the change are never compared with hashes made after it.
"""

from __future__ import annotations

import reprlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from loguru import logger
from PIL import ExifTags, Image, TiffImagePlugin

from winnow._image_open import EXIF_READ_ERRORS, png_cicp
from winnow.hash._colour import UNKNOWN_COLOURS, names_other_colours, to_srgb

HASH_PROFILE_ID: Final[str] = "orientation"
"""Name of the preprocessing applied before a perceptual hash."""

ORIENTATION_VERSION: Final[int] = 1
"""Sample movement only, also used in exact-content digests."""

HASH_PROFILE_VERSION: Final[int] = 2
"""Version of what :data:`HASH_PROFILE_ID` does to pixels."""

_ORIENTATION_TAG: Final[int] = ExifTags.Base.Orientation.value
_EXIF_INFO_KEYS: Final[tuple[str, ...]] = ("exif", "Raw profile type exif")
_XMP_INFO_KEYS: Final[tuple[str, ...]] = ("XML:com.adobe.xmp", "xmp")


class OrientationStatus(StrEnum):
    """What :func:`normalize_orientation` found and did."""

    ABSENT = "absent"
    INVALID = "invalid"
    APPLIED_1 = "applied:1"
    APPLIED_2 = "applied:2"
    APPLIED_3 = "applied:3"
    APPLIED_4 = "applied:4"
    APPLIED_5 = "applied:5"
    APPLIED_6 = "applied:6"
    APPLIED_7 = "applied:7"
    APPLIED_8 = "applied:8"


_APPLIED: Final[dict[int, OrientationStatus]] = {
    value: OrientationStatus(f"applied:{value}") for value in range(1, 9)
}
_DISPLAY_TRANSPOSE: Final[dict[int, Image.Transpose]] = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

ORIENTATION_TRANSFORMS: Final[Mapping[int, Image.Transpose]] = MappingProxyType(
    _DISPLAY_TRANSPOSE,
)
"""Pillow transpose turning an upright image into EXIF orientation 2..8."""

INVERSE_ORIENTATION: Final[Mapping[int, int]] = MappingProxyType(
    {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 8, 7: 7, 8: 6},
)
"""EXIF orientation that undoes each orientation 1..8."""


@dataclass(frozen=True, slots=True)
class NormalizedImage:
    """An image in its displayed orientation, and how it got there.

    Args:
        image: Displayed pixels in sRGB where supported. The public normalizer
            makes an independent copy without EXIF or XMP.
        orientation: Orientation found on the decoded source. A decoder that
            rotates while loading leaves nothing to apply: Pillow's TIFF reader
            then reports ``absent`` and pillow-heif ``applied:1``.
        colour_warning: Why colour management fell back to the original samples.
        full_size: Displayed dimensions before reduction for hashing.
    """

    image: Image.Image
    orientation: OrientationStatus
    colour_warning: str | None = None
    full_size: tuple[int, int] | None = None


def normalize_orientation(
    image: Image.Image, *, convert_colour: bool = True
) -> NormalizedImage:
    """Return a copy of ``image`` in the orientation a viewer displays.

    The tag is read after the pixels are loaded, because some decoders (TIFF, and
    HEIC container rotation) rotate while loading and then clear it. That way it is
    applied exactly once for every format. Only EXIF counts here: an orientation
    that is present in XMP alone is ignored. (Pillow's own TIFF reader applies one
    while loading.) An Orientation outside 1 to 8, or EXIF that cannot be read, is
    logged as a warning. Perceptual comparisons use sRGB.

    The EXIF used is the one the image was opened with (``image.info``). A change made
    to ``image.getexif()`` in memory is not seen until the image is saved and opened
    again.

    Args:
        image: Pillow image, with its file still open if it is not loaded yet. The
            decoder can populate metadata such as PNG cICP. Source samples
            and file contents stay unchanged.
        convert_colour: Disable only for the exact-content digest.

    Returns:
        The displayed image and the orientation status.
    """
    return _normalize(image, convert_colour=convert_colour, independent=True)


def display_pixels(image: Image.Image, *, for_hash: bool = False) -> NormalizedImage:
    """Borrow already upright sRGB pixels for a read-only comparison."""
    return _normalize(image, convert_colour=True, independent=False, for_hash=for_hash)


def comparable_pixels(
    first: Image.Image, second: Image.Image
) -> tuple[NormalizedImage, NormalizedImage]:
    """Bring two pictures to one colour space, which they may share already.

    With the same profile the stored numbers can be compared as they are. That is
    faster, and a new brightness stays the simple change it was: after a conversion
    each channel would depend on all three.
    """
    declared = [
        (image.info.get("icc_profile"), image.info.get("nclx_profile"), png_cicp(image))
        for image in (first, second)
    ]
    shared = (
        first.mode == second.mode == "RGB"
        and declared[0] == declared[1]
        and any(declared[0])
    )
    one, two = (
        _normalize(image, convert_colour=not shared, independent=False)
        for image in (first, second)
    )
    return one, two


def _normalize(
    image: Image.Image,
    *,
    convert_colour: bool,
    independent: bool,
    for_hash: bool = False,
) -> NormalizedImage:
    """Share one orientation and colour decision across all perceptual paths."""
    cicp = png_cicp(image) if convert_colour else None
    image.load()
    orientation, exif = _read_orientation(image)
    transpose = (
        None
        if isinstance(orientation, OrientationStatus)
        else _DISPLAY_TRANSPOSE.get(orientation)
    )
    # Turn first so partial reduction blocks always fall on the same edges.
    source = image if transpose is None else image.transpose(transpose)
    upright, warning = (
        to_srgb(source, exif, cicp, for_hash=for_hash)
        if convert_colour
        else (source, None)
    )
    if warning and (independent or for_hash):  # A comparison returns it instead.
        logger.warning(
            "Unsupported colour profile in {}, treating as sRGB",
            getattr(image, "filename", "") or "in-memory image",
        )
    if independent and upright is image:
        upright = image.copy()
    if upright is not image:
        for key in (*_EXIF_INFO_KEYS, *_XMP_INFO_KEYS):
            upright.info.pop(key, None)
        if not convert_colour and names_other_colours(exif):
            upright.info[UNKNOWN_COLOURS] = True
    return NormalizedImage(
        image=upright,
        colour_warning=warning,
        full_size=source.size,
        orientation=(
            orientation
            if isinstance(orientation, OrientationStatus)
            else _APPLIED[orientation]
        ),
    )


def _read_orientation(image: Image.Image) -> tuple[int | OrientationStatus, Image.Exif]:
    """Read the Orientation still to be applied to a loaded image.

    Args:
        image: Loaded Pillow image.

    Returns:
        Orientation or absence status, and EXIF for colour declarations.
    """
    source = getattr(image, "filename", "") or "in-memory image"
    try:
        exif = _pending_exif(image)
        value = exif.get(_ORIENTATION_TAG)
    except EXIF_READ_ERRORS as error:
        logger.warning("unreadable EXIF in {}, not rotating: {}", source, error)
        return OrientationStatus.INVALID, Image.Exif()
    if value is None:
        return OrientationStatus.ABSENT, exif
    if isinstance(value, int) and value in _APPLIED:
        return value, exif
    logger.warning(
        "invalid EXIF Orientation {} in {}, not rotating",
        reprlib.repr(value),
        source,
    )
    return OrientationStatus.INVALID, exif


def _pending_exif(image: Image.Image) -> Image.Exif:
    """Read the EXIF of a loaded image without its XMP and without side effects.

    ``Image.getexif`` falls back to a loose search in XMP, which reads ``60`` as 6,
    and remembers a failed read as empty EXIF. Reading through a stand-in that
    carries only the EXIF avoids both. A TIFF keeps its tags in the file, and its
    reader has already used up any XMP orientation while loading.

    Args:
        image: Loaded Pillow image.

    Returns:
        The EXIF, empty when there is none.
    """
    if isinstance(image, TiffImagePlugin.TiffImageFile):
        return image.getexif()
    stand_in = Image.new(mode="1", size=(1, 1))
    stand_in.info = {
        key: image.info[key] for key in _EXIF_INFO_KEYS if key in image.info
    }
    return stand_in.getexif()


__all__ = [
    "HASH_PROFILE_ID",
    "HASH_PROFILE_VERSION",
    "INVERSE_ORIENTATION",
    "ORIENTATION_TRANSFORMS",
    "NormalizedImage",
    "OrientationStatus",
    "normalize_orientation",
]
