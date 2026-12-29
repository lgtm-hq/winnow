"""Turn a decoded image the way a viewer shows it before it is compared.

A camera often stores rotated pixels and an EXIF Orientation tag that says how to
display them. Two copies of one picture only compare equal when both are brought
to the displayed orientation first.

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

from winnow._image_open import EXIF_READ_ERRORS

HASH_PROFILE_ID: Final[str] = "orientation"
"""Name of the preprocessing applied before a perceptual hash."""

HASH_PROFILE_VERSION: Final[int] = 1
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
        image: Independent copy holding the displayed pixels in the source's mode.
            It stays usable after the source is closed. It carries no EXIF or XMP,
            so no orientation is left to apply a second time.
        orientation: Orientation found on the decoded source. A decoder that
            rotates while loading leaves nothing to apply: Pillow's TIFF reader
            then reports ``absent`` and pillow-heif ``applied:1``.
    """

    image: Image.Image
    orientation: OrientationStatus


def normalize_orientation(image: Image.Image) -> NormalizedImage:
    """Return a copy of ``image`` in the orientation a viewer displays.

    The tag is read after the pixels are loaded, because some decoders (TIFF, and
    HEIC container rotation) rotate while loading and then clear it. That way it is
    applied exactly once for every format. Only EXIF counts here: an orientation
    that is present in XMP alone is ignored. (Pillow's own TIFF reader applies one
    while loading.) An Orientation outside 1 to 8, or EXIF that cannot be read, is
    logged as a warning and the pixels are kept as stored. Samples are only moved,
    never resampled or converted.

    The EXIF used is the one the image was opened with (``image.info``). A change made
    to ``image.getexif()`` in memory is not seen until the image is saved and opened
    again.

    Args:
        image: Pillow image, with its file still open if it is not loaded yet. The
            image and its file are left unchanged.

    Returns:
        The displayed image and the orientation status.
    """
    image.load()
    orientation = _read_orientation(image)
    transpose = (
        None
        if isinstance(orientation, OrientationStatus)
        else _DISPLAY_TRANSPOSE.get(orientation)
    )
    upright = image.copy() if transpose is None else image.transpose(transpose)
    for key in (*_EXIF_INFO_KEYS, *_XMP_INFO_KEYS):
        upright.info.pop(key, None)
    return NormalizedImage(
        image=upright,
        orientation=(
            orientation
            if isinstance(orientation, OrientationStatus)
            else _APPLIED[orientation]
        ),
    )


def _read_orientation(image: Image.Image) -> int | OrientationStatus:
    """Read the Orientation still to be applied to a loaded image.

    Args:
        image: Loaded Pillow image.

    Returns:
        The orientation, 1 to 8, or the status saying why there is none.
    """
    source = getattr(image, "filename", "") or "in-memory image"
    try:
        value = _pending_exif(image).get(_ORIENTATION_TAG)
    except EXIF_READ_ERRORS as error:
        logger.warning("unreadable EXIF in {}, not rotating: {}", source, error)
        return OrientationStatus.INVALID
    if value is None:
        return OrientationStatus.ABSENT
    if isinstance(value, int) and value in _APPLIED:
        return value
    logger.warning(
        "invalid EXIF Orientation {} in {}, not rotating",
        reprlib.repr(value),
        source,
    )
    return OrientationStatus.INVALID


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
