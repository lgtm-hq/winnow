"""Display decoded pixels in sRGB. Never change the exact-content samples."""

from __future__ import annotations

import struct
from functools import cache, lru_cache
from io import BytesIO
from itertools import product
from math import isclose
from threading import Lock

from PIL import ExifTags, Image, ImageChops, ImageCms

from winnow._image_open import EXIF_READ_ERRORS

_COLOUR_ERRORS: tuple[type[Exception], ...] = (
    *EXIF_READ_ERRORS,
    ImageCms.PyCMSError,
    ImportError,
    IndexError,
    RuntimeError,
)
_MAX_ICC = 4 << 20
_BUILD = Lock()
_SPACES = {"RGB": b"RGB ", "RGBA": b"RGB ", "L": b"GRAY", "CMYK": b"CMYK"}
_SRGB_CHROMA = (0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06)
_ROUNDING = 1e-4
"""Writers round or cut PNG gamma and chromaticity values in the last digits."""
COLOUR_FALLBACK = "colour_profile_treated_as_srgb"
"""Warning that a picture was read as sRGB. Stored in the hash cache."""
UNKNOWN_COLOURS = "winnow_unknown_colours"
"""Mark on a picture whose EXIF named other colours before it was removed."""
_Result = tuple[Image.Image, str | None]


@cache
def _display_p3() -> bytes:
    """CICP 12/13 uses sRGB's transfer curve with P3 primaries, adapted to D50."""
    data = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    for tag, xyz in (
        (b"rXYZ", (0.51512, 0.24120, -0.00105)),
        (b"gXYZ", (0.29198, 0.69225, 0.04189)),
        (b"bXYZ", (0.15710, 0.06657, 0.78407)),
    ):
        offset = struct.unpack_from(">I", data, data.index(tag) + 4)[0]
        struct.pack_into(">iii", data, offset + 8, *(round(x * 65536) for x in xyz))
    return bytes(data)


def _declaration(
    image: Image.Image, exif: Image.Exif, cicp: bytes | None
) -> tuple[int, int]:
    """Recognize standard primaries and transfer after the decoder handles YUV."""
    info = image.info
    if cicp is not None:
        if len(cicp) == 4 and cicp[2:] == b"\0\1":
            return cicp[0], cicp[1]
        return 0, 0
    if "nclx_profile" in info:
        nclx = info["nclx_profile"]
        if isinstance(nclx, dict):
            return nclx.get("color_primaries", 0), nclx.get(
                "transfer_characteristics", 0
            )
        return 0, 0
    measured = (info.get("gamma", 0.45455), *info.get("chromaticity", _SRGB_CHROMA))
    if "srgb" in info or (
        UNKNOWN_COLOURS not in info
        and all(
            isclose(value, wanted, rel_tol=0, abs_tol=_ROUNDING)
            for value, wanted in zip(measured, (0.45455, *_SRGB_CHROMA), strict=True)
        )
        and _srgb_exif(exif)
    ):
        return 1, 13
    return 0, 0


def _srgb_exif(exif: Image.Exif) -> bool:
    """Adobe RGB is sometimes indicated by the interoperability index alone."""
    if not exif:
        return True
    tags = exif.get_ifd(ExifTags.IFD.Exif)
    space = ExifTags.Base.ColorSpace
    return (
        tags.get(space, exif.get(space)) in (None, 1, 65535)
        and exif.get_ifd(ExifTags.IFD.Interop).get(1) != "R03"
    )


def names_other_colours(exif: Image.Exif) -> bool:
    """Tell whether EXIF, which a normalized copy loses, speaks against sRGB."""
    try:
        return not _srgb_exif(exif)
    except _COLOUR_ERRORS:
        return True


def _checked(data: object, mode: str) -> bytes | None:
    """Return the profile without padding, or reject it before LittleCMS sees it."""
    if not isinstance(data, bytes) or not 132 <= len(data) <= _MAX_ICC:
        return None
    size = int.from_bytes(data[:4], "big")
    if not 132 <= size <= len(data):
        return None
    data = data[:size]
    fits = (
        data[8] in (2, 4)
        and data[12:16] in (b"mntr", b"scnr", b"prtr", b"spac")
        and data[16:20] == _SPACES.get(mode)
        and data[20:24] in (b"XYZ ", b"Lab ")
        and data[36:40] == b"acsp"
        and 0
        < int.from_bytes(data[128:132], "big")
        <= min(256, (len(data) - 132) // 12)
    )
    return data if fits else None


def _identity(transform: ImageCms.ImageCmsTransform, mode: str) -> bool:
    """Allow one rounding level on a 17³ RGB grid, including gamut boundaries."""
    levels = (*range(0, 256, 16), 255)
    samples = bytes(x for rgb in product(levels, repeat=3) for x in rgb)
    probe = Image.frombytes("RGB", (17**2, 17), samples).convert(mode)
    delta = ImageChops.difference(probe, transform.apply(probe))
    return not any(count for i, count in enumerate(delta.histogram()) if i % 256 > 1)


@lru_cache(maxsize=8)
def _build(data: bytes, mode: str) -> ImageCms.ImageCmsTransform | None:
    """Cache even identity transforms. Disable the shared mutable pixel cache."""
    transform = ImageCms.buildTransform(
        BytesIO(data),
        ImageCms.createProfile("sRGB"),
        mode,
        mode if mode == "RGBA" else "RGB",
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        flags=ImageCms.Flags.BLACKPOINTCOMPENSATION | ImageCms.Flags.NOCACHE,
    )
    if mode in ("RGB", "RGBA") and _identity(transform, mode):
        return None
    return transform


def to_srgb(
    image: Image.Image, exif: Image.Exif, cicp: bytes | None, *, for_hash: bool
) -> _Result:
    """Return original or converted pixels and a warning for unusable colour data."""
    try:
        if "icc_profile" in image.info and cicp is None:
            stored = image.info["icc_profile"]
        else:
            codes = _declaration(image, exif, cicp)
            if codes == (1, 13):
                return image, None
            if codes != (12, 13):
                return image, COLOUR_FALLBACK
            stored = _display_p3()
        factor = min(4, min(image.size) // 1000) if for_hash else 1
        mode = image.mode
        if mode in ("P", "RGB", "RGBA"):
            # Hashing ignores alpha. Avoid premultiplication in Image.reduce.
            mode = "RGBA" if not for_hash and image.has_transparency_data else "RGB"
        if (data := _checked(stored, mode)) is None:
            return image, COLOUR_FALLBACK
        with _BUILD:
            transform = _build(data, mode)
        if transform is None:
            return image, None
        source = image if mode == image.mode else image.convert(mode)
        result = transform.apply(source.reduce(factor) if factor > 1 else source)
        if not for_hash and mode == "L" and image.has_transparency_data:
            result.putalpha(image.convert("RGBA").getchannel("A"))
        return result, None
    except _COLOUR_ERRORS:
        return image, COLOUR_FALLBACK
