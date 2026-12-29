"""Exact copies keep all oriented samples, including hidden RGB, and their colour.
Thumbnails and descriptive tags do not count, but removing an HDR gain map,
depth plane or additional JPEG changes what the picture contains. A decoder
can silently recover damaged input: equality describes the samples it returned.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
from pathlib import Path
from time import monotonic
from typing import IO

import PIL
from PIL import ExifTags, Image, ImageFile, JpegImagePlugin, features

from winnow._image_open import ImageReadError, open_image_file, register_heif_decoder
from winnow.fs._compare import file_version
from winnow.hash._heic import inspect_heic
from winnow.hash._parts import BLOCK, Parts, Unsupported, require
from winnow.hash.normalize import (
    ORIENTATION_VERSION,
    OrientationStatus,
    normalize_orientation,
)
from winnow.models.relations import ContentDigest, NamedValue, RelationReason

_MAX_FILE = 128 << 20
# Ten seconds per file, checked between phases. A blocking OS or native codec
# call must return before its result can be discarded.
_SECONDS = 10
# Text that describes a picture. Anything else can be a source or a layer.
_PNG_TEXT = re.compile(
    rb"(?:title|author|artist|creator|description|comment|copyright|disclaimer"
    rb"|warning|source|software|keywords|label|make|model|rating|url"
    rb"|[\w:. -]*(?:date|time)[\w:. -]*|exif:\w+"
    rb"|raw profile type (?:exif|iptc|xmp))\0",
    re.I,
)
_XMP = b"XML:com.adobe.xmp\0\0\0"
_PNG_COLOUR = {b"gAMA": 4, b"cHRM": 32, b"sRGB": 1, b"cICP": 4, b"mDCV": 24, b"cLLI": 8}


def _png(fp: IO[bytes], channels: int, size: int, parts: Parts) -> None:
    """Check native precision and CRCs through IEND, even beyond Pillow's load."""
    fp.seek(8)
    require(fp.read(8) == struct.pack(">I4s", 13, b"IHDR"))
    header = parts.extent(fp, b"", 13, png=b"IHDR")
    require(header[8:10] == bytes((8, 2 if channels == 3 else 6)))
    known = b"IDAT IEND iCCP eXIf sBIT pHYs iDOT tEXt iTXt zTXt tIME".split()
    seen: set[bytes] = set()
    for _ in range(8192):
        length, tag = struct.unpack(">I4s", fp.read(8))
        require(tag not in (b"acTL", b"fcTL", b"fdAT", b"tRNS", b"IHDR"))
        if tag in _PNG_COLOUR or tag in (b"iCCP", b"eXIf", b"sBIT"):
            require(tag not in seen and (tag == b"eXIf" or b"IDAT" not in seen))
            seen.add(tag)
        require(length + 4 <= size - fp.tell())
        parts.gain |= tag in (b"gmAP", b"gdAT")
        keep = tag not in known and tag not in _PNG_COLOUR
        if tag in (b"tEXt", b"iTXt", b"zTXt"):
            head = fp.read(min(length, 80))
            fp.seek(-len(head), 1)
            packet = head.startswith(_XMP) and length <= BLOCK
            keep = not packet and _PNG_TEXT.match(head) is None
        data = parts.extent(fp, tag if keep else b"", length, png=tag)
        if data.startswith(_XMP) and not keep:
            parts.xmp(data)
        if tag in _PNG_COLOUR:
            require(length == _PNG_COLOUR[tag])
            parts.fields[tag.decode()] = data.hex()
        elif tag == b"pHYs":
            x, y, _ = struct.unpack(">IIB", data)
            parts.aspect(y, x)
        elif tag == b"sBIT":
            require(length == channels and data == bytes([8]) * channels)
        elif tag == b"IDAT":
            seen.add(tag)
        elif tag == b"IEND":
            require(not length and b"IDAT" in seen)
            return
    raise Unsupported


def _jpeg(
    image: JpegImagePlugin.JpegImageFile, fp: IO[bytes], size: int, parts: Parts
) -> None:
    """Preserve APP data, late scan markers and complete indexed pictures."""
    require(image.bits == 8 and not image.icclist and not image.decoderconfig)
    ignored = {
        "APP0": (b"JFXX\0",),
        "APP1": (b"Exif\0\0",),
        "APP2": (b"ICC_PROFILE\0", b"MPF\0"),
        "APP14": (b"Adobe",),  # Names the colour transform the decoder applied.
    }
    exif = 0
    for name, data in image.applist:
        # The decoder reads the first EXIF block only.
        exif += name == "APP1" and data.startswith(b"Exif\0\0")
        if name == "APP0" and data.startswith(b"JFIF\0"):
            x, y = struct.unpack_from(">HH", data, 8)
            parts.aspect(y, x)
        elif name == "APP1" and data.startswith(b"http://ns.adobe.com/xap/1.0/\0"):
            parts.xmp(data)
        elif name == "APP13" and data.startswith(b"Photoshop 3.0\0"):
            parts.photoshop(data)
        elif name != "COM" and (
            not data.startswith(ignored.get(name, ())) or (exif > 1 and name == "APP1")
        ):
            parts.gain |= b"21496" in data or b"gainmap" in data.lower()
            parts.add(name.encode(), data)

    _end_of_scan(fp, size, parts)
    # Further pictures follow and are kept as they are. The index only says where.
    parts.gain |= "mp" in image.info


def _end_of_scan(fp: IO[bytes], end: int, parts: Parts) -> None:
    """Find EOI, respecting marker lengths even between progressive scans."""
    tail = b""
    for _ in range(4096):
        block = fp.read(min(BLOCK, end - fp.tell()))
        if not block:
            raise EOFError
        data = tail + block
        marker = re.search(rb"\xff[\xc0-\xcf\xd9-\xfe]", data)
        if marker is None:
            tail = block[-1:]
            continue
        fp.seek(marker.end() - len(data), 1)
        if marker[0] == b"\xff\xd9":
            return
        length = int.from_bytes(fp.read(2), "big") - 2
        require(0 <= length <= end - fp.tell())
        if 0xE0 <= marker[0][1] < 0xFE:  # A comment is descriptive here too.
            parts.add(marker[0], fp.read(length))
        else:
            fp.seek(length, 1)
        tail = b""
    raise Unsupported


def _inspect(image: ImageFile.ImageFile, fp: IO[bytes], size: int) -> Parts:
    """Prove precision and account for content while the file is still open."""
    parts = Parts()
    require(not ImageFile.LOAD_TRUNCATED_IMAGES)
    require(image.width * image.height <= (Image.MAX_IMAGE_PIXELS or 89_478_485))
    if isinstance(image, JpegImagePlugin.JpegImageFile):
        require(image.mode in ("L", "RGB"))
        _jpeg(image, fp, size, parts)
    else:
        require(getattr(image, "n_frames", None) == 1)
        if image.format == "PNG":
            require(image.mode in ("RGB", "RGBA"))
            _png(fp, len(image.mode), size, parts)
        else:
            require(image.format == "HEIF" and image.mode == "RGB")
            require(image.info.get("bit_depth") == 8)
            inspect_heic(image, fp, size, parts)
    parts.extent(fp, b"trailer", size - fp.tell(), padding=True)
    return parts


def _decoders() -> dict[str, str | None]:
    """Bind all stills to the same decoder versions, including native codecs."""
    versions = {
        "pillow": PIL.__version__,
        "pillow_heif": None,
        "jpeg": features.version_codec("jpg"),
        "libjpeg_turbo": features.version_feature("libjpeg_turbo"),
        "zlib": features.version_codec("zlib"),
    }
    if register_heif_decoder():
        import pillow_heif

        info = pillow_heif.libheif_info()
        versions["pillow_heif"] = pillow_heif.__version__
        versions["libheif"] = info["libheif"]
        versions["hevc"] = json.dumps(info["decoders"], sort_keys=True)
        preferred = pillow_heif.options.PREFERRED_DECODER["HEIF"]
        versions["preferred_hevc"] = preferred or None
    return versions


def _colour(image: Image.Image, parts: Parts) -> dict[str, str | None]:
    """Keep colour evidence, leaving out descriptive metadata."""
    icc = image.info.get("icc_profile")
    require("icc_profile" not in image.info or bool(icc))
    exif = image.getexif()
    tags = exif.get_ifd(ExifTags.IFD.Exif)
    interop = exif.get_ifd(ExifTags.IFD.Interop).get(1)
    if parts.gain and ExifTags.Base.MakerNote in tags:
        parts.maker(tags[ExifTags.Base.MakerNote])
    space = tags.get(ExifTags.Base.ColorSpace, exif.get(ExifTags.Base.ColorSpace))
    # sRGB, not calibrated and no entry at all are displayed alike.
    space = None if space in (1, 0xFFFF) else space
    interop = None if interop == "R98" else interop
    result = {
        **parts.fields,
        "parts_sha256": parts.digest.hexdigest(),
        "interop": str(interop) if interop is not None else None,
        "gamma": str(tags[0xA500]) if 0xA500 in tags else None,
        "icc_sha256": hashlib.sha256(icc).hexdigest() if icc else None,
        "exif_colour_space": str(space) if space is not None else None,
    }
    hdr = "nclx_profile content_light_level mastering_display_colour_volume"
    hdr += " ambient_viewing_environment nominal_diffuse_white_luminance"
    for key in hdr.split():
        if key in image.info:
            result[key] = json.dumps(image.info[key], sort_keys=True)
    return result


def _digest(image: Image.Image, colour: dict[str, str | None]) -> ContentDigest:
    """Hash a u32be length, sorted compact JSON and tightly packed displayed rows."""
    fields = {
        "profile": "still-v1",
        "orientation_version": str(ORIENTATION_VERSION),
        "width": str(image.width),
        "height": str(image.height),
        "mode": image.mode,
        "bit_depth": "8",
        "frames": "1",
        "duration": None,
        "alpha": "straight" if image.mode == "RGBA" else None,
        **_decoders(),
        **colour,
    }
    header = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(struct.pack(">I", len(header)) + header)
    # Stream Pillow's raw encoder as in Image.tobytes(), without joining a
    # second full-frame buffer. The encoder must fit at least one whole row.
    remaining = image.width * image.height * len(image.mode)
    encoder = Image._getencoder(image.mode, "raw", image.mode)
    try:
        encoder.setimage(image.im, (0, 0, *image.size))
        while True:
            _, status, data = encoder.encode(max(BLOCK, image.width * 4))
            remaining -= len(data)
            digest.update(data)
            if status < 0 or (status and remaining) or not data:
                raise ValueError("sample encoding failed")
            if status:
                break
    finally:
        encoder.cleanup()
    values = tuple(NamedValue(name=k, value=v) for k, v in sorted(fields.items()))
    return ContentDigest(digest=digest.hexdigest(), descriptor=values)


def _in_time(deadline: float) -> None:
    """A slow read says nothing about the file, unlike an unsupported one."""
    if monotonic() >= deadline:
        raise TimeoutError


def hash_open_image(
    image: ImageFile.ImageFile, *, before: os.stat_result
) -> ContentDigest | RelationReason:
    """Hash before any pixel load. The scan can then reuse image for pHash."""
    try:
        deadline = monotonic() + _SECONDS
        require(before.st_size <= _MAX_FILE)
        fp = image.fp
        if fp is None or not image.filename:
            raise Unsupported
        path = Path(os.fsdecode(image.filename))
        info = os.fstat(fp.fileno())
        version = file_version(before)
        if version != file_version(info):
            return RelationReason.FILE_CHANGED
        position = fp.tell()
        try:
            declarations = _inspect(image, fp, info.st_size)
            if "cICP" in declarations.fields:
                image.info["cICP"] = bytes.fromhex(declarations.fields["cICP"])
        finally:
            fp.seek(position)
        # Pillow closes its file on load. Keep the handle for the final stat.
        with os.fdopen(os.dup(fp.fileno()), "rb") as held:
            _in_time(deadline)
            original = image.size
            image.load()  # PNG can carry EXIF after the last pixel.
            _in_time(deadline)
            require(image.size == original)
            samples: Image.Image = image
            if image.info.get("exif") or image.info.get("Raw profile type exif"):
                upright = normalize_orientation(image, convert_colour=False)
                if upright.orientation is OrientationStatus.INVALID:
                    return RelationReason.INCOMPLETE
                samples = upright.image
            result = _digest(samples, _colour(image, declarations))
            _in_time(deadline)
            after = file_version(os.fstat(held.fileno()))
            if version != after or version != file_version(path.lstat()):
                return RelationReason.FILE_CHANGED
            return result
    except Unsupported:
        return RelationReason.UNSUPPORTED
    except MemoryError:
        raise
    except Exception:
        # Plugin-specific failures during load, as at the shared open boundary.
        return RelationReason.INCOMPLETE


def hash_decoded_image(path: Path) -> ContentDigest | RelationReason:
    """Read one still for the exact-content pass, returning a reason on failure."""
    try:
        deadline = monotonic() + _SECONDS
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size > _MAX_FILE:
            return RelationReason.UNSUPPORTED
        with open_image_file(path) as image:
            result = hash_open_image(image, before=before)
            return result if monotonic() < deadline else RelationReason.INCOMPLETE
    except (OSError, ValueError, ImageReadError):
        return RelationReason.INCOMPLETE
