"""Exact copies keep all oriented samples, including hidden RGB, and their colour.
Thumbnails and descriptive tags do not count, but removing an HDR gain map,
depth plane or additional JPEG changes what the picture contains.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import zlib
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from time import monotonic
from typing import IO

import PIL
from PIL import ExifTags, Image, ImageFile, JpegImagePlugin, features

from winnow._image_open import ImageReadError, open_image_file, register_heif_decoder
from winnow.fs._compare import file_version
from winnow.hash.normalize import (
    HASH_PROFILE_VERSION,
    OrientationStatus,
    normalize_orientation,
)
from winnow.models.relations import ContentDigest, NamedValue, RelationReason

_BLOCK = 256 * 1024
_RGB8 = bytes((0, 0, 0, 0, 3, 8, 8, 8))
_MAX_FILE = 128 << 20
# Ten seconds per file, checked between phases. A blocking OS or native codec
# call must return before its result can be discarded.
_SECONDS = 10


class _Unsupported(Exception):
    """The container cannot prove that the samples represent the whole picture."""


def _require(condition: bool) -> None:
    """Refuse an ambiguous inventory or exhausted read budget."""
    if not condition:
        raise _Unsupported


_PNG_COLOUR = {b"gAMA": 4, b"cHRM": 32, b"sRGB": 1, b"cICP": 4, b"mDCV": 24, b"cLLI": 8}


def _chunk(fp: IO[bytes], tag: bytes, length: int) -> bytes:
    """Check a PNG chunk in bounded blocks, retaining only short fields."""
    crc = zlib.crc32(tag)
    data = b""
    while length:
        data = fp.read(min(length, _BLOCK))
        if not data:
            raise EOFError
        length -= len(data)
        crc = zlib.crc32(data, crc)
    if struct.pack(">I", crc) != fp.read(4):
        raise ValueError("damaged PNG")
    return data


def _png(fp: IO[bytes], channels: int, size: int) -> dict[str, str]:
    """Check native precision and CRCs through IEND, even beyond Pillow's load."""
    fp.seek(8)
    _require(fp.read(8) == struct.pack(">I4s", 13, b"IHDR"))
    _require(_chunk(fp, b"IHDR", 13)[8:10] == bytes((8, 2 if channels == 3 else 6)))
    colour: dict[str, str] = {}
    seen: set[bytes] = set()
    for _ in range(8192):
        length, tag = struct.unpack(">I4s", fp.read(8))
        _require(tag not in (b"acTL", b"fcTL", b"fdAT", b"tRNS"))
        _require(tag[:1].islower() or tag in (b"PLTE", b"IDAT", b"IEND"))
        if tag in _PNG_COLOUR or tag in (b"iCCP", b"eXIf", b"sBIT"):
            _require(tag not in seen and b"IDAT" not in seen)
            seen.add(tag)
        _require(length + 4 <= size - fp.tell())
        data = _chunk(fp, tag, length)
        if tag in _PNG_COLOUR:
            _require(length == _PNG_COLOUR[tag])
            colour[tag.decode()] = data.hex()
        elif tag == b"sBIT":
            _require(length == channels and data == bytes([8]) * channels)
        elif tag == b"IDAT":
            seen.add(tag)
        elif tag == b"IEND":
            _require(not length and not fp.read(1) and b"IDAT" in seen)
            return colour
    raise _Unsupported


def _jpeg(
    image: JpegImagePlugin.JpegImageFile, fp: IO[bytes], size: int
) -> dict[str, str]:
    """Require one scan or an MP index covering every JPEG without gaps."""
    _require(image.bits == 8 and not image.icclist and not image.decoderconfig)
    if "mp" in image.info:
        index = getattr(image, "mpinfo", None) or image._getmp()
        entries = index[0xB002] if index else []
        _require(1 < len(entries) <= 32 and entries[0]["DataOffset"] == 0)
        # Pillow removes mpoffset on adoption as MPO, retaining absolute offsets.
        offsets = getattr(image, "_MpoImageFile__mpoffsets", None)
        if offsets is None:
            offsets = [0] + [
                e["DataOffset"] + image.info["mpoffset"] for e in entries[1:]
            ]
        position, extra = 0, {}
        for i, (start, entry) in enumerate(zip(offsets, entries, strict=True)):
            length = entry["Size"]
            _require(start == position and 4 <= length <= size - start)
            position += length
            fp.seek(start)
            _require(fp.read(2) == b"\xff\xd8")
            # Skip length-delimited headers (possibly with EXIF thumbnails).
            for _ in range(256):
                marker, n = struct.unpack(">HH", fp.read(4))
                _require(marker >= 0xFF01 and 2 <= n <= position - fp.tell() + 2)
                fp.seek(n - 2, 1)
                if marker == 0xFFDA:
                    break
            else:
                raise _Unsupported
            _end_of_scan(fp, position)
            if i:
                fp.seek(start)
                extra[f"jpeg_{i}"] = _stored(fp, length)
        _require(position == size)
        return extra
    _end_of_scan(fp, size)
    return {}


def _end_of_scan(fp: IO[bytes], end: int) -> None:
    """Require the first EOI after SOS to be exactly at the declared boundary."""
    tail = b""
    while fp.tell() < end:
        block = fp.read(min(_BLOCK, end - fp.tell()))
        _require(bool(block))
        data = tail + block
        pos = data.find(b"\xff\xd9")
        if pos >= 0:
            _require(pos == len(data) - 2 and fp.tell() == end)
            return
        tail = block[-1:]
    raise EOFError


def _stored(fp: IO[bytes], length: int) -> str:
    """Hash exactly one bounded stored extent."""
    digest = hashlib.sha256()
    while length:
        data = fp.read(min(length, _BLOCK))
        _require(bool(data))
        digest.update(data)
        length -= len(data)
    return digest.hexdigest()


def _boxes(data: bytes, start: int = 0) -> Iterator[tuple[bytes, bytes]]:
    """Read ordinary-size children of one bounded metadata box."""
    count = 0
    while start < len(data):
        size, kind = struct.unpack_from(">I4s", data, start)
        count += 1
        _require(count <= 1024 and 8 <= size <= len(data) - start)
        yield kind, data[start + 8 : start + size]
        start += size


def _unique(pairs: Iterator[tuple[bytes, bytes]]) -> dict[bytes, bytes]:
    """Reject ambiguous duplicate tables and properties."""
    result = {}
    for key, value in pairs:
        _require(key not in result)
        result[key] = value
    return result


def _items(data: bytes) -> dict[int, bytes]:
    """Read a version-zero item table with unprotected 16-bit item IDs."""
    version, count = struct.unpack_from(">IH", data)
    _require(version == 0 and count <= 512)
    items = {}
    for tag, info in _boxes(data, 6):
        item, protection, kind = struct.unpack_from(">HH4s", info, 4)
        _require(
            tag == b"infe" and info[0] == 2 and not protection and item not in items
        )
        if kind == b"mime":
            _require(info[12:].split(b"\0", 2)[1] == b"application/rdf+xml")
        items[item] = kind
    _require(len(items) == count)
    return items


def _properties(data: bytes) -> dict[int, dict[bytes, bytes]]:
    """Resolve property associations by item, including hidden HEVC tiles."""
    tables = _unique(_boxes(data))
    props = list(_boxes(tables[b"ipco"]))
    stream = BytesIO(tables[b"ipma"])
    flags, count = struct.unpack(">II", stream.read(8))
    _require(flags <= 1 and count <= 512)
    result = {}
    for _ in range(count):
        item, n = struct.unpack(">HB", stream.read(3))
        _require(item not in result and n <= 32)
        ids = struct.unpack(
            f">{n}{'H' if flags else 'B'}", stream.read(n * (1 + flags))
        )
        indices = [i & (32767 if flags else 127) for i in ids]
        _require(0 not in indices)
        result[item] = _unique(props[i - 1] for i in indices)
    _require(not stream.read(1))
    return result


def _locations(data: bytes, size: int) -> dict[int, tuple[int, int]]:
    """Resolve single file extents. Grid descriptions may instead use idat."""
    version, widths, base, count = struct.unpack_from(">IBBH", data)
    _require(version in (0, 1 << 24) and count <= 512)
    base, index = divmod(base, 16)
    _require(base in (0, 4, 8) and index in (0, 4, 8))
    offset, length = divmod(widths, 16)
    _require(offset in (0, 4, 8) and length in (4, 8))
    stream = BytesIO(data[8:])
    locations = {}
    for _ in range(count):
        item = int.from_bytes(stream.read(2), "big")
        method = int.from_bytes(stream.read(2), "big") if version else 0
        _require(stream.read(2) == b"\0\0" and method <= 1)
        start = int.from_bytes(stream.read(base), "big")
        _require(stream.read(2) == b"\0\1")
        stream.read(index)
        start += int.from_bytes(stream.read(offset), "big")
        extent = int.from_bytes(stream.read(length), "big")
        _require(item not in locations and 0 < extent <= size - start)
        locations[item] = (-1 if method else start, extent)
    _require(stream.tell() == len(data) - 8)
    return locations


def _roles(
    data: bytes, primary: int, items: dict[int, bytes]
) -> tuple[dict[int, tuple[int, ...]], dict[int, list[int]]]:
    """Account for each item exactly once: tiles by picture, and what is attached.

    The second table lists the auxiliary pictures with the text describing each.
    """
    _require(data[:4] == bytes(4))
    grids: dict[int, tuple[int, ...]] = {}
    links: list[tuple[bytes, int, int]] = []
    seen = {primary}
    for role, ref in _boxes(data, 4):
        source, count = struct.unpack_from(">HH", ref)
        _require(0 < count <= 512)
        targets = struct.unpack(f">{count}H", ref[4:])
        if role == b"dimg":
            _require(source not in grids and items[source] == b"grid")
            _require(len({*targets}) == count and seen.isdisjoint(targets))
            _require(all(items[tile] == b"hvc1" for tile in targets))
            grids[source] = targets
            seen.update(targets)
        else:
            _require(count == 1 and source not in seen)
            links.append((role, source, targets[0]))
            seen.add(source)
    aux: dict[int, list[int]] = {s: [] for role, s, _ in links if role == b"auxl"}
    for role, source, target in links:
        kind = items[source]
        if role == b"cdsc":
            _require(kind in (b"mime", b"Exif") and target in (primary, *aux))
            if target in aux:
                aux[target].append(source)
        else:
            _require(role in (b"auxl", b"thmb") and target == primary)
            _require(kind == b"hvc1" or (role == b"auxl" and source in grids))
    _require(seen == items.keys() and grids.keys() <= {primary, *aux})
    return grids, aux


def _heic(image: Image.Image, fp: IO[bytes], size: int) -> dict[str, str]:
    """Accept one displayed picture and preserve typed auxiliary payloads."""
    fp.seek(0)
    meta: dict[bytes, bytes] = {}
    for _ in range(32):
        if fp.tell() == size:
            break
        first = fp.tell() == 0
        n, kind = struct.unpack(">I4s", fp.read(8))
        n -= 8
        if n == 1 - 8:  # Phones write the picture data with a 64-bit length.
            n = struct.unpack(">Q", fp.read(8))[0] - 16
        _require(0 <= n <= size - fp.tell())
        # A second start is another file behind the picture, such as a video.
        _require((kind == b"ftyp") == first)
        if kind == b"meta":
            _require(not meta and n <= 4 << 20)
            meta = _unique(_boxes(fp.read(n), 4))
        else:
            _require(kind in (b"ftyp", b"mdat", b"free"))
            fp.seek(n, 1)
    _require(fp.tell() == size)
    version, primary = struct.unpack(">IH", meta[b"pitm"])
    items = _items(meta[b"iinf"])
    props = _properties(meta[b"iprp"])
    _require(version == 0 and items[primary] in (b"hvc1", b"grid"))
    _require(props[primary].get(b"colr", b"nclx")[:4] in (b"nclx", b"rICC", b"prof"))
    grids, aux = _roles(meta.get(b"iref", bytes(4)), primary, items)
    tiles = grids.get(primary, ())
    if items[primary] == b"grid":
        grid = image.info["tiling"]
        _require(0 < len(tiles) == grid["num_columns"] * grid["num_rows"])
        _require(image.size == (grid["image_width"], grid["image_height"]))
        _require(grid["tile_width"] * grid["tile_height"] * len(tiles) <= 100_000_000)
    for item in tiles or (primary,):
        codec = props[item][b"hvcC"]
        _require(items[item] == b"hvc1" and codec[17:19] == b"\xf8\xf8")
    for item in (*tiles, primary):
        _require(props[item].get(b"pixi", _RGB8) == _RGB8)
    locations = _locations(meta[b"iloc"], size)
    _require(locations.keys() == items.keys())
    extra = {}
    budget = 32 << 20
    for item, texts in aux.items():
        aux_type = props[item][b"auxC"]
        _require(5 < len(aux_type) <= 260 and b"\0" in aux_type[4:])
        kind = aux_type[4:].split(b"\0")[0].decode("ascii")
        _require(bool(kind) and kind not in extra)
        # How it is cut, turned and applied belongs to it, as do its samples.
        parts = [meta.get(b"idat", b"").hex() if item in grids else ""]
        parts += [f"{tag!r}{props[item][tag].hex()}" for tag in sorted(props[item])]
        for part in (*grids.get(item, (item,)), *texts):
            start, length = locations[part]
            budget -= length
            _require(start >= 0 and budget >= 0)
            fp.seek(start)
            parts.append(_stored(fp, length))
        extra[kind] = hashlib.sha256("\n".join(parts).encode()).hexdigest()
    return {"auxiliary": json.dumps(extra, sort_keys=True)} if extra else {}


def _inspect(image: ImageFile.ImageFile, fp: IO[bytes], size: int) -> dict[str, str]:
    """Establish precision and inventory while the original file is still open."""
    _require(image.mode in ("RGB", "RGBA") and not ImageFile.LOAD_TRUNCATED_IMAGES)
    _require(image.width * image.height <= (Image.MAX_IMAGE_PIXELS or 89_478_485))
    if isinstance(image, JpegImagePlugin.JpegImageFile):
        return _jpeg(image, fp, size)
    _require(image.format in ("PNG", "HEIF") and getattr(image, "n_frames", None) == 1)
    if image.format == "PNG":
        return _png(fp, len(image.mode), size)
    _require(image.mode == "RGB" and image.info.get("bit_depth") == 8)
    return _heic(image, fp, size)


def _decoders() -> dict[str, str | None]:
    """Bind all stills to the same decoder versions, including native codecs."""
    versions = {
        "pillow": PIL.__version__,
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
        versions["preferred_hevc"] = (
            pillow_heif.options.PREFERRED_DECODER["HEIF"] or None
        )
    else:
        versions["pillow_heif"] = None
    return versions


def _colour(image: Image.Image) -> dict[str, str | None]:
    """Keep colour evidence, leaving out descriptive metadata."""
    icc = image.info.get("icc_profile")
    if "icc_profile" in image.info and not icc:
        raise ValueError("incomplete ICC profile")
    exif = image.getexif()
    space = exif.get_ifd(ExifTags.IFD.Exif).get(
        ExifTags.Base.ColorSpace, exif.get(ExifTags.Base.ColorSpace)
    )
    result = {
        "icc_sha256": hashlib.sha256(icc).hexdigest() if icc else None,
        "exif_colour_space": str(space) if space is not None else None,
    }
    for key in (
        "nclx_profile",
        "content_light_level",
        "mastering_display_colour_volume",
        "ambient_viewing_environment",
        "nominal_diffuse_white_luminance",
    ):
        if key in image.info:
            result[key] = json.dumps(image.info[key], sort_keys=True)
    return result


def _digest(image: Image.Image, colour: dict[str, str | None]) -> ContentDigest:
    """Hash a u32be length, sorted compact JSON and tightly packed displayed rows."""
    fields = {
        "profile": "still-v1",
        "orientation_version": str(HASH_PROFILE_VERSION),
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
            _, status, data = encoder.encode(max(_BLOCK, image.width * 4))
            remaining -= len(data)
            digest.update(data)
            if status < 0 or (status and remaining) or not data:
                raise ValueError("sample encoding failed")
            if status:
                break
    finally:
        encoder.cleanup()
    return ContentDigest(
        digest=digest.hexdigest(),
        descriptor=tuple(
            NamedValue(name=k, value=v) for k, v in sorted(fields.items())
        ),
    )


def hash_open_image(
    image: ImageFile.ImageFile, *, before: os.stat_result
) -> ContentDigest | RelationReason:
    """Check a freshly opened, unmodified file before any pixel load.

    Args:
        image: From open_image_file(path). Afterwards the scan can call
            ImageHasher.hash_candidate_keys(image) on the same loaded pixels.
        before: The path's lstat immediately before opening the file.

    Returns:
        Stable content evidence or the reason this pass was inconclusive.
    """
    try:
        deadline = monotonic() + _SECONDS
        _require(before.st_size <= _MAX_FILE)
        fp = image.fp
        if fp is None or not image.filename:
            raise _Unsupported
        path = Path(os.fsdecode(image.filename))
        info = os.fstat(fp.fileno())
        version = file_version(before)
        if version != file_version(info):
            return RelationReason.FILE_CHANGED
        position = fp.tell()
        try:
            declarations = _inspect(image, fp, info.st_size)
        finally:
            fp.seek(position)
        # Pillow closes its file on load. Keep the handle for the final stat.
        with os.fdopen(os.dup(fp.fileno()), "rb") as held:
            _require(monotonic() < deadline)
            original = image.size
            upright = normalize_orientation(image)
            _require(image.size == original and monotonic() < deadline)
            if upright.orientation is OrientationStatus.INVALID:
                return RelationReason.INCOMPLETE
            result = _digest(upright.image, {**declarations, **_colour(image)})
            _require(monotonic() < deadline)
            after = file_version(os.fstat(held.fileno()))
            if version != after or version != file_version(path.lstat()):
                return RelationReason.FILE_CHANGED
            return result
    except _Unsupported:
        return RelationReason.UNSUPPORTED
    except MemoryError:
        raise
    except Exception:
        # Plugin-specific failures during load, as at the shared open boundary.
        return RelationReason.INCOMPLETE


def hash_decoded_image(path: Path) -> ContentDigest | RelationReason:
    """Read one still for the exact-content pass.

    Args:
        path: Regular image file.

    Returns:
        Its complete decoded digest, or a refusal without a partial digest.
    """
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
