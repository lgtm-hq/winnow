"""Inventory the main HEIC picture and preserve other items as stored."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterator
from io import BytesIO
from typing import IO

from PIL import Image

from winnow.hash._parts import Parts, require

_BUDGET = 32 << 20
_RGB8 = bytes((0, 0, 0, 0, 3, 8, 8, 8))
_Props = dict[int, list[tuple[bytes, bytes]]]


def _boxes(data: bytes, start: int = 0) -> Iterator[tuple[bytes, bytes]]:
    """Read child boxes from one bounded metadata box."""
    count = 0
    while start < len(data):
        size, kind = struct.unpack_from(">I4s", data, start)
        count += 1
        header = 16 if size == 1 else 8
        if size == 1:
            size = struct.unpack_from(">Q", data, start + 8)[0]
        size = size or len(data) - start
        require(count <= 1024 and header <= size <= len(data) - start)
        yield kind, data[start + header : start + size]
        start += size


def _tables(
    data: bytes, names: bytes, parts: Parts, start: int = 0
) -> dict[bytes, bytes]:
    """Keep unknown children, including grouping and vendor boxes."""
    found = {}
    for tag, value in _boxes(data, start):
        if tag in names.split():
            require(tag not in found)
            found[tag] = value
        elif tag != b"free" or value.strip(b"\0"):
            parts.add(tag, value)
    return found


def _items(data: bytes) -> dict[int, bytes]:
    """Read a version-zero item table with unprotected 16-bit item IDs."""
    version, count = struct.unpack_from(">IH", data)
    require(version == 0 and count <= 512)
    items = {}
    for tag, info in _boxes(data, 6):
        item, lock, kind = struct.unpack_from(">HH4s", info, 4)
        require(tag == b"infe" and info[0] == 2 and not lock and item not in items)
        if kind == b"mime":
            # A packed text has its encoding as a third string and stays opaque.
            kind += b"".join(info[12:].split(b"\0")[1:3])
        elif kind == b"uri ":
            kind += info[12:]
        items[item] = kind
    require(len(items) == count)
    return items


def _properties(data: bytes, parts: Parts) -> _Props:
    """Resolve property associations by item, including hidden HEVC tiles."""
    tables = _tables(data, b"ipco ipma", parts)
    props = dict(enumerate(_boxes(tables[b"ipco"]), 1))
    used: set[int] = set()
    stream = BytesIO(tables[b"ipma"])
    flags, count = struct.unpack(">II", stream.read(8))
    require(flags <= 1 and count <= 512)
    result = {}
    for _ in range(count):
        item, n = struct.unpack(">HB", stream.read(3))
        require(item not in result and n <= 32)
        fmt = struct.Struct(f">{n}{'H' if flags else 'B'}")
        ids = fmt.unpack(stream.read(fmt.size))
        indices = [i & (32767 if flags else 127) for i in ids]
        used.update(indices)
        result[item] = [props[i] for i in indices]
    for i, prop in props.items():
        if i not in used:
            parts.add(*prop)
    require(not stream.read(1))
    return result


def _locations(data: bytes, size: int) -> dict[int, tuple[int, int]]:
    """Resolve single file extents. Grid descriptions may instead use idat."""
    version, widths, base, count = struct.unpack_from(">IBBH", data)
    require(version in (0, 1 << 24) and count <= 512)
    base, index = divmod(base, 16)
    require(base in (0, 4, 8) and index in (0, 4, 8))
    offset, length = divmod(widths, 16)
    require(offset in (0, 4, 8) and length in (4, 8))
    fmt = struct.Struct(f">H{2 if version else 0}sH{base}sH{index}x{offset}s{length}s")
    locations = {}
    for item, method, ref, origin, n, pos, span in fmt.iter_unpack(data[8:]):
        require(not ref and n == 1 and method in (b"", b"\0\0", b"\0\1"))
        start = int.from_bytes(origin, "big") + int.from_bytes(pos, "big")
        extent = int.from_bytes(span, "big")
        require(item not in locations and 0 < extent <= size - start)
        locations[item] = (~start if method == b"\0\1" else start, extent)
    require(len(locations) == count)
    return locations


def _inventory(
    fp: IO[bytes], size: int, parts: Parts
) -> tuple[dict[bytes, bytes], list[tuple[int, int]]]:
    """Locate metadata and data boxes. Keep opaque trailers and filled padding."""
    fp.seek(0)
    meta: dict[bytes, bytes] = {}
    ranges = []
    for _ in range(32):
        start = fp.tell()
        if size - start < 8:
            break
        n, kind = struct.unpack(">I4s", fp.read(8))
        if n == 1:
            n = struct.unpack(">Q", fp.read(8))[0]
        end = start + n if n else size
        if kind == b"ftyp" and start or (end > size and kind not in (b"meta", b"mdat")):
            fp.seek(start)
            break
        require(fp.tell() <= end <= size)
        if kind == b"meta":
            require(not meta and end - start <= 4 << 20)
            names = b"hdlr pitm iloc iinf iprp iref idat"
            meta = _tables(fp.read(end - fp.tell()), names, parts, 4)
        elif kind == b"mdat":
            ranges.append((fp.tell(), end))
        elif kind != b"ftyp":
            fill = kind == b"free" or not any(kind)
            parts.extent(fp, kind, end - fp.tell(), padding=fill)
        fp.seek(end)
    return meta, ranges


def _references(
    data: bytes, primary: int, items: dict[int, bytes], parts: Parts
) -> tuple[tuple[int, ...], set[int]]:
    """Exclude only the displayed tile links and direct, descriptive attachments."""
    require(data[:4] == bytes(4))
    tiles: tuple[int, ...] = ()
    ignored: set[int] = set()
    retained: set[int] = set()
    descriptions = {b"thmb": (b"hvc1",), b"cdsc": (b"Exif", b"mimeapplication/rdf+xml")}
    for role, ref in _boxes(data, 4):
        source, count = struct.unpack_from(">HH", ref)
        require(0 < count <= 512 and source in items)
        targets = struct.unpack(f">{count}H", ref[4:])
        require(items.keys() >= set(targets))
        if role == b"dimg" and source == primary:
            require(not tiles and items[primary] == b"grid")
            require(len(set(targets)) == count)
            tiles = targets
        elif items[source] in descriptions.get(role, ()) and (
            targets == (primary,) or (role == b"cdsc" and primary in targets)
        ):
            ignored.add(source)
        else:
            retained.update((source, *targets))
            parts.add(role, ref)
    require(not ignored.intersection((primary, *tiles)))
    return tiles, ignored - retained


def _main(
    image: Image.Image,
    items: dict[int, bytes],
    props: _Props,
    primary: int,
    tiles: tuple[int, ...],
    parts: Parts,
) -> None:
    """Check all tile depths and retain interpretations lost by the decoder."""
    main = dict(props[primary])
    single = b"clli pasp clap irot imir ispe pixi hvcC".split()
    tags = [tag for tag, _ in props[primary] if tag in single]
    require(len(set(tags)) == len(tags))
    # Common colour declarations already enter through the decoder fields.
    colours = [d for t, d in props[primary] if t == b"colr"]
    keys = {b"nclx": "nclx_profile", b"prof": "icc_profile", b"rICC": "icc_profile"}
    if len(colours) == 1 and keys.get(colours[0][:4]) in image.info:
        for i in (primary, *tiles):
            props[i] = [p for p in props[i] if p != (b"colr", colours[0])]
    if "content_light_level" in image.info:
        props[primary] = [p for p in props[primary] if p[0] != b"clli"]
    rotation = main.get(b"irot", b"\0")[0] & 3
    stored = image.info.get("original_orientation")
    if stored and stored != (1, 8, 3, 6)[rotation]:
        parts.fields["stored_orientation"] = str(stored)
    if items[primary] == b"grid" and len(tiles) != 1:
        grid = image.info["tiling"]
        require(0 < len(tiles) == grid["num_columns"] * grid["num_rows"])
        require(
            b"clap" in main or image.size == (grid["image_width"], grid["image_height"])
        )
        require(grid["tile_width"] * grid["tile_height"] * len(tiles) <= 100_000_000)
    for item in (primary, *tiles):
        current = dict(props[item])
        require(current.get(b"pixi", _RGB8) == _RGB8)
        if item != primary or not tiles:
            codec = current[b"hvcC"]
            require(items[item] == b"hvc1" and codec[17:19] == b"\xf8\xf8")
        if b"pasp" in current:
            parts.aspect(*struct.unpack(">II", current[b"pasp"]))


def _gaps(
    fp: IO[bytes],
    ranges: list[tuple[int, int]],
    locations: list[tuple[int, int]],
    parts: Parts,
) -> None:
    """Keep unclaimed bytes without hashing the encoded main picture."""
    for start, end in ranges:
        for pos, n in [*sorted(locations), (end, 0)]:
            if start <= pos < end or not n:
                require(pos + n <= end)
                if start < pos:
                    fp.seek(start)
                    parts.extent(fp, b"gap", pos - start, padding=True)
                start = pos + n


def inspect_heic(image: Image.Image, fp: IO[bytes], size: int, parts: Parts) -> None:
    """Preserve all items outside the main decode and known descriptions."""
    meta, ranges = _inventory(fp, size, parts)
    end = fp.tell()
    version, primary = struct.unpack(">IH", meta[b"pitm"])
    items = _items(meta[b"iinf"])
    props = _properties(meta[b"iprp"], parts)
    require(version == 0 and items[primary] in (b"hvc1", b"grid"))
    tiles, ignored = _references(meta.get(b"iref", bytes(4)), primary, items, parts)
    _main(image, items, props, primary, tiles, parts)
    locations = _locations(meta[b"iloc"], size)
    locations = {i: locations[i] for i in items}
    idat = BytesIO(meta.get(b"idat", b""))
    _gaps(fp, ranges, list(locations.values()), parts)
    inline = [(~p, n) for p, n in locations.values() if p < 0]
    _gaps(idat, [(0, len(idat.getbuffer()))], inline, parts)
    _extras((fp, idat), items, props, locations, ignored, {primary, *tiles}, parts)
    fp.seek(end)


def _extras(
    files: tuple[IO[bytes], BytesIO],
    items: dict[int, bytes],
    props: _Props,
    locations: dict[int, tuple[int, int]],
    ignored: set[int],
    decoded: set[int],
    parts: Parts,
) -> None:
    """Hash associated properties in order, reading each shared payload once."""
    cache: dict[int, bytes] = {}
    budget = _BUDGET
    for item, kind in items.items():
        start, length = locations[item]
        if item in ignored and not kind.startswith(b"mime"):
            continue
        if item not in decoded:
            budget -= length
            require(budget >= 0)
            stream = files[int(start < 0)]
            stream.seek(~start if start < 0 else start)
            if item in ignored:
                require(length <= 4 << 20)
                parts.xmp(stream.read(length))
                continue
            parts.extent(stream, kind + struct.pack(">H", item), length)
        for tag, data in props.get(item, []):
            if item in decoded and tag in b"ispe hvcC pixi irot imir clap pasp".split():
                continue
            if tag == b"auxC":
                name = data[4:260].split(b"\0")[0]
                parts.fields["auxiliary"] = name.decode("ascii", "replace")
                parts.gain = True
            if id(data) not in cache:
                cache[id(data)] = hashlib.sha256(data).digest()
            parts.add(tag + struct.pack(">H", item), cache[id(data)])
