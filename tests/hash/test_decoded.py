"""Generated controls for complete, lossless image evidence."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from typing import Any

import PIL
import pytest
from assertpy import assert_that
from PIL import ExifTags, Image, ImageFile

from winnow._image_open import open_image_file, register_heif_decoder
from winnow.hash import ImageHasher, _heic, decoded, hash_decoded_image, hash_open_image
from winnow.hash._heic import _boxes
from winnow.hash._parts import Parts, Unsupported
from winnow.models.relations import ContentDigest, RelationReason


@pytest.fixture
def path(tmp_path: Path) -> Path:
    register_heif_decoder()
    return tmp_path / "photo.png"


def _digest(path: Path, data: bytes = b"") -> ContentDigest:
    """Require a verified digest, never equality of two refusals."""
    if data:
        path.write_bytes(data)
    result = hash_decoded_image(path)
    if not isinstance(result, ContentDigest):
        raise AssertionError(result)
    return result


def test_dated_stripped_and_lossy(tmp_path: Path) -> None:
    """Only the byte copy has T1. The lossless export also has T2."""
    files = ("source.jpg", "copy", "export.png", "lossy.jpg")
    source, copy, stripped, lossy = map(tmp_path.joinpath, files)
    exif = Image.Exif()
    stamp = "2020:01:02 03:04:05"
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = stamp
    Image.linear_gradient("L").convert("RGB").save(source, exif=exif, quality=98)
    copy.write_bytes(source.read_bytes())
    with Image.open(source) as image:
        saved = image.getexif().get_ifd(ExifTags.IFD.Exif)
        assert_that(saved[ExifTags.Base.DateTimeOriginal]).is_equal_to(stamp)
        clean = Image.frombytes("RGB", image.size, image.tobytes())
        clean.save(stripped)
        clean.save(lossy, quality=10)
    assert_that(source.read_bytes()).is_not_equal_to(stripped.read_bytes())
    original, exported, changed = map(_digest, (source, stripped, lossy))
    assert_that(_digest(copy)).is_equal_to(original)
    assert_that(exported).is_equal_to(original)
    assert_that(changed).is_not_equal_to(original).is_not_equal_to(exported)


def test_descriptor_and_oriented_samples(tmp_path: Path) -> None:
    """Rebuild the v1 length prefix, descriptor and displayed pixels independently."""
    source, turned = tmp_path / "source.png", tmp_path / "turned.png"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    image = Image.frombytes("RGB", (2, 1), b"abcdef")
    image.save(source, exif=exif)
    image.transpose(Image.Transpose.ROTATE_270).save(turned)
    result = _digest(source)
    assert_that(_digest(turned)).is_equal_to(result)
    fields = {item.name: item.value for item in result.descriptor}
    keys = "profile width height mode bit_depth alpha frames duration icc_sha256 pillow"
    values = ("still-v1", "1", "2", "RGB", "8", None, "1", None, None, PIL.__version__)
    assert_that(tuple(fields[k] for k in keys.split())).is_equal_to(values)
    header = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    expected = hashlib.sha256(struct.pack(">I", len(header)) + header + b"abcdef")
    assert_that(result.digest).is_equal_to(expected.hexdigest())


def test_red_blue_collision(tmp_path: Path) -> None:
    """The same perceptual hash does not establish decoded equality."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (64, 64), "red").save(a)
    Image.new("RGB", (64, 64), "blue").save(b)
    hasher = ImageHasher()
    assert_that(hasher.hash_file(a)).is_equal_to(hasher.hash_file(b))
    assert_that(_digest(a)).is_not_equal_to(_digest(b))


def test_transparency(path: Path) -> None:
    """Straight alpha and hidden samples matter. Reject other representations."""
    variants = []
    for pixel in ((1, 2, 3, 0), (1, 2, 3, 1), (2, 2, 3, 0), (1, 2, 3, 255)):
        Image.new("RGBA", (1, 1), pixel).save(path)
        variants.append(_digest(path).digest)
    assert_that(variants).does_not_contain_duplicates()
    for mode, key in [("P", 0), ("RGB", (0, 0, 0))]:
        Image.new(mode, (1, 1)).save(path, transparency=key)
        assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    # TIFF ExtraSamples, associated instead of unassociated alpha.
    im = Image.new("RGBA", (1, 1), (1, 1, 1, 2))
    field = struct.pack("<HHI", 338, 3, 1)
    path.write_bytes(_save(im, "TIFF").replace(field + b"\2", field + b"\1"))
    with Image.open(path) as premul:
        assert_that(premul.getpixel((0, 0))).is_not_equal_to(im.getpixel((0, 0)))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


@pytest.mark.parametrize("fmt", ["GIF", "PNG", "TIFF", "HEIF"], ids=str)
def test_hidden_frame(path: Path, fmt: str) -> None:
    first = Image.new("RGB", (64, 64), "red")
    for colour in ("blue", "green"):
        last = Image.new("RGB", first.size, colour)
        first.save(path, fmt, save_all=True, append_images=[last])
        assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def _chunk(tag: bytes, data: bytes) -> bytes:
    """Build a PNG chunk independently of Pillow's supported sample modes."""
    crc = struct.pack(">I", zlib.crc32(tag + data))
    return struct.pack(">I", len(data)) + tag + data + crc


def test_low_bits(path: Path) -> None:
    """Two distinct RGB16 inputs decode to the very same RGB8 in Pillow."""
    pixels = []
    for low in (1, 2):
        path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(bytes([0, 9, low, 8, 0, 7, 0])))
            + _chunk(b"IEND", b"")
        )
        with Image.open(path) as image:
            pixels.append(image.tobytes())
        assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    assert_that(pixels).is_equal_to([bytes([9, 8, 7])] * 2)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "HEIF"], ids=str)
def test_shared_decode(path: Path, fmt: str) -> None:
    """Reuse the scan's pixels, refuse missing bytes or uncertain declarations."""
    Image.new("RGB", (128, 128), "red").save(path, fmt, tile_size=64)
    expected = _digest(path)
    with open_image_file(path) as image:
        assert_that(hash_open_image(image, before=path.lstat())).is_equal_to(expected)
        assert_that(image.fp).is_none()
        hasher = ImageHasher()
        assert_that(hasher.hash(image)).is_equal_to(hasher.hash_file(path))
    keys = {"HEIF": "num_rows image_width", "JPEG": "icclist", "PNG": "n_frames"}
    for key in keys[fmt].split():
        with open_image_file(path) as image:
            if fmt == "HEIF":
                image.info["tiling"][key] += 1
            else:
                setattr(image, key, None if fmt == "PNG" else [b"bad"])
            result = hash_open_image(image, before=path.lstat())
            assert_that(result).is_equal_to(RelationReason.UNSUPPORTED)
    path.write_bytes(path.read_bytes()[:-1])
    assert_that(hash_decoded_image(path)).is_instance_of(RelationReason)


@pytest.mark.parametrize("changed", [1, 2, 3], ids=["opened", "held", "path"])
def test_changed(path: Path, monkeypatch: pytest.MonkeyPatch, changed: int) -> None:
    """Change one observation at a time, even if the others still match."""
    Image.new("RGB", (2, 2)).save(path)
    versions = iter(i == changed for i in range(4))
    monkeypatch.setattr(decoded, "file_version", lambda _: next(versions))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.FILE_CHANGED)


def test_heic_precision_and_decoder(path: Path) -> None:
    """Retain the actual HEVC decoder stack and refuse downconverted high depth."""
    import pillow_heif

    Image.new("RGB", (64, 64)).save(path, "HEIF")
    fields = {item.name: item.value for item in _digest(path).descriptor}
    info = pillow_heif.libheif_info()
    assert_that(fields["libheif"]).is_equal_to(info["libheif"])
    decoders = json.dumps(info["decoders"], sort_keys=True)
    assert_that(fields["hevc"]).is_equal_to(decoders)
    assert_that(fields).contains_key("nclx_profile")
    high = pillow_heif.from_bytes("RGB;16", (64, 64), bytes(64 * 64 * 6))
    high.save(path, format="HEIF")
    with open_image_file(path) as image:
        assert_that(image.mode).is_equal_to("RGB")
        assert_that(image.info["bit_depth"]).is_greater_than(8)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def test_png_checks(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CRC, precision, orientation, late pixels and decoder version."""
    im = Image.new("RGB", (501, 300))
    p = _save(im, "PNG")
    plain = _digest(path, p)
    for extra in (_chunk(b"sBIT", bytes([7]) * 3), _chunk(b"gAMA", bytes(4)) * 2):
        path.write_bytes(p[:33] + extra + p[33:])
        assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    path.write_bytes(p[:-13] + bytes([p[-13] ^ 1]) + p[-12:])
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)
    tags = Image.Exif()
    tags[274] = 9
    im.save(path, exif=tags)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)
    im.putpixel((500, 299), (1, 0, 0))
    im.save(path)
    changed = _digest(path)
    assert_that(changed).is_not_equal_to(plain)
    monkeypatch.setattr(PIL, "__version__", "future")
    assert_that(_digest(path)).is_not_equal_to(changed)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 20)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)


def test_limits(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    im = Image.new("RGB", (128, 128))
    h = _heif(im)
    for kind, offset in [(b"hvcC", 17), (b"pixi", 6)]:
        data = bytearray(h)
        data[h.index(kind) + 4 + offset] ^= 1
        with pytest.raises(Unsupported):
            _heic.inspect_heic(im, BytesIO(data), len(data), Parts())
    path.write_bytes(_heif(im, _box(b"test", b"") * 33))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    j = _save(im, "JPEG", icc_profile=b"test")
    path.write_bytes(j.replace(b"ICC_PROFILE\0\1\1", b"ICC_PROFILE\0\1\2"))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    twice = _box(b"pasp", struct.pack(">II", 2, 1))
    twice += _box(b"pasp", struct.pack(">II", 1, 1))
    path.write_bytes(_heif(im, twice))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    monkeypatch.setattr(_heic, "_BUDGET", 1)
    path.write_bytes(_heif(im, text=b"<x/>"))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    im.save(path)
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    monkeypatch.setattr(decoded, "_SECONDS", 0)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)
    with open_image_file(path) as image:
        assert_that(hash_open_image(image, before=path.lstat())).is_equal_to(
            RelationReason.INCOMPLETE
        )
    with path.open("ab") as stream:
        stream.truncate((128 << 20) + 1)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def _save(image: Image.Image, fmt: str, **options: Any) -> bytes:
    buf = BytesIO()
    image.save(buf, fmt, **options)
    return buf.getvalue()


def _box(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I4s", len(data) + 8, tag) + data


def _heif(
    image: Image.Image,
    prop: bytes = b"",
    *,
    grid: bytes = b"",
    tile: bytes = b"",
    text: bytes = b"",
    meta: bytes = b"",
) -> bytes:
    """Rehouse a real HEVC sample with optional tiled auxiliary plane and text."""
    top = dict(_boxes(_save(image, "HEIF")))
    iprp = dict(_boxes(top[b"meta"], 4))[b"iprp"]
    pool = dict(_boxes(iprp))[b"ipco"]
    sample = top[b"mdat"]
    first = _box(b"ftyp", top[b"ftyp"])
    # Put mdat first so adding properties cannot move any payload.
    items = [(b"hvc1", sample, pool + prop)]
    refs = b""
    if grid:
        size = _box(b"ispe", struct.pack(">III", 0, 64, 64))
        aux = _box(b"auxC", bytes(4) + b"urn:test:hdrgainmap\0")
        items += [(b"grid", grid, size + aux), (b"hvc1", sample, pool + tile)]
        refs = _box(b"auxl", struct.pack(">3H", 2, 1, 1))
        refs += _box(b"dimg", struct.pack(">3H", 2, 1, 3))
        if b"clap" in prop:
            items = [(b"grid", grid, size + prop), items[2]]
            refs = _box(b"dimg", struct.pack(">3H", 1, 1, 2))
    if text:
        exif = text.startswith(b"Exif")
        body = struct.pack(">I", 6) + text if exif else text
        items.append((b"Exif" if exif else b"mime", body, b""))
        target = 2 if grid and not exif else 1
        refs += _box(b"cdsc", struct.pack(">3H", len(items), 1, target))
    count = len(items)
    info = bytes(4) + struct.pack(">H", count)
    loc = b"\x01\0\0\0\x44\0" + struct.pack(">H", count)
    assoc = struct.pack(">II", 0, count)
    props = payload = b""
    for i, (kind, body, fields) in enumerate(items, 1):
        extra = b"application/rdf+xml\0" if kind == b"mime" else b""
        hidden = int(i > 1 and kind == b"hvc1")
        entry = struct.pack(">IHH4sx", 2 << 24 | hidden, i, 0, kind)
        info += _box(b"infe", entry + extra)
        start = len(first) + 8 + len(payload)
        loc += struct.pack(">HHHHII", i, 0, 0, 1, start, len(body))
        payload += body
        idx = len(list(_boxes(props))) + 1
        n = len(list(_boxes(fields)))
        assoc += struct.pack(">HB", i, n) + bytes(range(idx, idx + n))
        props += fields
    header = _box(b"hdlr", bytes(8) + b"pict" + bytes(13))
    header += _box(b"pitm", bytes(5) + b"\1")
    header += _box(b"iinf", info) + _box(b"iloc", loc) + _box(b"iref", bytes(4) + refs)
    header += _box(b"iprp", _box(b"ipco", props) + _box(b"ipma", assoc))
    return first + _box(b"mdat", payload) + _box(b"meta", bytes(4) + header + meta)


Pairs = Iterator[tuple[str, bytes, bytes, bool]]


def _apple(strength: int, *, tag: int = 0x21, filler: bytes = b"") -> bytes:
    """Apple's note: a header, one HDR entry and its value behind other data."""
    pos = 32 + len(filler)
    entry = struct.pack(">HHHIII", 1, tag, 10, 1, pos, 0)
    return b"Apple iOS\0\0\1MM" + entry + filler + struct.pack(">ii", strength, 2)


def _photoshop(code: int, value: bytes) -> bytes:
    return b"8BIM" + struct.pack(">HHI", code, 0, len(value)) + value + b"\0"


def _jpeg_pairs(im: Image.Image) -> Pairs:
    """Pairs with identical main samples and known APP, scan and trailer changes."""
    j = _save(im, "JPEG", progressive=True)
    for xmp in (b"", b'<xml hdrgm:Version="1.0"/>'):
        base = _save(im, "JPEG")
        for colour in ("blue", "green"):
            extra = Image.new("RGB", im.size, colour)
            mpo = _save(im, "MPO", save_all=True, append_images=[extra], xmp=xmp)
            yield "MPF", base, mpo, False
            base = mpo
    note = Image.Exif()
    note[270] = "description"
    first = _save(im, "JPEG", exif=note, progressive=True)
    data = note.tobytes()
    second = struct.pack(">HH", 0xFFE1, len(data) + 2) + data
    yield "EXIF", j, first, True
    yield "second EXIF", first, first[:2] + second + first[2:], False
    yield "grey", _save(im.convert("L"), "JPEG"), j, False
    yield "SEFT", j, j + b"dataSEFT", False
    yield "padding", j, j + bytes(6), True
    yield "second JPEG", j, j + j, False
    yield "JFIF", j, j[:17] + b"\2" + j[18:], False
    yield "fill", j, j[:2] + b"\xff" + j[2:], True
    xmp = b"http://ns.adobe.com/xap/1.0/\0"
    for m, data, same in [
        (1, b"FLIR", False),
        (2, b"urn:iso:std:iso:ts:21496:-1", False),
        (7, j, False),
        (11, b"JP", False),
        (13, b"Photoshop 3.0\0" + _photoshop(0x0404, b"cap"), True),
        (13, b"Photoshop 3.0\0" + _photoshop(0x07D0, b"abc"), False),
        (13, b"Photoshop 3.0\0" + _photoshop(0x0404, b"cap") + b"?", False),
        (13, b"Photoshop 3.0\0?", False),
        (13, b"Photoshop 3.0\0?" + _photoshop(0x0404, b"cap"), False),
        (14, b"Adobe\0\x64\0\0\0\0\1", True),
        (1, xmp + b"<plain/>", True),
        (1, xmp + b"<GDepth:data/>", False),
        (1, xmp + b'<x GPano:ProjectionType="equirectangular"/>', False),
        (1, xmp + b"<title>A container at depth</title>", True),
        (1, b"http://ns.adobe.com/xmp/extension/\0", False),
    ]:
        segment = struct.pack(">HH", 0xFFE0 + m, len(data) + 2) + data
        yield f"APP{m}", j, j[:2] + segment + j[2:], same
    for pos in (j.index(b"\xff\xda", j.index(b"\xff\xda") + 2), len(j) - 2):
        for marker in (0xFFE4, 0xFFFE):
            seg = struct.pack(">HHB", marker, 3, 7)
            yield "late data", j, j[:pos] + seg + j[pos:], marker == 0xFFFE


def _png_pairs(im: Image.Image) -> Pairs:
    p = _save(im, "PNG")
    for tag in b"gmAP gdAT sTER zzZz iDOT tEXt sBIT".split():
        data = bytes([8]) * 3 if tag == b"sBIT" else b"Title\0a"
        same = tag in (b"iDOT", b"tEXt", b"sBIT")
        yield repr(tag), p, p[:33] + _chunk(tag, data) + p[33:], same
    for tag, value in [
        (b"pHYs", struct.pack(">IIB", 1, 2, 0)),
        (b"gAMA", bytes(4)),
        (b"cICP", b"\1\x0d\0\1"),
        (b"tEXt", b"mxfile\0<diagram/>"),
        (b"zTXt", b"Raw profile type icc\0\0x"),
        (b"iTXt", b"XML:com.adobe.xmp\0\1" + bytes(3) + b"packed"),
        (b"iTXt", b"XML:com.adobe.xmp" + bytes(5) + b"<GDepth:x/>"),
    ]:
        yield repr(tag), p, p[:33] + _chunk(tag, value) + p[33:], False
    plain = _chunk(b"iTXt", b"XML:com.adobe.xmp" + bytes(5) + b"<x>plain</x>")
    depth = _chunk(b"iTXt", b"XML:com.adobe.xmp" + bytes(5) + b"<GDepth:x/>")
    yield "plain XMP", p, p[:33] + plain + p[33:], True
    dated = _chunk(b"tEXt", b"create-date\x002001-02-03T04:05:06")
    yield "text date", p, p[:33] + dated + p[33:], True
    yield "two XMP", p, p[:33] + depth + plain + p[33:], False
    ex = Image.Exif()
    ex[270] = "description"
    yield "late EXIF", p, p[:-12] + _chunk(b"eXIf", ex.tobytes()[6:]) + p[-12:], True
    one = _save(im, "PNG", icc_profile=b"one")
    yield "ICC", one, _save(im, "PNG", icc_profile=b"two"), False
    for code, setting, same in [
        (0xA001, 1, True),
        (0xA001, 0xFFFF, True),
        (0xA001, 2, False),
        (0xA005, {1: "R98"}, True),
        (0xA005, {1: "R03"}, False),
        (0xA500, 2.2, False),
    ]:
        ex = Image.Exif()
        ex.get_ifd(ExifTags.IFD.Exif)[code] = setting
        yield str(code), p, _save(im, "PNG", exif=ex.tobytes()), same


def _hdr_pairs(im: Image.Image) -> Pairs:
    """Of Apple's note only the strength counts, wherever an editor put it."""
    grid = bytes(4) + struct.pack(">HH", 64, 64)
    g = _heif(im, grid=grid)
    hdr = []
    for note in (_apple(1), _apple(1, filler=b"moved"), _apple(3), b"Apple iOS\0?"):
        ex = Image.Exif()
        ex.get_ifd(ExifTags.IFD.Exif)[37500] = note
        hdr.append(_heif(im, grid=grid, text=ex.tobytes()))
    notes = []
    for strength in (1, 3):
        ex = Image.Exif()
        ex.get_ifd(ExifTags.IFD.Exif)[37500] = _apple(strength, tag=0x30)
        notes.append(ex.tobytes())
    a, b = (_heif(im, grid=grid, text=note) for note in notes)
    yield "gain value", a, b, False
    # The note counts only beside an HDR layer, in every format.
    a, b = (_save(im, "JPEG", exif=note) for note in notes)
    yield "JPEG without a layer", a, b, True
    segment = b"\xff\xe2\0\x0a21496:-1"
    yield "JPEG with a layer", a[:2] + segment + a[2:], b[:2] + segment + b[2:], False
    more: dict[str, Any] = {"save_all": True, "append_images": [im]}
    a, b = (_save(im, "MPO", exif=note, **more) for note in notes)
    yield "JPEG with a second picture", a, b, False
    a, b = (_save(im, "PNG", exif=note) for note in notes)
    yield "PNG without a layer", a, b, True
    layer = _chunk(b"gmAP", b"map")
    yield "PNG with a layer", a[:33] + layer + a[33:], b[:33] + layer + b[33:], False
    yield "headroom", g, hdr[0], False
    yield "rearranged note", hdr[0], hdr[1], True
    yield "other headroom", hdr[0], hdr[2], False
    yield "unreadable note", g, hdr[3], False


def _heic_pairs(im: Image.Image) -> Pairs:
    h = _heif(im)
    yield "last", h, h + bytes(4) + b"free" + bytes(5), True
    yield "dual", h, _heif(im, _box(b"colr", b"profabc")), False
    yield "clli", h, _heif(im, _box(b"clli", b"\0\1\0\2")), False
    yield "free", h, h + _box(b"free", b"secret"), False
    yield "64-bit padding", h, h + struct.pack(">I4sQ", 1, b"free", 21) + bytes(5), True
    yield "second file", h, h + _box(b"ftyp", b"mp42") + _box(b"mdat", b""), False
    yield "trailer", h, h + _box(b"sefd", b"data"), False
    yield "group", h, _heif(im, meta=_box(b"grpl", b"")), False
    yield "unknown", h, _heif(im, _box(b"zzzz", b"a")), False
    yield "pasp", h, _heif(im, _box(b"pasp", struct.pack(">II", 1, 2))), False
    yield "plain XMP", h, _heif(im, text=b"<x>spring again</x>"), True
    yield "spatial XMP", h, _heif(im, text=b"<x GPano:Type='sphere'/>"), False
    yield "zero padding", h, h + bytes(16), True
    grid = bytes(4) + struct.pack(">HH", 64, 64)
    crop = _box(b"clap", struct.pack(">8I", 32, 1, 32, 1, 0, 1, 0, 1))
    yield "crop", h, _heif(im, crop, grid=grid), False
    g = _heif(im, grid=grid)
    yield "aux", h, g, False
    x = _heif(im, grid=grid, text=b"<x/>")
    yield "aux text", x, _heif(im, grid=grid, text=b"<y/>"), False
    yield "grid in mdat", g, _heif(im, grid=grid[:-1] + b"?"), False
    ex = Image.Exif()
    ex[274] = 1
    upright = _heif(im, text=ex.tobytes())
    ex[274] = 6
    yield "unapplied", upright, _heif(im, text=ex.tobytes()), False
    rot, mirror = _box(b"irot", b"\1"), _box(b"imir", b"\0")
    yield "tile turn", g, _heif(im, grid=grid, tile=rot), False
    turned = _heif(im, grid=grid, tile=rot + mirror)
    yield "order", turned, _heif(im, grid=grid, tile=mirror + rot), False
    changed = bytearray(g)
    changed[g.rindex(b"hvcC") + 5] ^= 1
    yield "tile codec", g, bytes(changed), False
    off = h.index(b"mdat") - 4
    size = int.from_bytes(h[off : off + 4], "big")
    gap = _box(b"mdat", h[off + 8 : off + size] + b"x")
    yield "gap", h, h[:off] + gap + h[off + size :], False
    t = _save(im, "HEIF", tile_size=64, thumbnails=[32], exif=Image.Exif(), xmp=b"<x/>")
    yield "thumbnail", _save(im, "HEIF", tile_size=64), t, True
    yield "unknown role", t, t.replace(b"cdsc", b"unkn"), False
    yield "tiling", h, _save(im, "HEIF", tile_size=64), True
    alpha = b"urn:mpeg:hevc:2015:auxid:1"
    gain = b"urn:test:hdrgainmap".ljust(len(alpha), b"\0")
    for level in (100, 120):
        rgba = Image.new("RGBA", im.size, (255, 0, 0, level))
        plane = _save(rgba, "HEIF").replace(alpha, gain)
        yield "plane", h, plane, False
        h = plane


def test_pairs(path: Path) -> None:
    """Descriptive differences alone preserve equality. All others must survive."""
    im = Image.new("RGB", (128, 128), "red")
    for pairs in (_jpeg_pairs, _png_pairs, _heic_pairs, _hdr_pairs):
        for label, a, b, same in pairs(im):
            first = _digest(path, a)
            second = _digest(path, b)
            if label == "thumbnail":
                path.write_bytes(b.replace(b"thmb", b"unkn"))
                assert_that(hash_decoded_image(path)).is_instance_of(RelationReason)
            if label == "plane":
                fields = {e.name: e.value for e in second.descriptor}
                assert_that(fields["auxiliary"]).contains("urn:test:hdrgainmap")
                assert_that(_digest(path)).is_equal_to(second)
            assert_that(second == first).described_as(label).is_equal_to(same)


def test_followed_link_must_still_reach_open_picture(tmp_path: Path) -> None:
    """Repointing a link after open invalidates even equal decoded pixels."""
    a, b, link = [tmp_path / name for name in ("a.png", "b.png", "link")]
    Image.new("RGB", (8, 8)).save(a)
    b.write_bytes(a.read_bytes())
    link.symlink_to(a)
    assert_that(_digest(link)).is_equal_to(_digest(a))
    before = link.stat()
    with open_image_file(link) as image:
        link.unlink()
        link.symlink_to(b)
        result = hash_open_image(image, before=before)
    assert_that(result).is_equal_to(RelationReason.FILE_CHANGED)
