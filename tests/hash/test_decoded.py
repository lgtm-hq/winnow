"""Generated controls for complete, lossless image evidence."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import PIL
import pytest
from assertpy import assert_that
from PIL import ExifTags, Image, PngImagePlugin

from winnow._image_open import open_image_file, register_heif_decoder
from winnow.hash import ImageHasher, hash_decoded_image, hash_open_image
from winnow.hash.decoded import _roles, _Unsupported
from winnow.models.relations import ContentDigest, RelationReason


def _digest(path: Path) -> ContentDigest:
    """Require a verified digest, never equality of two refusals."""
    result = hash_decoded_image(path)
    if not isinstance(result, ContentDigest):
        raise AssertionError(result)
    return result


def test_dated_stripped_and_lossy(tmp_path: Path) -> None:
    """Only the byte copy has T1. The lossless export also has T2."""
    source, copy, stripped, lossy = (
        tmp_path / name for name in ("source.jpg", "copy", "export.png", "lossy.jpg")
    )
    exif = Image.Exif()
    taken = exif.get_ifd(ExifTags.IFD.Exif)
    taken[ExifTags.Base.DateTimeOriginal] = "2020:01:02 03:04:05"
    Image.linear_gradient("L").convert("RGB").save(source, exif=exif, quality=98)
    copy.write_bytes(source.read_bytes())
    with Image.open(source) as image:
        saved = image.getexif().get_ifd(ExifTags.IFD.Exif)
        date = saved[ExifTags.Base.DateTimeOriginal]
        assert_that(date).is_equal_to("2020:01:02 03:04:05")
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


def test_colour_and_metadata(tmp_path: Path) -> None:
    """Descriptive EXIF is irrelevant, but ICC and declared colour are content."""
    path = tmp_path / "source.png"
    image = Image.new("RGB", (4, 3), "navy")
    image.save(path)
    plain = _digest(path)
    tags = Image.Exif()
    tags[ExifTags.Base.ImageDescription] = "A description"
    image.save(path, exif=tags)
    assert_that(_digest(path)).is_equal_to(plain)
    tags.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.ColorSpace] = 1
    image.save(path, exif=tags)
    assert_that(_digest(path)).is_not_equal_to(plain)
    image.save(path, icc_profile=b"profile one")
    first = _digest(path)
    image.save(path, icc_profile=b"profile two")
    assert_that(_digest(path)).is_not_equal_to(first).is_not_equal_to(plain)
    for tag, data in ((b"gAMA", b"\0\0\xb1\x8f"), (b"cICP", b"\x01\x0d\0\x01")):
        chunks = PngImagePlugin.PngInfo()
        chunks.add(tag, data)
        image.save(path, pnginfo=chunks)
        assert_that(_digest(path)).is_not_equal_to(plain)


def test_red_blue_collision(tmp_path: Path) -> None:
    """The same perceptual hash does not establish decoded equality."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (64, 64), "red").save(a)
    Image.new("RGB", (64, 64), "blue").save(b)
    hasher = ImageHasher()
    assert_that(hasher.hash_file(a)).is_equal_to(hasher.hash_file(b))
    assert_that(_digest(a)).is_not_equal_to(_digest(b))


def test_alpha(tmp_path: Path) -> None:
    """All four straight samples count, even hidden RGB at alpha zero."""
    path = tmp_path / "alpha.png"
    variants = []
    for pixel in ((1, 2, 3, 0), (1, 2, 3, 1), (2, 2, 3, 0), (1, 2, 3, 255)):
        Image.new("RGBA", (1, 1), pixel).save(path)
        variants.append(_digest(path).digest)
    assert_that(variants).does_not_contain_duplicates()
    Image.new("P", (1, 1)).save(path, transparency=0)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
    Image.new("RGB", (1, 1)).save(path, transparency=(0, 0, 0))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


@pytest.mark.parametrize("ext", ["gif", "png", "tiff", "heic"], ids=str)
def test_hidden_frame(tmp_path: Path, ext: str) -> None:
    """Never infer equality of animations or documents from their first frame."""
    register_heif_decoder()
    first = Image.new("RGB", (64, 64), "red")
    for colour in ("blue", "green"):
        path = tmp_path / f"{colour}.{ext}"
        last = Image.new("RGB", first.size, colour)
        first.save(path, save_all=True, append_images=[last])
        assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def _chunk(tag: bytes, data: bytes) -> bytes:
    """Build a PNG chunk independently of Pillow's supported sample modes."""
    crc = struct.pack(">I", zlib.crc32(tag + data))
    return struct.pack(">I", len(data)) + tag + data + crc


def test_low_bits(tmp_path: Path) -> None:
    """Two distinct RGB16 inputs decode to the very same RGB8 in Pillow."""
    pixels = []
    for low in (1, 2):
        path = tmp_path / f"{low}.png"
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


def test_unknown_count_and_premultiplication(tmp_path: Path) -> None:
    """An absent item count and premultiplied samples cannot prove equality."""
    path = tmp_path / "unknown.png"
    Image.new("RGB", (1, 1)).save(path)
    before = path.lstat()
    with open_image_file(path) as image:
        delattr(image, "n_frames")
        assert_that(hash_open_image(image, before=before)).is_equal_to(
            RelationReason.UNSUPPORTED
        )
    Image.new("RGBA", (1, 1), (1, 1, 1, 2)).save(path, format="TIFF")
    # Change TIFF ExtraSamples from unassociated to associated alpha.
    field = struct.pack("<HHI", 338, 3, 1)
    path.write_bytes(path.read_bytes().replace(field + b"\x02", field + b"\x01"))
    with Image.open(path) as premultiplied:
        assert_that(premultiplied.getpixel((0, 0))).is_not_equal_to((1, 1, 1, 2))
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


@pytest.mark.parametrize("ext", ["jpg", "png", "heic"], ids=str)
def test_one_decode_and_truncation(tmp_path: Path, ext: str) -> None:
    """Share a decode with the scan and refuse even a missing trailer byte."""
    register_heif_decoder()
    path = tmp_path / f"picture.{ext}"
    Image.new("RGB", (64, 64), "blue").save(path)
    expected = _digest(path)
    before = path.lstat()
    with open_image_file(path) as image:
        assert_that(hash_open_image(image, before=before)).is_equal_to(expected)
        assert_that(image.fp).is_none()
        hasher = ImageHasher()
        assert_that(hasher.hash(image)).is_equal_to(hasher.hash_file(path))
    path.write_bytes(path.read_bytes()[:-1])
    assert_that(hash_decoded_image(path)).is_instance_of(RelationReason)


def test_changed_during_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A new file at the same path invalidates the digest of the held file."""
    path, other = tmp_path / "first.png", tmp_path / "second.png"
    Image.new("RGB", (2, 2)).save(path)
    other.write_bytes(path.read_bytes())
    before = path.lstat()
    with open_image_file(path) as image:
        load = image.load

        def replace() -> object:
            if other.exists():
                other.replace(path)
            return load()

        monkeypatch.setattr(image, "load", replace)
        assert_that(hash_open_image(image, before=before)).is_equal_to(
            RelationReason.FILE_CHANGED
        )


def test_heic_precision_and_decoder(tmp_path: Path) -> None:
    """Retain the actual HEVC decoder stack and refuse downconverted high depth."""
    import pillow_heif

    register_heif_decoder()
    path = tmp_path / "hevc.heic"
    Image.new("RGB", (64, 64)).save(path)
    fields = {item.name: item.value for item in _digest(path).descriptor}
    info = pillow_heif.libheif_info()
    assert_that(fields["libheif"]).is_equal_to(info["libheif"])
    assert_that(fields["hevc"]).is_equal_to(
        json.dumps(info["decoders"], sort_keys=True)
    )
    high = pillow_heif.from_bytes("RGB;16", (64, 64), bytes(64 * 64 * 6))
    high.save(path)
    with open_image_file(path) as image:
        assert_that(image.mode).is_equal_to("RGB")
        assert_that(image.info["bit_depth"]).is_greater_than(8)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def test_damaged_and_extra_data(tmp_path: Path) -> None:
    """Reject a bad IDAT checksum and a second JPEG after the first EOI."""
    path = tmp_path / "picture"
    image = Image.new("RGB", (12, 12))
    image.save(path, format="PNG")
    damaged = bytearray(path.read_bytes())
    damaged[-13] ^= 1
    path.write_bytes(damaged)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)
    image.save(path, format="JPEG")
    path.write_bytes(path.read_bytes() * 2)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def test_full_frame_and_decoder_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hash through the final partial block, and never mix decoder versions."""
    path = tmp_path / "large.png"
    image = Image.new("RGB", (501, 300))
    image.save(path)
    plain = _digest(path)
    image.putpixel((500, 299), (1, 0, 0))
    image.save(path)
    changed = _digest(path)
    assert_that(changed).is_not_equal_to(plain)
    monkeypatch.setattr(PIL, "__version__", "future")
    assert_that(_digest(path)).is_not_equal_to(changed)


def test_pixel_limit_and_bad_orientation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversized or ambiguously oriented picture is never exact evidence."""
    path = tmp_path / "invalid.png"
    tags = Image.Exif()
    tags[ExifTags.Base.Orientation] = 9
    Image.new("RGB", (10, 10)).save(path, exif=tags)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 20)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)


def test_full_precision_significant_bits(tmp_path: Path) -> None:
    """Full-depth sBIT is redundant, but lower precision is not."""
    path = tmp_path / "screen.png"
    Image.new("RGB", (4, 3)).save(path)
    plain, data = _digest(path), path.read_bytes()
    for bits in (8, 7):
        path.write_bytes(data[:33] + _chunk(b"sBIT", bytes([bits]) * 3) + data[33:])
        expected = plain if bits == 8 else RelationReason.UNSUPPORTED
        assert_that(hash_decoded_image(path)).is_equal_to(expected)


def test_tiled_phone_picture(tmp_path: Path) -> None:
    """Only the main grid counts, regardless of thumbnail, EXIF or XMP."""
    register_heif_decoder()
    path = tmp_path / "grid.heic"
    image = Image.new("RGB", (254, 192), "red")
    image.save(path, tile_size=128)
    plain = _digest(path)
    image.save(path, tile_size=128, thumbnails=[64], exif=Image.Exif(), xmp=b"<x/>")
    data = path.read_bytes()
    assert_that(data).contains(b"dimg", b"thmb", b"cdsc")
    assert_that(_digest(path)).is_equal_to(plain)
    for tag in (b"thmb", b"hvcC"):
        path.write_bytes(data.replace(tag, b"unkn", 1))
        assert_that(hash_decoded_image(path)).is_instance_of(RelationReason)


@pytest.mark.parametrize("hdr", [False, True], ids=["mpo", "ultra-hdr"])
def test_mpf_inventory(tmp_path: Path, hdr: bool) -> None:
    """Hash each indexed JPEG and reject an incomplete inventory."""
    path = tmp_path / "extra.mpo"
    image = Image.new("RGB", (64, 64), "red")
    image.save(path, format="JPEG")
    base = _digest(path)
    for colour in ("blue", "green"):
        extra = Image.new("RGB", image.size, colour)
        xmp = b'<xml hdrgm:Version="1.0"/>' if hdr else b""
        image.save(path, save_all=True, append_images=[extra], xmp=xmp)
        current = _digest(path)
        assert_that(current).is_not_equal_to(base)
        base = current
    path.write_bytes(path.read_bytes()[:-2])
    assert_that(hash_decoded_image(path)).is_instance_of(RelationReason)


def test_auxiliary_content(tmp_path: Path) -> None:
    """Retype a monochrome alpha item as an HDR plane without moving extents."""
    register_heif_decoder()
    path = tmp_path / "aux.heic"
    alpha = b"urn:mpeg:hevc:2015:auxid:1"
    gain = b"urn:test:hdrgainmap".ljust(len(alpha), b"\0")
    Image.new("RGB", (64, 64), "red").save(path)
    digests = [_digest(path)]
    for level in (100, 120):
        Image.new("RGBA", (64, 64), (255, 0, 0, level)).save(path)
        path.write_bytes(path.read_bytes().replace(alpha, gain))
        result = _digest(path)
        assert_that(_digest(path)).is_equal_to(result)
        fields = {e.name: e.value for e in result.descriptor}
        assert_that(fields["auxiliary"]).contains("urn:test:hdrgainmap")
        digests.append(result)
    assert_that(digests).does_not_contain_duplicates()


def test_text_describing_an_auxiliary_picture(tmp_path: Path) -> None:
    """The text says how to apply an HDR plane, so it is part of the content."""
    register_heif_decoder()
    path = tmp_path / "aux.heic"
    alpha = b"urn:mpeg:hevc:2015:auxid:1"
    gain = b"urn:test:hdrgainmap".ljust(len(alpha), b"\0")
    digests = {}
    for text in (b"<x>1</x>", b"<x>2</x>"):
        Image.new("RGBA", (64, 64), (255, 0, 0, 100)).save(path, xmp=text)
        data = bytearray(path.read_bytes().replace(alpha, gain))
        path.write_bytes(data)
        digests["picture", text] = _digest(path)
        # A reference is its role, source, count and target.
        plane = data.index(b"auxl") + 4
        target = data.index(b"cdsc") + 8
        data[target : target + 2] = data[plane : plane + 2]
        path.write_bytes(data)
        digests["plane", text] = _digest(path)
    assert_that(digests["picture", b"<x>1</x>"]).is_equal_to(
        digests["picture", b"<x>2</x>"]
    )
    assert_that({value.digest for value in digests.values()}).is_length(3)


def _reference(role: bytes, source: int, *targets: int) -> bytes:
    body = struct.pack(f">{2 + len(targets)}H", source, len(targets), *targets)
    return struct.pack(">I4s", 8 + len(body), role) + body


def test_tiled_auxiliary_picture() -> None:
    """An HDR plane can be cut into tiles, and no tile belongs to two pictures."""
    items = {1: b"grid", 2: b"hvc1", 3: b"hvc1", 4: b"grid", 5: b"hvc1", 6: b"mime"}
    table = bytes(4) + _reference(b"dimg", 1, 2, 3) + _reference(b"auxl", 4, 1)
    table += _reference(b"cdsc", 6, 4)
    grids, aux = _roles(table + _reference(b"dimg", 4, 5), 1, items)
    assert_that(grids).is_equal_to({1: (2, 3), 4: (5,)})
    assert_that(aux).is_equal_to({4: [6]})
    for tail in (b"", _reference(b"dimg", 4, 3), _reference(b"dimg", 4, 5, 5)):
        assert_that(_roles).raises(_Unsupported).when_called_with(
            table + tail, 1, items
        )


def test_video_behind_the_picture(tmp_path: Path) -> None:
    """A second file at the end is content. Padding with a 64-bit length is not."""
    register_heif_decoder()
    path = tmp_path / "motion.heic"
    Image.new("RGB", (64, 64), "red").save(path)
    plain, data = _digest(path), path.read_bytes()
    path.write_bytes(data + struct.pack(">I4sQ", 1, b"free", 21) + b"empty")
    assert_that(_digest(path)).is_equal_to(plain)
    video = struct.pack(">I4s8s", 16, b"ftyp", b"mp42") + struct.pack(
        ">I4s", 8, b"mdat"
    )
    path.write_bytes(data + video)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)


def test_read_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail closed on an expired time budget or a file beyond the byte cap."""
    path = tmp_path / "large.png"
    Image.new("RGB", (4, 3)).save(path)
    monkeypatch.setattr("winnow.hash.decoded._SECONDS", 0)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.INCOMPLETE)
    with path.open("ab") as stream:
        stream.truncate((128 << 20) + 1)
    assert_that(hash_decoded_image(path)).is_equal_to(RelationReason.UNSUPPORTED)
