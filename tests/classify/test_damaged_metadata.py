"""An image whose pixels open gets a result, however damaged its metadata is.

Every damaged file is made in the test. The EXIF is written by hand, because
Pillow does not write damaged EXIF.
"""

from __future__ import annotations

import errno
import struct
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest
from assertpy import assert_that
from loguru import logger
from PIL import ExifTags, Image

from winnow.classify import _image as image_module
from winnow.classify import (
    detect_ai_generated,
    detect_photo_or_graphic,
    detect_screenshot,
)
from winnow.exceptions import HashError, MediaError
from winnow.hash import ImageHasher

_FIXTURES: Final[Path] = Path(__file__).parents[1] / "media" / "fixtures"
_SIZE: Final[tuple[int, int]] = (16, 16)
_CLASSIFIERS: Final[tuple[Callable[..., object], ...]] = (
    detect_ai_generated,
    detect_photo_or_graphic,
    detect_screenshot,
)

_PHOTOMETRIC: Final[int] = 0x0106
_MAKE: Final[int] = 0x010F
_ORIENTATION: Final[int] = 0x0112
_XMP: Final[int] = 0x02BC
_EXIF_IFD: Final[int] = 0x8769
_GPS_IFD: Final[int] = 0x8825
_ISO: Final[int] = 0x8827
_FLASH_ENERGY: Final[int] = 0x920B
_FLASH_ENERGY_AGAIN: Final[int] = 0xA20B
_BYTE: Final[int] = 1
_ASCII: Final[int] = 2
_SHORT: Final[int] = 3
_LONG: Final[int] = 4
_SIGNED_LONG: Final[int] = 9

_Entry = tuple[int, int, bytes]
"""Type, count and the four value bytes of one directory entry."""

_FAR: Final[_Entry] = (_LONG, 1, b"\xf0\xff\xff\xff")
_LOOP: Final[_Entry] = (_LONG, 1, struct.pack("<L", 8))
"""Points back to the base directory of the block :func:`_exif` writes."""
_NEGATIVE: Final[_Entry] = (_SIGNED_LONG, 1, b"\xff\xff\xff\xff")
_TURNED: Final[_Entry] = (_SHORT, 1, struct.pack("<HH", 6, 0))


def _directory(entries: Mapping[int, _Entry]) -> bytes:
    """Return a little-endian TIFF directory.

    Args:
        entries: Entries by tag.

    Returns:
        The directory, with no directory after it.
    """
    body = b"".join(
        struct.pack("<HHL4s", tag, *entries[tag]) for tag in sorted(entries)
    )
    return struct.pack("<H", len(entries)) + body + bytes(4)


def _exif(
    changes: Mapping[int, _Entry] | None = None,
    *,
    sub_changes: Mapping[int, _Entry] | None = None,
) -> bytes:
    """Return an EXIF block with a Make, an ISO in its ExifIFD, and a GPS block.

    Args:
        changes: Base entries to add or replace.
        sub_changes: ExifIFD entries to add or replace.

    Returns:
        The block, from its byte order mark on.
    """
    changes = changes or {}
    count = len({_MAKE, _EXIF_IFD, _GPS_IFD} | set(changes))
    sub = {_ISO: (_SHORT, 1, struct.pack("<HH", 400, 0)), **(sub_changes or {})}
    base_size, sub_size = 2 + count * 12 + 4, 2 + len(sub) * 12 + 4
    entries: dict[int, _Entry] = {
        _MAKE: (_ASCII, 4, b"Cam\0"),
        _EXIF_IFD: (_LONG, 1, struct.pack("<L", 8 + base_size)),
        _GPS_IFD: (_LONG, 1, struct.pack("<L", 8 + base_size + sub_size)),
    }
    return (
        b"II*\0"
        + struct.pack("<L", 8)
        + _directory({**entries, **changes})
        + _directory(sub)
        + _directory({1: (_ASCII, 2, b"N\0\0\0")})
    )


def _write_image(path: Path, *, exif: bytes) -> Path:
    """Write a small image carrying the given EXIF block.

    Args:
        path: File to write. Its suffix picks the format.
        exif: EXIF block, from its byte order mark on.

    Returns:
        The path.
    """
    Image.new("RGB", _SIZE, (200, 10, 30)).save(path, exif=b"Exif\0\0" + exif)
    return path


def _write_tiff(
    path: Path,
    *,
    changes: Mapping[int, _Entry],
    compression: str = "raw",
    loop: int | None = None,
    image: Image.Image | None = None,
) -> Path:
    """Write a small TIFF that has a Make and the given entries.

    Args:
        path: File to write.
        changes: Entries to add to the file's directory.
        compression: Pillow's name of the compression.
        loop: Pointer tag to add that points back to the file's own directory.
        image: The picture; a plain one when not given.

    Returns:
        The path.
    """
    picture = image or Image.new("RGB", _SIZE, (200, 10, 30))
    picture.save(path, compression=compression)
    data = path.read_bytes()
    data += bytes(len(data) % 2)
    (start,) = struct.unpack_from("<L", data, 4)
    (count,) = struct.unpack_from("<H", data, start)
    entries: dict[int, _Entry] = {_MAKE: (_ASCII, 4, b"Cam\0")}
    for index in range(count):
        tag, kind, number, value = struct.unpack_from(
            "<HHL4s",
            data,
            start + 2 + index * 12,
        )
        entries[tag] = (kind, number, value)
    if loop is not None:
        entries[loop] = (_LONG, 1, struct.pack("<L", len(data)))
    path.write_bytes(
        data[:4]
        + struct.pack("<L", len(data))
        + data[8:]
        + _directory({**entries, **changes}),
    )
    return path


def _write_png(path: Path, *chunks: tuple[bytes, bytes], after: bool = False) -> Path:
    """Write a small PNG with extra chunks.

    Args:
        path: File to write.
        *chunks: Chunk types and contents.
        after: Put the chunks after the pixels instead of before them.

    Returns:
        The path.
    """
    Image.new("RGB", _SIZE, (200, 10, 30)).save(path)
    data = path.read_bytes()
    at = data.index(b"IEND" if after else b"IDAT") - 4
    extra = b"".join(
        struct.pack(">L", len(content))
        + kind
        + content
        + struct.pack(">L", zlib.crc32(kind + content))
        for kind, content in chunks
    )
    path.write_bytes(data[:at] + extra + data[at:])
    return path


def _fail_on_disk(*_: object) -> None:
    """Stand in for a read that the disk fails.

    Raises:
        OSError: Always.
    """
    raise OSError(errno.EIO, "disk failed")


def _read(path: Path) -> tuple[dict[str, str], dict[str, str], str | None]:
    """Classify a file with every classifier, then read its metadata.

    Args:
        path: The image.

    Returns:
        Its EXIF tags, text chunks and XMP.
    """
    for classify in _CLASSIFIERS:
        assert_that(classify(path)).is_not_none()
    with image_module.open_image(path) as image:
        return (
            dict(image_module.extract_exif(image)),
            dict(image_module.extract_text_chunks(image)),
            image_module.extract_xmp(image),
        )


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
@pytest.mark.parametrize(
    "exif",
    [
        pytest.param(bytes(64), id="zeros"),
        pytest.param(b"XX" + _exif()[2:], id="byte-order-mark"),
        pytest.param(b"MM" + _exif()[2:], id="other-byte-order"),
        pytest.param(b"II\x63\0" + _exif()[4:], id="magic-number"),
        pytest.param(b"II\x2b\0" + _exif()[4:], id="bigtiff-header"),
        pytest.param(_exif()[:3], id="cut-in-mark"),
        pytest.param(_exif()[:6], id="cut-in-header"),
        pytest.param(_exif()[:8], id="cut-after-header"),
        pytest.param(_exif()[:4] + b"\xf0\xff\xff\xff", id="base-block-out-of-range"),
    ],
)
def test_unreadable_exif_counts_as_missing(
    tmp_path: Path,
    suffix: str,
    exif: bytes,
) -> None:
    """EXIF whose start is damaged gives the result of an image without EXIF."""
    tags, _, _ = _read(_write_image(tmp_path / f"image.{suffix}", exif=exif))

    assert_that(tags).is_empty()


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
@pytest.mark.parametrize(
    "pointer",
    [
        pytest.param(_FAR, id="out-of-range"),
        pytest.param(_LOOP, id="loop"),
        pytest.param(_NEGATIVE, id="negative"),
        pytest.param((_ASCII, 4, b"abc\0"), id="text"),
    ],
)
@pytest.mark.parametrize("block", [_EXIF_IFD, _GPS_IFD], ids=["exif", "gps"])
def test_damaged_sub_block_keeps_the_base_block(
    tmp_path: Path,
    suffix: str,
    pointer: _Entry,
    block: int,
) -> None:
    """A damaged ExifIFD or GPS block costs only the tags inside it."""
    exif = _exif({block: pointer})
    path = _write_image(tmp_path / f"image.{suffix}", exif=exif)

    tags, _, _ = _read(path)

    assert_that(tags).contains_entry({"Make": "Cam"})
    assert_that("ISOSpeedRatings" in tags).is_equal_to(block == _GPS_IFD)


@pytest.mark.parametrize("block", [_EXIF_IFD, _GPS_IFD], ids=["exif", "gps"])
@pytest.mark.parametrize("suffix", ["jpg", "png", "webp", "tiff", "lzw.tiff"])
def test_looping_pointer_gives_a_result(
    tmp_path: Path,
    suffix: str,
    block: int,
) -> None:
    """A sub-block pointer back to the base block is followed once."""
    path = tmp_path / f"image.{suffix}"
    if suffix.endswith("tiff"):
        compression = "tiff_lzw" if suffix.startswith("lzw") else "raw"
        _write_tiff(path, changes={}, compression=compression, loop=block)
    else:
        _write_image(path, exif=_exif({block: _LOOP}))

    tags, _, _ = _read(path)

    assert_that(tags).contains_entry({"Make": "Cam"})
    with Image.open(path) as image:
        looped = image.getexif().get_ifd(block)
    # The block holds the base block's own pointer again, so this is a loop.
    assert_that(looped).contains_key(_MAKE, block)


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
@pytest.mark.parametrize("block", ["base", "exif"])
def test_two_tags_with_one_name_keep_their_order(
    tmp_path: Path,
    suffix: str,
    block: str,
) -> None:
    """The last of two tags counts in the base block, the first in the ExifIFD."""
    pair: dict[int, _Entry] = {
        _FLASH_ENERGY: (_SHORT, 1, struct.pack("<HH", 1, 0)),
        _FLASH_ENERGY_AGAIN: (_SHORT, 1, struct.pack("<HH", 2, 0)),
    }
    exif = _exif(pair) if block == "base" else _exif(sub_changes=pair)
    path = _write_image(tmp_path / f"image.{suffix}", exif=exif)
    with Image.open(path) as image:
        raw = image.getexif()
        source = raw if block == "base" else raw.get_ifd(ExifTags.IFD.Exif)
        in_order = [str(source[tag]) for tag in source if tag in pair]
    assert_that(in_order).is_length(2)

    tags, _, _ = _read(path)

    expected = in_order[-1] if block == "base" else in_order[0]
    assert_that(tags).contains_entry({"FlashEnergy": expected})


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp"])
def test_damaged_tag_keeps_the_other_tags(tmp_path: Path, suffix: str) -> None:
    """A tag that Pillow lists but cannot return costs only itself."""
    two_values: _Entry = (_SHORT, 2, struct.pack("<HH", 2, 2))
    path = _write_image(
        tmp_path / f"image.{suffix}",
        exif=_exif({_PHOTOMETRIC: two_values}),
    )

    tags, _, _ = _read(path)

    assert_that(tags).contains_entry({"Make": "Cam"}, {"ISOSpeedRatings": "400"})
    assert_that(tags).does_not_contain_key("PhotometricInterpretation")


def test_cut_exif_keeps_the_tags_before_the_cut(tmp_path: Path) -> None:
    """EXIF that ends inside the base block keeps the entries before the end."""
    path = _write_image(tmp_path / "image.png", exif=_exif()[: 8 + 2 + 12 + 5])

    tags, _, _ = _read(path)

    assert_that(tags).is_equal_to({"Make": "Cam"})


def test_heic_with_overwritten_exif_gives_a_result(tmp_path: Path) -> None:
    """A HEIC whose EXIF is overwritten with zeros counts as having none."""
    pytest.importorskip("pillow_heif")
    data = (_FIXTURES / "dated.heic").read_bytes()
    path = tmp_path / "damaged.heic"
    path.write_bytes(data[:510] + bytes(len(data) - 510))

    tags, _, _ = _read(path)

    assert_that(tags).is_empty()


def test_heic_with_damaged_sub_block_keeps_the_base_block(tmp_path: Path) -> None:
    """A HEIC whose ExifIFD pointer is negative keeps its base date."""
    pytest.importorskip("pillow_heif")
    data = (_FIXTURES / "dated.heic").read_bytes()
    order = "<" if b"II*\0" in data else ">"
    pointer = struct.pack(f"{order}HHL", _EXIF_IFD, _LONG, 1)
    at = data.index(pointer)
    negative = struct.pack(f"{order}HHLl", _EXIF_IFD, _SIGNED_LONG, 1, -1)
    path = tmp_path / "damaged.heic"
    path.write_bytes(data[:at] + negative + data[at + len(negative) :])

    tags, _, _ = _read(path)

    assert_that(tags).contains_entry({"DateTime": "2024:03:02 00:00:00"})
    assert_that(tags).does_not_contain_key("DateTimeOriginal")


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw"])
@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({_EXIF_IFD: _FAR}, id="exif-out-of-range"),
        pytest.param({_EXIF_IFD: _NEGATIVE}, id="exif-negative"),
        pytest.param({_GPS_IFD: _FAR}, id="gps-out-of-range"),
        pytest.param({_GPS_IFD: _NEGATIVE}, id="gps-negative"),
        pytest.param({_XMP: (_ASCII, 4, b"<x>\0")}, id="xmp-as-text"),
        pytest.param({_XMP: (_SHORT, 2, b"<x/>")}, id="xmp-as-numbers"),
    ],
)
def test_tiff_with_damaged_metadata_gives_a_result(
    tmp_path: Path,
    changes: Mapping[int, _Entry],
    compression: str,
) -> None:
    """Metadata that Pillow reads while decoding a TIFF does not fail the decode."""
    path = _write_tiff(
        tmp_path / "image.tiff",
        changes=changes,
        compression=compression,
    )

    tags, _, _ = _read(path)

    assert_that(tags).contains_entry({"Make": "Cam"})


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw"])
def test_tiff_with_damaged_pixels_and_metadata_still_fails(
    tmp_path: Path,
    compression: str,
) -> None:
    """Damaged metadata does not hide that the pixels cannot be decoded."""
    path = _write_tiff(
        tmp_path / "image.tiff",
        changes={_EXIF_IFD: _NEGATIVE, 0x0111: _FAR},
        compression=compression,
    )

    for classify in _CLASSIFIERS:
        with pytest.raises(MediaError, match="could not read image"):
            classify(path)


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw"])
@pytest.mark.parametrize(
    "xmp",
    [
        pytest.param((_BYTE, 4, b"<x/>"), id="bytes"),
        pytest.param((_ASCII, 4, b"<x>\0"), id="text"),
        pytest.param((_SHORT, 2, b"<x/>"), id="numbers"),
        pytest.param((_LONG, 1, b"<x/>"), id="one-number"),
    ],
)
def test_turned_tiff_with_damaged_xmp_is_still_turned(
    tmp_path: Path,
    xmp: _Entry,
    compression: str,
) -> None:
    """XMP of the wrong type costs neither the pixels nor their orientation."""
    stored = Image.linear_gradient("L").resize((24, 16)).convert("RGB")
    path = _write_tiff(
        tmp_path / "image.tiff",
        changes={_ORIENTATION: _TURNED, _XMP: xmp},
        compression=compression,
        image=stored,
    )
    shown = stored.transpose(Image.Transpose.ROTATE_270)

    tags, _, _ = _read(path)

    assert_that(tags).contains_entry({"Make": "Cam"})
    with image_module.open_image(path) as image:
        assert_that(image.size).is_equal_to((16, 24))
        assert_that(image.tobytes()).is_equal_to(shown.tobytes())


@pytest.mark.parametrize("reader", ["load_from_fp", "get_ifd"])
def test_disk_error_in_a_tiff_is_not_taken_for_damage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
) -> None:
    """A failing disk fails the file; no result is made without its orientation."""
    path = _write_tiff(
        tmp_path / "image.tiff",
        changes={_ORIENTATION: _TURNED},
        loop=_EXIF_IFD,
    )
    monkeypatch.setattr(Image.Exif, reader, _fail_on_disk)

    with pytest.raises(HashError):
        ImageHasher().hash_file(path)
    for classify in _CLASSIFIERS:
        with pytest.raises(MediaError, match="could not read image"):
            classify(path)


def test_invalid_seek_to_the_start_of_the_exif_is_not_taken_for_damage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a pointer can be damaged so that seeking to it is invalid."""

    def _refuse(*_: object) -> None:
        """Stand in for a seek that the system refuses.

        Raises:
            OSError: Always.
        """
        raise OSError(errno.EINVAL, "invalid seek")

    path = _write_tiff(tmp_path / "image.tiff", changes={_ORIENTATION: _TURNED})
    monkeypatch.setattr(Image.Exif, "load_from_fp", _refuse)

    with pytest.raises(HashError):
        ImageHasher().hash_file(path)


@pytest.mark.parametrize("reader", ["load", "get_ifd", "__getitem__"])
def test_disk_error_is_not_taken_for_damaged_exif(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
) -> None:
    """An error of the system while EXIF is read is raised, not logged."""
    path = _write_image(tmp_path / "image.png", exif=_exif())

    with image_module.open_image(path) as image:
        monkeypatch.setattr(Image.Exif, reader, _fail_on_disk)
        with pytest.raises(OSError, match="disk") as caught:
            image_module.extract_exif(image)

    assert_that(caught.value.errno).is_equal_to(errno.EIO)


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize(
    "chunk",
    [
        pytest.param((b"zTXt", b"note\0\0not compressed"), id="bad-compression"),
        pytest.param((b"iTXt", b"note\0\0\0\0\0\xff\xfe"), id="bad-utf-8"),
        pytest.param((b"iTXt", b"note\0"), id="cut"),
        pytest.param((b"tEXt", b"xmp\0<x/>"), id="text-named-xmp"),
        pytest.param((b"tEXt", b"exif\0junk"), id="text-named-exif"),
        pytest.param(
            (b"zTXt", b"exif\0\0" + zlib.compress(b"junk")),
            id="packed-text-named-exif",
        ),
        pytest.param(
            (b"tEXt", b"Raw profile type exif\0\nexif\n4\nzzzz"),
            id="exif-not-hexadecimal",
        ),
        pytest.param(
            (b"tEXt", b"Raw profile type exif\0\nexif\n4\n00112233"),
            id="exif-in-text-damaged",
        ),
    ],
)
def test_damaged_text_chunk_keeps_the_other_chunks(
    tmp_path: Path,
    chunk: tuple[bytes, bytes],
    after: bool,
) -> None:
    """A damaged PNG text chunk costs only itself."""
    path = _write_png(
        tmp_path / "image.png",
        (b"tEXt", b"parameters\0a cat"),
        chunk,
        (b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0<x:xmpmeta/>"),
        after=after,
    )

    _, text, xmp = _read(path)

    assert_that(text).contains_entry({"parameters": "a cat"})
    assert_that(xmp).is_not_none()
    assert_that(detect_ai_generated(path).is_ai_generated).is_true()


def test_misplaced_xmp_text_keeps_the_exif(tmp_path: Path) -> None:
    """A PNG text that Pillow takes for XMP does not cost the EXIF tags."""
    path = _write_png(
        tmp_path / "image.png",
        (b"eXIf", _exif()),
        (b"tEXt", b"xmp\0<x/>"),
    )

    tags, _, xmp = _read(path)

    assert_that(tags).contains_entry({"Make": "Cam"}, {"ISOSpeedRatings": "400"})
    assert_that(xmp).is_equal_to("<x/>")


@pytest.mark.parametrize(
    "exif",
    [bytes(64), _exif({_EXIF_IFD: _NEGATIVE})],
    ids=["header", "sub-block"],
)
def test_damaged_exif_is_logged_once_with_the_file(tmp_path: Path, exif: bytes) -> None:
    """One debug line names the file whose EXIF is damaged."""
    path = _write_image(tmp_path / "image.png", exif=exif)
    messages: list[str] = []
    sink = logger.add(messages.append, level="DEBUG", format="{level} {message}")
    try:
        detect_screenshot(path)
    finally:
        logger.remove(sink)

    about_exif = [message for message in messages if "EXIF" in message]
    assert_that(about_exif).is_length(1)
    assert_that(about_exif[0]).starts_with("DEBUG").contains(str(path))


@pytest.mark.parametrize("reader", ["getexif", "get_ifd"])
def test_memory_error_is_not_taken_for_damage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: str,
) -> None:
    """Running out of memory says nothing about the file, so it is raised."""

    def _no_memory(*_: object) -> None:
        raise MemoryError

    path = _write_image(tmp_path / "image.png", exif=_exif())
    owner = Image.Image if reader == "getexif" else Image.Exif

    with image_module.open_image(path) as image:
        monkeypatch.setattr(owner, reader, _no_memory)
        with pytest.raises(MemoryError):
            image_module.extract_exif(image)
