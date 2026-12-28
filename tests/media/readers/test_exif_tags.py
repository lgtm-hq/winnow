"""Tests for the bounded reader of exifread-named tags (#564)."""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Sequence
from types import ModuleType

import exifread
import pytest
from assertpy import assert_that

from winnow.media.readers import _exif_tags, _segments
from winnow.media.readers._exif_tags import find_exif, named_tags
from winnow.media.readers._segments import MAX_COPIES

_BYTE, _TEXT, _SHORT, _LONG, _RATIO, _RAW, _FLOAT = 1, 2, 3, 4, 5, 7, 11
_WIDTHS = {_BYTE: 1, _TEXT: 1, _SHORT: 2, _LONG: 4, _RATIO: 8, _RAW: 1, _FLOAT: 4}

_Tag = tuple[int, int, bytes | str]


def _structure(endian: str, *directories: Sequence[_Tag], pages: int = 1) -> bytes:
    """Build a TIFF structure.

    Args:
        endian: Its byte order.
        directories: ``(tag, type, value bytes)`` entries of each directory. A
            text value ``"@n"`` is the offset of directory ``n``.
        pages: How many of the first directories form the chain of images.

    Returns:
        The directories in order, then their longer values.
    """
    offsets = [8]
    for entries in directories:
        offsets.append(offsets[-1] + 2 + 12 * len(entries) + 4)
    values, body = bytearray(), bytearray()
    for number, entries in enumerate(directories):
        body += struct.pack(f"{endian}H", len(entries))
        for tag, kind, value in entries:
            if isinstance(value, str):
                value = struct.pack(f"{endian}I", offsets[int(value[1:])])
            count = len(value) // _WIDTHS[kind]
            body += struct.pack(f"{endian}HHI", tag, kind, count)
            if len(value) <= 4:
                body += value.ljust(4, b"\0")
            else:
                body += struct.pack(f"{endian}I", offsets[-1] + len(values))
                values += value
        following = offsets[number + 1] if number + 1 < pages else 0
        body += struct.pack(f"{endian}I", following)
    order = b"II" if endian == "<" else b"MM"
    return bytes(order + struct.pack(f"{endian}HI", 42, 8) + body + values)


def _camera(endian: str) -> bytes:
    """Build what a camera writes: thumbnail, ExifIFD, GPS, interoperability.

    Args:
        endian: Its byte order.

    Returns:
        The structure.
    """

    def pack(code: str, *numbers: float) -> bytes:
        return struct.pack(f"{endian}{len(numbers)}{code}", *numbers)

    return _structure(
        endian,
        [
            (0x010E, _TEXT, "Caf\u00e9 at noon\0".encode()),
            (0x010F, _TEXT, b"Winnow\0"),
            (0x0111, _LONG, pack("I", *range(1200))),
            (0x0112, _SHORT, pack("H", 6)),
            (0x0117, _LONG, pack("I", *range(60))),
            (0x011A, _RATIO, pack("I", 72, 1)),
            (0x0132, _TEXT, b"2024:03:02 00:00:00\0"),
            (0x02BC, _BYTE, b"<x:xmpmeta/>"),
            (0x8769, _LONG, "@3"),
            (0x8825, _LONG, "@4"),
            (0x9999, _FLOAT, pack("f", 1.5, 2.5)),
        ],
        [(0x0103, _SHORT, pack("H", 6)), (0x0201, _LONG, pack("I", 20))],
        [(0x0100, _SHORT, pack("H", 160))],
        [
            (0x829D, _RATIO, pack("I", 0, 0)),
            (0x9000, _RAW, b"0232"),
            (0x9003, _TEXT, b"2024:03:01 12:34:56\0"),
            (0x9101, _RAW, b"\1\2\3\0"),
            (0x927C, _RAW, b"Canon\0\0\0"),
            (0x9286, _RAW, b"ASCII\0\0\0hello"),
            (0xA002, _LONG, pack("I", 4032)),
            (0xA005, _LONG, "@5"),
            (0xA460, _SHORT, pack("H", 2)),
        ],
        [
            (0x0001, _TEXT, b"N\0"),
            (0x0002, _RATIO, pack("I", 35, 1, 40, 1, 1234, 100)),
            (0x001F, _RATIO, pack("I", 47, 10)),
        ],
        [(0x0001, _TEXT, b"R98\0"), (0x0055, _SHORT, pack("H", 4))],
        pages=3,
    )


def _exifread(data: bytes) -> dict[str, str]:
    """Read a healthy structure with exifread alone.

    Args:
        data: The structure.

    Returns:
        Its tags, without the thumbnail's bytes.
    """
    found = exifread.process_file(io.BytesIO(data), details=False)
    return {name: str(tag) for name, tag in found.items() if name != "JPEGThumbnail"}


@pytest.mark.parametrize("endian", ["<", ">"], ids=["little", "big"])
def test_named_tags_are_exactly_those_of_exifread(endian: str) -> None:
    """Every directory, name and rendered value is the one exifread gives."""
    data = _camera(endian)

    tags, problems = named_tags(io.BytesIO(data))

    assert_that(tags).is_equal_to(_exifread(data))
    assert_that(problems).is_empty()
    assert_that(tags).contains_key(
        *("Image Make", "Thumbnail Compression", "IFD 2 ImageWidth"),
        *("EXIF DateTimeOriginal", "GPS GPSLatitude", "GPS Tag 0x001F"),
        *("Interoperability InteroperabilityIndex", "Image GPSInfo"),
    )


@pytest.mark.parametrize("endian", ["<", ">"], ids=["little", "big"])
@pytest.mark.parametrize("dropped", [1, 9, 40, 200])
def test_values_cut_off_read_as_with_exifread(endian: str, dropped: int) -> None:
    """Values past the end keep their tags as before, and are reported."""
    data = _camera(endian)[:-dropped]

    tags, problems = named_tags(io.BytesIO(data))

    assert_that(tags).is_equal_to(_exifread(data))
    assert_that(problems).is_not_empty()


def test_a_damaged_entry_count_keeps_the_real_entries() -> None:
    """A directory that declares too many entries still gives its own."""
    data = bytearray(_structure("<", [(0x010F, _TEXT, b"Winnow\0")]))
    data[9] = 0x80

    tags, problems = named_tags(io.BytesIO(bytes(data)))

    assert_that(tags["Image Make"]).is_equal_to("Winnow")
    assert_that(problems[0]).contains("declares 32769 entries")


def test_a_text_length_past_the_file_costs_no_other_tag() -> None:
    """One damaged length is read to its NUL and leaves the budget alone."""
    data = bytearray(
        _structure(
            "<",
            [(0x010F, _TEXT, b"Winnow\0"), (0x0132, _TEXT, b"2024:03:02 00:00:00\0")],
        ),
    )
    data[8 + 2 + 4 : 8 + 2 + 8] = b"\xf0\xff\xff\xff"

    tags, problems = named_tags(io.BytesIO(bytes(data) + b"\1" * 1_000_000))

    assert_that(tags["Image Make"]).is_equal_to("Winnow")
    assert_that(tags["Image DateTime"]).is_equal_to("2024:03:02 00:00:00")
    assert_that(problems).is_length(1)


def test_a_chain_of_images_that_loops_is_read_once() -> None:
    """Two directories that name each other give one image and a thumbnail."""
    data = bytearray(
        _structure("<", [(0x100, _SHORT, b"\1\0")], [(0x100, _SHORT, b"\2\0")], pages=2)
    )
    data[8 + 18 + 14 : 8 + 18 + 18] = struct.pack("<I", 8)

    tags, problems = named_tags(io.BytesIO(bytes(data)))

    assert_that(tags).is_equal_to(
        {"Image ImageWidth": "1", "Thumbnail ImageWidth": "2"},
    )
    assert_that(problems).is_empty()


def test_the_number_of_images_is_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    """Images past the limit are not read, and that is reported."""
    monkeypatch.setattr(_exif_tags, "MAX_PAGES", 3)
    data = _structure("<", *[[(0x100, _SHORT, b"\1\0")]] * 5, pages=5)

    tags, problems = named_tags(io.BytesIO(data))

    assert_that(tags).is_length(3)
    assert_that(problems).is_equal_to(["TIFF: only the first 3 images were read"])


def test_the_numbers_exifread_decodes_are_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Many tags that share one value cannot multiply the work."""
    monkeypatch.setattr(_exif_tags, "MAX_WORK", 1000)
    data = _structure("<", [(0x1000 + tag, _BYTE, b"\1" * 500) for tag in range(50)])

    tags, problems = named_tags(io.BytesIO(data))

    assert_that(tags).is_length(2)
    assert_that(problems).is_equal_to(
        ["TIFF: Image: only 1000 tags and numbers were read"],
    )


@pytest.mark.parametrize(
    ("limited", "limit", "problem"),
    [
        ((_exif_tags, "MAX_WORK"), 1000, "only 1000 tags and numbers were read"),
        ((_segments, "SCAN_BUDGET"), 2500, "cut short"),
    ],
    ids=["work", "bytes"],
)
def test_later_images_do_not_use_up_the_limits_of_the_first(
    monkeypatch: pytest.MonkeyPatch,
    limited: tuple[ModuleType, str],
    limit: int,
    problem: str,
) -> None:
    """The capture date and place are read before anything of the other pages."""
    monkeypatch.setattr(*limited, limit)
    page = [(0x0140, _SHORT, b"\1\0" * 768)]
    page += [(0x1000 + tag, _SHORT, b"\1\0") for tag in range(100)]
    data = _structure(
        "<",
        [page[0], (0x8769, _LONG, "@4"), (0x8825, _LONG, "@5")],
        *[page] * 3,
        [(0x9003, _TEXT, b"2020:03:01 12:34:56\0")],
        [(0x0001, _TEXT, b"N\0")],
        pages=4,
    )

    tags, problems = named_tags(io.BytesIO(data))

    assert_that(tags["EXIF DateTimeOriginal"]).is_equal_to("2020:03:01 12:34:56")
    assert_that(tags["GPS GPSLatitudeRef"]).is_equal_to("N")
    assert_that("; ".join(problems)).contains(problem)


@pytest.mark.parametrize("data", [b"", b"II", b"hello world, no image", b"MM\0*"])
def test_a_file_without_exif_gives_nothing(data: bytes) -> None:
    """What is not an image winnow can search has no structure or no tags."""
    structures, problems = find_exif(io.BytesIO(data))

    assert_that(problems).is_empty()
    assert_that(
        [tags for found in structures for tags in named_tags(found)[0]]
    ).is_empty()


def _png(*blocks: bytes, checksum: int = 0) -> bytes:
    """Build a PNG that holds only EXIF chunks.

    Args:
        blocks: The EXIF blocks.
        checksum: Changes each chunk's checksum when not 0.

    Returns:
        The file.
    """
    chunks = b"".join(
        struct.pack(">I", len(block))
        + b"eXIf"
        + block
        + struct.pack(">I", zlib.crc32(b"eXIf" + block) ^ checksum)
        for block in blocks
    )
    return b"\x89PNG\r\n\x1a\n" + chunks + b"\0\0\0\0IEND\xaeB`\x82"


@pytest.mark.parametrize("profile_first", [True, False])
def test_find_exif_puts_the_png_chunk_before_a_profile_text(
    profile_first: bool,
) -> None:
    """A partial profile text written first does not hide the real EXIF."""
    partial = _structure("<", [(0x010F, _TEXT, b"Other\0")])
    text = b"Raw profile type exif\0\nexif\n%8d\n" % len(partial)
    body = b"tEXt" + text + partial.hex().encode()
    chunk = (
        struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
    )
    png = _png(_camera("<"))
    at = 8 if profile_first else len(png) - 12

    structures, problems = find_exif(io.BytesIO(png[:at] + chunk + png[at:]))

    assert_that(problems).is_empty()
    assert_that([named_tags(found)[0] for found in structures]).is_equal_to(
        [_exifread(_camera("<")), {"Image Make": "Other"}],
    )


def test_find_exif_keeps_a_png_chunk_with_a_wrong_checksum() -> None:
    """The tags are read as before, and the damage is reported."""
    structures, problems = find_exif(io.BytesIO(_png(_camera("<"), checksum=1)))

    assert_that(named_tags(structures[0])[0]).is_equal_to(_exifread(_camera("<")))
    assert_that(problems[0]).contains("its checksum is wrong")


@pytest.mark.parametrize(
    "data",
    [
        b"\x89PNG\r\n\x1a\n" + b"\0\0\1\0IDATcut",
        b"\xff\xd8\xff\xe0\0\x40JFIF",
        b"RIFF\xff\0\0\0WEBPVP8 \xf0\0\0\0cut",
    ],
    ids=["png", "jpeg", "webp"],
)
def test_find_exif_is_silent_about_damage_without_exif(data: bytes) -> None:
    """A cut file that shows no sign of EXIF is not reported as losing some."""
    assert_that(find_exif(io.BytesIO(data))).is_equal_to(([], []))


def test_find_exif_reports_exif_cut_short() -> None:
    """A JPEG that ends inside its EXIF gives what is there, with a problem."""
    exif = b"Exif\0\0" + _camera("<")
    data = b"\xff\xd8\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif[:-40]

    structures, problems = find_exif(io.BytesIO(data))

    assert_that(named_tags(structures[0])[0]).contains_entry({"Image Make": "Winnow"})
    assert_that(problems).is_length(1)


def test_find_exif_limits_the_blocks() -> None:
    """A file cannot multiply the work by repeating its EXIF."""
    structures, problems = find_exif(io.BytesIO(_png(*[_camera("<")] * 20)))

    assert_that(structures).is_length(MAX_COPIES)
    assert_that(problems).is_equal_to([f"20 EXIF blocks, {MAX_COPIES} read"])


def test_find_exif_does_not_report_damaged_iptc() -> None:
    """Damage in a JPEG's Photoshop segment says nothing about its EXIF."""
    broken = b"Photoshop 3.0\0garbage"
    segments = (
        (b"\xff\xed", broken),
        (b"\xff\xe1", b"Exif\0\0" + _camera(">")),
    )
    data = b"\xff\xd8" + b"".join(
        marker + struct.pack(">H", len(body) + 2) + body for marker, body in segments
    )

    structures, problems = find_exif(io.BytesIO(data + b"\xff\xd9"))

    assert_that(structures).is_length(1)
    assert_that(problems).is_empty()
