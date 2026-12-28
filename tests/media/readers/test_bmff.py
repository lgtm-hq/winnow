"""Tests for the bounded ISO-BMFF and JPEG XL EXIF search (#559)."""

from __future__ import annotations

import io
import os
import struct
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import Image

from tests.media.bmff_support import (
    Heic,
    box,
    ftyp,
    hdlr,
    large_box,
    moov,
    two_image_heif,
)
from tests.media.detect_support import cpu_seconds
from tests.script_runner import run_script
from winnow.media.image import heif_encoding_supported
from winnow.media.readers._bmff import (
    MAX_BOXES,
    MAX_EXTENTS,
    MAX_ITEMS,
    MAX_PROBLEMS,
    MAX_REFERENCES,
    is_bmff,
    scan_bmff,
)
from winnow.media.readers._segments import MAX_COPIES

_REPOSITORY = Path(__file__).resolve().parents[3]
_TIFF = b"MM\0*\0\0\0\x08\0\0\0\0\0\0"
_ITEM = b"\0\0\0\x06Exif\0\0" + _TIFF
_HEIC = Heic(_ITEM)
_JXL = b"\0\0\0\x0cJXL \r\n\x87\n" + ftyp("jxl ")


def _scan(data: bytes) -> tuple[tuple[bytes, ...], tuple[str, ...]]:
    """Scan a file's bytes.

    Args:
        data: The bytes.

    Returns:
        The EXIF blocks and the problems.
    """
    return scan_bmff(io.BytesIO(data))


def _infe(item: int = 1, *, version: int = 2, kind: bytes = b"Exif") -> bytes:
    """Build an ``infe`` box with a 16-bit item id.

    Args:
        item: The item's id.
        version: The box's version.
        kind: The item's type.

    Returns:
        The encoded box.
    """
    return box(b"infe", struct.pack(">IHH", version << 24, item, 0) + kind + b"\0")


def _iinf(*entries: bytes) -> bytes:
    """Build an ``iinf`` box.

    Args:
        entries: Its ``infe`` boxes.

    Returns:
        The encoded box.
    """
    return box(b"iinf", struct.pack(">IH", 0, len(entries)) + b"".join(entries))


def _file(*children: bytes, rest: bytes = b"") -> bytes:
    """Build a HEIC from the children of its ``meta`` box.

    Args:
        children: The boxes in ``meta``.
        rest: What follows ``meta``.

    Returns:
        The file.
    """
    return ftyp("heic") + box(b"meta", b"\0" * 4 + b"".join(children)) + rest


def _iloc(count: int, items: bytes, *, sizes: int = 0x4400, version: int = 0) -> bytes:
    """Build an ``iloc`` box.

    Args:
        count: The item count it declares.
        items: Its encoded items.
        sizes: Its four field sizes.
        version: Its version.

    Returns:
        The encoded box.
    """
    number = struct.pack(">I" if version == 2 else ">H", count)
    head = struct.pack(">IH", version << 24, sizes)
    return box(b"iloc", head + number + items)


@pytest.mark.parametrize("extents", [1, 3])
@pytest.mark.parametrize("field_size", [4, 8])
@pytest.mark.parametrize(
    ("iloc_version", "method", "infe_version", "item_id"),
    [
        (0, 0, 2, 2),
        (1, 0, 2, 65535),
        (1, 1, 2, 2),
        (2, 0, 2, 2),
        (2, 0, 3, 70000),
        (2, 1, 3, 70000),
    ],
    ids=["v0", "v1", "v1_idat", "v2", "v2_wide_ids", "v2_wide_ids_idat"],
)
def test_scan_bmff_finds_the_exif_item(
    extents: int,
    field_size: int,
    iloc_version: int,
    method: int,
    infe_version: int,
    item_id: int,
) -> None:
    """Every supported way to store the item gives the same exact block."""
    heic = Heic(
        _ITEM,
        item_id=item_id,
        infe_version=infe_version,
        iloc_version=iloc_version,
        method=method,
        extents=extents,
        field_size=field_size,
        base=0 if method else 17,
    )

    assert_that(_scan(heic.build())).is_equal_to(((_TIFF,), ()))


@pytest.mark.parametrize(
    "item",
    [
        b"\0\0\0\0" + _TIFF,
        b"\0\0\0\0Exif\0\0" + _TIFF,
        b"\0\0\0\x0a\xff\xe1\0\x16Exif\0\0" + _TIFF,
    ],
    ids=["bare_tiff", "zero_offset_with_header", "app1_header"],
)
def test_scan_bmff_accepts_every_item_header(item: bytes) -> None:
    """Phones put nothing, an EXIF header or an APP1 header before the TIFF."""
    assert_that(_scan(Heic(item).build())).is_equal_to(((_TIFF,), ()))


def test_scan_bmff_reads_64_bit_and_open_ended_boxes() -> None:
    """A 64-bit size and a last box that runs to the end are both legal."""
    heic = _HEIC.build()
    at = heic.index(b"mdat") - 4
    open_ended = heic[:at] + b"\0\0\0\0" + heic[at + 4 :]
    wide = _JXL + large_box(b"Exif", _ITEM)

    assert_that(_scan(open_ended)).is_equal_to(((_TIFF,), ()))
    assert_that(_scan(wide)).is_equal_to(((_TIFF,), ()))


def test_scan_bmff_finds_meta_after_the_media_data() -> None:
    """The order of the top-level boxes does not matter."""
    built = Heic(_ITEM, iloc_version=1, method=1).build()
    head = ftyp("heic", ("mif1", "heic"))

    moved = head + box(b"mdat", b"\0" * 99) + built[len(head) :]

    assert_that(_scan(moved)).is_equal_to(((_TIFF,), ()))


@pytest.mark.parametrize(
    "data",
    [_file(hdlr("pict"), _iinf(_infe(kind=b"hvc1"))), _JXL + box(b"jxlc", b"\xff\x0a")],
    ids=["heic", "jpeg_xl"],
)
def test_scan_bmff_is_silent_about_an_image_without_exif(data: bytes) -> None:
    """A sound image that names no EXIF is not damaged."""
    assert_that(_scan(data)).is_equal_to(((), ()))


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        (replace(_HEIC, iloc_version=1, method=2).build(), "construction method 2"),
        (replace(_HEIC, reference=1).build(), "data reference 1 is not supported"),
        (replace(_HEIC, protection=1).build(), "is protected"),
        (_file(_iinf(_infe(version=1))), "infe version 1 is not supported"),
        (_file(_iinf(_infe()), _iloc(1, b"", version=3)), "iloc version 3"),
        (_JXL + box(b"brob", b"Exif\x0b"), "Brotli-compressed"),
        (ftyp("crx ") + moov(), "no meta box was found"),
        (_file(), "no iinf box"),
        (_file(_iinf(_infe())), "EXIF item 1 has no location"),
        (_file(_iinf(_infe()), _iloc(1, b"", sizes=0x4300)), "declares field sizes"),
        (_file(_iinf(_infe()), _iloc(1, b"\0\1")), "ends before its 1 items do"),
        (
            _file(_iinf(_infe()), _iloc(1, struct.pack(">HHHI", 1, 0, 1, 0))),
            "ends inside EXIF item 1",
        ),
        (_file(_iinf(_infe()), box(b"iloc", b"\0" * 5)), "iloc box is cut short"),
        (_file(box(b"iinf", b"\0" * 5)), "iinf box is cut short"),
        (_file(_iinf(box(b"infe", b"\2\0\0\0\0\1"))), "is cut short"),
        (_file(_iinf(box(b"infe"))), "is cut short"),
        (
            _file(box(b"iinf", struct.pack(">IH", 0, 9) + _infe(kind=b"hvc1"))),
            "declares 9 items and holds 1",
        ),
        (
            _file(_iinf(_infe()), _iloc(1, struct.pack(">HHHII", 1, 0, 1, 0, 0))),
            "extent without a length",
        ),
        (
            _file(
                _iinf(_infe()),
                _iloc(1, struct.pack(">HHHHII", 1, 1, 0, 1, 0, 9), version=1),
            ),
            "there is none",
        ),
        (Heic(b"\0\0\0\xff" + _ITEM).build(), "no TIFF header inside"),
        (Heic(b"\0").build(), "no TIFF header inside"),
        (_file(_iinf(), _iinf()), "a second b'iinf' box"),
        (ftyp("heic") + b"\0\0\0", "cut short"),
        (ftyp("heic") + b"\0\0\0\x07meta", "declares no valid size"),
        (ftyp("heic") + b"\0\0\0\x01meta" + bytes(8), "declares no valid size"),
        (ftyp("heic") + b"\0\0\0\x01meta\0", "declares no valid size"),
        (ftyp("heic") + b"\0\0\0\xffmeta" + bytes(8), "runs past the end"),
    ],
    ids=[
        "construction_method",
        "data_reference",
        "protected",
        "infe_version",
        "iloc_version",
        "brotli",
        "cr3",
        "no_iinf",
        "no_iloc",
        "field_sizes",
        "iloc_cut_in_item",
        "iloc_cut_in_extent",
        "iloc_cut_header",
        "iinf_cut_header",
        "infe_cut",
        "infe_empty",
        "item_count",
        "no_length",
        "no_idat",
        "tiff_offset",
        "item_too_short",
        "second_iinf",
        "header_cut",
        "size_below_header",
        "large_size_zero",
        "large_size_cut",
        "past_parent",
    ],
)
def test_scan_bmff_names_what_it_cannot_read(data: bytes, problem: str) -> None:
    """Damage and unsupported storage are named, and no block is guessed."""
    blocks, problems = _scan(data)

    assert_that(blocks).is_empty()
    assert_that("; ".join(problems)).contains(problem)


def test_scan_bmff_keeps_a_cut_item_as_far_as_it_goes() -> None:
    """A file cut inside the EXIF item gives the bytes it still holds."""
    blocks, problems = _scan(_HEIC.build()[:-3])

    assert_that(blocks).is_equal_to((_TIFF[:-3],))
    assert_that(problems).is_length(1)
    assert_that(problems[0]).contains("declares 24 bytes", "only 21 were read")


def test_scan_bmff_never_reads_outside_idat() -> None:
    """An ``idat`` extent that leaves its box is cut at the box's end."""
    data = Heic(_ITEM, iloc_version=1, method=1).build()
    length = struct.pack(">I", len(_ITEM))
    at = data.index(length, data.index(b"iloc"))
    longer = data[:at] + struct.pack(">I", 999) + data[at + 4 :] + b"secret" * 200

    blocks, problems = _scan(longer)

    assert_that(blocks).is_equal_to((_TIFF,))
    assert_that(problems[0]).contains("declares 999 bytes", "only 24 were read")


def test_scan_bmff_limits_exif_items_and_says_so() -> None:
    """Only the first items are read when a file names too many."""
    count = MAX_COPIES + 1
    entries = [_infe(number) for number in range(1, count + 1)]
    places = b"".join(
        struct.pack(">HHHII", number, 0, 1, 0, 24) for number in range(1, count + 1)
    )

    _, problems = _scan(_file(_iinf(*entries), _iloc(count, places)))

    assert_that(problems).contains(f"{count} EXIF items, {MAX_COPIES} read")


def test_scan_bmff_limits_exif_boxes_and_says_so() -> None:
    """A JPEG XL with too many ``Exif`` boxes gives the first ones."""
    blocks, problems = _scan(_JXL + box(b"Exif", _ITEM) * (MAX_COPIES + 1))

    assert_that(blocks).is_length(MAX_COPIES)
    assert_that(problems).is_length(1)


def test_scan_bmff_reads_the_first_location_of_an_item() -> None:
    """A second ``iloc`` entry for one item is reported, not mixed in."""
    place = struct.pack(">HHHII", 1, 0, 1, 0, 24)

    _, problems = _scan(_file(_iinf(_infe()), _iloc(2, place * 2)))

    assert_that(problems).contains("a second location of EXIF item 1 was not read")


_ENTRY = struct.pack(">HHH", 9, 0, 65535)
_WIDE_ENTRY = struct.pack(">IHHH", 9, 0, 0, 65535)
_OVERLAPPING = struct.pack(">HHH", 1, 0, 65535) + struct.pack(">II", 0, 10**6) * 65535


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        (ftyp("heic") + box(b"free") * (MAX_BOXES + 1), f"after {MAX_BOXES} boxes"),
        (
            _file(_iinf(_infe()), _iloc(65535, _ENTRY * 65535, sizes=0)),
            "EXIF item 1 has no location",
        ),
        (
            _file(
                _iinf(_infe()),
                _iloc(2**32 - 1, _WIDE_ENTRY * (MAX_ITEMS + 1), sizes=0, version=2),
            ),
            f"{MAX_ITEMS} were read",
        ),
        (
            _file(_iinf(_infe()), _iloc(1, _OVERLAPPING), rest=bytes(10**6)),
            f"65535 extents, {MAX_EXTENTS} were read",
        ),
        (
            _file(_iinf(*[_infe(version=1)] * 1000)),
            "further problems are not listed",
        ),
    ],
    ids=["boxes", "empty_extents", "items", "overlapping_extents", "problems"],
)
def test_scan_bmff_bounds_crafted_files(data: bytes, problem: str) -> None:
    """Huge counts and repeated references cost little and are reported."""
    (_, problems), seconds = cpu_seconds(lambda: _scan(data))

    assert_that("; ".join(problems)).contains(problem)
    assert_that(len(problems)).is_less_than_or_equal_to(MAX_PROBLEMS + 1)
    assert_that(seconds).is_less_than(2)


def _pitm(item: int, version: int = 0) -> bytes:
    """Build a ``pitm`` box.

    Args:
        item: The primary item's id.
        version: 0 for a 16-bit id, 1 for a 32-bit one.

    Returns:
        The encoded box.
    """
    return box(
        b"pitm", struct.pack(">IH" if not version else ">II", version << 24, item)
    )


def _iref(
    *references: tuple[bytes, int, tuple[int, ...]],
    version: int = 0,
) -> bytes:
    """Build an ``iref`` box.

    Args:
        references: The type, source and targets of each reference.
        version: 0 for 16-bit ids, 1 for 32-bit ones.

    Returns:
        The encoded box.
    """
    code = "I" if version else "H"
    return box(
        b"iref",
        struct.pack(">I", version << 24)
        + b"".join(
            box(kind, struct.pack(f">{code}H{len(to)}{code}", source, len(to), *to))
            for kind, source, to in references
        ),
    )


def _exif_of(item: int) -> bytes:
    """Return the EXIF block that :func:`_described` stores in an item.

    Args:
        item: The item's id.

    Returns:
        The block.
    """
    return _TIFF + bytes([item])


def _described(
    *boxes: bytes,
    exif: tuple[int, ...] = (2, 4),
    others: tuple[tuple[int, bytes], ...] = ((1, b"hvc1"), (3, b"hvc1")),
) -> bytes:
    """Build a HEIC whose EXIF items each hold a block of their own.

    Args:
        boxes: Further children of ``meta``.
        exif: Ids of the EXIF items.
        others: Id and type of every other item.

    Returns:
        The file.
    """
    entries = [_infe(item, kind=kind) for item, kind in others]
    entries += [_infe(item) for item in exif]
    stored = [bytes(4) + _exif_of(item) for item in exif]
    size = len(stored[0])
    places = b"".join(
        struct.pack(">HHHHII", item, 1, 0, 1, number * size, size)
        for number, item in enumerate(exif)
    )
    return _file(
        _iinf(*entries),
        _iloc(len(exif), places, version=1),
        box(b"idat", b"".join(stored)),
        *boxes,
    )


_BOTH = ((b"cdsc", 2, (1,)), (b"cdsc", 4, (3,)))


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize(
    ("primary", "references", "expected"),
    [
        (1, _BOTH, (2,)),
        (3, _BOTH, (4,)),
        (3, ((b"cdsc", 2, (1, 3)), (b"cdsc", 4, (1,))), (2,)),
        (3, ((b"cdsc", 2, (1,)), (b"cdsc", 4, (1,))), ()),
        (3, ((b"cdsc", 2, (3,)), (b"cdsc", 4, (3,))), (2, 4)),
        (3, ((b"cdsc", 2, (1,)), (b"cdsc", 2, (3,)), (b"cdsc", 4, (1,))), (2,)),
    ],
    ids=[
        "first_is_primary",
        "second_is_primary",
        "one_describes_both",
        "only_the_other_image",
        "both_describe_the_primary",
        "two_references",
    ],
)
def test_scan_bmff_keeps_only_the_exif_of_the_primary_image(
    version: int,
    primary: int,
    references: tuple[tuple[bytes, int, tuple[int, ...]], ...],
    expected: tuple[int, ...],
) -> None:
    """EXIF of another image is not the file's, and a sound file has no problem."""
    data = _described(_pitm(primary, version), _iref(*references, version=version))

    blocks = tuple(_exif_of(item) for item in expected)
    assert_that(_scan(data)).is_equal_to((blocks, ()))


def test_scan_bmff_keeps_the_exif_of_a_tiled_phone_picture() -> None:
    """A grid of tiles with a thumbnail and a depth map keeps its one EXIF item."""
    tiles = tuple(range(1, 49))
    kinds = ((49, b"grid"), (50, b"hvc1"), (51, b"hvc1"), (53, b"mime"))
    data = _described(
        _pitm(49),
        _iref(
            (b"dimg", 49, tiles),
            (b"thmb", 50, (49,)),
            (b"auxl", 51, (49,)),
            (b"cdsc", 52, (49,)),
            (b"cdsc", 53, (51,)),
        ),
        exif=(52,),
        others=(*((tile, b"hvc1") for tile in tiles), *kinds),
    )

    assert_that(_scan(data)).is_equal_to(((_exif_of(52),), ()))


def test_scan_bmff_is_silent_about_unread_exif_of_another_image() -> None:
    """How another image's EXIF is stored is no problem of this file."""
    protected = box(b"infe", struct.pack(">IHH", 2 << 24, 2, 1) + b"Exif\0")
    data = _file(
        _iinf(_infe(1, kind=b"hvc1"), protected, _infe(3, kind=b"hvc1")),
        _pitm(3),
        _iref((b"cdsc", 2, (1,))),
    )

    assert_that(_scan(data)).is_equal_to(((), ()))


@pytest.mark.parametrize(
    ("boxes", "expected", "problem"),
    [
        ((_pitm(9), _iref(*_BOTH)), (), "names item 9, which is no image"),
        ((_pitm(4), _iref(*_BOTH)), (), "names item 4, which is no image"),
        (
            (_pitm(3), _iref((b"cdsc", 2, (1,)), (b"cdsc", 4, (9,)))),
            (),
            "EXIF item 4 describes no image of this file",
        ),
        (
            (_pitm(1), _iref((b"cdsc", 2, (1,)))),
            (2,),
            "EXIF item 4 describes no image of this file",
        ),
        ((_iref(*_BOTH),), (), "no pitm box"),
        ((box(b"pitm", b"\0\0\0\0\0"), _iref(*_BOTH)), (), "pitm box is cut"),
        ((box(b"pitm", b"\2" + bytes(9)), _iref(*_BOTH)), (), "pitm version 2"),
        ((_pitm(1), box(b"iref", b"\2\0\0\0")), (), "iref version 2"),
        ((_pitm(1), box(b"iref", b"\0")), (), "iref box is cut short"),
        (
            (_pitm(1), box(b"iref", bytes(4) + box(b"cdsc", b"\0\2\0"))),
            (),
            "cut short",
        ),
        (
            (_pitm(1), box(b"iref", bytes(4) + box(b"cdsc", b"\0\2\0\2\0\1"))),
            (2,),
            "EXIF item 2 is cut short",
        ),
        ((_pitm(1), _iref(*_BOTH), _iref(*_BOTH)), (2,), "a second b'iref' box"),
        ((_pitm(1), _pitm(3), _iref(*_BOTH)), (2,), "a second b'pitm' box"),
    ],
    ids=[
        "primary_missing",
        "primary_is_exif",
        "image_missing",
        "exif_without_reference",
        "no_pitm",
        "pitm_cut",
        "pitm_version",
        "iref_version",
        "iref_cut",
        "reference_cut",
        "targets_cut",
        "second_iref",
        "second_pitm",
    ],
)
def test_scan_bmff_names_damage_that_hides_whose_exif_it_is(
    boxes: tuple[bytes, ...],
    expected: tuple[int, ...],
    problem: str,
) -> None:
    """EXIF whose image is not known is never chosen or dropped silently."""
    blocks, problems = _scan(_described(*boxes))

    assert_that(blocks).is_equal_to(tuple(_exif_of(item) for item in expected))
    assert_that("; ".join(problems)).contains(problem)


def test_scan_bmff_limits_the_references_it_reads() -> None:
    """Repeated references to many images cost little and are reported."""
    many = (b"cdsc", 2, (1,) * 65535)
    data = _described(_pitm(1), _iref(many, many, many, version=1))

    (blocks, problems), seconds = cpu_seconds(lambda: _scan(data))

    assert_that(blocks).is_equal_to((_exif_of(2),))
    assert_that("; ".join(problems)).contains(f"more than {MAX_REFERENCES} images")
    assert_that(seconds).is_less_than(2)


def test_scan_bmff_reports_a_second_meta_box() -> None:
    """EXIF in a second ``meta`` box is not lost without a word."""
    first = _file(_iinf(_infe(kind=b"hvc1")))
    second = _HEIC.build()[len(ftyp("heic", ("mif1", "heic"))) :]

    assert_that(_scan(first + box(b"mdat", b"\0" * 9) + second)).is_equal_to(
        ((), ("a second b'meta' box was not read",)),
    )


@pytest.mark.parametrize(
    ("first", "problems"),
    [(_HEIC.build(), 0), (_file(_iinf(_infe(kind=b"hvc1"))), 1)],
    ids=["exif_found", "no_exif_found"],
)
def test_scan_bmff_names_an_unreadable_rest_only_when_exif_may_be_in_it(
    first: bytes,
    problems: int,
) -> None:
    """Bytes a phone adds after the last box are no damage to EXIF found before."""
    _, found = _scan(first + b"\0\0\0\x07tail")

    assert_that(found).is_length(problems)


@pytest.mark.parametrize("brand", ["heic", "avif", "mif1", "crx ", "qt  "])
def test_is_bmff_does_not_depend_on_the_brand(brand: str) -> None:
    """Any file that opens with a box is recognised, whatever it holds."""
    assert_that(is_bmff(ftyp(brand))).is_true()
    assert_that(is_bmff(box(b"free") + ftyp(brand))).is_true()
    assert_that(is_bmff(_JXL)).is_true()


@pytest.mark.parametrize(
    "head",
    [
        b"II*\0\x08\0\0\0",
        b"\xff\xd8\xff\xe0\0\x10JFIF",
        b"\x89PNG\r\n\x1a\n",
        b"",
        b"ftyp",
    ],
    ids=["tiff", "jpeg", "png", "empty", "short"],
)
def test_is_bmff_rejects_other_files(head: bytes) -> None:
    """Formats without boxes are left to their own readers."""
    assert_that(is_bmff(head)).is_false()


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "pictures",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not heif_encoding_supported(),
                reason="pillow-heif HEIF encoder unavailable",
            ),
        ),
    ],
    ids=["exif_only", "two_pictures"],
)
def test_ten_thousand_damaged_heic_files_all_finish(
    tmp_path: Path,
    pictures: bool,
    seed: int,
) -> None:
    """2,500 damaged files per seed are read through every path in time.

    They start from a file without a picture, which Pillow rejects, and from
    one with two pictures, which it opens.
    """
    from tests.media.readers.test_exif import _rich_exif

    exif = _rich_exif().tobytes()
    healthy = tmp_path / "healthy.heic"
    if pictures:
        healthy.write_bytes(two_image_heif(exif, exif, primary=1))
        with Image.open(healthy) as image:
            assert_that(image.size).is_equal_to((80, 48))
    else:
        tiff = exif.removeprefix(b"Exif\0\0")
        healthy.write_bytes(Heic(b"\0\0\0\x06Exif\0\0" + tiff).build())
    module = "tests.media.readers.read_damaged_heic"

    result = run_script(
        [sys.executable, "-m", module, str(tmp_path), "2500", str(seed)],
        env=os.environ,
        cwd=_REPOSITORY,
        timeout=60,
    )

    assert_that((result.returncode, result.stdout.strip())).is_equal_to((0, "2500"))


@pytest.mark.parametrize(
    "boxes",
    [(), (_pitm(3),), (_iref((b"cdsc", 2, (1,)), (b"cdsc", 4, (3,))),)],
    ids=["nothing", "no_reference", "no_primary"],
)
def test_scan_bmff_never_guesses_between_two_images(boxes: tuple[bytes, ...]) -> None:
    """EXIF of unknown ownership is read only when there is nothing to confuse.

    Args:
        boxes: What the file says about its images.
    """
    blocks, problems = _scan(_described(*boxes))
    single = _scan(_described(*boxes, exif=(2,)))
    alone, _ = _scan(_described(*boxes, others=((1, b"hvc1"),)))

    assert_that(blocks).is_empty()
    assert_that("; ".join(problems)).contains("nothing says which of 2 images")
    assert_that(single[0]).is_empty()
    assert_that("; ".join(single[1])).contains("nothing says which of 2 images")
    assert_that(alone).is_equal_to((_exif_of(2), _exif_of(4)))
