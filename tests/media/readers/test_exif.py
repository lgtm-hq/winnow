"""Tests for the still-image EXIF, GPS and IPTC evidence reader (#395 PR A1)."""

from __future__ import annotations

import io
import struct
import time
import tracemalloc
import warnings
import zlib
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import exifread
import pytest
from assertpy import assert_that
from PIL import Image, ImageFile, TiffImagePlugin

from tests.media.bmff_support import Heic, box, ftyp, looping_heic, two_image_heif
from winnow.media import detect
from winnow.media.evidence import collect_evidence
from winnow.media.image import heif_encoding_supported
from winnow.media.readers import ExifReader, _segments
from winnow.models.evidence import (
    Claim,
    EvidenceSet,
    Observation,
    ParseStatus,
    Precision,
    SourceKind,
    TimeValue,
)
from winnow.models.media import MediaType

_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825
_READ_SOURCES = frozenset({SourceKind.EXIF, SourceKind.IPTC})
_POINTERS = (_EXIF_IFD, _GPS_IFD)


def _rational(numerator: int, denominator: int) -> TiffImagePlugin.IFDRational:
    """Build a Pillow rational.

    Args:
        numerator: Numerator.
        denominator: Denominator.

    Returns:
        The rational.
    """
    return TiffImagePlugin.IFDRational(numerator, denominator)


def _exif(
    *,
    ifd0: dict[int, object] | None = None,
    exif_ifd: dict[int, object] | None = None,
    gps: dict[int, object] | None = None,
) -> Image.Exif:
    """Build an EXIF block.

    Args:
        ifd0: IFD0 tags.
        exif_ifd: ExifIFD tags.
        gps: GPS IFD tags.

    Returns:
        The block.
    """
    exif = Image.Exif()
    for tag, value in (ifd0 or {}).items():
        exif[tag] = value
    for pointer, tags in ((_EXIF_IFD, exif_ifd), (_GPS_IFD, gps)):
        if tags:
            exif.get_ifd(pointer).update(tags)
    return exif


def _iim(dataset: int, value: bytes) -> bytes:
    """Encode one IPTC IIM record 2 dataset.

    Args:
        dataset: The dataset number, such as 55 for ``DateCreated``.
        value: Its bytes.

    Returns:
        The encoded dataset.
    """
    return bytes([0x1C, 2, dataset]) + struct.pack(">H", len(value)) + value


def _with_iptc(jpeg: bytes, iim: bytes) -> bytes:
    """Insert an APP13 Photoshop IPTC resource after a JPEG's SOI marker.

    Args:
        jpeg: The JPEG bytes.
        iim: The IIM block; the resource's size is its exact length and a
            pad byte follows an odd one, as Photoshop writes it.

    Returns:
        The JPEG with the block.
    """
    resource = (
        b"8BIM"
        + struct.pack(">H", 0x0404)
        + b"\0\0"
        + struct.pack(">I", len(iim))
        + iim
        + b"\0" * (len(iim) % 2)
    )
    segment = b"Photoshop 3.0\0" + resource
    marker = b"\xff\xed" + struct.pack(">H", len(segment) + 2) + segment
    return jpeg[:2] + marker + jpeg[2:]


def _write_jpeg(
    path: Path,
    exif: Image.Exif | bytes | None = None,
    iptc: list[tuple[int, bytes]] | None = None,
    *,
    iim: bytes | None = None,
) -> Path:
    """Write a tiny JPEG with optional EXIF and IPTC.

    Args:
        path: Where to write it.
        exif: Its EXIF block, or the raw ``APP1`` payload.
        iptc: Its IPTC datasets.
        iim: A raw IIM block, used instead of ``iptc``.

    Returns:
        The path.
    """
    buffer = io.BytesIO()
    image = Image.new("RGB", (8, 8))
    if exif is None:
        image.save(buffer, format="JPEG")
    else:
        image.save(buffer, format="JPEG", exif=exif)
    data = buffer.getvalue()
    if iptc is not None:
        iim = b"".join(_iim(dataset, value) for dataset, value in iptc)
    path.write_bytes(data if iim is None else _with_iptc(data, iim))
    return path


def _collect(path: Path) -> EvidenceSet:
    """Collect a file's evidence with the EXIF reader only.

    Args:
        path: The file.

    Returns:
        The evidence.
    """
    return collect_evidence(path, readers=[ExifReader()])


def _read(path: Path) -> list[Observation]:
    """Return the EXIF reader's observations about a file.

    Args:
        path: The file.

    Returns:
        Its EXIF and IPTC observations, in collection order.
    """
    evidence = _collect(path)
    return [o for o in evidence.observations if o.source in _READ_SOURCES]


def _at(observations: list[Observation], locator: str) -> Observation:
    """Return the one observation at a locator.

    Args:
        observations: The observations.
        locator: The locator.

    Returns:
        The observation.
    """
    found = [o for o in observations if o.locator == locator]
    assert_that(found).is_length(1)
    return found[0]


def _time(observation: Observation) -> TimeValue:
    """Return an observation's time value.

    Args:
        observation: The observation.

    Returns:
        Its value, checked to be a :class:`TimeValue`.
    """
    value = observation.value
    if not isinstance(value, TimeValue):
        pytest.fail(f"{observation.locator} holds {value!r}, not a time value")
    return value


@pytest.fixture
def set_tz(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Switch the process timezone, restoring it afterwards.

    Yields:
        A function that sets ``TZ`` and applies it with ``time.tzset``.
    """

    def apply(zone: str) -> None:
        monkeypatch.setenv("TZ", zone)
        time.tzset()

    yield apply
    monkeypatch.undo()
    time.tzset()


def test_exif_reader_keeps_offset_and_subsec(tmp_path: Path) -> None:
    """DateTimeOriginal with its offset and sub-seconds is one precise value."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            exif_ifd={0x9003: "2019:07:04 10:10:10", 0x9291: "123", 0x9011: "+09:00"},
        ),
    )

    observations = _read(path)

    original = _at(observations, "ExifIFD:DateTimeOriginal#0")
    value = _time(original)
    assert_that(original.claim).is_equal_to(Claim.CAPTURE_TIME)
    assert_that(original.raw).is_equal_to("2019:07:04 10:10:10 | 123 | +09:00")
    assert_that(value.wall).is_equal_to(datetime(2019, 7, 4, 10, 10, 10, 123000))
    assert_that(value.offset_minutes).is_equal_to(540)
    assert_that(value.offset_origin).is_equal_to("source")
    assert_that(value.precision).is_equal_to(Precision.SUBSECOND)
    assert_that(value.fraction_digits).is_equal_to(3)
    companions = [
        _at(observations, f"ExifIFD:{n}#0")
        for n in ("SubSecTimeOriginal", "OffsetTimeOriginal")
    ]
    assert_that([(o.claim, o.raw, o.status) for o in companions]).is_equal_to(
        [
            (Claim.UNKNOWN, "123", ParseStatus.OK),
            (Claim.UNKNOWN, "+09:00", ParseStatus.OK),
        ],
    )


def test_exif_reader_labels_ifd0_datetime_as_modified(tmp_path: Path) -> None:
    """IFD0 DateTime alone is one modified time and never a capture time."""
    path = _write_jpeg(tmp_path / "a.jpg", _exif(ifd0={0x0132: "2021:01:01 09:00:00"}))

    observations = _read(path)

    assert_that([o.claim for o in observations]).is_equal_to([Claim.MODIFIED_TIME])
    modified = _time(observations[0])
    assert_that(modified.wall).is_equal_to(datetime(2021, 1, 1, 9))
    assert_that(modified.offset_minutes).is_none()
    assert_that(modified.precision).is_equal_to(Precision.SECOND)


def test_exif_reader_applies_exif_ifd_companions_to_ifd0_datetime(
    tmp_path: Path,
) -> None:
    """IFD0 DateTime takes its offset and sub-seconds from ExifIFD."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            ifd0={0x0132: "2021:01:01 09:00:00"},
            exif_ifd={0x9290: "5", 0x9010: "-05:30"},
        ),
    )

    modified = _at(_read(path), "IFD0:DateTime#0")

    assert_that(modified.claim).is_equal_to(Claim.MODIFIED_TIME)
    assert_that(_time(modified).render()).is_equal_to("2021-01-01T09:00:00.5-05:30")


def test_exif_reader_reads_digitized(tmp_path: Path) -> None:
    """DateTimeDigitized is a digitized time, read even without DateTimeOriginal."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9004: "2019:07:04 10:10:10", 0x9012: "+02:00"}),
    )

    observations = _read(path)

    digitized = _at(observations, "ExifIFD:DateTimeDigitized#0")
    assert_that(digitized.claim).is_equal_to(Claim.DIGITIZED_TIME)
    assert_that(_time(digitized).render()).is_equal_to("2019-07-04T10:10:10+02:00")
    assert_that([o.claim for o in observations]).does_not_contain(Claim.CAPTURE_TIME)


def test_exif_reader_reads_gps_utc(tmp_path: Path) -> None:
    """GPS date and time are one UTC capture value with fractional seconds."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            gps={
                0x001D: "2019:07:04",
                0x0007: (_rational(1, 1), _rational(10, 1), _rational(1234, 100)),
            },
        ),
    )

    observations = _read(path)

    gps = _at(observations, "GPS:GPSDateStamp+GPSTimeStamp#0")
    value = _time(gps)
    assert_that(gps.claim).is_equal_to(Claim.CAPTURE_TIME)
    assert_that(gps.family).is_equal_to("exif-gps")
    assert_that(gps.raw).is_equal_to("2019:07:04 | 1/1 10/1 617/50")
    assert_that(value.render()).is_equal_to("2019-07-04T01:10:12.34+00:00")
    assert_that(value.offset_origin).is_equal_to("utc-by-spec")
    assert_that(
        [o.status for o in observations if o.claim is Claim.UNKNOWN],
    ).is_equal_to([ParseStatus.OK, ParseStatus.OK])


def test_exif_reader_gps_without_time_is_empty(tmp_path: Path) -> None:
    """A GPS date without a time gives an empty capture value and keeps the date."""
    path = _write_jpeg(tmp_path / "a.jpg", _exif(gps={0x001D: "2019:07:04"}))

    observations = _read(path)

    gps = _at(observations, "GPS:GPSDateStamp+GPSTimeStamp#0")
    assert_that((gps.status, gps.raw, gps.value)).is_equal_to(
        (ParseStatus.EMPTY, "2019:07:04", None),
    )
    date = _at(observations, "GPS:GPSDateStamp#0")
    assert_that((date.status, date.value)).is_equal_to((ParseStatus.OK, "2019:07:04"))


def test_exif_reader_malformed_gps_rational_keeps_raw(tmp_path: Path) -> None:
    """A zero denominator makes the GPS time malformed; the raw values stay."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            exif_ifd={0x9003: "2019:07:04 10:10:10"},
            gps={
                0x001D: "2019:07:04",
                0x0007: (_rational(1, 1), _rational(10, 0), _rational(12, 1)),
            },
        ),
    )

    observations = _read(path)

    gps = _at(observations, "GPS:GPSDateStamp+GPSTimeStamp#0")
    assert_that((gps.status, gps.raw)).is_equal_to(
        (ParseStatus.MALFORMED, "2019:07:04 | 1/1 10/0 12/1"),
    )
    time_stamp = _at(observations, "GPS:GPSTimeStamp#0")
    assert_that(time_stamp.status).is_equal_to(ParseStatus.MALFORMED)
    assert_that(_at(observations, "GPS:GPSDateStamp#0").status).is_equal_to(
        ParseStatus.OK,
    )
    original = _at(observations, "ExifIFD:DateTimeOriginal#0")
    assert_that(original.status).is_equal_to(ParseStatus.OK)


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ("0000:00:00 00:00:00", ParseStatus.PLACEHOLDER),
        ("    :  :     :  :  ", ParseStatus.PLACEHOLDER),
        ("", ParseStatus.EMPTY),
    ],
    ids=["zeros", "blanks", "empty"],
)
def test_exif_reader_placeholder_values(
    tmp_path: Path,
    raw: str,
    status: ParseStatus,
) -> None:
    """Placeholder and empty dates are kept, with their raw text, as no value."""
    path = _write_jpeg(tmp_path / "a.jpg", _exif(exif_ifd={0x9003: raw}))

    original = _at(_read(path), "ExifIFD:DateTimeOriginal#0")

    assert_that((original.raw, original.status, original.value)).is_equal_to(
        (raw, status, None),
    )


@pytest.mark.parametrize(
    ("raw", "rendered", "precision"),
    [
        ("2019:07:04   :  :  ", "2019-07-04", Precision.DAY),
        ("2019:07:     :  :  ", "2019-07", Precision.MONTH),
        ("2019:  :     :  :  ", "2019", Precision.YEAR),
    ],
    ids=["date_only", "month_only", "year_only"],
)
def test_exif_reader_partial_dates(
    tmp_path: Path,
    raw: str,
    rendered: str,
    precision: Precision,
) -> None:
    """Blank EXIF components give a partial date; nothing is filled in."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9003: raw, 0x9011: "+09:00"}),
    )

    original = _at(_read(path), "ExifIFD:DateTimeOriginal#0")
    value = _time(original)

    assert_that(value.render()).is_equal_to(rendered)
    assert_that(value.precision).is_equal_to(precision)
    assert_that(value.offset_minutes).is_none()
    assert_that(original.raw).is_equal_to(raw)


def test_exif_reader_malformed_date_keeps_raw(tmp_path: Path) -> None:
    """A malformed date is kept with its raw text and no value."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9003: "2019:13:45 10:10:10", 0x9004: "yesterday"}),
    )

    observations = _read(path)

    assert_that(
        [(o.raw, o.status, o.value) for o in observations],
    ).is_equal_to(
        [
            ("2019:13:45 10:10:10", ParseStatus.MALFORMED, None),
            ("yesterday", ParseStatus.MALFORMED, None),
        ],
    )


def test_exif_reader_invalid_companions_keep_the_base_date(tmp_path: Path) -> None:
    """An invalid offset or sub-second value is kept apart from a valid date."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            exif_ifd={
                0x9003: "2019:07:04 10:10:10",
                0x9291: "12a",
                0x9011: "+25:00",
            },
        ),
    )

    observations = _read(path)

    original = _at(observations, "ExifIFD:DateTimeOriginal#0")
    assert_that(original.raw).is_equal_to("2019:07:04 10:10:10")
    assert_that(_time(original).render()).is_equal_to("2019-07-04T10:10:10")
    for name, raw in (("SubSecTimeOriginal", "12a"), ("OffsetTimeOriginal", "+25:00")):
        companion = _at(observations, f"ExifIFD:{name}#0")
        assert_that((companion.claim, companion.raw, companion.status)).is_equal_to(
            (Claim.UNKNOWN, raw, ParseStatus.MALFORMED),
        )


def test_exif_reader_lone_offset_cannot_date_a_file(tmp_path: Path) -> None:
    """An offset without its date is recorded but is never a time claim."""
    path = _write_jpeg(tmp_path / "a.jpg", _exif(exif_ifd={0x9011: "+09:00"}))

    observations = _read(path)

    assert_that([(o.claim, o.value) for o in observations]).is_equal_to(
        [(Claim.UNKNOWN, "+09:00")],
    )


def test_exif_reader_keeps_the_same_moment_in_two_tags(tmp_path: Path) -> None:
    """Equal values in two tags are two observations; neither is dropped."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            exif_ifd={
                0x9003: "2019:07:04 10:10:10",
                0x9004: "2019:07:04 10:10:10",
                0x9011: "+09:00",
            },
            gps={
                0x001D: "2019:07:04",
                0x0007: (_rational(1, 1), _rational(10, 1), _rational(10, 1)),
            },
        ),
    )

    observations = _read(path)

    original = _time(_at(observations, "ExifIFD:DateTimeOriginal#0"))
    digitized = _time(_at(observations, "ExifIFD:DateTimeDigitized#0"))
    gps = _time(_at(observations, "GPS:GPSDateStamp+GPSTimeStamp#0"))
    assert_that(digitized.wall).is_equal_to(original.wall)
    assert_that(digitized.offset_minutes).is_none()
    assert_that(gps.instant()).is_equal_to(original.instant())
    assert_that(len({o.id for o in observations})).is_equal_to(len(observations))


def test_exif_reader_keeps_conflicting_tags(tmp_path: Path) -> None:
    """Contradicting capture tags are all kept; the reader chooses none."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9003: "2019:07:04 10:10:10"}),
        iptc=[(55, b"20200101"), (60, b"080000+0100")],
    )

    observations = _read(path)

    captures = [o for o in observations if o.claim is Claim.CAPTURE_TIME]
    assert_that([_time(o).render() for o in captures]).is_equal_to(
        ["2019-07-04T10:10:10", "2020-01-01T08:00:00+01:00"],
    )
    assert_that([o.source for o in captures]).is_equal_to(
        [SourceKind.EXIF, SourceKind.IPTC],
    )


def test_exif_reader_file_without_dates(fixtures_dir: Path) -> None:
    """An image with no metadata gives no observations and no issues."""
    evidence = _collect(fixtures_dir / "sample.png")

    assert_that(
        [o for o in evidence.observations if o.source in _READ_SOURCES]
    ).is_empty()
    assert_that(evidence.issues).is_empty()


def test_exif_reader_skips_files_that_are_not_images(fixtures_dir: Path) -> None:
    """Audio and video files are not read."""
    path = fixtures_dir / "sample.mp3"

    observations, issues = ExifReader().read(path, detection=detect(path))

    assert_that(observations).is_empty()
    assert_that(issues).is_empty()


def test_exif_reader_reads_text_fields(tmp_path: Path) -> None:
    """Software, make, model and the image unique id are recorded as text."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            ifd0={0x0131: "Editor 1.0", 0x010F: "Apple", 0x0110: "iPhone 8\0"},
            exif_ifd={0xA420: "   "},
        ),
    )

    observations = _read(path)

    assert_that(
        [(o.claim, o.locator, o.value, o.status) for o in observations],
    ).is_equal_to(
        [
            (Claim.SOFTWARE, "IFD0:Software#0", "Editor 1.0", ParseStatus.OK),
            (Claim.DEVICE, "IFD0:Make#0", "Apple", ParseStatus.OK),
            (Claim.DEVICE, "IFD0:Model#0", "iPhone 8", ParseStatus.OK),
            (Claim.CONTENT_ID, "ExifIFD:ImageUniqueID#0", None, ParseStatus.EMPTY),
        ],
    )


def _apple_maker_note(identifier: str) -> bytes:
    """Build an Apple MakerNote holding a content identifier in tag 0x0011.

    Args:
        identifier: The identifier.

    Returns:
        The MakerNote bytes.
    """
    payload = identifier.encode("ascii") + b"\x00"
    entry = struct.pack(">HHII", 0x0011, 2, len(payload), 14 + 2 + 12 + 4)
    ifd = struct.pack(">H", 1) + entry + struct.pack(">I", 0)
    return b"Apple iOS\x00" + b"\x00\x01" + b"MM" + ifd + payload


def test_exif_reader_reads_apple_content_identifier(tmp_path: Path) -> None:
    """The Apple MakerNote identifier keeps the parser that decoded it."""
    identifier = "A1B2C3D4-E5F6-4711-8899-AABBCCDDEEFF"
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x927C: _apple_maker_note(identifier)}),
    )

    content_id = _at(_read(path), "MakerNotes:Apple:Tag 0x0011#0")

    assert_that(
        (content_id.claim, content_id.value, content_id.reader, content_id.family),
    ).is_equal_to((Claim.CONTENT_ID, identifier, "winnow", "apple-makernote"))


_UUID = "A1B2C3D4-E5F6-4711-8899-AABBCCDDEEFF"


def _issues(evidence: EvidenceSet) -> list[str]:
    """Return the blocks the EXIF reader reported as damaged.

    Args:
        evidence: The evidence.

    Returns:
        Each issue's block name, in order.
    """
    return [
        issue.message.split(" damaged:")[0]
        for issue in evidence.issues
        if issue.reader == "exif"
    ]


def _before_frame(data: bytes) -> bytes:
    """Cut a JPEG written by Pillow just before its quantisation tables.

    Pillow cannot open the result; its APP1 and APP13 segments are intact.

    Args:
        data: The JPEG bytes.

    Returns:
        The truncated bytes.
    """
    return data[: data.index(b"\xff\xdb")]


def _write_tiff(
    path: Path,
    exif: Image.Exif,
    iptc: bytes | None = None,
    *,
    as_longs: bool = False,
    big: bool = False,
) -> Path:
    """Write a tiny TIFF with EXIF and an optional IPTC-NAA tag.

    Pillow ignores ``exif=`` when ``tiffinfo=`` is given, so the EXIF tags
    go into the TIFF directory itself, sub-directories as nested mappings.

    Args:
        path: Where to write it.
        exif: Its EXIF block.
        iptc: The tag 33723 bytes; a multiple of four with ``as_longs``.
        as_longs: Retype the tag as LONG values, as Photoshop writes it;
            Pillow's writer keeps one value of a LONG tag 33723, so the
            UNDEFINED entry it writes is patched in place.
        big: Write BigTIFF.

    Returns:
        The path.
    """
    directory = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, value in exif.items():
        if tag not in _POINTERS:
            directory[tag] = value
    for pointer in _POINTERS:
        if sub_directory := dict(exif.get_ifd(pointer)):
            directory[pointer] = sub_directory
    if iptc is not None:
        directory[33723] = iptc
        directory.tagtype[33723] = 7
    Image.new("RGB", (8, 8)).save(
        path,
        format="TIFF",
        tiffinfo=directory,
        big_tiff=big,
    )
    if iptc is not None and as_longs:
        data = path.read_bytes()
        entry = struct.pack("<HHI", 33723, 7, len(iptc))
        longs = struct.pack("<HHI", 33723, 4, len(iptc) // 4)
        assert_that(data.count(entry)).is_equal_to(1)
        path.write_bytes(data.replace(entry, longs))
    return path


def _refuse_pixels(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Lower Pillow's pixel limit until it refuses to open ``path``.

    Args:
        monkeypatch: Restores the limit afterwards.
        path: An 8x8 image.
    """
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    with pytest.raises(Image.DecompressionBombError):
        Image.open(path)


def _summary(observations: list[Observation]) -> list[tuple[object, ...]]:
    """Reduce observations to what two backends must agree on.

    Args:
        observations: The observations.

    Returns:
        Claim, locator, raw value, value and status of each.
    """
    return [(o.claim, o.locator, o.raw, o.value, o.status) for o in observations]


def test_exif_reader_apple_identifier_is_the_same_on_every_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every backend decodes the Apple note's original bytes the same way."""
    exif = _exif(ifd0={0x010F: "Apple"}, exif_ifd={0x927C: _apple_maker_note(_UUID)})
    jpeg = _write_jpeg(tmp_path / "whole.jpg", exif)
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(_before_frame(jpeg.read_bytes()))
    with pytest.raises(OSError, match="truncated|cannot identify"):
        Image.open(cut).load()
    tiff = _write_tiff(tmp_path / "a.tiff", exif)
    by_pillow = _read(tiff)
    _refuse_pixels(monkeypatch, tiff)

    found = [_read(path) for path in (jpeg, cut, tiff)] + [by_pillow]

    identifiers = [
        [
            (o.locator, o.value, o.status)
            for o in observations
            if o.claim is Claim.CONTENT_ID
        ]
        for observations in found
    ]
    expected = [("MakerNotes:Apple:Tag 0x0011#0", _UUID, ParseStatus.OK)]
    assert_that(identifiers).is_equal_to([expected] * 4)


def test_exif_reader_keeps_iptc_when_pillow_refuses_the_pixels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A JPEG above Pillow's pixel limit keeps its EXIF and IPTC dates."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9003: "2019:07:04 10:10:10"}),
        iptc=[(55, b"20180704"), (60, b"101010+0900")],
    )
    _refuse_pixels(monkeypatch, path)

    observations = _read(path)

    created = _time(_at(observations, "IPTC:DateCreated#0"))
    assert_that(created.render()).is_equal_to("2018-07-04T10:10:10+09:00")
    assert_that(_at(observations, "ExifIFD:DateTimeOriginal#0").status).is_equal_to(
        ParseStatus.OK,
    )


def test_exif_reader_keeps_iptc_of_a_truncated_jpeg(tmp_path: Path) -> None:
    """A JPEG cut before its image data keeps its IPTC dates and no issue."""
    whole = _write_jpeg(
        tmp_path / "whole.jpg",
        _exif(exif_ifd={0x9003: "2019:07:04 10:10:10"}),
        iptc=[(55, b"20180704"), (60, b"101010+0900")],
    )
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(_before_frame(whole.read_bytes()))

    evidence = _collect(cut)

    observations = [o for o in evidence.observations if o.source in _READ_SOURCES]
    assert_that(_summary(observations)).is_equal_to(_summary(_read(whole)))
    assert_that(_issues(evidence)).is_empty()


def test_exif_reader_reads_tiff_with_exifread_like_pillow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exifread reads the same fields, at the same locators, as Pillow does."""
    exif = _exif(
        ifd0={0x0132: "2021:01:01 09:00:00", 0x010F: "Apple"},
        exif_ifd={0x9003: "2019:07:04 10:10:10", 0x9291: "123", 0x9011: "+09:00"},
        gps={
            0x001D: "2019:07:04",
            0x0007: (_rational(1, 1), _rational(10, 1), _rational(1234, 100)),
        },
    )
    path = _write_tiff(tmp_path / "a.tiff", exif, iptc=_iim(55, b"20180704"))
    by_pillow = _read(path)
    _refuse_pixels(monkeypatch, path)

    by_exifread = _read(path)

    assert_that(_summary(by_exifread)).is_equal_to(_summary(by_pillow))
    assert_that([o.locator for o in by_pillow]).contains(
        "ExifIFD:DateTimeOriginal#0",
        "GPS:GPSDateStamp+GPSTimeStamp#0",
        "IFD0:DateTime#0",
    )
    assert_that(
        {o.reader for o in by_exifread if o.source is SourceKind.EXIF}
    ).is_equal_to(
        {"exifread"},
    )
    assert_that(_at(by_pillow, "IPTC:DateCreated#0").status).is_equal_to(ParseStatus.OK)


@pytest.mark.parametrize("pixels_refused", [False, True], ids=["pillow", "exifread"])
def test_exif_reader_reads_tiff_iptc_stored_as_longs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pixels_refused: bool,
) -> None:
    """IPTC stored as TIFF LONG values is turned back into its bytes."""
    block = _iim(55, b"20180704") + _iim(60, b"101010+0900")
    block += b"\0" * (-len(block) % 4)
    path = _write_tiff(tmp_path / "a.tiff", _exif(), iptc=block, as_longs=True)
    if pixels_refused:
        _refuse_pixels(monkeypatch, path)

    created = _at(_read(path), "IPTC:DateCreated#0")

    assert_that(_time(created).render()).is_equal_to("2018-07-04T10:10:10+09:00")


def test_exif_reader_reports_exifread_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When neither backend can read the file, the reader reports a failure."""
    path = _write_tiff(tmp_path / "a.tiff", _exif())
    _refuse_pixels(monkeypatch, path)

    def broken(*args: object, **kwargs: object) -> object:
        raise ValueError("broken")

    monkeypatch.setattr(exifread, "process_file", broken)

    assert_that(_issues(_collect(path))).is_equal_to(["exifread"])


def _cut_exif_ifd(exif: Image.Exif) -> bytes:
    """Cut an EXIF block in the middle of its ExifIFD's second entry.

    Args:
        exif: An EXIF block whose ExifIFD holds at least two entries.

    Returns:
        The damaged bytes, ``Exif`` header included.
    """
    data: bytes = exif.tobytes()
    parsed = Image.Exif()
    parsed.load(data)
    offset = parsed[_EXIF_IFD]
    if not isinstance(offset, int):
        pytest.fail(f"ExifIFD pointer is {offset!r}")
    return data[: 6 + offset + 2 + 12 + 6]


def test_exif_reader_reports_a_corrupt_exif_directory(tmp_path: Path) -> None:
    """An ExifIFD cut short is reported; IFD0 and IPTC are still read."""
    damaged = _cut_exif_ifd(
        _exif(
            ifd0={0x0132: "2021:01:01 09:00:00"},
            exif_ifd={0x9003: "2019:07:04 10:10:10", 0x9004: "2019:07:04 10:10:10"},
        ),
    )
    path = _write_jpeg(tmp_path / "a.jpg", damaged, iptc=[(55, b"20180704")])

    evidence = _collect(path)

    observations = [o for o in evidence.observations if o.source in _READ_SOURCES]
    assert_that([o.locator for o in observations]).contains(
        "IFD0:DateTime#0",
        "IPTC:DateCreated#0",
    )
    assert_that(_issues(evidence)).contains("ExifIFD")


def test_exif_reader_reports_a_malformed_exif_header(tmp_path: Path) -> None:
    """An EXIF block whose TIFF header is wrong is reported, not read as absent."""
    data = _exif(ifd0={0x0132: "2021:01:01 09:00:00"}).tobytes()
    damaged = data[:6] + b"XX" + data[8:]
    path = _write_jpeg(tmp_path / "a.jpg", damaged, iptc=[(55, b"20180704")])

    evidence = _collect(path)

    observations = [o for o in evidence.observations if o.source in _READ_SOURCES]
    assert_that([o.locator for o in observations]).is_equal_to(["IPTC:DateCreated#0"])
    assert_that(_issues(evidence)).is_equal_to(["EXIF"])


@pytest.mark.parametrize(
    "note",
    [
        _apple_maker_note(_UUID)[:12] + b"XX" + _apple_maker_note(_UUID)[14:],
        _apple_maker_note(_UUID)[:-10],
    ],
    ids=["bad_byte_order", "value_cut_short"],
)
def test_exif_reader_reports_a_damaged_apple_note(tmp_path: Path, note: bytes) -> None:
    """A damaged Apple note gives an issue and no identifier; other fields stay."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9003: "2019:07:04 10:10:10", 0x927C: note}),
    )

    evidence = _collect(path)

    observations = [o for o in evidence.observations if o.source in _READ_SOURCES]
    assert_that([o.claim for o in observations]).is_equal_to([Claim.CAPTURE_TIME])
    assert_that(_issues(evidence)).is_equal_to(["MakerNote"])


def test_exif_reader_ignores_another_vendors_maker_note(tmp_path: Path) -> None:
    """Tag 0x0011 of a non-Apple note is not read as an Apple identifier."""
    note = b"Canon\x00\x00\x01MM" + struct.pack(">H", 0)
    path = _write_jpeg(tmp_path / "a.jpg", _exif(exif_ifd={0x927C: note}))

    evidence = _collect(path)

    assert_that(
        [o for o in evidence.observations if o.source in _READ_SOURCES]
    ).is_empty()
    assert_that(evidence.issues).is_empty()


@pytest.mark.parametrize(
    "tail",
    [
        bytes([0x1C, 2, 60, 0]),
        bytes([0x1C, 2, 60]) + struct.pack(">H", 12) + b"101010+0900",
    ],
    ids=["header_cut_short", "length_overstated"],
)
def test_exif_reader_keeps_iptc_date_before_a_damaged_time(
    tmp_path: Path,
    tail: bytes,
) -> None:
    """A complete DateCreated survives a damaged TimeCreated at day precision."""
    path = _write_jpeg(tmp_path / "a.jpg", iim=_iim(55, b"20180704") + tail)

    evidence = _collect(path)

    observations = [o for o in evidence.observations if o.source in _READ_SOURCES]
    assert_that(_summary(observations)).is_length(1)
    created = _at(observations, "IPTC:DateCreated#0")
    assert_that((created.raw, _time(created).render())).is_equal_to(
        ("20180704", "2018-07-04"),
    )
    assert_that(_issues(evidence)).is_equal_to(["IPTC"])


def test_exif_reader_keeps_an_empty_iptc_dataset(tmp_path: Path) -> None:
    """A zero-length DateCreated is kept as an empty observation."""
    path = _write_jpeg(tmp_path / "a.jpg", iptc=[(55, b"")])

    created = _at(_read(path), "IPTC:DateCreated#0")

    assert_that((created.raw, created.status)).is_equal_to(("", ParseStatus.EMPTY))


def test_exif_reader_reports_a_cut_short_exif_segment(tmp_path: Path) -> None:
    """A file ending inside its EXIF segment is reported as damaged."""
    whole = _write_jpeg(tmp_path / "whole.jpg", _exif(ifd0={0x010F: "Apple"}))
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(whole.read_bytes()[:30])

    assert_that(_issues(_collect(cut))).is_equal_to(["JPEG segments"])


def test_exif_reader_iptc_date_only_keeps_day_precision(tmp_path: Path) -> None:
    """IPTC DateCreated without TimeCreated stays a day."""
    path = _write_jpeg(tmp_path / "a.jpg", iptc=[(55, b"20190704")])

    created = _at(_read(path), "IPTC:DateCreated#0")

    assert_that(created.claim).is_equal_to(Claim.CAPTURE_TIME)
    assert_that(_time(created).precision).is_equal_to(Precision.DAY)
    assert_that(created.raw).is_equal_to("20190704")


def test_exif_reader_iptc_repeated_datasets_are_not_paired(tmp_path: Path) -> None:
    """Repeated DateCreated values are each kept and none takes the time."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        iptc=[(55, b"20190704"), (55, b"20190000"), (60, b"10101")],
    )

    observations = _read(path)

    assert_that(
        [(o.locator, o.raw, o.status) for o in observations],
    ).is_equal_to(
        [
            ("IPTC:DateCreated#0", "20190704", ParseStatus.OK),
            ("IPTC:DateCreated#1", "20190000", ParseStatus.OK),
            ("IPTC:TimeCreated#0", "10101", ParseStatus.MALFORMED),
        ],
    )
    assert_that(_time(observations[1]).render()).is_equal_to("2019")


def test_exif_reader_iptc_non_ascii_bytes_are_hex(tmp_path: Path) -> None:
    """IPTC bytes that are not ASCII are stored as hex and are malformed."""
    path = _write_jpeg(tmp_path / "a.jpg", iptc=[(55, b"\xff\xfe"), (60, b"\xe9")])

    observations = _read(path)

    assert_that([(o.raw, o.status) for o in observations]).is_equal_to(
        [("hex:fffe", ParseStatus.MALFORMED), ("hex:e9", ParseStatus.MALFORMED)],
    )


@pytest.mark.skipif(
    not heif_encoding_supported(),
    reason="pillow-heif HEIF encoder unavailable",
)
def test_exif_reader_reads_heic(tmp_path: Path) -> None:
    """A HEIC still's EXIF dates are read through pillow-heif."""
    path = tmp_path / "a.heic"
    exif = _exif(exif_ifd={0x9003: "2019:07:04 10:10:10", 0x9011: "+09:00"})
    Image.new("RGB", (8, 8)).save(path, format="HEIF", exif=exif.tobytes())

    original = _at(_read(path), "ExifIFD:DateTimeOriginal#0")

    assert_that(_time(original).render()).is_equal_to("2019-07-04T10:10:10+09:00")


@pytest.mark.parametrize("image_format", ["PNG", "WEBP", "TIFF"])
def test_exif_reader_reads_other_formats(tmp_path: Path, image_format: str) -> None:
    """PNG, WebP and TIFF EXIF dates are read the same way as JPEG's."""
    path = tmp_path / f"a.{image_format.lower()}"
    exif = _exif(exif_ifd={0x9003: "2019:07:04 10:10:10"})
    Image.new("RGB", (8, 8)).save(path, format=image_format, exif=exif.tobytes())

    original = _at(_read(path), "ExifIFD:DateTimeOriginal#0")

    assert_that(_time(original).render()).is_equal_to("2019-07-04T10:10:10")


def test_observations_independent_of_tz(
    tmp_path: Path,
    set_tz: Callable[[str], None],
) -> None:
    """Observations are byte-identical under two different host timezones."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(
            ifd0={0x0132: "2021:01:01 09:00:00"},
            exif_ifd={0x9003: "2019:07:04 10:10:10", 0x9291: "123", 0x9011: "+09:00"},
            gps={
                0x001D: "2019:07:04",
                0x0007: (_rational(1, 1), _rational(10, 1), _rational(12, 1)),
            },
        ),
        iptc=[(55, b"20190704"), (60, b"101010+0900")],
    )

    dumps = []
    for zone in ("UTC", "Pacific/Kiritimati"):
        set_tz(zone)
        dumps.append(_collect(path).model_dump_json())

    assert_that(dumps[1]).is_equal_to(dumps[0])


def test_exif_reader_version_names_every_backend() -> None:
    """The reader version names winnow and both backends."""
    assert_that(ExifReader().version()).contains("winnow ", "pillow ", "exifread ")


_DATED_IIM = _iim(55, b"20180704") + _iim(60, b"101010+0900")
_DATED_IPTC = [
    ("IPTC:DateCreated#0", "20180704 | 101010+0900", "2018-07-04T10:10:10+09:00"),
    ("IPTC:TimeCreated#0", "101010+0900", "101010+0900"),
]


def _iptc_summary(observations: list[Observation]) -> list[tuple[str, str | None, str]]:
    """Reduce IPTC observations to locator, raw value and rendered value.

    Args:
        observations: The observations.

    Returns:
        One tuple per IPTC observation.
    """
    return [
        (
            o.locator,
            o.raw,
            o.value.render() if isinstance(o.value, TimeValue) else str(o.value),
        )
        for o in observations
        if o.source is SourceKind.IPTC
    ]


def _caption_iim(size: int) -> bytes:
    """Build IPTC with the dated datasets and a caption of ``size`` bytes.

    Args:
        size: The caption's length.

    Returns:
        The IIM block.
    """
    return _DATED_IIM + _iim(120, b"c" * size)


@pytest.mark.parametrize("pixels_refused", [False, True], ids=["pillow", "fallback"])
@pytest.mark.parametrize(
    ("iptc", "as_longs", "big"),
    [
        (_DATED_IIM, False, True),
        (_caption_iim(1500), False, False),
        (_caption_iim(3966), True, False),
    ],
    ids=["bigtiff", "caption_1534_bytes", "longs_1000"],
)
def test_exif_reader_reads_iptc_of_healthy_tiffs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    iptc: bytes,
    as_longs: bool,
    big: bool,
    pixels_refused: bool,
) -> None:
    """BigTIFF, a long caption and LONG-typed IPTC all keep their dates."""
    if as_longs:
        assert_that(len(iptc) // 4).is_equal_to(1000)
    path = _write_tiff(
        tmp_path / "a.tiff", _rich_exif(), iptc=iptc, as_longs=as_longs, big=big
    )
    if pixels_refused:
        _refuse_pixels(monkeypatch, path)

    evidence = _collect(path)

    assert_that(_iptc_summary(list(evidence.observations))).is_equal_to(_DATED_IPTC)
    exif = [o for o in evidence.observations if o.source is SourceKind.EXIF]
    assert_that([(o.locator, o.raw) for o in exif]).is_equal_to(
        [(row[1], row[3]) for row in _EXPECTED_EXIF],
    )
    assert_that(_issues(evidence)).is_empty()


def _cut_inside(data: bytes, marker: bytes, keep: int) -> bytes:
    """Cut bytes ``keep`` bytes into the first occurrence of ``marker``.

    Args:
        data: The bytes.
        marker: What to cut inside.
        keep: How many of its bytes to keep.

    Returns:
        The cut bytes.
    """
    return data[: data.index(marker) + keep]


def test_exif_reader_fallback_never_publishes_a_cut_tiff_identifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A TIFF cut inside its Apple identifier gives an issue and no identifier."""
    exif = _exif(ifd0={0x010F: "Apple"}, exif_ifd={0x927C: _apple_maker_note(_UUID)})
    whole = _write_tiff(tmp_path / "whole.tiff", exif)
    cut = tmp_path / "cut.tiff"
    cut.write_bytes(_cut_inside(whole.read_bytes(), _UUID.encode(), len(_UUID) - 4))
    _refuse_pixels(monkeypatch, cut)

    evidence = _collect(cut)

    assert_that([o.claim for o in evidence.observations]).does_not_contain(
        Claim.CONTENT_ID,
    )
    assert_that(_issues(evidence)).contains("TIFF tags")


def _rich_exif() -> Image.Exif:
    """Build the EXIF block of the healthy-file comparison.

    Returns:
        Capture, digitized and modified dates with offsets and sub-seconds,
        a GPS stamp, make, model, software, an image unique id and an Apple
        MakerNote.
    """
    return _exif(
        ifd0={
            0x0132: "2021:01:01 09:00:00",
            0x010F: "Apple",
            0x0110: "iPhone 8",
            0x0131: "17.1",
        },
        exif_ifd={
            0x9003: "2019:07:04 10:10:10",
            0x9291: "123",
            0x9011: "+09:00",
            0x9004: "2019:07:04 10:10:11",
            0x9292: "5",
            0x9012: "+09:00",
            0x9290: "25",
            0x9010: "-05:00",
            0xA420: "0123456789abcdef0123456789abcdef",
            0x927C: _apple_maker_note(_UUID),
        },
        gps={
            0x001D: "2019:07:04",
            0x0007: (_rational(1, 1), _rational(10, 1), _rational(1234, 100)),
        },
    )


def _with_gap(data: bytes, gap: bytes) -> bytes:
    """Insert bytes after a JPEG's JFIF APP0 segment.

    Args:
        data: The JPEG bytes.
        gap: The bytes to insert.

    Returns:
        The damaged JPEG.
    """
    app0 = data.index(b"\xff\xe0")
    (length,) = struct.unpack(">H", data[app0 + 2 : app0 + 4])
    end = app0 + 2 + length
    return data[:end] + gap + data[end:]


@pytest.mark.parametrize("gap", [b"\x00\x00\x00", b"\xff\x00"], ids=["nul", "ff00"])
def test_exif_reader_reads_through_a_marker_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gap: bytes,
) -> None:
    """Stray bytes after APP0 lose nothing; the fallback scan reports them."""
    whole = _write_jpeg(tmp_path / "whole.jpg", _rich_exif(), iim=_DATED_IIM)
    damaged = tmp_path / "gap.jpg"
    damaged.write_bytes(_with_gap(whole.read_bytes(), gap))
    expected = _summary(_read(whole))

    by_pillow = _collect(damaged)
    _refuse_pixels(monkeypatch, damaged)
    by_fallback = _collect(damaged)

    def own(evidence: EvidenceSet) -> list[Observation]:
        return [o for o in evidence.observations if o.source in _READ_SOURCES]

    assert_that(expected).is_length(19)
    assert_that(_summary(own(by_pillow))).is_equal_to(expected)
    assert_that(_issues(by_pillow)).is_empty()
    assert_that(_summary(own(by_fallback))).is_equal_to(expected)
    assert_that(_issues(by_fallback)).is_equal_to(["JPEG segments"])


def test_exif_reader_keeps_iptc_before_a_cut_app13(tmp_path: Path) -> None:
    """A JPEG cut inside its caption keeps the complete date and time before it."""
    whole = _write_jpeg(tmp_path / "whole.jpg", _rich_exif(), iim=_caption_iim(400))
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(_cut_inside(whole.read_bytes(), b"c" * 400, 300))
    with pytest.raises(OSError):
        Image.open(cut).load()

    evidence = _collect(cut)

    assert_that(_iptc_summary(list(evidence.observations))).is_equal_to(_DATED_IPTC)
    assert_that(_issues(evidence)).is_equal_to(["JPEG segments", "IPTC"])


def test_exif_reader_reads_dates_after_an_extended_iptc_dataset(tmp_path: Path) -> None:
    """A dataset with an IIM extended length does not hide the dates after it."""
    preview = b"p" * 40
    extended = bytes([0x1C, 2, 202, 0x80, 0x02]) + struct.pack(">H", len(preview))
    path = _write_jpeg(tmp_path / "a.jpg", iim=extended + preview + _DATED_IIM)

    evidence = _collect(path)

    assert_that(_iptc_summary(list(evidence.observations))).is_equal_to(_DATED_IPTC)
    assert_that(_issues(evidence)).is_empty()


def _time_json(
    wall: str,
    offset: int,
    origin: str,
    precision: str,
    digits: int | None,
) -> dict[str, object]:
    """Write out a stored time value.

    Args:
        wall: The wall reading.
        offset: The offset in minutes.
        origin: The offset's origin.
        precision: The precision.
        digits: The fraction digits.

    Returns:
        The value as ``model_dump(mode="json")`` gives it.
    """
    return {
        "wall": wall,
        "offset_minutes": offset,
        "offset_origin": origin,
        "precision": precision,
        "fraction_digits": digits,
    }


_EXPECTED_EXIF: list[tuple[object, ...]] = [
    (
        "exif",
        "ExifIFD:DateTimeOriginal#0",
        "capture_time",
        "2019:07:04 10:10:10 | 123 | +09:00",
        _time_json("2019-07-04T10:10:10.123000", 540, "source", "subsecond", 3),
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "ExifIFD:SubSecTimeOriginal#0",
        "unknown",
        "123",
        "123",
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "ExifIFD:OffsetTimeOriginal#0",
        "unknown",
        "+09:00",
        "+09:00",
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "ExifIFD:DateTimeDigitized#0",
        "digitized_time",
        "2019:07:04 10:10:11 | 5 | +09:00",
        _time_json("2019-07-04T10:10:11.500000", 540, "source", "subsecond", 1),
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "ExifIFD:SubSecTimeDigitized#0",
        "unknown",
        "5",
        "5",
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "ExifIFD:OffsetTimeDigitized#0",
        "unknown",
        "+09:00",
        "+09:00",
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "IFD0:DateTime#0",
        "modified_time",
        "2021:01:01 09:00:00 | 25 | -05:00",
        _time_json("2021-01-01T09:00:00.250000", -300, "source", "subsecond", 2),
        "ok",
        "exif",
        "pillow",
    ),
    ("exif", "ExifIFD:SubSecTime#0", "unknown", "25", "25", "ok", "exif", "pillow"),
    (
        "exif",
        "ExifIFD:OffsetTime#0",
        "unknown",
        "-05:00",
        "-05:00",
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "GPS:GPSDateStamp+GPSTimeStamp#0",
        "capture_time",
        "2019:07:04 | 1/1 10/1 617/50",
        _time_json("2019-07-04T01:10:12.340000", 0, "utc-by-spec", "subsecond", 2),
        "ok",
        "exif-gps",
        "pillow",
    ),
    (
        "exif",
        "GPS:GPSDateStamp#0",
        "unknown",
        "2019:07:04",
        "2019:07:04",
        "ok",
        "exif-gps",
        "pillow",
    ),
    (
        "exif",
        "GPS:GPSTimeStamp#0",
        "unknown",
        "1/1 10/1 617/50",
        "1/1 10/1 617/50",
        "ok",
        "exif-gps",
        "pillow",
    ),
    ("exif", "IFD0:Software#0", "software", "17.1", "17.1", "ok", "exif", "pillow"),
    ("exif", "IFD0:Make#0", "device", "Apple", "Apple", "ok", "exif", "pillow"),
    ("exif", "IFD0:Model#0", "device", "iPhone 8", "iPhone 8", "ok", "exif", "pillow"),
    (
        "exif",
        "ExifIFD:ImageUniqueID#0",
        "content_id",
        "0123456789abcdef0123456789abcdef",
        "0123456789abcdef0123456789abcdef",
        "ok",
        "exif",
        "pillow",
    ),
    (
        "exif",
        "MakerNotes:Apple:Tag 0x0011#0",
        "content_id",
        _UUID,
        _UUID,
        "ok",
        "apple-makernote",
        "winnow",
    ),
]
"""The observations head 74966ca gave for :func:`_rich_exif`, field for field."""

_EXPECTED_IPTC: list[tuple[object, ...]] = [
    (
        "iptc",
        "IPTC:DateCreated#0",
        "capture_time",
        "20180704 | 101010+0900",
        _time_json("2018-07-04T10:10:10", 540, "source", "second", None),
        "ok",
        "iptc",
        "winnow",
    ),
    (
        "iptc",
        "IPTC:TimeCreated#0",
        "unknown",
        "101010+0900",
        "101010+0900",
        "ok",
        "iptc",
        "winnow",
    ),
]
"""The IPTC observations head 74966ca gave, read by winnow's IIM parser
(74966ca named Pillow's ``getiptcinfo`` as the reader)."""


def _healthy(tmp_path: Path, image_format: str) -> Path:
    """Write a healthy image carrying :func:`_rich_exif` and, where the
    format holds it, IPTC date and time.

    Args:
        tmp_path: Where to write it.
        image_format: ``JPEG``, ``PNG``, ``TIFF``, ``WEBP`` or ``HEIF``.

    Returns:
        The path.
    """
    path = tmp_path / f"a.{image_format.lower()}"
    if image_format == "JPEG":
        return _write_jpeg(path, _rich_exif(), iim=_DATED_IIM)
    if image_format == "TIFF":
        return _write_tiff(path, _rich_exif(), iptc=_DATED_IIM)
    if image_format == "HEIF" and not heif_encoding_supported():
        pytest.skip("pillow-heif HEIF encoder unavailable")
    Image.new("RGB", (8, 8)).save(
        path, format=image_format, exif=_rich_exif().tobytes()
    )
    return path


@pytest.mark.parametrize(
    ("image_format", "with_iptc"),
    [("JPEG", True), ("TIFF", True), ("PNG", False), ("WEBP", False), ("HEIF", False)],
    ids=["jpeg", "tiff", "png", "webp", "heic"],
)
def test_exif_reader_healthy_files_match_the_first_reader(
    tmp_path: Path,
    image_format: str,
    with_iptc: bool,
) -> None:
    """A healthy image gives exactly what the first version of the reader gave.

    The expected values are those of head 74966ca, written out; only the
    IPTC reader attribution differs (Pillow's ``getiptcinfo`` then, winnow's
    IIM parser on Pillow's raw buffer now).
    """
    evidence = _collect(_healthy(tmp_path, image_format))

    found = [
        (
            str(o.source),
            o.locator,
            str(o.claim),
            o.raw,
            (
                o.value.model_dump(mode="json")
                if isinstance(o.value, TimeValue)
                else o.value
            ),
            str(o.status),
            o.family,
            o.reader,
        )
        for o in evidence.observations
        if o.source in _READ_SOURCES
    ]

    expected = _EXPECTED_EXIF + (_EXPECTED_IPTC if with_iptc else [])
    assert_that(found).is_equal_to(expected)
    assert_that(evidence.issues).is_empty()


_BASE = "2019:07:04 10:10:10"
_OTHER = "2001:01:01 01:01:01"


def _patched(data: bytes, old: bytes, new: bytes) -> bytes:
    """Replace the one occurrence of some bytes with as many others.

    Args:
        data: The bytes.
        old: What to replace.
        new: Its replacement, of the same length.

    Returns:
        The patched bytes.
    """
    assert_that(data.count(old)).is_equal_to(1)
    assert_that(new).is_length(len(old))
    return data.replace(old, new)


def _retagged(path: Path, old: int, new: int, count: int) -> Path:
    """Turn one ASCII entry of a little-endian TIFF into a copy of another.

    Args:
        path: The TIFF, changed in place.
        old: The entry's tag.
        new: The tag it becomes.
        count: The entry's count.

    Returns:
        The path.
    """
    entry = struct.pack("<HHI", old, 2, count)
    copy = struct.pack("<HHI", new, 2, count)
    path.write_bytes(_patched(path.read_bytes(), entry, copy))
    return path


def _both_paths(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[EvidenceSet, EvidenceSet]:
    """Collect an 8x8 image's evidence through Pillow and the fallback.

    Args:
        path: The image.
        monkeypatch: Lowers Pillow's pixel limit for the second read.

    Returns:
        The evidence of both, checked to agree in everything but the reader.
    """
    by_pillow = _collect(path)
    _refuse_pixels(monkeypatch, path)
    by_fallback = _collect(path)
    assert_that(_summary(_own(by_fallback))).is_equal_to(_summary(_own(by_pillow)))
    assert_that(_issues(by_fallback)).is_equal_to(_issues(by_pillow))
    return by_pillow, by_fallback


def _own(evidence: EvidenceSet) -> list[Observation]:
    """Return the EXIF and IPTC observations of a file.

    Args:
        evidence: The file's evidence.

    Returns:
        The observations, in collection order.
    """
    return [o for o in evidence.observations if o.source in _READ_SOURCES]


def test_exif_reader_bad_unrelated_tag_costs_no_date(tmp_path: Path) -> None:
    """Two values in PhotometricInterpretation lose no EXIF or IPTC date."""
    data = _exif(ifd0={0x0106: 2, 0x0132: _BASE}, exif_ifd={0x9003: _BASE}).tobytes()
    at = data.index(struct.pack(">HHI", 0x0106, 3, 1))
    entry = struct.pack(">HHIHH", 0x0106, 3, 2, 2, 2)
    damaged = data[:at] + entry + data[at + 12 :]
    path = _write_jpeg(tmp_path / "a.jpg", damaged, iptc=[(55, b"20180704")])

    observations, _ = ExifReader().read(path, detection=detect(path))

    assert_that([(o.locator, o.status) for o in observations]).is_equal_to(
        [
            ("ExifIFD:DateTimeOriginal#0", ParseStatus.OK),
            ("IFD0:DateTime#0", ParseStatus.OK),
            ("IPTC:DateCreated#0", ParseStatus.OK),
        ],
    )


@pytest.mark.parametrize("image_format", ["TIFF", "BIGTIFF", "PNG", "WEBP", "JPEG"])
def test_exif_reader_fallback_reads_what_pillow_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    image_format: str,
) -> None:
    """An image Pillow refuses keeps every EXIF value, BigTIFF and WebP too."""
    if image_format == "BIGTIFF":
        path = _write_tiff(tmp_path / "a.tiff", _rich_exif(), big=True)
    else:
        path = _healthy(tmp_path, image_format)

    _, by_fallback = _both_paths(path, monkeypatch)

    found = [o.locator for o in _own(by_fallback) if o.source is SourceKind.EXIF]
    assert_that(found).is_equal_to([row[1] for row in _EXPECTED_EXIF])
    assert_that(_issues(by_fallback)).is_empty()


def test_exif_reader_says_when_a_container_was_not_read(tmp_path: Path) -> None:
    """An image no fallback understands gives an issue, not silence."""
    path = tmp_path / "a.gif"
    path.write_bytes(b"GIF89a")

    observations, issues = ExifReader().read(
        path,
        detection=detect(path).model_copy(update={"media_type": MediaType.IMAGE}),
    )

    assert_that(observations).is_empty()
    assert_that([issue.message for issue in issues]).is_length(1)
    assert_that(issues[0].message).contains("no EXIF was read")


def _item(exif: Image.Exif) -> bytes:
    """Encode an EXIF block as a HEIC's EXIF item.

    Args:
        exif: The block.

    Returns:
        The item: its TIFF header offset, ``Exif\\0\\0`` and the TIFF data.
    """
    tiff: bytes = exif.tobytes().removeprefix(b"Exif\0\0")
    return b"\0\0\0\x06Exif\0\0" + tiff


def _write_heic(path: Path, item: bytes) -> Path:
    """Write a HEIC that holds only an EXIF item, so nothing can decode it.

    Args:
        path: Where to write it.
        item: The EXIF item's bytes.

    Returns:
        The path.
    """
    path.write_bytes(Heic(item).build())
    with pytest.raises(OSError):
        Image.open(path)
    return path


def test_exif_reader_reads_a_heic_pillow_cannot_open(tmp_path: Path) -> None:
    """The fallback gives every value of a healthy HEIC and no issue."""
    evidence = _collect(_write_heic(tmp_path / "a.heic", _item(_rich_exif())))

    found = [(o.locator, o.raw) for o in _own(evidence)]
    assert_that(found).is_equal_to([(row[1], row[3]) for row in _EXPECTED_EXIF])
    assert_that(evidence.issues).is_empty()


def test_exif_reader_keeps_the_dates_of_a_cut_heic(tmp_path: Path) -> None:
    """A HEIC cut inside its EXIF keeps the whole values and names the cut."""
    path = _write_heic(tmp_path / "a.heic", _item(_rich_exif()))
    path.write_bytes(path.read_bytes()[:-60])

    evidence = _collect(path)

    original = _at(_own(evidence), "ExifIFD:DateTimeOriginal#0")
    assert_that(original.status).is_equal_to(ParseStatus.OK)
    messages = [i.message for i in evidence.issues if i.reader == "exif"]
    assert_that(messages[0]).starts_with("EXIF may be incomplete: EXIF item 2")


def test_exif_reader_reports_a_heic_whose_boxes_are_damaged(tmp_path: Path) -> None:
    """A box without a valid size ends the search and is reported (#559)."""
    path = tmp_path / "a.heic"
    path.write_bytes(looping_heic(_item(_rich_exif())))

    evidence = _collect(path)

    assert_that(_own(evidence)).is_empty()
    messages = [i.message for i in evidence.issues if i.reader == "exif"]
    assert_that(messages).is_length(1)
    assert_that(messages[0]).starts_with("EXIF could not be read: box b'hdlr'")


def test_exif_reader_reads_jpeg_xl(tmp_path: Path) -> None:
    """A JPEG XL container's ``Exif`` box is read without exifread."""
    path = tmp_path / "a.jxl"
    head = b"\0\0\0\x0cJXL \r\n\x87\n" + ftyp("jxl ")
    path.write_bytes(head + box(b"Exif", _item(_rich_exif())))

    evidence = _collect(path)

    found = [(o.locator, o.raw) for o in _own(evidence)]
    assert_that(found).is_equal_to([(row[1], row[3]) for row in _EXPECTED_EXIF])
    assert_that(evidence.issues).is_empty()


@pytest.mark.skipif(
    not heif_encoding_supported(),
    reason="pillow-heif HEIF encoder unavailable",
)
@pytest.mark.parametrize("primary", [0, 1])
def test_exif_reader_gives_the_primary_image_date_on_both_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary: int,
) -> None:
    """Two dated images in one HEIC are no conflict; the primary one counts."""
    dates = ("2001:01:01 01:01:01", "2002:02:02 02:02:02")
    first, second = (_exif(exif_ifd={0x9003: date}).tobytes() for date in dates)
    path = tmp_path / "a.heic"
    path.write_bytes(two_image_heif(first, second, primary=primary))
    pillow = _collect(path)

    def refuse(*_args: object, **_kwargs: object) -> Image.Image:
        raise OSError("refused")

    monkeypatch.setattr(Image, "open", refuse)
    fallback = _collect(path)

    for evidence in (pillow, fallback):
        found = [(o.locator, o.raw) for o in _own(evidence)]
        assert_that(found).is_equal_to([("ExifIFD:DateTimeOriginal#0", dates[primary])])
        assert_that([i for i in evidence.issues if i.reader == "exif"]).is_empty()


def test_exif_reader_says_when_pillow_missed_a_heic_exif_item(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EXIF kept in an unsupported way is reported although the image opens."""
    heic = Heic(_item(_rich_exif()), iloc_version=1, method=2)
    path = tmp_path / "a.heic"
    path.write_bytes(heic.build())
    opened = Image.new("RGB", (8, 8))
    monkeypatch.setattr(Image, "open", lambda *_args, **_kwargs: opened)

    evidence = _collect(path)

    messages = [i.message for i in evidence.issues if i.reader == "exif"]
    assert_that(messages).is_length(1)
    assert_that(messages[0]).contains("construction method 2 is not supported")


def test_exif_reader_keeps_conflicting_copies_of_a_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both copies of a repeated date are kept, reported, on both paths."""
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(exif_ifd={0x9003: _BASE, 0x9004: _OTHER, 0x9011: "+09:00"}),
    )
    _retagged(path, 0x9004, 0x9003, 20)

    for evidence in _both_paths(path, monkeypatch):
        observations = _own(evidence)
        assert_that([(o.locator, o.raw) for o in observations]).is_equal_to(
            [
                ("ExifIFD:DateTimeOriginal#0", _BASE),
                ("ExifIFD:DateTimeOriginal#1", _OTHER),
                ("ExifIFD:OffsetTimeOriginal#0", "+09:00"),
            ],
        )
        assert_that(_time(observations[0]).offset_minutes).is_none()
        messages = [i.message for i in evidence.issues if i.reader == "exif"]
        assert_that(messages).is_length(1)
        assert_that(messages[0]).contains("DateTimeOriginal has 2 different values")


def test_exif_reader_text_and_numbers_that_look_alike_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GPS time and a text copy that prints the same are different values."""
    text = "9/1 10/1 11/1"
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(
            gps={
                0x0007: tuple(_rational(part, 1) for part in (9, 10, 11)),
                0x0008: text,
                0x001D: "2019:07:04",
            },
        ),
    )
    _retagged(path, 0x0008, 0x0007, len(text) + 1)

    for evidence in _both_paths(path, monkeypatch):
        combined = _at(_own(evidence), "GPS:GPSDateStamp+GPSTimeStamp#0")
        assert_that(combined.status).is_not_equal_to(ParseStatus.OK)
        messages = [i.message for i in evidence.issues if i.reader == "exif"]
        assert_that(messages).is_length(1)
        assert_that(messages[0]).contains("GPSTimeStamp has 2 different values")


def test_exif_reader_applies_no_conflicting_offset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two different offsets are both kept and neither is applied to the date."""
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(exif_ifd={0x9003: _BASE, 0x9011: "+09:00", 0x9012: "-05:00"}),
    )
    _retagged(path, 0x9012, 0x9011, 7)

    for evidence in _both_paths(path, monkeypatch):
        observations = _own(evidence)
        original = _at(observations, "ExifIFD:DateTimeOriginal#0")
        assert_that(original.raw).is_equal_to(_BASE)
        assert_that(_time(original).offset_minutes).is_none()
        assert_that(
            [o.raw for o in observations if o.claim is Claim.UNKNOWN],
        ).is_equal_to(["+09:00", "-05:00"])
        assert_that(_issues(evidence)).is_equal_to(["TIFF tags"])


def test_exif_reader_equal_copies_are_not_a_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal copies are both kept, take their offset and raise no issue."""
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(exif_ifd={0x9003: _BASE, 0x9004: _BASE, 0x9011: "+09:00"}),
    )
    _retagged(path, 0x9004, 0x9003, 20)

    for evidence in _both_paths(path, monkeypatch):
        captures = [o for o in _own(evidence) if o.claim is Claim.CAPTURE_TIME]
        assert_that([_time(o).render() for o in captures]).is_equal_to(
            ["2019-07-04T10:10:10+09:00"] * 2,
        )
        assert_that(_issues(evidence)).is_empty()


def _ifd(*entries: tuple[int, int, int, int], following: int = 0) -> bytes:
    """Encode a little-endian TIFF directory.

    Args:
        entries: ``(tag, type, count, value or offset)`` in tag order.
        following: Offset of the next directory.

    Returns:
        Its bytes.
    """
    body = b"".join(struct.pack("<HHII", *entry) for entry in entries)
    return struct.pack("<H", len(entries)) + body + struct.pack("<I", following)


def test_exif_reader_combines_gps_only_within_a_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second page's GPS time is not joined to the first page's GPS date."""
    path = _write_tiff(tmp_path / "a.tiff", _exif(gps={0x001D: "2020:03:04"}))
    data = path.read_bytes()
    end = len(data)
    link = 10 + 12 * int.from_bytes(data[8:10], "little")
    path.write_bytes(
        data[:link]
        + struct.pack("<I", end)
        + data[link + 4 :]
        + _ifd((_GPS_IFD, 4, 1, end + 18))
        + _ifd((0x0007, 5, 3, end + 36))
        + struct.pack("<6I", 9, 1, 10, 1, 11, 1),
    )

    for evidence in _both_paths(path, monkeypatch):
        assert_that(
            [(o.locator, o.raw, o.status) for o in _own(evidence)],
        ).is_equal_to(
            [
                (
                    "GPS:GPSDateStamp+GPSTimeStamp#0",
                    "2020:03:04",
                    ParseStatus.EMPTY,
                ),
                ("GPS:GPSDateStamp#0", "2020:03:04", ParseStatus.OK),
            ],
        )


def test_exif_reader_keeps_two_gps_directories_apart(tmp_path: Path) -> None:
    """Two GPS directories give two results, neither borrowing a part."""
    gps_a, gps_b, values = 38, 56, 74
    block = (
        b"II*\0\x08\0\0\0"
        + _ifd((_GPS_IFD, 4, 1, gps_a), (_GPS_IFD, 4, 1, gps_b))
        + _ifd((0x001D, 2, 11, values))
        + _ifd((0x0007, 5, 3, values + 12))
        + b"2020:03:04\0\0"
        + struct.pack("<6I", 9, 1, 10, 1, 11, 1)
    )
    path = _write_jpeg(tmp_path / "a.jpg", b"Exif\0\0" + block)

    observations = _read(path)

    assert_that([(o.locator, o.raw, o.status) for o in observations]).is_equal_to(
        [
            ("GPS:GPSDateStamp+GPSTimeStamp#0", "2020:03:04", ParseStatus.EMPTY),
            ("GPS:GPSDateStamp+GPSTimeStamp#1", "9/1 10/1 11/1", ParseStatus.EMPTY),
            ("GPS:GPSDateStamp#0", "2020:03:04", ParseStatus.OK),
            ("GPS:GPSTimeStamp#0", "9/1 10/1 11/1", ParseStatus.OK),
        ],
    )


@pytest.mark.parametrize(
    "stamp",
    [(9,), (9, 10, 11)],
    ids=["one_value", "three_values"],
)
def test_exif_reader_gps_time_without_date_is_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stamp: tuple[int, ...],
) -> None:
    """A GPS time without a date is empty on both paths, whatever its count."""
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(gps={0x0007: tuple(_rational(part, 1) for part in stamp)}),
    )

    for evidence in _both_paths(path, monkeypatch):
        moment = _at(_own(evidence), "GPS:GPSDateStamp+GPSTimeStamp#0")
        assert_that(moment.status).is_equal_to(ParseStatus.EMPTY)
        part = _at(_own(evidence), "GPS:GPSTimeStamp#0")
        expected = ParseStatus.OK if len(stamp) == 3 else ParseStatus.MALFORMED
        assert_that(part.status).is_equal_to(expected)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    """Encode one PNG chunk with its checksum.

    Args:
        kind: Its type.
        data: Its data.

    Returns:
        The chunk.
    """
    checksum = struct.pack(">I", zlib.crc32(kind + data))
    return struct.pack(">I", len(data)) + kind + data + checksum


def _write_png(path: Path, *late: bytes, side: int = 8, pixels: bytes = b"") -> Path:
    """Write a PNG with chunks between its image data and its end.

    Args:
        path: Where to write it.
        late: The encoded chunks.
        side: Its width and height.
        pixels: Its compressed image data; valid 8x8 pixels when empty.

    Returns:
        The path.
    """
    header = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    data = pixels or zlib.compress((b"\0" * 9) * 8)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", data)
        + b"".join(late)
        + _png_chunk(b"IEND", b""),
    )
    return path


def _dated_block(text: str = "2019:07:04 10:10:10") -> bytes:
    """Build a TIFF structure holding only DateTimeOriginal.

    Args:
        text: The date.

    Returns:
        The structure, without an ``Exif`` header.
    """
    block: bytes = _exif(exif_ifd={0x9003: text}).tobytes()[6:]
    return block


def _read_quietly(path: Path) -> tuple[list[tuple[str, str | None]], list[str]]:
    """Read a file and check that no Python warning leaks.

    Args:
        path: The file.

    Returns:
        Each observation's locator and raw text, and the issues' messages.
    """
    detection = detect(path)
    with warnings.catch_warnings(record=True) as leaked:
        warnings.simplefilter("always")
        observations, issues = ExifReader().read(path, detection=detection)
    assert_that([str(w.message) for w in leaked]).is_empty()
    return [(o.locator, o.raw) for o in observations], [i.message for i in issues]


@pytest.fixture
def no_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test that decodes an image's pixels.

    Args:
        monkeypatch: Restores the decoder afterwards.
    """

    def load(self: object) -> None:
        pytest.fail("the reader decoded the image")

    monkeypatch.setattr(ImageFile.ImageFile, "load", load)


@pytest.mark.parametrize(
    ("side", "pixels"),
    [(8, b""), (8, b"damaged"), (10_000, b"")],
    ids=["valid", "damaged_pixels", "100_megapixels"],
)
@pytest.mark.parametrize("dated", [True, False], ids=["exif", "no_exif"])
@pytest.mark.usefixtures("no_pixels")
def test_exif_reader_reads_a_png_without_its_pixels(
    tmp_path: Path,
    side: int,
    pixels: bytes,
    dated: bool,
) -> None:
    """A PNG's EXIF after its image data needs no pixels and warns of nothing."""
    late = [_png_chunk(b"eXIf", _dated_block())] if dated else []
    path = _write_png(tmp_path / "a.png", *late, side=side, pixels=pixels)

    found, messages = _read_quietly(path)

    expected = [("ExifIFD:DateTimeOriginal#0", _BASE)] if dated else []
    assert_that(found).is_equal_to(expected)
    assert_that(messages).is_empty()


def test_exif_reader_leaks_no_warning_about_a_large_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A JPEG above Pillow's warning size is read without a Python warning."""
    path = _write_jpeg(tmp_path / "a.jpg", _exif(exif_ifd={0x9003: _BASE}))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 40)

    found, messages = _read_quietly(path)

    assert_that(found).is_equal_to([("ExifIFD:DateTimeOriginal#0", _BASE)])
    assert_that(messages).is_empty()


@pytest.mark.parametrize("compressed", [False, True], ids=["tEXt", "zTXt"])
def test_exif_reader_reads_imagemagick_profile_text(
    tmp_path: Path,
    compressed: bool,
) -> None:
    """EXIF that ImageMagick wrote as hexadecimal PNG text is read."""
    block = b"Exif\0\0" + _dated_block()
    text = f"\nexif\n{len(block):8d}\n{block.hex()}\n".encode()
    key = b"Raw profile type exif\0"
    chunk = (
        _png_chunk(b"zTXt", key + b"\0" + zlib.compress(text))
        if compressed
        else _png_chunk(b"tEXt", key + text)
    )
    path = _write_png(tmp_path / "a.png", chunk)
    assert_that(Image.open(path).getexif().get_ifd(_EXIF_IFD)).contains_key(0x9003)

    found, messages = _read_quietly(path)

    assert_that(found).is_equal_to([("ExifIFD:DateTimeOriginal#0", _BASE)])
    assert_that(messages).is_empty()


def _write_twice(path: Path, first: bytes, second: bytes) -> Path:
    """Write an 8x8 image holding two EXIF blocks.

    Args:
        path: Where to write it; its suffix names the format.
        first: The first TIFF structure.
        second: The second.

    Returns:
        The path.
    """
    if path.suffix == ".png":
        return _write_png(path, *(_png_chunk(b"eXIf", b) for b in (first, second)))
    if path.suffix == ".webp":
        Image.new("RGB", (8, 8)).save(path, format="WEBP", exif=b"Exif\0\0" + first)
        data = path.read_bytes() + b"EXIF" + struct.pack("<I", len(second)) + second
        data += b"\0" * (len(data) % 2)
        path.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
        return path
    data = _write_jpeg(path, b"Exif\0\0" + first).read_bytes()
    segment = b"Exif\0\0" + second
    marker = b"\xff\xe1" + struct.pack(">H", len(segment) + 2) + segment
    at = data.index(b"\xff\xdb")
    path.write_bytes(data[:at] + marker + data[at:])
    return path


@pytest.mark.parametrize("suffix", ["png", "webp", "jpg"])
def test_exif_reader_keeps_two_exif_blocks_that_disagree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    """Two EXIF blocks with different dates are both kept, and reported."""
    path = _write_twice(tmp_path / f"a.{suffix}", _dated_block(), _dated_block(_OTHER))

    for evidence in _both_paths(path, monkeypatch):
        assert_that([(o.locator, o.raw) for o in _own(evidence)]).is_equal_to(
            [
                ("ExifIFD:DateTimeOriginal#0", _BASE),
                ("ExifIFD:DateTimeOriginal#1", _OTHER),
            ],
        )
        messages = [i.message for i in evidence.issues if i.reader == "exif"]
        assert_that(messages).is_equal_to(
            ["ExifIFD damaged: DateTimeOriginal has 2 different values"],
        )


@pytest.mark.parametrize("suffix", ["png", "webp", "jpg"])
def test_exif_reader_combines_no_field_across_exif_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    """One block's offset or GPS time never completes another block's date."""
    path = _write_twice(
        tmp_path / f"a.{suffix}",
        _exif(ifd0={0x0132: _BASE}, gps={0x001D: "2019:07:04"}).tobytes()[6:],
        _exif(
            exif_ifd={0x9010: "+09:00"},
            gps={0x0007: tuple(_rational(part, 1) for part in (1, 2, 3))},
        ).tobytes()[6:],
    )

    for evidence in _both_paths(path, monkeypatch):
        observations = _own(evidence)
        modified = _time(_at(observations, "IFD0:DateTime#0"))
        assert_that(modified.offset_minutes).is_none()
        assert_that(
            [o.status for o in observations if o.claim is Claim.CAPTURE_TIME],
        ).is_equal_to([ParseStatus.EMPTY, ParseStatus.EMPTY])
        assert_that(_issues(evidence)).is_empty()


def test_exif_reader_limits_exif_blocks_and_says_so(tmp_path: Path) -> None:
    """EXIF blocks past the limit are not read, and the number is reported."""
    chunks = [_png_chunk(b"eXIf", _dated_block())] * 17
    path = _write_png(tmp_path / "a.png", *chunks)

    found, messages = _read_quietly(path)

    assert_that(found).is_length(16)
    assert_that(messages).is_equal_to(["EXIF damaged: 17 EXIF blocks, 16 read"])


def test_exif_reader_joins_a_jpeg_exif_block_in_two_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An EXIF block longer than one segment is read across both."""
    block = b"II*\0\x08\0\0\0" + _ifd((0x0132, 2, 20, 70_000))
    block = block.ljust(70_000, b"\0") + _BASE.encode() + b"\0"
    path = _write_twice(tmp_path / "a.jpg", block[:65527], block[65527:])

    for evidence in _both_paths(path, monkeypatch):
        assert_that([(o.locator, o.raw) for o in _own(evidence)]).is_equal_to(
            [("IFD0:DateTime#0", _BASE)],
        )
        assert_that(_issues(evidence)).is_empty()


def test_exif_reader_publishes_nothing_from_a_png_with_a_wrong_checksum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed EXIF chunk is damage, never a clean date, on both paths."""
    path = _write_png(tmp_path / "a.png", _png_chunk(b"eXIf", _dated_block()))
    path.write_bytes(_patched(path.read_bytes(), b"2019:07:04", b"2018:07:04"))

    for evidence in _both_paths(path, monkeypatch):
        assert_that(_own(evidence)).is_empty()
        assert_that(_issues(evidence)).is_equal_to(["Image chunks"])


@pytest.mark.parametrize("after_header", [-1, 0, 4, 8, 20])
def test_exif_reader_reports_a_webp_cut_near_its_exif(
    tmp_path: Path,
    after_header: int,
) -> None:
    """A WebP cut around its EXIF chunk's header always says so."""
    path = _healthy(tmp_path, "WEBP")
    data = path.read_bytes()
    path.write_bytes(data[: data.rindex(b"EXIF") + after_header])

    evidence = _collect(path)

    assert_that(_own(evidence)).is_empty()
    assert_that(_issues(evidence)).contains("Image chunks")


@pytest.mark.parametrize("padding", [0, 8, 1000])
def test_exif_reader_ignores_webp_data_after_the_riff_length(
    tmp_path: Path,
    padding: int,
) -> None:
    """An EXIF chunk after the declared RIFF length is no evidence, reported."""
    path = tmp_path / "a.webp"
    Image.new("RGB", (8, 8)).save(path, format="WEBP")
    block = _dated_block()
    late = b"EXIF" + struct.pack("<I", len(block)) + block
    path.write_bytes(path.read_bytes() + bytes(padding) + late)

    found, messages = _read_quietly(path)

    assert_that(found).is_empty()
    assert_that(messages).is_length(1)
    assert_that(messages[0]).contains("data after the declared RIFF length")


@pytest.mark.parametrize(
    ("kind", "stored", "raw"),
    [
        (3, struct.pack("<3H", 9, 10, 11), "hex:09000a000b00"),
        (4, struct.pack("<3I", 9, 10, 11), "hex:090000000a0000000b000000"),
        (9, struct.pack("<3i", 9, 10, 11), "hex:090000000a0000000b000000"),
        (
            10,
            struct.pack("<6i", 9, 1, 10, 1, 11, 1),
            "hex:09000000010000000a000000010000000b00000001000000",
        ),
        (2, b"9 1\0", "9 1"),
    ],
    ids=["short", "long", "slong", "srational", "ascii"],
)
def test_exif_reader_gps_time_must_be_rational(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: int,
    stored: bytes,
    raw: str,
) -> None:
    """A GPS time of another type is malformed on both paths, never a UTC time."""
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(
            gps={
                0x001D: "2019:07:04",
                0x0007: tuple(_rational(part, 1) for part in (1, 2, 3)),
            },
        ),
    )
    data = path.read_bytes()
    count = len(stored) if kind == 2 else 3
    at = data.index(struct.pack("<HHI", 0x0007, 5, 3))
    field = stored if len(stored) <= 4 else struct.pack("<I", len(data))
    entry = struct.pack("<HHI", 0x0007, kind, count) + field
    path.write_bytes(data[:at] + entry + data[at + 12 :] + stored)

    for evidence in _both_paths(path, monkeypatch):
        observations = _own(evidence)
        for locator in ("GPS:GPSDateStamp+GPSTimeStamp#0", "GPS:GPSTimeStamp#0"):
            assert_that(_at(observations, locator).status).is_equal_to(
                ParseStatus.MALFORMED,
            )
        assert_that(_at(observations, "GPS:GPSTimeStamp#0").raw).is_equal_to(raw)
        assert_that(_at(observations, "GPS:GPSDateStamp#0").status).is_equal_to(
            ParseStatus.OK,
        )


@pytest.mark.parametrize(
    ("kind", "status"),
    [(5, ParseStatus.OK), (4, ParseStatus.MALFORMED), (10, ParseStatus.MALFORMED)],
    ids=["rational", "long", "srational"],
)
def test_exif_reader_gps_time_type_is_checked_in_a_heic(
    tmp_path: Path,
    kind: int,
    status: ParseStatus,
) -> None:
    """The fallback's reading of a HEIC follows the same rule."""
    gps, stored = 26, struct.pack("<6I", 9, 1, 10, 1, 11, 1)
    block = b"II*\0\x08\0\0\0" + _ifd((_GPS_IFD, 4, 1, gps))
    block += _ifd((0x0007, kind, 3, gps + 30), (0x001D, 2, 11, gps + 54))
    block += stored + b"2019:07:04\0"
    path = _write_heic(tmp_path / "a.heic", b"\0\0\0\x06Exif\0\0" + block)

    observations = _read(path)

    assert_that(_at(observations, "GPS:GPSTimeStamp#0").status).is_equal_to(status)
    assert_that(
        _at(observations, "GPS:GPSDateStamp+GPSTimeStamp#0").status,
    ).is_equal_to(status)


def test_exif_reader_never_reads_outside_a_png_exif_chunk(tmp_path: Path) -> None:
    """A pointer past the EXIF chunk is damage, not a date from other data."""
    block = b"II*\0\x08\0\0\0" + _ifd((_EXIF_IFD, 4, 1, 26))
    block += _ifd((0x9003, 2, 20, 56))
    chunk = _png_chunk(b"eXIf", block)
    text = struct.pack(">I", 500) + b"tEXt" + _OTHER.encode() + b"\0"
    header = (
        struct.pack(">I", 13) + b"IHDR" + struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
    )
    path = tmp_path / "a.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + header + b"\0" * 4 + chunk + text)
    with pytest.raises(OSError):
        Image.open(path)
    start = path.read_bytes().index(b"II*\0")
    assert_that(path.read_bytes()[start + 56 :]).starts_with(_OTHER.encode())

    evidence = _collect(path)

    assert_that(_own(evidence)).is_empty()
    assert_that(_issues(evidence)).is_equal_to(["ExifIFD"])


@pytest.mark.parametrize(
    ("tag", "text", "keep"),
    [
        (0xA420, "0123456789abcdef", 5),
        (0x9291, "123456", 2),
        (0x9011, "+09:00", 6),
    ],
    ids=["unique_id", "subsec", "ending_nul"],
)
def test_exif_reader_never_publishes_a_cut_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tag: int,
    text: str,
    keep: int,
) -> None:
    """A value cut off by the end of the file is damage; the date stays."""
    whole = _write_tiff(
        tmp_path / "whole.tiff", _exif(exif_ifd={0x9003: _BASE, tag: text})
    )
    cut = tmp_path / "cut.tiff"
    cut.write_bytes(_cut_inside(whole.read_bytes(), text.encode(), keep))

    _refuse_pixels(monkeypatch, cut)
    evidence = _collect(cut)

    assert_that([(o.locator, o.raw) for o in _own(evidence)]).is_equal_to(
        [("ExifIFD:DateTimeOriginal#0", _BASE)],
    )
    assert_that(_issues(evidence)).is_equal_to(["TIFF tags"])


def _peak(path: Path) -> int:
    """Measure the memory one read of a file takes.

    Args:
        path: The file.

    Returns:
        The peak in bytes.
    """
    detection = detect(path)
    tracemalloc.start()
    try:
        ExifReader().read(path, detection=detection)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_exif_reader_bounds_repeated_references(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """160 wanted entries naming one 32 KiB value do not expand a small file.

    Without the budget on referenced bytes the same file takes more than
    the limit, so the limit is what holds it.
    """
    tags = (0x9003, 0x9004, 0x9010, 0x9011, 0x9012, 0x9290, 0x9291, 0x9292)
    wanted = [tag for tag in (*tags, 0x927C, 0xA420) for _ in range(16)]
    shared, exif_ifd = b"X" * 32767 + b"\0", 26
    first = exif_ifd + 2 + 12 * len(wanted) + 4
    path = tmp_path / "a.dng"
    path.write_bytes(
        b"II*\0\x08\0\0\0"
        + _ifd((_EXIF_IFD, 4, 1, exif_ifd))
        + _ifd(*((tag, 2, len(shared), first) for tag in wanted))
        + shared,
    )
    limit = 4 * 1024 * 1024

    bounded = _peak(path)
    monkeypatch.setattr(_segments, "SHARED_BYTES", _segments.SCAN_BUDGET)
    unbounded = _peak(path)

    assert_that(path.stat().st_size).is_less_than(50_000)
    assert_that(bounded).is_less_than(limit)
    assert_that(unbounded).is_greater_than(limit)


def test_exif_reader_bounds_references_in_a_maker_note(tmp_path: Path) -> None:
    """1,024 MakerNote entries naming one value do not expand a 45 KB file."""
    shared, entries = b"X" * 32767 + b"\0", 1024
    directory = _ifd(
        *(
            (0xC800 + index, 2, len(shared), 20 + 12 * entries)
            for index in range(entries)
        ),
    )
    note = b"Apple iOS\0\0\x01II" + directory + shared
    path = _write_jpeg(tmp_path / "a.jpg", _exif(exif_ifd={0x927C: note}))

    peak = _peak(path)

    assert_that(path.stat().st_size).is_less_than(50_000)
    assert_that(peak).is_less_than(4 * 1024 * 1024)


@pytest.mark.parametrize(
    ("offset", "minutes"),
    [("-00:00", None), ("+00:00", 0)],
    ids=["unknown", "utc"],
)
def test_exif_reader_unknown_local_offset_is_not_utc(
    tmp_path: Path,
    offset: str,
    minutes: int | None,
) -> None:
    """``-00:00`` leaves EXIF and IPTC times without an offset; ``+00:00`` is UTC."""
    path = _write_jpeg(
        tmp_path / "a.jpg",
        _exif(exif_ifd={0x9003: _BASE, 0x9011: offset}),
        iptc=[(55, b"20190704"), (60, b"101010" + offset.replace(":", "").encode())],
    )

    observations = _read(path)

    for locator in ("ExifIFD:DateTimeOriginal#0", "IPTC:DateCreated#0"):
        value = _time(_at(observations, locator))
        assert_that(value.wall).is_equal_to(datetime(2019, 7, 4, 10, 10, 10))
        assert_that(value.offset_minutes).is_equal_to(minutes)
        origin = None if minutes is None else "source"
        assert_that(value.offset_origin).is_equal_to(origin)
    assert_that(_at(observations, "ExifIFD:OffsetTimeOriginal#0").raw).is_equal_to(
        offset,
    )


@pytest.mark.parametrize("big", [False, True], ids=["pointer", "bigtiff_value"])
def test_exif_reader_bad_offset_keeps_the_dates_already_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    big: bool,
) -> None:
    """A two-value ExifIFD pointer or an all-ones offset costs nothing else.

    The first eight bytes of the ExifIFD, read as the pointer's two values,
    make an offset past what a file can seek to.
    """
    path = _write_tiff(
        tmp_path / "a.tiff",
        _exif(ifd0={0x0132: _BASE}, exif_ifd={0x927C: b"n" * 0x8000}),
        iptc=_iim(55, b"20180704"),
        big=big,
    )
    data = path.read_bytes()
    if big:
        at = data.index(struct.pack("<H", 0x927C)) + 12
        assert_that(data[at - 8 : at]).is_equal_to(struct.pack("<Q", 0x8000))
        path.write_bytes(data[:at] + b"\xff" * 8 + data[at + 8 :])
    else:
        one = struct.pack("<HHI", _EXIF_IFD, 4, 1)
        path.write_bytes(_patched(data, one, struct.pack("<HHI", _EXIF_IFD, 4, 2)))
    _refuse_pixels(monkeypatch, path)

    evidence = _collect(path)

    assert_that([o.locator for o in _own(evidence)]).is_equal_to(
        ["IFD0:DateTime#0", "IPTC:DateCreated#0"],
    )
    assert_that(_issues(evidence)).is_equal_to(["TIFF tags"])


def test_exif_reader_reports_an_empty_exif_block(tmp_path: Path) -> None:
    """An EXIF segment that is only its header is damage, not absence."""
    path = _write_jpeg(tmp_path / "a.jpg", b"Exif\0\0", iptc=[(55, b"20180704")])

    evidence = _collect(path)

    assert_that([o.locator for o in _own(evidence)]).is_equal_to(["IPTC:DateCreated#0"])
    assert_that(_issues(evidence)).is_equal_to(["EXIF"])


def test_exif_reader_leaks_no_pillow_warning(tmp_path: Path) -> None:
    """A tag Pillow warns about becomes evidence, never a Python warning."""
    data = _exif(ifd0={0x0131: "ab", 0x0132: _BASE}).tobytes()
    at = data.index(struct.pack(">HHI", 0x0131, 2, 3))
    entry = struct.pack(">HHIHH", 0x0131, 3, 2, 1, 2)
    path = _write_jpeg(tmp_path / "a.jpg", data[:at] + entry + data[at + 12 :])
    detection = detect(path)

    with warnings.catch_warnings(record=True) as leaked:
        warnings.simplefilter("always")
        observations, _ = ExifReader().read(path, detection=detection)

    assert_that([str(w.message) for w in leaked]).is_empty()
    assert_that([(o.locator, o.status) for o in observations]).is_equal_to(
        [
            ("IFD0:DateTime#0", ParseStatus.OK),
            ("IFD0:Software#0", ParseStatus.MALFORMED),
        ],
    )


@pytest.mark.parametrize(
    ("stored", "raw"),
    [
        (b"2019:07:04 10:10:10\0junk\0", "2019:07:04 10:10:10\0junk"),
        (b"2019:07:04 10:10:1\xb2\0", "2019:07:04 10:10:1\xb2"),
    ],
    ids=["text_after_nul", "not_ascii"],
)
def test_exif_reader_reads_odd_text_the_same_on_both_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: bytes,
    raw: str,
) -> None:
    """Text the two backends would decode differently is malformed on both."""
    filler = "f" * (len(stored) - 1)
    path = _write_tiff(tmp_path / "a.tiff", _exif(exif_ifd={0x9003: filler}))
    path.write_bytes(_patched(path.read_bytes(), filler.encode() + b"\0", stored))

    for evidence in _both_paths(path, monkeypatch):
        original = _at(_own(evidence), "ExifIFD:DateTimeOriginal#0")
        assert_that((original.raw, original.status)).is_equal_to(
            (raw, ParseStatus.MALFORMED),
        )


def test_exif_reader_keeps_gps_rationals_as_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPS seconds of 1234/100 are recorded unreduced on both paths."""
    path = _write_tiff(tmp_path / "a.tiff", _rich_exif())
    stored, reduced = struct.pack("<2I", 1234, 100), struct.pack("<2I", 617, 50)
    path.write_bytes(_patched(path.read_bytes(), reduced, stored))

    for evidence in _both_paths(path, monkeypatch):
        moment = _at(_own(evidence), "GPS:GPSDateStamp+GPSTimeStamp#0")
        assert_that(moment.raw).is_equal_to("2019:07:04 | 1/1 10/1 1234/100")
        assert_that(_time(moment).render()).is_equal_to("2019-07-04T01:10:12.34+00:00")
