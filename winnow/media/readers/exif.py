"""Date and identity evidence from a still image's EXIF and IPTC (#395 PR A1).

:class:`ExifReader` records every date-bearing EXIF, GPS and IPTC field of
an image, and the software, device and content-identifier fields the
resolver (#396) uses with them. It decides nothing.

How a file is read:

- Structure. winnow's own bounded walk
  (:func:`~winnow.media.readers._segments.read_tiff_block`) finds every copy
  of each field in the first image's IFD0, ExifIFD and GPS directories, on
  every path the same way. Each value must lie inside its own block: the
  EXIF block of a JPEG, PNG, WebP, HEIC or AVIF, or the whole of a TIFF file
  (DNG and other TIFF-based RAW included). Later pages of a TIFF describe
  other images and are not read.
- Blocks. A PNG or WebP is never opened as an image: winnow walks its
  chunks (:func:`~winnow.media.readers._segments.scan_chunks`), so damaged
  pixels cost nothing. A PNG chunk whose checksum is wrong is damage and
  gives no value. A file with several EXIF blocks (PNG chunks, WebP chunks
  or JPEG segments) is read as one with several copies of each field, up to
  a reported limit.
- Values. A backend decodes the values found: exifread for a TIFF Pillow
  cannot open (a truncated stream, an image above its pixel limit), Pillow
  for everything else. What the two would decode differently is taken from
  the stored bytes instead, so the path never changes the evidence:
  rationals, text that is not plain ASCII ending in at most one NUL, and a
  field of the wrong type. ``GPSTimeStamp`` must be RATIONAL, as EXIF says;
  any other type is malformed.
- IPTC comes from the buffer Pillow holds for a JPEG (its ``0x0404``
  Photoshop resource), from the ``APP13`` segments of a JPEG it cannot open,
  or from a TIFF's tag 33723, split by winnow's IIM parser.
- A container none of these covers (HEIC, AVIF or a RAW that is not
  TIFF-based, when Pillow cannot open it) is read by exifread alone. Nothing
  checks that structure, so an issue always says the result is unverified.

Damage is reported and never published as a value: each damaged block (JPEG
segments, image chunks, TIFF tags, EXIF, ExifIFD, GPS, MakerNote, IPTC,
exifread) gives a ``failed`` issue and every other value is kept. A value
cut off by the end of its block is damaged.

Repeated tags: every copy is kept, numbered ``#0``, ``#1`` and so on in file
order, up to a reported limit. Copies that differ are conflicting: an issue
names them, and none of them is combined with another field, because the
pairing would be a guess. Fields are combined only within one directory
(IFD0 ``DateTime`` takes its companions from the ExifIFD of the same block,
where EXIF puts them).

Observations, in this order, each only when its field is present:

1. For ``DateTimeOriginal`` (``capture_time``), ``DateTimeDigitized``
   (``digitized_time``) and IFD0 ``DateTime`` (``modified_time``): one
   observation of the date with its ``SubSecTime*`` and ``OffsetTime*``
   companions applied when they are valid, at the date's own locator; its
   ``raw`` is the date's text followed by `` | `` and each companion's text
   that was applied. Then each companion present, as its own ``unknown``
   observation with its own status, so a lone offset or sub-second value can
   never date a file.
2. GPS: one ``capture_time`` observation at
   ``GPS:GPSDateStamp+GPSTimeStamp#n`` per GPS directory, in UTC by
   specification (``empty`` when either part is absent, ``malformed`` when
   its copies conflict), then each part present as its own ``unknown``
   observation.
3. IFD0 ``Software`` (``software``), ``Make`` and ``Model`` (``device``),
   ExifIFD ``ImageUniqueID`` (``content_id``).
4. The Apple MakerNote content identifier (``content_id``) at
   ``MakerNotes:Apple:Tag 0x0011#n``, decoded by winnow's Apple parser
   (:func:`~winnow.media.image.decode_apple_maker_note`) from the note's
   complete original bytes; a damaged Apple note gives an issue and no
   identifier.
5. IPTC: each 2:55 ``DateCreated`` (``capture_time``), with the 2:60
   ``TimeCreated`` applied when the file holds exactly one complete copy of
   each, in the same IPTC block, and it parses; then each ``TimeCreated``
   as its own ``unknown`` observation. Datasets before a damaged one are
   kept.

Raw values are stored as the backend gives them: text as it decoded it,
bytes as ``hex:``, rationals as ``n/d`` separated by spaces. The NUL that
ends an ASCII tag is dropped.
"""

from __future__ import annotations

import io
import numbers
import re
import struct
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import BinaryIO, Final, NamedTuple, TypeVar

import exifread
import PIL
from loguru import logger
from PIL import Image, ImageFile, JpegImagePlugin, TiffImagePlugin

from winnow import __version__
from winnow.media._dates import (
    parse_exif_date_value,
    parse_exif_datetime_value,
    parse_exif_offset,
    parse_exif_subsec,
    parse_gps_datetime_value,
    parse_gps_time,
    parse_iptc_time,
    parse_iptc_value,
)
from winnow.media._detect_base import DetectionResult
from winnow.media.image import decode_apple_maker_note
from winnow.media.readers._segments import (
    IPTC_NAA,
    MAKER_NOTE,
    MAX_COPIES,
    JpegMetadata,
    TiffBlock,
    TiffValue,
    iim_datasets,
    join_exif,
    read_tiff_block,
    scan_chunks,
    scan_jpeg,
    tiff_block_bytes,
)
from winnow.models.evidence import (
    HEX_PREFIX,
    Claim,
    Observation,
    ParseStatus,
    Precision,
    ReadIssue,
    SourceKind,
    TimeValue,
)
from winnow.models.media import MediaType

READER_NAME: Final[str] = "exif"
"""Name of :class:`ExifReader`, used on its issues."""

_JOIN: Final[str] = " | "
_PADDING: Final[str] = " \x00"
_JPEG: Final[str] = "jpeg"
_EXIF_IFD: Final[int] = 0x8769
_GPS_IFD: Final[int] = 0x8825
_ASCII_TYPE: Final[int] = 2
_RATIONAL_TYPE: Final[int] = 5
_MAX_NUMBERS: Final[int] = 16
_IPTC_RESOURCE: Final[int] = 0x0404
_TIFF_HEADS: Final[frozenset[bytes]] = frozenset(
    {
        *(b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
        *(b"II\x00*", b"MM*\x00", b"IIRO", b"IIRS", b"MMOR", b"IIU\x00"),
    },
)
"""Starts of a TIFF, BigTIFF, byte-swapped TIFF, ORF and RW2 file."""

_PNG_HEAD: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_EXIF_PREFIX: Final[re.Pattern[bytes]] = re.compile(rb"(?:Exif\x00\x00){1,2}")
_IPTC_DATE_CREATED: Final[tuple[int, int]] = (2, 55)
_IPTC_TIME_CREATED: Final[tuple[int, int]] = (2, 60)
_APPLE_CONTENT_ID: Final[str] = "Tag 0x0011"
_APPLE_LOCATOR: Final[str] = f"MakerNotes:Apple:{_APPLE_CONTENT_ID}"

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _Tag:
    """One EXIF tag.

    Args:
        ifd: The directory it lives in: ``IFD0``, ``ExifIFD`` or ``GPS``.
        tag: Its numeric id.
        name: Its EXIF name.
        exifread: exifread's key for it.
    """

    ifd: str
    tag: int
    name: str
    exifread: str

    def locator(self, index: int) -> str:
        """Return the locator of one copy of the tag.

        Args:
            index: The copy's position among all copies, in file order.

        Returns:
            ``<ifd>:<name>#<index>``.
        """
        return f"{self.ifd}:{self.name}#{index}"


@dataclass(frozen=True, slots=True)
class _DateField:
    """An EXIF date with its sub-second and offset companions.

    Args:
        claim: What the date is evidence of.
        base: The date tag.
        subsec: Its ``SubSecTime*`` tag.
        offset: Its ``OffsetTime*`` tag.
    """

    claim: Claim
    base: _Tag
    subsec: _Tag
    offset: _Tag


def _exif_tag(tag: int, name: str) -> _Tag:
    """Describe an ExifIFD tag.

    Args:
        tag: Its numeric id.
        name: Its EXIF name.

    Returns:
        The tag.
    """
    return _Tag("ExifIFD", tag, name, f"EXIF {name}")


_DATE_FIELDS: Final[tuple[_DateField, ...]] = (
    _DateField(
        Claim.CAPTURE_TIME,
        _exif_tag(0x9003, "DateTimeOriginal"),
        _exif_tag(0x9291, "SubSecTimeOriginal"),
        _exif_tag(0x9011, "OffsetTimeOriginal"),
    ),
    _DateField(
        Claim.DIGITIZED_TIME,
        _exif_tag(0x9004, "DateTimeDigitized"),
        _exif_tag(0x9292, "SubSecTimeDigitized"),
        _exif_tag(0x9012, "OffsetTimeDigitized"),
    ),
    _DateField(
        Claim.MODIFIED_TIME,
        _Tag("IFD0", 0x0132, "DateTime", "Image DateTime"),
        _exif_tag(0x9290, "SubSecTime"),
        _exif_tag(0x9010, "OffsetTime"),
    ),
)
"""EXIF dates; the offset and sub-second tags live in ExifIFD even for the
IFD0 ``DateTime`` they qualify."""

_GPS_DATE: Final[_Tag] = _Tag("GPS", 0x001D, "GPSDateStamp", "GPS GPSDate")
_GPS_TIME: Final[_Tag] = _Tag("GPS", 0x0007, "GPSTimeStamp", "GPS GPSTimeStamp")
_GPS_LOCATOR: Final[str] = "GPS:GPSDateStamp+GPSTimeStamp"

_TEXT_FIELDS: Final[tuple[tuple[Claim, _Tag], ...]] = (
    (Claim.SOFTWARE, _Tag("IFD0", 0x0131, "Software", "Image Software")),
    (Claim.DEVICE, _Tag("IFD0", 0x010F, "Make", "Image Make")),
    (Claim.DEVICE, _Tag("IFD0", 0x0110, "Model", "Image Model")),
    (Claim.CONTENT_ID, _exif_tag(0xA420, "ImageUniqueID")),
)

_ALL_TAGS: Final[tuple[_Tag, ...]] = (
    *(tag for date in _DATE_FIELDS for tag in (date.base, date.subsec, date.offset)),
    _GPS_DATE,
    _GPS_TIME,
    *(tag for _, tag in _TEXT_FIELDS),
)

_WANTED: Final[tuple[tuple[str, int], ...]] = (
    *((tag.ifd, tag.tag) for tag in _ALL_TAGS),
    ("ExifIFD", MAKER_NOTE),
    ("IFD0", IPTC_NAA),
)
"""Everything read from a TIFF structure; dates first, large values last."""


@dataclass(frozen=True, slots=True)
class _Writer:
    """Builds observations from one backend about one file.

    Args:
        path: The file.
        source: Where the values were read.
        family: Their provenance family.
        reader: The backend that read them.
        version: That backend's version.
    """

    path: Path
    source: SourceKind
    family: str
    reader: str
    version: str

    def observe(
        self,
        claim: Claim,
        locator: str,
        *,
        raw: str | None,
        parsed: TimeValue | str | ParseStatus,
    ) -> Observation:
        """Build one observation.

        Args:
            claim: What it is evidence of.
            locator: The exact field.
            raw: The value as read.
            parsed: The parsed value, or why there is none.

        Returns:
            The observation; its ``id`` is assigned by the collector.
        """
        status = parsed if isinstance(parsed, ParseStatus) else ParseStatus.OK
        return Observation(
            id="",
            claim=claim,
            source=self.source,
            locator=locator,
            origin=self.path,
            raw=raw,
            value=None if isinstance(parsed, ParseStatus) else parsed,
            status=status,
            family=self.family,
            reader=self.reader,
            reader_version=self.version,
        )

    def with_family(self, family: str) -> _Writer:
        """Return this writer for another provenance family.

        Args:
            family: The family.

        Returns:
            The writer.
        """
        return _Writer(self.path, self.source, family, self.reader, self.version)


class _Copy(NamedTuple):
    """One copy of a tag as a backend decoded it.

    Args:
        block: Position of the EXIF block that holds it.
        directory: Position of its directory in that block.
        value: Its value.
    """

    block: int
    directory: int
    value: object


@dataclass(frozen=True, slots=True)
class _Tags:
    """EXIF values one backend read, keyed by directory name and tag id.

    Args:
        values: ``(ifd, tag) -> copies``, in file order.
        writer: Builds observations attributed to that backend.
    """

    values: Mapping[tuple[str, int], Sequence[_Copy]]
    writer: _Writer

    def copies(self, tag: _Tag) -> Sequence[_Copy]:
        """Return every copy of a tag.

        Args:
            tag: The tag.

        Returns:
            Its copies, in file order; empty when absent.
        """
        return self.values.get((tag.ifd, tag.tag), ())

    def different(
        self,
        tag: _Tag,
        block: int | None = None,
        directory: int | None = None,
    ) -> list[object]:
        """Return a tag's values, equal copies once.

        Text that only looks like a stored number is a different value.

        Args:
            tag: The tag.
            block: Only the copies in this block; all when ``None``.
            directory: Only the copies in this directory; all when ``None``.

        Returns:
            The different values, in file order; more than one conflict.
        """
        found: dict[tuple[bool, str], object] = {}
        for copy in self.copies(tag):
            if block in (None, copy.block) and directory in (None, copy.directory):
                key = isinstance(copy.value, str), _raw(copy.value)
                found.setdefault(key, copy.value)
        return list(found.values())

    def companion(self, date: _Tag, copy: _Copy, tag: _Tag) -> object | None:
        """Return the companion value that belongs to one copy of a date.

        Args:
            date: The date tag.
            copy: The copy.
            tag: The companion tag.

        Returns:
            Its value; ``None`` when absent from the block, or when copies of
            either field conflict there, so which belongs to which is
            unknown.
        """
        same = copy.directory if tag.ifd == date.ifd else None
        values = self.different(tag, copy.block, same)
        dates = self.different(date, copy.block, copy.directory)
        if len(values) != 1 or len(dates) != 1:
            return None
        return values[0]


@dataclass
class ExifReader:
    """Read EXIF, GPS, IPTC and Apple MakerNote evidence from images.

    Only files detected as images are read; any other file gives nothing.
    See the module docstring for the backends, the observations and their
    order.

    Args:
        name: The reader's name, recorded on its issues.
    """

    name: str = READER_NAME

    def version(self) -> str:
        """Return the versions of winnow and both backends.

        Returns:
            ``winnow <v>; pillow <v>; exifread <v>``.
        """
        return (
            f"winnow {__version__}; pillow {PIL.__version__};"
            f" exifread {exifread.__version__}"
        )

    def read(
        self,
        path: Path,
        *,
        detection: DetectionResult,
    ) -> tuple[list[Observation], list[ReadIssue]]:
        """Read one image.

        Args:
            path: The file.
            detection: Its content-detection result.

        Returns:
            The observations in documented order and the blocks that are
            damaged or could not be read.
        """
        if detection.media_type is not MediaType.IMAGE:
            return [], []
        issues: list[ReadIssue] = []
        head = _head(path)
        if head[:8] == _PNG_HEAD or (head[:4], head[8:]) == (b"RIFF", b"WEBP"):
            return _read_chunks(path, issues), issues
        try:
            with warnings.catch_warnings():
                # The metadata damage Pillow warns about here is found, and
                # reported, by winnow's own walk; no pixels are decoded.
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                image = Image.open(path)
        except Exception as exc:
            logger.debug("Pillow cannot open {} ({}); using the fallback", path, exc)
            return _read_fallback(path, detection, issues), issues
        with image:
            return _read_with_pillow(path, image, issues), issues


def _read_with_pillow(
    path: Path,
    image: ImageFile.ImageFile,
    issues: list[ReadIssue],
) -> list[Observation]:
    """Read an image Pillow opened: its EXIF, MakerNote and raw IPTC.

    Args:
        path: The file.
        image: The opened image.
        issues: Receives a ``failed`` issue per damaged block.

    Returns:
        The observations.
    """
    if _head(path)[:4] in _TIFF_HEADS:
        return _read_tiff(path, _PILLOW, issues)
    observations = _exif_blocks(path, _pillow_exif(image), issues)
    observations.extend(_iptc_observations(path, _pillow_iptc(image), issues))
    return observations


def _pillow_iptc(image: ImageFile.ImageFile) -> tuple[bytes, ...]:
    """Take the raw IPTC-NAA buffer Pillow holds for a JPEG.

    These are the bytes ``PIL.IptcImagePlugin.getiptcinfo`` parses: the
    ``0x0404`` Photoshop resource.

    Args:
        image: The opened image.

    Returns:
        The buffer, or nothing.
    """
    photoshop = image.info.get("photoshop")
    data = photoshop.get(_IPTC_RESOURCE) if isinstance(photoshop, dict) else None
    return (data,) if isinstance(data, bytes) else ()


def _pillow_exif(image: ImageFile.ImageFile) -> tuple[bytes, ...]:
    """Take an opened image's raw EXIF blocks.

    Args:
        image: The opened image.

    Returns:
        The blocks. Pillow joins all of a JPEG's EXIF segments into one, so
        those are taken from its list of segments instead.
    """
    if isinstance(image, JpegImagePlugin.JpegImageFile):
        return join_exif(
            [
                data
                for name, data in image.applist
                if name == "APP1" and data.startswith(b"Exif\0\0")
            ],
        )
    data = image.info.get("exif")
    return (data,) if isinstance(data, bytes) and data else ()


def _read_fallback(
    path: Path,
    detection: DetectionResult,
    issues: list[ReadIssue],
) -> list[Observation]:
    """Read an image Pillow cannot open.

    Args:
        path: The file.
        detection: Its content-detection result.
        issues: Receives a ``failed`` issue per damaged block.

    Returns:
        The observations, from the reader for the file's container.
    """
    if detection.container == _JPEG:
        return _read_jpeg(path, issues)
    if _head(path)[:4] in _TIFF_HEADS:
        return _read_tiff(path, _EXIFREAD, issues)
    return _read_unchecked(path, issues)


def _read_jpeg(path: Path, issues: list[ReadIssue]) -> list[Observation]:
    """Read a JPEG Pillow cannot open from its metadata segments.

    Args:
        path: The file.
        issues: Receives a ``failed`` issue per damaged block.

    Returns:
        The observations.
    """
    metadata = _guarded("JPEG segments", issues, partial(_scan, path))
    if metadata is None:
        return []
    if metadata.problems:
        issues.append(_failed("JPEG segments", "; ".join(metadata.problems)))
    observations = _exif_blocks(path, metadata.exif, issues)
    observations.extend(_iptc_observations(path, metadata.iptc, issues))
    return observations


def _scan(path: Path) -> JpegMetadata:
    """Walk a JPEG's marker segments.

    Args:
        path: The file.

    Returns:
        What the segments hold.
    """
    with path.open("rb") as handle:
        return scan_jpeg(handle)


def _read_chunks(path: Path, issues: list[ReadIssue]) -> list[Observation]:
    """Read the EXIF chunks of a PNG or WebP.

    Args:
        path: The file.
        issues: Receives a ``failed`` issue per damaged block.

    Returns:
        The observations.
    """
    with path.open("rb") as handle:
        exif, problems = scan_chunks(handle)
    if problems:
        issues.append(_failed("Image chunks", "; ".join(problems)))
    return _exif_blocks(path, exif, issues)


def _read_tiff(
    path: Path,
    backend: _Backend,
    issues: list[ReadIssue],
) -> list[Observation]:
    """Read a TIFF file's EXIF, MakerNote and IPTC.

    Args:
        path: The file.
        backend: Decodes the values.
        issues: Receives a ``failed`` issue per damaged block.

    Returns:
        The observations.
    """
    with path.open("rb") as handle:
        block = read_tiff_block(handle, _WANTED)
    observations, conflicts = _block_observations(path, [block], backend, issues)
    problems = [detail for _, detail in (*block.problems, *conflicts)]
    if problems:
        issues.append(_failed("TIFF tags", "; ".join(problems)))
    iptc = [value.data for _, value in block.copies("IFD0", IPTC_NAA)]
    observations.extend(_iptc_observations(path, iptc, issues))
    return observations


def _exif_blocks(
    path: Path,
    blocks: Sequence[bytes],
    issues: list[ReadIssue],
) -> list[Observation]:
    """Read the EXIF blocks of an image that is not itself a TIFF.

    Args:
        path: The file they came from.
        blocks: The blocks, with or without their ``Exif\\0\\0`` header.
        issues: Receives a ``failed`` issue per damaged directory.

    Returns:
        The EXIF observations, then the Apple content identifiers.
    """
    damage: dict[str, list[str]] = {}
    if len(blocks) > MAX_COPIES:
        damage["EXIF"] = [f"{len(blocks)} EXIF blocks, {MAX_COPIES} read"]
    read: list[TiffBlock] = []
    for data in blocks[:MAX_COPIES]:
        prefix = _EXIF_PREFIX.match(data)
        body = data[prefix.end() :] if prefix else data
        read.append(read_tiff_block(io.BytesIO(body), _WANTED))
    observations, conflicts = _block_observations(path, read, _PILLOW, issues)
    for name, detail in (*(p for block in read for p in block.problems), *conflicts):
        damage.setdefault("EXIF" if name == "IFD0" else name, []).append(detail)
    issues.extend(_failed(name, "; ".join(found)) for name, found in damage.items())
    return observations


def _block_observations(
    path: Path,
    blocks: Sequence[TiffBlock],
    backend: _Backend,
    issues: list[ReadIssue],
) -> tuple[list[Observation], list[tuple[str, str]]]:
    """Turn the values of a file's TIFF structures into observations.

    Args:
        path: The file.
        blocks: The values each structure's directories hold.
        backend: Decodes them.
        issues: Receives a ``failed`` issue when the backend fails and per
            damaged MakerNote.

    Returns:
        The EXIF observations, then the Apple content identifiers; and
        ``(directory, conflict)`` for each tag whose copies differ.
    """
    writer = _Writer(path, SourceKind.EXIF, "exif", backend.name, backend.version)
    values: dict[tuple[str, int], list[_Copy]] = {}
    for number, block in enumerate(blocks):
        for key, copies in _decoded(block, number, backend, issues).items():
            values.setdefault(key, []).extend(copies)
    tags = _Tags(values, writer)
    conflicts = [
        (tag.ifd, f"{tag.name} has {len(different)} different values")
        for tag in _ALL_TAGS
        if len(different := tags.different(tag)) > 1
    ]
    notes = [
        value.data
        for block in blocks
        for _, value in block.copies("ExifIFD", MAKER_NOTE)
    ]
    observations = _exif_observations(tags)
    observations.extend(_maker_note_observations(path, notes, issues))
    return observations, conflicts


def _decoded(
    block: TiffBlock,
    number: int,
    backend: _Backend,
    issues: list[ReadIssue],
) -> dict[tuple[str, int], list[_Copy]]:
    """Decode every value of a TIFF structure with a backend.

    The backend sees small clean structures holding only these values: one
    with the first copy of each tag, one with each second copy, and so on.

    Args:
        block: The values.
        number: The block's position in the file.
        backend: Decodes them.
        issues: Receives a ``failed`` issue when the backend fails.

    Returns:
        ``(ifd, tag) -> copies``, in file order.
    """
    copies = {(tag.ifd, tag.tag): block.copies(tag.ifd, tag.tag) for tag in _ALL_TAGS}
    decoded: dict[tuple[str, int], list[_Copy]] = {key: [] for key in copies}
    for index in range(max(1, *map(len, copies.values()))):
        current = {
            key: found[index] for key, found in copies.items() if index < len(found)
        }
        values: dict[tuple[str, int], object] = {}
        clean: dict[str, dict[int, TiffValue]] = {}
        for (ifd, tag), (_, value) in current.items():
            if _is_plain(value):
                clean.setdefault(ifd, {})[tag] = value
            else:
                values[ifd, tag] = _as_stored(value, block.endian)
        data = tiff_block_bytes(block.endian, clean)
        values |= _guarded(backend.name, issues, partial(backend.decode, data)) or {}
        for key, (directory, _) in current.items():
            if key in values:
                decoded[key].append(_Copy(number, directory, values[key]))
    return decoded


def _is_plain(value: TiffValue) -> bool:
    """Tell whether both backends decode a value, and the same way.

    Args:
        value: The value.

    Returns:
        ``True`` for ASCII text whose only NUL, if any, ends it. Rationals
        are not: exifread reduces them, so ``1234/100`` would not be kept as
        stored.
    """
    text = value.data.removesuffix(b"\0")
    return (
        value.kind == _ASCII_TYPE
        and bool(value.data)
        and text.isascii()
        and b"\0" not in text
    )


def _as_stored(value: TiffValue, endian: str) -> object:
    """Return a value no backend is asked to decode.

    Args:
        value: The value.
        endian: Its byte order.

    Returns:
        ASCII-typed text without its ending NUL, a few rationals with their
        stored numerators and denominators, or any other value's bytes.
    """
    if value.kind == _ASCII_TYPE:
        return value.data.removesuffix(b"\0").decode("latin-1")
    if value.kind == _RATIONAL_TYPE and 0 < value.number <= _MAX_NUMBERS:
        return [
            TiffImagePlugin.IFDRational(numerator, denominator)
            for numerator, denominator in struct.iter_unpack(f"{endian}II", value.data)
        ]
    return value.data


def _decode_with_pillow(data: bytes) -> dict[tuple[str, int], object]:
    """Decode a clean TIFF structure with Pillow.

    Args:
        data: The structure.

    Returns:
        ``(ifd, tag) -> value``.
    """
    exif = Image.Exif()
    exif.load(data)
    directories: dict[str, Mapping[int, object]] = {
        "ExifIFD": exif.get_ifd(_EXIF_IFD),
        "GPS": exif.get_ifd(_GPS_IFD),
        "IFD0": exif,
    }
    return {
        (ifd, tag): value
        for ifd, directory in directories.items()
        for tag, value in directory.items()
    }


def _decode_with_exifread(data: bytes) -> dict[tuple[str, int], object]:
    """Decode a clean TIFF structure with exifread.

    Args:
        data: The structure.

    Returns:
        ``(ifd, tag) -> value``.
    """
    return _exifread_values(io.BytesIO(data))


def _exifread_values(handle: BinaryIO) -> dict[tuple[str, int], object]:
    """Run exifread without MakerNote details or thumbnails.

    Args:
        handle: The file or structure.

    Returns:
        ``(ifd, tag) -> value`` of every tag this reader uses. A
        ``GPSTimeStamp`` that is not RATIONAL is given as text, which is no
        time.
    """
    found = exifread.process_file(handle, details=False, extract_thumbnail=False)
    values = {
        (tag.ifd, tag.tag): getattr(found[tag.exifread], "values", None)
        for tag in _ALL_TAGS
        if tag.exifread in found
    }
    stamp = found.get(_GPS_TIME.exifread)
    if stamp is not None and getattr(stamp, "field_type", None) != _RATIONAL_TYPE:
        key = (_GPS_TIME.ifd, _GPS_TIME.tag)
        values[key] = _raw(values[key])
    return values


@dataclass(frozen=True, slots=True)
class _Backend:
    """A library that decodes EXIF values.

    Args:
        name: Its name.
        version: Its version.
        decode: Decodes a clean TIFF structure into ``(ifd, tag) -> value``.
    """

    name: str
    version: str
    decode: Callable[[bytes], dict[tuple[str, int], object]]


_PILLOW: Final[_Backend] = _Backend("pillow", PIL.__version__, _decode_with_pillow)
_EXIFREAD: Final[_Backend] = _Backend(
    "exifread",
    exifread.__version__,
    _decode_with_exifread,
)


def _head(path: Path) -> bytes:
    """Read a file's first twelve bytes.

    Args:
        path: The file.

    Returns:
        The bytes.
    """
    with path.open("rb") as handle:
        return handle.read(12)


def _read_unchecked(path: Path, issues: list[ReadIssue]) -> list[Observation]:
    """Read a container only exifread knows how to search.

    exifread keeps one value per tag, reads past the end of the EXIF block
    and does not say when it found nothing it could read, so an issue is
    always added.

    Args:
        path: The file, which Pillow cannot open.
        issues: Receives that issue, or one for exifread's failure.

    Returns:
        The EXIF observations.
    """
    with path.open("rb") as handle:
        values = _guarded("exifread", issues, partial(_exifread_values, handle))
    if values is None:
        return []
    found = "its values are not checked" if values else "no EXIF was read"
    issues.append(
        ReadIssue(
            reader=READER_NAME,
            status="failed",
            message=f"EXIF unverified: only exifread reads this container; {found}",
        ),
    )
    writer = _Writer(path, SourceKind.EXIF, "exif", _EXIFREAD.name, _EXIFREAD.version)
    copies = {key: [_Copy(0, 0, value)] for key, value in values.items()}
    return _exif_observations(_Tags(copies, writer))


def _failed(block: str, detail: str) -> ReadIssue:
    """Describe a damaged or unreadable block.

    Args:
        block: The block's name.
        detail: What went wrong.

    Returns:
        A ``failed`` issue for this reader.
    """
    return ReadIssue(
        reader=READER_NAME,
        status="failed",
        message=f"{block} damaged: {detail}",
    )


@contextmanager
def _block(name: str, issues: list[ReadIssue]) -> Iterator[None]:
    """Read one block, reporting an exception or a corruption warning.

    Pillow reports damage it reads past (``Corrupt EXIF data``, ``Truncated
    File Read``) as a warning and keeps the rest; those warnings, and any
    exception, become one ``failed`` issue for the block. Values the caller
    stored before the problem are kept.

    Args:
        name: The block's name.
        issues: Receives the issue.

    Yields:
        Nothing; the block runs inside.
    """
    problems: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        except Exception as exc:
            problems.append(f"{type(exc).__name__}: {exc}")
    damage = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    if damage or problems:
        issues.append(_failed(name, "; ".join([*damage, *problems])))


def _guarded(
    block: str,
    issues: list[ReadIssue],
    read: Callable[[], _T],
) -> _T | None:
    """Read one block inside :func:`_block`.

    Args:
        block: The block's name, for the issue.
        issues: Receives the issue.
        read: Reads the block.

    Returns:
        What ``read`` returned, or ``None`` when it raised.
    """
    with _block(block, issues):
        return read()
    return None


def _exif_observations(tags: _Tags) -> list[Observation]:
    """Turn EXIF values into observations, in documented order.

    Args:
        tags: The values one backend read.

    Returns:
        The date, GPS and text observations.
    """
    observations: list[Observation] = []
    for date in _DATE_FIELDS:
        observations.extend(_date_observations(tags, date))
    observations.extend(_gps_observations(tags))
    for claim, tag in _TEXT_FIELDS:
        observations.extend(
            tags.writer.observe(
                claim,
                tag.locator(index),
                raw=_raw(copy.value),
                parsed=_text(copy.value),
            )
            for index, copy in enumerate(tags.copies(tag))
        )
    return observations


def _date_observations(tags: _Tags, date: _DateField) -> Iterator[Observation]:
    """Yield an EXIF date's combined observation and its companions.

    Args:
        tags: The values one backend read.
        date: The date field.

    Yields:
        One combined observation per copy of the date, then each copy of
        each companion.
    """
    for index, copy in enumerate(tags.copies(date.base)):
        base = copy.value
        subsec = tags.companion(date.base, copy, date.subsec)
        offset = tags.companion(date.base, copy, date.offset)
        parsed: TimeValue | ParseStatus = ParseStatus.MALFORMED
        if isinstance(base, str):
            parsed = parse_exif_datetime_value(
                base,
                subsec=subsec if isinstance(subsec, str) else None,
                offset=offset if isinstance(offset, str) else None,
            )
        applied = _applied(parsed, subsec=subsec, offset=offset)
        yield tags.writer.observe(
            date.claim,
            date.base.locator(index),
            raw=_JOIN.join(_raw(part) for part in (base, *applied)),
            parsed=parsed,
        )
    checks: tuple[tuple[_Tag, Callable[[str], object]], ...] = (
        (date.subsec, parse_exif_subsec),
        (date.offset, parse_exif_offset),
    )
    for tag, check in checks:
        for index, copy in enumerate(tags.copies(tag)):
            yield _companion(tags.writer, tag.locator(index), copy.value, check)


def _applied(
    parsed: TimeValue | ParseStatus,
    *,
    subsec: object | None,
    offset: object | None,
) -> list[object]:
    """Name the companions a parsed date used.

    Args:
        parsed: The parsed date.
        subsec: The sub-second value read.
        offset: The offset value read.

    Returns:
        The companion values the date includes, sub-seconds first.
    """
    if not isinstance(parsed, TimeValue):
        return []
    applied: list[object] = []
    if parsed.precision is Precision.SUBSECOND:
        applied.append(subsec)
    if parsed.offset_minutes is not None:
        applied.append(offset)
    return applied


def _companion(
    writer: _Writer,
    locator: str,
    value: object,
    check: Callable[[str], object],
) -> Observation:
    """Record a companion field on its own, as ``unknown``.

    Args:
        writer: Builds the observation.
        locator: The companion's locator.
        value: Its value as read.
        check: Its parser, returning a :class:`ParseStatus` when it fails.

    Returns:
        The observation: the padded text as value when it parses.
    """
    parsed: str | ParseStatus = ParseStatus.MALFORMED
    if isinstance(value, str):
        status = check(value)
        parsed = status if isinstance(status, ParseStatus) else value.strip(_PADDING)
    return writer.observe(Claim.UNKNOWN, locator, raw=_raw(value), parsed=parsed)


def _gps_observations(tags: _Tags) -> list[Observation]:
    """Turn ``GPSDateStamp`` and ``GPSTimeStamp`` into observations.

    Args:
        tags: The values one backend read.

    Returns:
        One combined UTC observation per GPS directory that holds either,
        then each copy of each part.
    """
    writer = tags.writer.with_family("exif-gps")
    dates, times = tags.copies(_GPS_DATE), tags.copies(_GPS_TIME)
    directories = sorted({copy[:2] for copy in (*dates, *times)})
    observations = [
        _gps_moment(
            writer,
            index,
            tags.different(_GPS_DATE, block, directory),
            tags.different(_GPS_TIME, block, directory),
        )
        for index, (block, directory) in enumerate(directories)
    ]
    observations.extend(
        _companion(writer, _GPS_DATE.locator(index), copy.value, parse_exif_date_value)
        for index, copy in enumerate(dates)
    )
    for index, copy in enumerate(times):
        status: str | ParseStatus = ParseStatus.MALFORMED
        rationals = _rationals(copy.value)
        if rationals is not None:
            checked = parse_gps_time(rationals)
            status = checked if isinstance(checked, ParseStatus) else _raw(copy.value)
        observations.append(
            writer.observe(
                Claim.UNKNOWN,
                _GPS_TIME.locator(index),
                raw=_raw(copy.value),
                parsed=status,
            ),
        )
    return observations


def _gps_moment(
    writer: _Writer,
    index: int,
    dates: Sequence[object],
    times: Sequence[object],
) -> Observation:
    """Combine one GPS directory's date and time.

    Args:
        writer: Builds the observation.
        index: The directory's position among those with a date or time.
        dates: Its different ``GPSDateStamp`` values.
        times: Its different ``GPSTimeStamp`` values.

    Returns:
        The UTC observation: ``empty`` when either part is absent,
        ``malformed`` when a part cannot be read or has conflicting values.
    """
    parsed: TimeValue | ParseStatus = ParseStatus.MALFORMED
    if not dates or not times:
        parsed = ParseStatus.EMPTY
    elif len(dates) == len(times) == 1:
        date, time = dates[0], _rationals(times[0])
        if isinstance(date, str) and time is not None:
            parsed = parse_gps_datetime_value(date, time)
    return writer.observe(
        Claim.CAPTURE_TIME,
        f"{_GPS_LOCATOR}#{index}",
        raw=_JOIN.join(_raw(part) for part in (*dates, *times)),
        parsed=parsed,
    )


def _maker_note_observations(
    path: Path,
    notes: Sequence[bytes],
    issues: list[ReadIssue],
) -> list[Observation]:
    """Record Apple content identifiers from MakerNotes' original bytes.

    Args:
        path: The file.
        notes: Each MakerNote's complete bytes, in file order.
        issues: Receives a ``failed`` issue per damaged Apple note.

    Returns:
        One ``content_id`` observation per identifier; none for a note that
        is not Apple's, holds no identifier or is damaged.
    """
    writer = _Writer(path, SourceKind.EXIF, "apple-makernote", "winnow", __version__)
    found = [
        (_guarded("MakerNote", issues, partial(_apple_tags, note)) or {}).get(
            _APPLE_CONTENT_ID,
        )
        for note in notes
    ]
    return [
        writer.observe(
            Claim.CONTENT_ID,
            f"{_APPLE_LOCATOR}#{index}",
            raw=value,
            parsed=_text(value),
        )
        for index, value in enumerate(v for v in found if v is not None)
    ]


def _apple_tags(note: bytes) -> dict[str, str]:
    """Decode an Apple MakerNote; another vendor's note decodes to nothing.

    Args:
        note: The MakerNote's bytes.

    Returns:
        The Apple tags, empty for another vendor's note.
    """
    return decode_apple_maker_note(note) or {}


def _iptc_observations(
    path: Path,
    blocks: Sequence[bytes],
    issues: list[ReadIssue],
) -> list[Observation]:
    """Turn IPTC 2:55 and 2:60 into observations.

    ``TimeCreated`` is combined with ``DateCreated`` only when the file holds
    exactly one complete copy of each, in the same block; repeated datasets
    cannot be paired reliably. A damaged dataset ends its block with a
    ``failed`` issue; the datasets before it are kept.

    Args:
        path: The file.
        blocks: The IIM blocks, in file order.
        issues: Receives a ``failed`` issue per damaged block.

    Returns:
        Each ``DateCreated`` then each ``TimeCreated``.
    """
    dates: list[tuple[int, bytes]] = []
    times: list[tuple[int, bytes]] = []
    for number, block in enumerate(blocks):
        found, damage = iim_datasets(block)
        if damage is not None:
            issues.append(_failed("IPTC", damage))
        for dataset in found:
            key = (dataset.record, dataset.dataset)
            if key == _IPTC_DATE_CREATED:
                dates.append((number, dataset.value))
            elif key == _IPTC_TIME_CREATED:
                times.append((number, dataset.value))
    writer = _Writer(path, SourceKind.IPTC, "iptc", "winnow", __version__)
    paired = len(dates) == 1 and len(times) == 1 and dates[0][0] == times[0][0]
    observations = [
        _iptc_date(writer, index, date, times[0][1] if paired else None)
        for index, (_, date) in enumerate(dates)
    ]
    for index, (_, time) in enumerate(times):
        text = _ascii(time)
        observations.append(
            _companion(
                writer,
                f"IPTC:TimeCreated#{index}",
                time if text is None else text,
                parse_iptc_time,
            ),
        )
    return observations


def _iptc_date(
    writer: _Writer,
    index: int,
    date: bytes,
    time: bytes | None,
) -> Observation:
    """Record one ``DateCreated``, with its paired ``TimeCreated`` applied.

    Args:
        writer: Builds the observation.
        index: The dataset's occurrence number.
        date: Its bytes.
        time: The paired ``TimeCreated`` bytes, if any.

    Returns:
        The observation; its ``raw`` joins the time only when it was applied.
    """
    date_text, time_text = _ascii(date), None if time is None else _ascii(time)
    parsed: TimeValue | ParseStatus = ParseStatus.MALFORMED
    if date_text is not None:
        parsed = parse_iptc_value(date_text, time_text)
    timed = isinstance(parsed, TimeValue) and parsed.precision is Precision.SECOND
    parts = [date, time] if timed and time is not None else [date]
    return writer.observe(
        Claim.CAPTURE_TIME,
        f"IPTC:DateCreated#{index}",
        raw=_JOIN.join(_iptc_raw(part) for part in parts),
        parsed=parsed,
    )


def _ascii(value: bytes) -> str | None:
    """Decode IPTC bytes that are ASCII.

    Args:
        value: The bytes.

    Returns:
        The text, or ``None`` when they are not ASCII.
    """
    try:
        return value.decode("ascii")
    except UnicodeDecodeError:
        return None


def _iptc_raw(value: bytes) -> str:
    """Render IPTC bytes as read.

    Args:
        value: The bytes.

    Returns:
        The text when they are ASCII, otherwise ``hex:`` and the bytes.
    """
    text = _ascii(value)
    return _raw(value) if text is None else text


def _rationals(value: object) -> list[tuple[int, int]] | None:
    """Read a sequence of rationals as integer pairs.

    Args:
        value: A tuple or list of rationals, or a lone one: Pillow unwraps a
            single value and exifread does not.

    Returns:
        ``(numerator, denominator)`` pairs, or ``None`` when ``value`` holds
        anything but integer rationals.
    """
    items = value if isinstance(value, tuple | list) else (value,)
    pairs = [_rational(item) for item in items]
    if any(pair is None for pair in pairs):
        return None
    return [pair for pair in pairs if pair is not None]


def _rational(value: object) -> tuple[int, int] | None:
    """Read one rational as an integer pair, zero denominators included.

    Args:
        value: A Pillow ``IFDRational`` or an exifread ``Ratio``.

    Returns:
        The pair, or ``None`` when ``value`` is not an integer rational.
    """
    if isinstance(value, int) or not isinstance(value, numbers.Rational):
        return None
    numerator, denominator = value.numerator, value.denominator
    if not (isinstance(numerator, int) and isinstance(denominator, int)):
        return None
    return numerator, denominator


def _raw(value: object) -> str:
    """Render a value exactly as read.

    Args:
        value: The value.

    Returns:
        Text unchanged, bytes as ``hex:``, rationals as ``n/d``, sequences
        as their items separated by spaces, anything else as ``str``.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return f"{HEX_PREFIX}{value.hex()}"
    if isinstance(value, tuple | list):
        return " ".join(_raw(item) for item in value)
    pair = _rational(value)
    return str(value) if pair is None else f"{pair[0]}/{pair[1]}"


def _text(value: object) -> str | ParseStatus:
    """Parse a text field such as ``Make`` or ``ImageUniqueID``.

    Args:
        value: The value as read.

    Returns:
        The text without NUL and space padding; ``EMPTY`` when nothing is
        left; ``MALFORMED`` when the value is not text.
    """
    if not isinstance(value, str):
        return ParseStatus.MALFORMED
    text = value.strip(_PADDING)
    return text if text else ParseStatus.EMPTY


__all__ = ["READER_NAME", "ExifReader"]
