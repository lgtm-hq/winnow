"""Bounded reads of image metadata (#395 PR A1).

:class:`~winnow.media.readers.ExifReader` uses these to find metadata; they
never decode pixels.

- :func:`read_tiff_block` walks the directories of a TIFF structure (a TIFF
  file, or the EXIF block of another format) and returns the exact bytes of
  every copy of the tags asked for, classic or BigTIFF.
- :func:`tiff_block_bytes` writes such values back as one small, clean TIFF
  structure for a backend to decode.
- :func:`scan_jpeg` walks a JPEG's marker segments up to the image data and
  returns every EXIF block and the IPTC resources of every Photoshop
  ``APP13`` segment, for a JPEG Pillow cannot open.
- :func:`join_exif` turns a JPEG's EXIF ``APP1`` segments into blocks.
- :func:`scan_chunks` finds every EXIF block of a PNG or WebP.
- :func:`iim_datasets` splits an IPTC IIM block into datasets.

Every reader checks each declared length against the bytes that are there,
keeps what it read before damage, and names the damage.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import BinaryIO, Final, NamedTuple, TypeVar

SCAN_BUDGET: Final[int] = 16 * 1024 * 1024
"""Most bytes one scan covers, read or skipped: 16 MiB.

JPEG metadata segments precede the image data and hold at most 64 KiB
each, so 16 MiB is room for 256 full segments, more than the ICC profile,
MPF index and preview segments of camera files need. The values of a TIFF
structure are held to the same limit. It bounds a crafted file (a long run
of fill bytes, a huge declared length) to a few thousand block reads."""

SHARED_BYTES: Final[int] = 64 * 1024
"""Bytes a TIFF structure may reference beyond twice its own size.

Two entries may legally share one value, so a few repeated references are
read; a small file whose entries all name one large value is not."""

MAX_COPIES: Final[int] = 16
"""Most copies kept of one tag in one directory, and of one sub-directory."""

MAX_CHUNKS: Final[int] = 65536
"""Most PNG or WebP chunks walked; only their 8-byte headers are read."""

MAX_SEGMENTS: Final[int] = 1024
"""Most JPEG marker segments walked."""

MAX_GAP: Final[int] = 64 * 1024
"""Most bytes searched for one JPEG marker, fill and stray bytes together."""

MAX_GAPS: Final[int] = 8
"""Most stray-byte gaps a JPEG scan resynchronises over before stopping."""

_BLOCK: Final[int] = 4096
_SOI: Final[bytes] = b"\xff\xd8"
_FILL: Final[int] = 0xFF
_STUFFED: Final[int] = 0x00
_APP1: Final[int] = 0xE1
_APP13: Final[int] = 0xED
_SOS: Final[int] = 0xDA
_EOI: Final[int] = 0xD9
_STANDALONE: Final[frozenset[int]] = frozenset({0x01, *range(0xD0, 0xD8)})
_EXIF_HEADER: Final[bytes] = b"Exif\x00\x00"
_FULL_SEGMENT: Final[int] = 0xFFFF - 2
_TRAILER_BYTES: Final[int] = 4096
_TIFF_HEADERS: Final[tuple[bytes, bytes]] = (b"II*\x00", b"MM\x00*")
_PHOTOSHOP_HEADER: Final[bytes] = b"Photoshop 3.0\x00"
_RESOURCE_SIGNATURE: Final[bytes] = b"8BIM"
_IPTC_RESOURCE: Final[int] = 0x0404
_RESOURCE_HEADER: Final[int] = 6
_IIM_TAG: Final[int] = 0x1C
_IIM_HEADER: Final[int] = 5
_IIM_EXTENDED: Final[int] = 0x8000
_IIM_MAX_LENGTH_BYTES: Final[int] = 4

_TIFF_CLASSIC: Final[frozenset[int]] = frozenset(
    {42, 42 << 8, 0x4F52, 0x5352, 0x0055},
)
"""Version numbers laid out as classic TIFF: TIFF itself, the byte-swapped
form Pillow also accepts, Olympus ORF (two forms) and Panasonic RW2."""

_TIFF_BIG: Final[int] = 43

TIFF_HEADS: Final[frozenset[bytes]] = frozenset(
    {
        *(b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
        *(b"II\x00*", b"MM*\x00", b"IIRO", b"IIRS", b"MMOR", b"IIU\x00"),
    },
)
"""Starts of a TIFF, BigTIFF, byte-swapped TIFF, ORF and RW2 file."""

_TIFF_ORDERS: Final[dict[bytes, str]] = {b"II": "<", b"MM": ">"}
_TIFF_MAX_ENTRIES: Final[int] = 4096
IPTC_NAA: Final[int] = 33723
"""TIFF tag of the IPTC-NAA block."""

MAKER_NOTE: Final[int] = 0x927C
"""ExifIFD tag of the MakerNote."""

_SUB_DIRECTORIES: Final[dict[str, int]] = {"ExifIFD": 0x8769, "GPS": 0x8825}
_POINTER_TYPES: Final[frozenset[int]] = frozenset({3, 4, 13})
_BIG_POINTER_TYPES: Final[frozenset[int]] = _POINTER_TYPES | {16, 18}
_VALUE_NAMES: Final[dict[int, str]] = {IPTC_NAA: "IPTC-NAA", MAKER_NOTE: "MakerNote"}
_PNG_HEAD: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_PNG_TEXT: Final[frozenset[bytes]] = frozenset({b"tEXt", b"zTXt", b"iTXt"})
_PROFILE_KEY: Final[bytes] = b"Raw profile type exif\x00"
_TIFF_TYPE_SIZES: Final[dict[int, int]] = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    13: 4,
    16: 8,
    17: 8,
    18: 8,
}
"""Bytes per value of each TIFF field type, BigTIFF's 8-byte types included."""


_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class JpegMetadata:
    """What a JPEG's marker segments hold.

    Args:
        exif: Each EXIF block, ``Exif\\0\\0`` header included, in file order,
            as far as the file holds it.
        iptc: Each IPTC-NAA (``0x0404``) resource, in file order, as far as
            the file holds it.
        problems: Each place the segments are damaged or the scan stopped
            early.
    """

    exif: tuple[bytes, ...] = ()
    iptc: tuple[bytes, ...] = ()
    problems: tuple[str, ...] = ()


class _Entry(NamedTuple):
    """One raw TIFF directory entry.

    Args:
        kind: Its field type.
        number: How many values it declares.
        field: Its value field: the value itself, or its offset.
    """

    kind: int
    number: int
    field: bytes


class TiffValue(NamedTuple):
    """One copy of a TIFF tag.

    Args:
        kind: Its TIFF field type.
        number: How many values it holds.
        data: Their bytes, exactly as stored and always complete.
    """

    kind: int
    number: int
    data: bytes


@dataclass(frozen=True, slots=True)
class TiffDirectory:
    """The tags asked for in one directory.

    Args:
        name: ``IFD0``, ``ExifIFD`` or ``GPS``.
        values: Every complete copy of each tag, in directory order.
    """

    name: str
    values: Mapping[int, Sequence[TiffValue]]


@dataclass(frozen=True, slots=True)
class TiffBlock:
    """What a TIFF structure's first image says about itself.

    Args:
        endian: Its byte order, ``<`` or ``>``.
        directories: IFD0, then each ExifIFD and GPS directory it points to.
        problems: ``(directory or value name, damage)`` for everything that
            was present and not recovered.
    """

    endian: str = "<"
    directories: tuple[TiffDirectory, ...] = ()
    problems: tuple[tuple[str, str], ...] = ()

    def copies(self, name: str, tag: int) -> list[tuple[int, TiffValue]]:
        """Return every copy of a tag in the directories of one name.

        Args:
            name: The directories' name.
            tag: The tag.

        Returns:
            ``(directory's position, value)`` pairs, in file order.
        """
        return [
            (position, value)
            for position, directory in enumerate(self.directories)
            if directory.name == name
            for value in directory.values.get(tag, ())
        ]


class IimDataset(NamedTuple):
    """One IPTC IIM dataset.

    Args:
        record: The record number, 2 for application records.
        dataset: The dataset number, such as 55 for ``DateCreated``.
        value: Its bytes, exactly as stored.
    """

    record: int
    dataset: int
    value: bytes


class _Budgeted:
    """A file read under a byte budget.

    Args:
        handle: The file.
    """

    def __init__(self, handle: BinaryIO) -> None:
        self._handle = handle
        self.size = handle.seek(0, 2)
        handle.seek(0)
        self.left = SCAN_BUDGET
        self.exhausted = False

    def tell(self) -> int:
        """Return the current offset.

        Returns:
            The offset.
        """
        return self._handle.tell()

    def give_back(self, offset: int) -> None:
        """Move back to ``offset`` and refund the bytes read past it.

        A budget that only this read went over is not exhausted.

        Args:
            offset: An offset inside the last read.
        """
        self.left += self.tell() - offset
        self.exhausted = False
        self._handle.seek(offset)

    def read(self, size: int) -> bytes:
        """Read up to ``size`` bytes within the budget.

        Args:
            size: The bytes wanted.

        Returns:
            The bytes read; fewer at the end of the file or the budget.
        """
        held = min(size, max(self.size - self.tell(), 0))
        self.exhausted = self.exhausted or held > self.left
        data = self._handle.read(min(held, self.left))
        self.left -= len(data)
        return data

    def read_at(self, offset: int, size: int) -> bytes:
        """Read up to ``size`` bytes at an untrusted offset.

        Args:
            offset: The offset, of any size.
            size: The bytes wanted, of any size.

        Returns:
            The bytes read; none when the offset is outside the file.
        """
        if not 0 <= offset < self.size:
            return b""
        self._handle.seek(offset)
        return self.read(size)

    def skip(self, size: int) -> bool:
        """Skip ``size`` bytes within the budget.

        Args:
            size: The bytes to skip.

        Returns:
            ``True`` when the skip stays within the file and the budget.
        """
        target = self.tell() + size
        if target > self.size:
            return False
        if size > self.left:
            self.exhausted = True
            return False
        self.left -= size
        self._handle.seek(target)
        return True


def scan_jpeg(handle: BinaryIO, *, iptc: bool = True) -> JpegMetadata:
    """Collect the EXIF and IPTC payloads of a JPEG.

    The walk stops at the start of scan, the end of image or the end of the
    file. Stray bytes between segments are skipped up to the next plausible
    marker (at most :data:`MAX_GAPS` gaps of at most :data:`MAX_GAP` bytes)
    and reported. A segment cut short is returned as far as it goes and
    reported, and the walk stops there. A file that ends before the image
    data is not a metadata problem.

    Args:
        handle: The file, at its start.
        iptc: Whether to read the ``APP13`` segments; otherwise they are
            skipped, and damage inside them is not looked for.

    Returns:
        The payloads found and the damage seen.
    """
    reader = _Budgeted(handle)
    if reader.read(2) != _SOI:
        return JpegMetadata(problems=("JPEG: no start-of-image marker",))
    scan = _JpegScan()
    kept = (_APP1, _APP13) if iptc else (_APP1,)
    for _ in range(MAX_SEGMENTS):
        found = _next_marker(reader, scan.problems)
        if found is None or not scan.accept_gap(*found[1:]):
            break
        code = found[0]
        if code in (_SOS, _EOI):
            break
        if code in _STANDALONE:
            continue
        payload, damage = _segment_payload(reader, code, keep=code in kept)
        if damage is None or payload != _EXIF_HEADER:
            scan.collect(code, payload)
        if damage is not None:
            scan.problems.append(damage)
            break
    else:
        scan.problems.append(f"JPEG: scan stopped after {MAX_SEGMENTS} segments")
    if reader.exhausted:
        scan.problems.append(f"JPEG: scan stopped after {SCAN_BUDGET} bytes")
    return JpegMetadata(
        exif=join_exif(scan.exif),
        iptc=tuple(scan.iptc),
        problems=tuple(scan.problems),
    )


@dataclass(slots=True)
class _JpegScan:
    """What a JPEG scan has collected so far.

    Args:
        exif: The EXIF ``APP1`` payloads.
        iptc: The IPTC resources.
        problems: The damage seen.
        gaps: Stray-byte gaps skipped.
    """

    exif: list[bytes] = field(default_factory=list)
    iptc: list[bytes] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    gaps: int = 0

    def accept_gap(self, gap: int, at: int) -> bool:
        """Report stray bytes before a marker.

        Args:
            gap: Stray bytes skipped before the marker's fill run.
            at: Offset of the fill run.

        Returns:
            Whether the scan may go on: ``False`` past :data:`MAX_GAPS`.
        """
        if not gap:
            return True
        self.gaps += 1
        self.problems.append(
            f"JPEG: {gap} stray bytes skipped before the marker at {at}"
        )
        if self.gaps <= MAX_GAPS:
            return True
        self.problems.append(f"JPEG: scan stopped after {MAX_GAPS} gaps")
        return False

    def collect(self, code: int, payload: bytes) -> None:
        """Keep a segment's EXIF or IPTC payload.

        Args:
            code: The marker code.
            payload: The payload, as far as the file holds it.
        """
        if code == _APP1 and payload.startswith(_EXIF_HEADER):
            self.exif.append(payload)
        elif code == _APP13 and payload.startswith(_PHOTOSHOP_HEADER):
            resources, damage = _photoshop_iptc(payload[len(_PHOTOSHOP_HEADER) :])
            self.iptc.extend(resources)
            self.problems.extend(damage)


def join_exif(segments: Sequence[bytes]) -> tuple[bytes, ...]:
    """Turn a JPEG's EXIF ``APP1`` payloads into EXIF blocks.

    A block too long for one segment fills it, or all but its last byte as
    ExifTool may, and goes on in the next, which then has no header of its own.
    Any other segment is its own block.

    Args:
        segments: The payloads, ``Exif\\0\\0`` header included, in file order.

    Returns:
        The blocks, each with one header.
    """
    blocks: list[list[bytes]] = []
    full = False
    for segment in segments:
        body = segment[len(_EXIF_HEADER) :]
        if full and not body.startswith((_EXIF_HEADER, *_TIFF_HEADERS)):
            blocks[-1].append(body)
        else:
            blocks.append([segment])
        full = len(segment) >= _FULL_SEGMENT - 1
    return tuple(b"".join(block) for block in blocks)


def _next_marker(
    reader: _Budgeted,
    problems: list[str],
) -> tuple[int, int, int] | None:
    """Find the next marker code, reading in blocks.

    ``0xFF`` fill before a marker is legal. Any other byte, including a
    stray ``FF 00``, belongs to a gap the caller reports. The search covers
    at most :data:`MAX_GAP` bytes.

    Args:
        reader: The file, just after a segment.
        problems: Receives a problem when the search gives up.

    Returns:
        The marker code with the file just after it, the stray bytes
        skipped before its fill run, and the run's offset; ``None`` at the
        end of the file or the budget, or past :data:`MAX_GAP`.
    """
    start = reader.tell()
    run_start: int | None = None
    while reader.tell() - start < MAX_GAP:
        base = reader.tell()
        block = reader.read(min(_BLOCK, MAX_GAP - (base - start)))
        if not block:
            return None
        found = _marker_in(block, base, run_start)
        if isinstance(found, tuple):
            code, offset, run_start = found
            reader.give_back(base + offset + 1)
            return code, run_start - start, run_start
        run_start = found
    problems.append(f"JPEG: no marker within {MAX_GAP} bytes of offset {start}")
    return None


def _marker_in(
    block: bytes,
    base: int,
    run_start: int | None,
) -> tuple[int, int, int] | int | None:
    """Look for a marker in one block.

    Args:
        block: The bytes read.
        base: Their offset in the file.
        run_start: Offset where a run of ``0xFF`` that reached the previous
            block's end began, if any.

    Returns:
        ``(code, offset in block, run start)`` for a marker; otherwise the
        start of a ``0xFF`` run still open at the block's end, or ``None``.
    """
    offset = 0
    while offset < len(block):
        if run_start is None:
            found = block.find(b"\xff", offset)
            if found < 0:
                return None
            run_start, offset = base + found, found + 1
        rest = block[offset:]
        offset += len(rest) - len(rest.lstrip(b"\xff"))
        if offset >= len(block):
            return run_start
        if block[offset] != _STUFFED:
            return block[offset], offset, run_start
        run_start, offset = None, offset + 1
    return run_start


def _segment_payload(
    reader: _Budgeted,
    code: int,
    *,
    keep: bool,
) -> tuple[bytes, str | None]:
    """Read or skip one segment's payload.

    Args:
        reader: The file, just after the marker.
        code: The marker code, for the problem text.
        keep: Whether to return the payload; other segments are skipped.

    Returns:
        The payload as far as the file holds it (empty when skipped), and a
        problem when the segment is damaged or cut short.
    """
    header = reader.read(2)
    if len(header) < 2:
        return b"", f"JPEG: segment 0x{code:02X} has no length"
    (length,) = struct.unpack(">H", header)
    if length < 2:
        return b"", f"JPEG: segment 0x{code:02X} declares length {length}"
    start = reader.tell()
    if not keep:
        if reader.skip(length - 2):
            return b"", None
        return b"", f"JPEG: segment 0x{code:02X} at {start} runs past the end"
    payload = reader.read(length - 2)
    if len(payload) < length - 2:
        return payload, (
            f"JPEG: segment 0x{code:02X} declares {length - 2} bytes,"
            f" only {len(payload)} remain"
        )
    return payload, None


def _photoshop_iptc(data: bytes) -> tuple[list[bytes], list[str]]:
    """Collect the IPTC-NAA resources of a Photoshop ``APP13`` payload.

    Args:
        data: The resource blocks after the ``Photoshop 3.0`` header.

    Returns:
        Each IPTC resource's data in order, and the damage seen; a resource
        cut short is returned as far as it goes, with a problem.
    """
    resources: list[bytes] = []
    position = 0
    while position < len(data):
        if data[position : position + 4] != _RESOURCE_SIGNATURE:
            if data[position:].strip(b"\x00"):
                return resources, [f"APP13: no resource signature at {position}"]
            break
        header_end = position + _RESOURCE_HEADER
        if header_end >= len(data):
            return resources, [f"APP13: resource header cut short at {position}"]
        (resource,) = struct.unpack(">H", data[position + 4 : header_end])
        name_length = data[header_end] + 1
        size_at = header_end + name_length + (name_length & 1)
        if size_at + 4 > len(data):
            return resources, [f"APP13: resource 0x{resource:04X} size cut short"]
        (size,) = struct.unpack(">I", data[size_at : size_at + 4])
        start = size_at + 4
        body = data[start : start + size]
        if resource == _IPTC_RESOURCE:
            resources.append(body)
        if start + size > len(data):
            return resources, [
                f"APP13: resource 0x{resource:04X} declares {size} bytes,"
                f" only {len(body)} remain",
            ]
        position = start + size + (size & 1)
    return resources, []


def iim_datasets(data: bytes) -> tuple[list[IimDataset], str | None]:
    """Split an IPTC IIM block into datasets.

    Each dataset is a ``0x1C`` tag byte, its record and dataset numbers, a
    two-byte length and that many bytes. A length with its top bit set is
    IIM's extended form: its low bits give the size (here at most four
    bytes) of the real length that follows. Reading stops at the first
    damage; every dataset before it is kept. Trailing NUL padding is not
    damage.

    Args:
        data: The IIM block.

    Returns:
        The complete datasets in order, and the damage seen, if any.
    """
    datasets: list[IimDataset] = []
    position = 0
    while position < len(data):
        if data[position] != _IIM_TAG:
            if data[position:].strip(b"\x00"):
                return datasets, f"IPTC: no dataset tag at offset {position}"
            break
        if position + _IIM_HEADER > len(data):
            return datasets, f"IPTC: dataset header cut short at offset {position}"
        record, dataset = data[position + 1], data[position + 2]
        name = f"{record}:{dataset}"
        span = _iim_span(data, position, name)
        if isinstance(span, str):
            return datasets, span
        start, end = span
        datasets.append(IimDataset(record, dataset, data[start:end]))
        position = end
    return datasets, None


def _iim_span(data: bytes, position: int, name: str) -> tuple[int, int] | str:
    """Locate one dataset's value, reading an extended length if present.

    Args:
        data: The IIM block.
        position: Offset of the dataset's tag byte.
        name: ``record:dataset``, for the problem text.

    Returns:
        The value's start and end offsets, or the damage.
    """
    (length,) = struct.unpack(">H", data[position + 3 : position + 5])
    start = position + _IIM_HEADER
    if length & _IIM_EXTENDED:
        size = length & ~_IIM_EXTENDED
        if not 1 <= size <= _IIM_MAX_LENGTH_BYTES:
            return f"IPTC: dataset {name} declares a {size}-byte extended length"
        if start + size > len(data):
            return f"IPTC: dataset {name} extended length cut short"
        length = int.from_bytes(data[start : start + size], "big")
        start += size
    if start + length > len(data):
        return (
            f"IPTC: dataset {name} declares {length} bytes,"
            f" only {len(data) - start} remain"
        )
    return start, start + length


def scan_chunks(
    handle: BinaryIO,
    *,
    keep_changed: bool = False,
    standard_first: bool = False,
) -> tuple[tuple[bytes, ...], tuple[str, ...]]:
    """Find every EXIF block of a PNG or a WebP.

    Only the chunk headers and the chunks that hold EXIF are read: a PNG's
    ``eXIf`` and the ``Raw profile type exif`` text ImageMagick writes, and a
    WebP's ``EXIF`` inside the length its RIFF header declares.

    Args:
        handle: The file, which starts with a PNG or RIFF WebP header.
        keep_changed: Whether to return a PNG chunk whose checksum is wrong.
            It is damage either way.
        standard_first: Whether to return a PNG's ``eXIf`` chunks before its
            profile texts.

    Returns:
        The blocks, in file order otherwise, and the damage seen. A chunk cut short is
        returned as far as it goes; one whose checksum is wrong is not
        returned unless asked for. A PNG that ends inside another chunk is
        damage only when no EXIF came before it.
    """
    reader = _Budgeted(handle)
    if reader.read(8) == _PNG_HEAD:
        scan = _ChunkScan(
            reader,
            png=True,
            offset=8,
            end=reader.size,
            keep_changed=keep_changed,
            standard_first=standard_first,
        )
        scan.walk()
    else:
        declared = 8 + int.from_bytes(reader.read_at(4, 4), "little")
        end = min(declared, reader.size)
        scan = _ChunkScan(reader, png=False, offset=12, end=end)
        scan.walk()
        scan.check_riff_length(declared)
    if reader.exhausted:
        scan.problems.append(f"scan stopped after {SCAN_BUDGET} bytes")
    return tuple(scan.exif), tuple(scan.problems)


@dataclass(slots=True)
class _ChunkScan:
    """A walk over the chunks of a PNG or a WebP.

    Args:
        reader: The file.
        png: Whether it is a PNG.
        offset: Offset of the current chunk.
        end: Where the chunks end: the file's end, or a WebP's RIFF length.
        keep_changed: Whether to keep a PNG chunk whose checksum is wrong.
        standard_first: Whether EXIF chunks go before profile texts.
        chunks: How many EXIF chunks were found.
        exif: The EXIF blocks found.
        problems: The damage seen.
    """

    reader: _Budgeted
    png: bool
    offset: int
    end: int
    keep_changed: bool = False
    standard_first: bool = False
    chunks: int = 0
    exif: list[bytes] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def walk(self) -> None:
        """Read every chunk up to the last one or the first damage."""
        for _ in range(MAX_CHUNKS):
            header = self.reader.read_at(self.offset, min(8, self._held(0)))
            if len(header) < 8:
                if self.png and not self.exif and not self.problems:
                    problem = "the file ends before its last chunk, without EXIF"
                    self.problems.append(problem)
                return
            if self.png:
                size, kind = struct.unpack(">I4s", header)
            else:
                kind, size = struct.unpack("<4sI", header)
            if self.png and kind == b"IEND":
                return
            if not self._collect(kind, size) and self._held(8) < size:
                if not self.exif:
                    problem = f"the file ends inside chunk {kind!r}, without EXIF"
                    self.problems.append(problem)
                return
            self.offset += 8 + size + (4 if self.png else size & 1)
        self.problems.append(f"scan stopped after {MAX_CHUNKS} chunks")

    def check_riff_length(self, declared: int) -> None:
        """Compare a walked WebP's declared length with what the file holds.

        Damage the walk already named explains any difference.

        Args:
            declared: Where the RIFF header says the file ends.
        """
        size = self.reader.size
        if self.problems:
            return
        if size < declared:
            self.problems.append(
                f"RIFF declares {declared - 8} bytes, only {max(size - 8, 0)} remain"
            )
        elif self.offset < declared:
            self.problems.append("the last chunk does not fit the RIFF length")
        elif self.reader.read_at(declared, _TRAILER_BYTES).strip(b"\0"):
            self.problems.append("data after the declared RIFF length was not read")

    def _held(self, skip: int) -> int:
        """Count the bytes from the current chunk to the end.

        Args:
            skip: Bytes of the chunk to leave out.

        Returns:
            The bytes, never negative.
        """
        return max(self.end - self.offset - skip, 0)

    def _collect(self, kind: bytes, size: int) -> bool:
        """Read the current chunk if it holds EXIF.

        Args:
            kind: Its type.
            size: Its declared size.

        Returns:
            Whether it holds EXIF.
        """
        profile = self.png and kind in _PNG_TEXT and self._is_profile(size)
        if not profile and kind != (b"eXIf" if self.png else b"EXIF"):
            return False
        name = "EXIF profile text" if profile else "EXIF chunk"
        data = self.reader.read_at(self.offset + 8, min(size, self._held(8)))
        cut = len(data) < size
        if cut:
            self.problems.append(
                f"{name} declares {size} bytes, only {len(data)} were read"
            )
        elif self.png and not self._is_intact(kind, data, name):
            return True
        if not profile:
            place = self.chunks if self.standard_first else len(self.exif)
            self.exif.insert(place, data)
            self.chunks += 1
        elif not cut:
            self._add_profile(kind, data[len(_PROFILE_KEY) :])
        return True

    def _is_profile(self, size: int) -> bool:
        """Tell whether the current text chunk is an EXIF profile.

        Args:
            size: Its declared size.

        Returns:
            Whether its keyword says so.
        """
        size = min(len(_PROFILE_KEY), size, self._held(8))
        return self.reader.read_at(self.offset + 8, size) == _PROFILE_KEY

    def _is_intact(self, kind: bytes, data: bytes, name: str) -> bool:
        """Check a PNG chunk's checksum, just after its data was read.

        Args:
            kind: Its type.
            data: Its complete data.
            name: What it is, for the problem text.

        Returns:
            ``False`` when the checksum says the data changed, unless such a
            chunk is kept. A checksum the file does not hold is reported, like
            a chunk cut short.
        """
        stored = self.reader.read(4)
        if len(stored) < 4:
            self.problems.append(f"{name} at {self.offset} has no checksum")
        elif int.from_bytes(stored, "big") != zlib.crc32(kind + data):
            self.problems.append(f"{name} at {self.offset}: its checksum is wrong")
            return self.keep_changed
        return True

    def _add_profile(self, kind: bytes, data: bytes) -> None:
        """Keep the block an EXIF profile text spells out.

        Args:
            kind: The text chunk's type.
            data: Its complete data after the keyword.
        """
        try:
            self.exif.append(_profile_block(self._profile_text(kind, data)))
        except (ValueError, zlib.error) as exc:
            self.problems.append(f"EXIF profile text at {self.offset}: {exc}")

    def _profile_text(self, kind: bytes, data: bytes) -> bytes:
        """Take the text of a PNG text chunk, inflated within the budget.

        Args:
            kind: The chunk's type.
            data: Its data after the keyword.

        Returns:
            The text.

        Raises:
            ValueError: If the chunk's fields or compressed data are cut short,
                or its text is longer than the budget.
        """
        compressed = kind == b"zTXt"
        if kind == b"iTXt":
            flags, fields = data[:2], data[2:].split(b"\0", 2)
            if len(fields) < 3:
                raise ValueError("it has no text")
            compressed, data = flags[0] == 1, fields[2]
        elif compressed:
            data = data[1:]
        if not compressed:
            return data
        stream = zlib.decompressobj()
        text = stream.decompress(data, self.reader.left + 1)
        if len(text) > self.reader.left:
            self.reader.left = 0
            raise ValueError("its text exceeds the read budget")
        self.reader.left -= len(text)
        if not stream.eof:
            raise ValueError("it ends before its compressed data does")
        return text


def _profile_block(text: bytes) -> bytes:
    """Read ImageMagick's profile text: a name, a size and hexadecimal data.

    Args:
        text: The text, each part on its own line after an empty one.

    Returns:
        The block.

    Raises:
        ValueError: If the text has another form or not as many bytes as it
            declares.
    """
    parts = text.split(b"\n", 3)
    if len(parts) < 4:
        raise ValueError("it is not a hexadecimal profile")
    declared = int(parts[2])
    block = bytes.fromhex(parts[3].decode("ascii"))
    if len(block) != declared:
        raise ValueError(f"it declares {declared} bytes, holds {len(block)}")
    return block


def read_tiff_block(
    handle: BinaryIO,
    wanted: Sequence[tuple[str, int]],
) -> TiffBlock:
    """Read every copy of some tags from a TIFF structure.

    IFD0 and each ExifIFD and GPS directory it points to are read; later
    pages describe other images and are not. Every offset is checked
    against the structure's own size, and every value read is charged to
    one budget each time it is referenced. A value the structure does not
    hold completely is reported and not returned, and costs no other value.

    Args:
        handle: The structure: a TIFF file, or an EXIF block on its own.
        wanted: ``(directory name, tag)`` pairs, the most important first.

    Returns:
        The values found and why a present one was not recovered.
    """
    opened = open_tiff(handle)
    if isinstance(opened, str):
        return TiffBlock(problems=(("IFD0", opened),))
    walk, first = opened
    directories = [("IFD0", walk.entries("IFD0", first))]
    for name, pointer in _SUB_DIRECTORIES.items():
        offsets = walk.pointers(name, directories[0][1].get(pointer, []))
        directories.extend((name, walk.entries(name, offset)) for offset in offsets)
    values: list[dict[int, list[TiffValue]]] = [{} for _ in directories]
    for name, tag in wanted:
        for (owner, entries), found in zip(directories, values, strict=True):
            if owner == name and tag in entries:
                found[tag] = walk.values(name, tag, entries[tag])
    return TiffBlock(
        endian=walk.endian,
        directories=tuple(
            TiffDirectory(name, found)
            for (name, _), found in zip(directories, values, strict=True)
        ),
        problems=tuple(walk.problems),
    )


def open_tiff(
    handle: BinaryIO,
    *,
    clip: bool = False,
) -> tuple[_TiffWalk, int] | str:
    """Start a bounded walk of a TIFF structure.

    Args:
        handle: The structure.
        clip: Whether to read the start of a directory that declares too many
            entries, instead of none of it.

    Returns:
        The walk and the offset of IFD0; or the damage.
    """
    reader = _Budgeted(handle)
    reader.left = min(SCAN_BUDGET, 2 * reader.size + SHARED_BYTES)
    layout = _tiff_layout(reader.read(16))
    if isinstance(layout, str):
        return layout
    return _TiffWalk(reader, *layout[:2], clip=clip), layout[2]


def _tiff_layout(header: bytes) -> tuple[str, bool, int] | str:
    """Read a TIFF header.

    Args:
        header: The structure's first 16 bytes.

    Returns:
        Byte order (``<`` or ``>``), whether it is BigTIFF, and the offset
        of IFD0; or the damage.
    """
    endian = _TIFF_ORDERS.get(header[:2])
    if endian is None or len(header) < 8:
        return "TIFF: no byte-order mark"
    (magic,) = struct.unpack(f"{endian}H", header[2:4])
    if magic in _TIFF_CLASSIC:
        return endian, False, struct.unpack(f"{endian}I", header[4:8])[0]
    if magic == _TIFF_BIG and len(header) == 16:
        return endian, True, struct.unpack(f"{endian}Q", header[8:16])[0]
    return f"TIFF: unknown version {magic}"


@dataclass(slots=True)
class _TiffWalk:
    """Bounded reads of one TIFF structure.

    Args:
        reader: The structure.
        endian: Its byte order.
        big: Whether it is BigTIFF.
        clip: Whether to read the first :data:`_TIFF_MAX_ENTRIES` entries of a
            directory that declares more, instead of none. It is damage either
            way.
        problems: The damage seen.
    """

    reader: _Budgeted
    endian: str
    big: bool
    clip: bool = False
    problems: list[tuple[str, str]] = field(default_factory=list)

    def entries(self, name: str, offset: int) -> dict[int, list[_Entry]]:
        """Read a directory's entries, keeping those before a cut.

        Args:
            name: The directory's name.
            offset: Its offset.

        Returns:
            ``tag -> entries``, in directory order.
        """
        count_format, entry_format = ("Q", "HHQ8s") if self.big else ("H", "HHI4s")
        count_size = struct.calcsize(count_format)
        entry = struct.Struct(f"{self.endian}{entry_format}")
        head = self.reader.read_at(offset, count_size)
        if len(head) < count_size:
            self.problems.append((name, f"TIFF: directory at {offset} cut short"))
            return {}
        (count,) = struct.unpack(f"{self.endian}{count_format}", head)
        if count > _TIFF_MAX_ENTRIES:
            detail = f"TIFF: directory at {offset} declares {count} entries"
            self.problems.append((name, detail))
            if not self.clip:
                return {}
            count = _TIFF_MAX_ENTRIES
        data = self.reader.read(count * entry.size)
        if len(data) < count * entry.size:
            self.problems.append((name, f"TIFF: directory at {offset} cut short"))
        found: dict[int, list[_Entry]] = {}
        whole = len(data) - len(data) % entry.size
        for tag, *rest in entry.iter_unpack(data[:whole]):
            found.setdefault(tag, []).append(_Entry(*rest))
        return found

    def pointers(self, name: str, entries: Sequence[_Entry]) -> list[int]:
        """Read the offsets of a sub-directory.

        Args:
            name: The sub-directory's name.
            entries: The entries pointing to it.

        Returns:
            Each different offset, in directory order.
        """
        offsets: dict[int, None] = {}
        for entry in entries:
            offset = self.pointer(entry)
            if offset is None:
                detail = (
                    f"TIFF: {name} pointer has type {entry.kind}"
                    f" and {entry.number} values"
                )
                self.problems.append((name, detail))
                continue
            offsets[offset] = None
        return self._capped(name, f"{name} pointer", list(offsets))

    def pointer(self, entry: _Entry) -> int | None:
        """Read the offset an entry holds.

        Args:
            entry: The entry.

        Returns:
            The offset; ``None`` when the entry is not one pointer.
        """
        kinds = _BIG_POINTER_TYPES if self.big else _POINTER_TYPES
        if entry.number != 1 or entry.kind not in kinds:
            return None
        return self.number(entry.field[: _TIFF_TYPE_SIZES[entry.kind]])

    def number(self, data: bytes) -> int:
        """Read an unsigned number in the structure's byte order.

        Args:
            data: Its bytes.

        Returns:
            The number.
        """
        return int.from_bytes(data, "little" if self.endian == "<" else "big")

    def values(self, name: str, tag: int, entries: Sequence[_Entry]) -> list[TiffValue]:
        """Read every copy of one tag.

        Args:
            name: The directory's name.
            tag: The tag.
            entries: Its entries.

        Returns:
            The complete copies.
        """
        label = _VALUE_NAMES.get(tag, f"{name} tag 0x{tag:04X}")
        block = _VALUE_NAMES.get(tag, name)
        found: list[TiffValue] = []
        for entry in self._capped(block, label, entries):
            data = self._value(entry)
            if isinstance(data, str):
                self.problems.append((block, f"TIFF: {label} {data}"))
            else:
                found.append(TiffValue(entry.kind, entry.number, data))
        return found

    def _value(self, entry: _Entry) -> bytes | str:
        """Read one entry's value bytes exactly.

        Args:
            entry: The entry.

        Returns:
            The bytes, or why they were not recovered.
        """
        width = _TIFF_TYPE_SIZES.get(entry.kind)
        if width is None:
            return f"has unknown type {entry.kind}"
        size = width * entry.number
        if size <= len(entry.field):
            return entry.field[:size]
        (offset,) = struct.unpack(
            f"{self.endian}{'Q' if self.big else 'I'}", entry.field
        )
        if size > self.reader.left:
            return f"of {size} bytes exceeds the read budget"
        data = self.reader.read_at(offset, size)
        if len(data) < size:
            return f"declares {size} bytes at {offset}, only {len(data)} remain"
        return data

    def _capped(self, block: str, label: str, found: Sequence[_T]) -> list[_T]:
        """Keep at most :data:`MAX_COPIES` items, reporting the rest.

        Args:
            block: The block the problem belongs to.
            label: What the items are.
            found: The items.

        Returns:
            The items kept.
        """
        if len(found) > MAX_COPIES:
            detail = f"TIFF: {label} occurs {len(found)} times, {MAX_COPIES} read"
            self.problems.append((block, detail))
        return list(found[:MAX_COPIES])


def tiff_block_bytes(
    endian: str,
    directories: Mapping[str, Mapping[int, TiffValue]],
) -> bytes:
    """Write values as a small classic TIFF structure.

    Args:
        endian: The byte order the values are stored in.
        directories: Per directory name, one value per tag.

    Returns:
        A structure holding exactly these values, every offset inside it.
    """
    order = b"II" if endian == "<" else b"MM"
    ifd0 = dict(directories.get("IFD0", {}))
    names = [name for name in _SUB_DIRECTORIES if directories.get(name)]
    for name in names:
        ifd0[_SUB_DIRECTORIES[name]] = TiffValue(4, 1, b"\0\0\0\0")
    offset = 8 + _directory_size(ifd0)
    body = b""
    for name in names:
        ifd0[_SUB_DIRECTORIES[name]] = TiffValue(
            4, 1, struct.pack(f"{endian}I", offset + len(body))
        )
        body += _directory_bytes(endian, directories[name], offset + len(body))
    header = order + struct.pack(f"{endian}HI", 42, 8)
    return header + _directory_bytes(endian, ifd0, 8) + body


def _directory_size(values: Mapping[int, TiffValue]) -> int:
    """Size a directory and its values take in :func:`tiff_block_bytes`.

    Args:
        values: Its values.

    Returns:
        The size in bytes.
    """
    stored = sum(len(v.data) for v in values.values() if len(v.data) > 4)
    return 2 + 12 * len(values) + 4 + stored


def _directory_bytes(endian: str, values: Mapping[int, TiffValue], at: int) -> bytes:
    """Write one directory followed by the values its entries point to.

    Args:
        endian: Byte order.
        values: One value per tag.
        at: The directory's offset.

    Returns:
        Its bytes.
    """
    entries = bytearray(struct.pack(f"{endian}H", len(values)))
    stored = bytearray()
    start = at + 2 + 12 * len(values) + 4
    for tag, value in sorted(values.items()):
        entries += struct.pack(f"{endian}HHI", tag, value.kind, value.number)
        if len(value.data) <= 4:
            entries += value.data.ljust(4, b"\0")
        else:
            entries += struct.pack(f"{endian}I", start + len(stored))
            stored += value.data
    return bytes(entries + b"\0\0\0\0" + stored)


__all__ = [
    "IPTC_NAA",
    "MAKER_NOTE",
    "MAX_CHUNKS",
    "MAX_COPIES",
    "MAX_GAP",
    "MAX_GAPS",
    "MAX_SEGMENTS",
    "SCAN_BUDGET",
    "SHARED_BYTES",
    "TIFF_HEADS",
    "IimDataset",
    "JpegMetadata",
    "TiffBlock",
    "TiffDirectory",
    "TiffValue",
    "iim_datasets",
    "join_exif",
    "open_tiff",
    "read_tiff_block",
    "scan_chunks",
    "scan_jpeg",
    "tiff_block_bytes",
]
