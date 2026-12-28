"""EXIF tags under exifread's names, from winnow's own bounded reads (#564).

exifread has no limit on the work a file can ask of it: it reads a directory
again for every entry that points to it, and follows a damaged HEIC box forever
(#559). So it never receives a file here, or bytes taken from one.

- :func:`find_exif` finds the EXIF structures of an image in any container
  winnow can search.
- :func:`named_tags` reads the directories exifread would read, each once,
  writes the values of each into a small clean structure, and lets exifread name
  and render those.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import BinaryIO, Final

import exifread
from exifread.tags import IGNORE_TAGS
from exifread.tags.exif import INTEROP_TAGS

from winnow.media.readers._bmff import is_bmff, scan_bmff
from winnow.media.readers._segments import (
    MAX_COPIES,
    SHARED_BYTES,
    TIFF_HEADS,
    TiffValue,
    _Entry,
    _TiffWalk,
    open_tiff,
    scan_chunks,
    scan_jpeg,
    tiff_block_bytes,
)

MAX_PAGES: Final[int] = 1024
"""Most images of one TIFF structure whose tags are read."""

MAX_WORK: Final[int] = 256 * 1024
"""Most tags, and numbers in them, exifread decodes for one structure.

It reads each number of a tag on its own, about a microsecond each. A photo has
a few hundred, a scanned document a few hundred per page."""

_UNREAD_NUMBERS: Final[int] = 1000
"""exifread renders a tag of this many numbers or more as ``[]``, unread."""

_JPEG_HEAD: Final[bytes] = b"\xff\xd8"
_PNG_HEAD: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_EXIF_PREFIX: Final[re.Pattern[bytes]] = re.compile(rb"(?:Exif\x00\x00){1,2}")
_ASCII: Final[int] = 2
_WIDTHS: Final[Mapping[int, int]] = {
    **dict.fromkeys((1, _ASCII, 6, 7), 1),
    **dict.fromkeys((3, 8), 2),
    **dict.fromkeys((4, 9, 11, 13), 4),
    **dict.fromkeys((5, 10, 12), 8),
}
"""Bytes per value of each field type exifread knows."""

_UNITS: Final[Mapping[int, int]] = {5: 4, 10: 4}
"""Bytes of one number where a value holds two: the rationals."""

_FLOATS: Final[frozenset[int]] = frozenset({11, 12})
"""Field types exifread leaves out, not zero, when their bytes are missing."""

_EXIF_POINTER: Final[int] = 0x8769
_LINKED: Final[tuple[tuple[str, int], ...]] = (
    ("GPS", 0x8825),
    ("Interoperability", 0xA005),
)
"""Directories any image or ExifIFD may point to, and the tag that does."""

_POINTERS: Final[Mapping[int, str]] = {
    _EXIF_POINTER: "ExifOffset",
    0x8825: "GPSInfo",
    0xA005: "InteroperabilityOffset",
}

_Directory = tuple[str, Mapping[int, Sequence[_Entry]]]
"""exifread's name for a directory, and its entries."""


def find_exif(handle: BinaryIO) -> tuple[list[BinaryIO], list[str]]:
    """Find the EXIF structures of an image.

    Args:
        handle: The file.

    Returns:
        At most :data:`~winnow.media.readers._segments.MAX_COPIES` TIFF
        structures in file order, a PNG's own EXIF chunks before those in its
        text, and the damage seen on the way to them. The
        file itself when it is a TIFF; nothing for a container winnow cannot
        search. A damaged JPEG, PNG or WebP in which no EXIF was found gives no
        damage: nothing says it had any.
    """
    head = handle.read(12)
    found: tuple[bytes, ...] = ()
    problems: tuple[str, ...] = ()
    if is_bmff(head):
        found, problems = scan_bmff(handle)
    elif head[:4] in TIFF_HEADS:
        return [handle], []
    elif head.startswith(_JPEG_HEAD):
        metadata = scan_jpeg(handle, iptc=False)
        found, problems = metadata.exif, metadata.problems
    elif head.startswith(_PNG_HEAD) or (head[:4], head[8:]) == (b"RIFF", b"WEBP"):
        found, problems = scan_chunks(
            handle,
            keep_changed=True,
            standard_first=True,
        )
    damage = list(problems) if found or is_bmff(head) else []
    if len(found) > MAX_COPIES:
        damage.append(f"{len(found)} EXIF blocks, {MAX_COPIES} read")
    return [_structure(data) for data in found[:MAX_COPIES]], damage


def _structure(block: bytes) -> BinaryIO:
    """Open an EXIF block without its ``Exif\\0\\0`` header, if it has one.

    Args:
        block: The block.

    Returns:
        Its TIFF structure.
    """
    prefix = _EXIF_PREFIX.match(block)
    return io.BytesIO(block[prefix.end() :] if prefix else block)


def named_tags(structure: BinaryIO) -> tuple[dict[str, str], list[str]]:
    """Read the tags of a TIFF structure under the names exifread gives them.

    These are the tags of ``exifread.process_file(..., details=False)``: every
    image in the structure (``Image``, ``Thumbnail``, ``IFD 2`` and so on), the
    first one's ExifIFD (``EXIF``), and the GPS and interoperability directories.
    When a directory repeats a tag, the last copy counts, as in Pillow.

    Damage reads as it does with exifread, and is reported: text that runs past
    the structure is kept as far as it goes, and numbers that do read as zero.

    Args:
        structure: The structure: a TIFF file, or an EXIF block on its own.

    Returns:
        Tag name to rendered value, and the damage seen.
    """
    opened = open_tiff(structure, clip=True)
    if isinstance(opened, str):
        return {}, [opened]
    walk, first = opened
    copy = _TagCopy(walk)
    pages = copy.pages(first)
    # All of the first image comes first: the pages after it may use up the limits.
    primary = [next(pages)]
    exif = walk.pointers("ExifIFD", primary[0][1].get(_EXIF_POINTER, ()))
    if exif:
        primary.append(("EXIF", walk.entries("ExifIFD", exif[-1])))
    copy.render_linked(primary)
    copy.render_linked(list(pages))
    return copy.tags, [detail for _, detail in walk.problems]


@dataclass(slots=True)
class _TagCopy:
    """Copies directories for exifread and collects what it makes of them.

    Args:
        walk: Bounded reads of the structure.
        work: Tags and numbers copied so far.
        tags: Tag name to rendered value.
        linked: Offsets of the linked directories rendered so far.
    """

    walk: _TiffWalk
    work: int = 0
    tags: dict[str, str] = field(default_factory=dict)
    linked: set[tuple[str, int]] = field(default_factory=set)

    def pages(self, first: int) -> Iterator[_Directory]:
        """Read the directory of each image, each once and when it is asked for.

        Args:
            first: Offset of IFD0.

        Yields:
            exifread's name for each directory, and its entries; at least IFD0's.
        """
        seen: set[int] = set()
        offset = first
        while not seen or (offset and offset not in seen):
            number = len(seen)
            if number == MAX_PAGES:
                self._report(f"only the first {MAX_PAGES} images were read")
                return
            seen.add(offset)
            name = ("Image", "Thumbnail")[number] if number < 2 else f"IFD {number}"
            damage = len(self.walk.problems)
            entries = self.walk.entries(name, offset)
            damaged = len(self.walk.problems) > damage
            # Read now: the next offset follows the directory just read.
            offset = 0 if damaged else self._next_page()
            yield name, entries

    def render_linked(self, directories: Sequence[_Directory]) -> None:
        """Render directories, then the GPS and interoperability ones they name.

        Args:
            directories: The directories.
        """
        for name, entries in directories:
            self.render(name, entries)
        for name, tag in _LINKED:
            links = [link for _, found in directories for link in found.get(tag, ())]
            for offset in self.walk.pointers(name, links):
                if (name, offset) not in self.linked:
                    self.linked.add((name, offset))
                    self.render(name, self.walk.entries(name, offset))

    def render(self, name: str, entries: Mapping[int, Sequence[_Entry]]) -> None:
        """Render the tags of one directory.

        Args:
            name: exifread's name for it.
            entries: Its entries.
        """
        values: dict[int, TiffValue] = {}
        for tag, copies in entries.items():
            if tag in IGNORE_TAGS:
                continue
            if name != "GPS" and tag in _POINTERS:
                # Kept out of the copy, where exifread would follow it.
                offset = self.walk.pointer(copies[-1])
                if offset is not None:
                    self.tags[f"{name} {_POINTERS[tag]}"] = str(offset)
                continue
            if self.work > MAX_WORK:
                self._report(f"{name}: only {MAX_WORK} tags and numbers were read")
                break
            value = self._value(f"{name} tag 0x{tag:04X}", copies[-1])
            if value is not None:
                values[tag] = value
        if values:
            self._decode(name, values)

    def _decode(self, name: str, values: Mapping[int, TiffValue]) -> None:
        """Let exifread name and render values, from a clean structure of them.

        Args:
            name: Its name for their directory.
            values: The values.
        """
        directory, prefix = ("GPS", "GPS ") if name == "GPS" else ("IFD0", "Image ")
        clean = tiff_block_bytes(self.walk.endian, {directory: values})
        found = exifread.process_file(
            io.BytesIO(clean),
            details=False,
            extract_thumbnail=False,
        )
        for key, value in found.items():
            if not key.startswith(prefix):
                continue
            label = key.removeprefix(prefix)
            if name == "Interoperability":
                label = INTEROP_TAGS.get(value.tag, (label, None))[0]
            self.tags[f"{name} {label}"] = str(value)

    def _value(self, label: str, entry: _Entry) -> TiffValue | None:
        """Read the value exifread would show for an entry.

        Args:
            label: The tag, for the damage.
            entry: The entry.

        Returns:
            The value, without its bytes when exifread does not read them;
            ``None`` when its type is unknown.
        """
        width = _WIDTHS.get(entry.kind)
        if width is None:
            return None
        text = entry.kind == _ASCII
        if not text and entry.number >= _UNREAD_NUMBERS:
            self.work += 1
            return TiffValue(entry.kind, entry.number, b"")
        self.work += 1 if text else 1 + entry.number
        size = width * entry.number
        if size <= len(entry.field):
            return TiffValue(entry.kind, entry.number, entry.field[:size])
        reader = self.walk.reader
        offset = self.walk.number(entry.field)
        # A damaged length must not use up what the other tags may read.
        cut = offset + size > reader.size
        data = reader.read_at(offset, min(size, SHARED_BYTES) if cut else size)
        if len(data) < size:
            self._report(f"{label} declares {size} bytes, only {len(data)} were read")
            return _cut_value(entry, data, width)
        return TiffValue(entry.kind, entry.number, data)

    def _next_page(self) -> int:
        """Read the offset that follows the directory just read.

        Returns:
            The offset; 0 at the end of the chain or of the structure.
        """
        size = 8 if self.walk.big else 4
        data = self.walk.reader.read(size)
        return self.walk.number(data) if len(data) == size else 0

    def _report(self, detail: str) -> None:
        """Name damage, or a limit that was reached.

        Args:
            detail: What it is.
        """
        self.walk.problems.append(("EXIF", f"TIFF: {detail}"))


def _cut_value(entry: _Entry, data: bytes, width: int) -> TiffValue:
    """Give a value that is not all there the form exifread gives it.

    Args:
        entry: Its entry.
        data: The bytes that are there.
        width: Bytes per value of its type.

    Returns:
        Text and floats as far as they go; other numbers with zeros for those
        that are missing.
    """
    whole = data[: len(data) - len(data) % _UNITS.get(entry.kind, width)]
    if entry.kind == _ASCII or entry.kind in _FLOATS:
        return TiffValue(entry.kind, len(whole) // width, whole)
    return TiffValue(entry.kind, entry.number, whole.ljust(width * entry.number, b"\0"))


__all__ = ["MAX_PAGES", "MAX_WORK", "find_exif", "named_tags"]
