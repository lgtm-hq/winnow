"""Bounded search for the EXIF of an ISO-BMFF image (#559).

HEIC, HEIF and AVIF keep EXIF as an *item* (ISO/IEC 14496-12, 8.11): the
file's ``meta`` box names it in ``iinf`` and says where its bytes are in
``iloc``; the bytes lie in ``mdat`` or in ``meta``'s own ``idat``, in one or
more extents. Only the primary image's EXIF is read
(:mod:`~winnow.media.readers._bmff_items`). A JPEG XL container keeps the same
bytes in a top-level ``Exif`` box (ISO/IEC 18181-2). :func:`scan_bmff` reads
both.

It is the only reader these files get besides Pillow: exifread follows a box
that declares no size forever. Here every box must lie in its parent and
move the walk forward, the boxes, items and extents visited are limited, and
all bytes read count against
:data:`~winnow.media.readers._segments.SCAN_BUDGET`. Damage, and anything
valid that is not supported, is named and never passed over.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import BinaryIO, Final, NamedTuple

from winnow.media.readers._bmff_boxes import (
    MAX_BOXES,
    MAX_PROBLEMS,
    Box,
    BoxWalk,
    uint,
)
from winnow.media.readers._bmff_items import EXIF, MAX_REFERENCES, own_exif_items
from winnow.media.readers._segments import MAX_COPIES, SCAN_BUDGET, _Budgeted

MAX_ITEMS: Final[int] = 65536
"""Most ``iloc`` entries walked."""

MAX_EXTENTS: Final[int] = 1024
"""Most extents read of one EXIF item."""

_EXIF_HEADER: Final[bytes] = b"Exif\x00\x00"
_JPEG_XL: Final[bytes] = b"JXL "
_FIRST_BOXES: Final[frozenset[bytes]] = frozenset(
    {
        *(b"ftyp", b"styp", b"meta", b"moov", b"moof", b"sidx", b"mdat"),
        *(b"free", b"skip", b"wide", b"pnot", b"uuid", _JPEG_XL),
    },
)
"""Box types an ISO-BMFF, QuickTime or JPEG XL file opens with."""

_FIELD_SIZES: Final[frozenset[int]] = frozenset({0, 4, 8})
"""Sizes ``iloc`` may declare for its offsets, lengths and indexes."""

_META_BOXES: Final[frozenset[bytes]] = frozenset(
    {b"iinf", b"iloc", b"idat", b"pitm", b"iref"},
)
"""Children of ``meta`` that say what the EXIF items are and where."""

_IN_FILE: Final[int] = 0
_IN_IDAT: Final[int] = 1


class _Location(NamedTuple):
    """Where ``iloc`` says an item's bytes are.

    Args:
        method: The construction method: 0 for file offsets, 1 for ``idat``.
        reference: The data reference; 0 is this file.
        extents: ``(offset, length)`` of each extent, base offset included.
        declared: How many extents it declares.
    """

    method: int
    reference: int
    extents: tuple[tuple[int, int], ...]
    declared: int


class _IlocLayout(NamedTuple):
    """How an ``iloc`` box encodes its items.

    Args:
        versioned: Whether items name a construction method (versions 1, 2).
        wide: Size of an item id, and of the item count.
        offset: Size of an extent's offset.
        length: Size of an extent's length.
        base: Size of an item's base offset.
        order: Size of an extent's index, which is not used.
    """

    versioned: bool
    wide: int
    offset: int
    length: int
    base: int
    order: int

    @property
    def fixed(self) -> int:
        """Return the size of an item without its extents.

        Returns:
            The size, from the id to the extent count.
        """
        return self.wide + 2 * self.versioned + 2 + self.base + 2

    @property
    def width(self) -> int:
        """Return the size of one extent.

        Returns:
            The size.
        """
        return self.order + self.offset + self.length

    def location(self, entry: bytes, extents: bytes) -> _Location:
        """Decode one item.

        Args:
            entry: Its bytes without the extents, complete.
            extents: Its extents, complete.

        Returns:
            Its location, with at most :data:`MAX_EXTENTS` extents.
        """
        reference_at = self.wide + 2 * self.versioned
        base_at = reference_at + 2
        base, declared = uint(entry[base_at:-2]), uint(entry[-2:])
        found: list[tuple[int, int]] = []
        for number in range(min(declared, MAX_EXTENTS)):
            start = number * self.width + self.order
            middle = start + self.offset
            offset = uint(extents[start:middle])
            length = uint(extents[middle : middle + self.length])
            found.append((base + offset, length))
        return _Location(
            method=uint(entry[self.wide : reference_at]) & 15,
            reference=uint(entry[reference_at:base_at]),
            extents=tuple(found),
            declared=declared,
        )


def _iloc_layout(data: bytes) -> _IlocLayout | str:
    """Read the start of an ``iloc`` box.

    Args:
        data: The box's payload.

    Returns:
        The layout, or why the box cannot be read.
    """
    version = data[0] if data else 0
    if version > 2:
        return f"iloc version {version} is not supported"
    wide = 4 if version == 2 else 2
    if len(data) < 6 + wide:
        return "the iloc box is cut short"
    index = data[5] & 15 if version else 0
    sizes = (data[4] >> 4, data[4] & 15, data[5] >> 4, index)
    if not _FIELD_SIZES.issuperset(sizes):
        return f"the iloc box declares field sizes {sizes}"
    return _IlocLayout(version > 0, wide, *sizes)


def is_bmff(head: bytes) -> bool:
    """Tell whether a file is made of ISO-BMFF boxes, whatever its brand.

    Args:
        head: The file's first eight bytes or more.

    Returns:
        ``True`` for HEIC, HEIF, AVIF, CR3, MP4, QuickTime and JPEG XL files.
    """
    return head[4:8] in _FIRST_BOXES


def scan_bmff(handle: BinaryIO) -> tuple[tuple[bytes, ...], tuple[str, ...]]:
    """Find every EXIF block of a JPEG XL, or of an ISO-BMFF file's primary image.

    Args:
        handle: The file.

    Returns:
        The TIFF structures in item order, and each reason EXIF may be
        missing or incomplete. An item cut short is returned as far as the
        file holds it. A sound image without EXIF gives neither, also when
        another image in the file has some.
    """
    scan = _BoxScan(_Budgeted(handle))
    needs_meta = True
    for box in scan.boxes(0, scan.reader.size):
        if box.kind == b"meta":
            scan.read_meta(box)
            scan.check_rest(box.end)
            needs_meta = False
            break
        if box.kind == _JPEG_XL:
            needs_meta = False
        elif box.kind == EXIF:
            scan.add_block("Exif box", scan.payload(box))
        elif box.kind == b"brob" and scan.payload(box, 4) == EXIF:
            scan.note("the Exif box is Brotli-compressed, which is not supported")
    if needs_meta:
        scan.note("no meta box was found; EXIF in other boxes, as in CR3, is not read")
    if scan.reader.exhausted:
        scan.note(f"scan stopped after {SCAN_BUDGET} bytes")
    return tuple(scan.blocks), tuple(scan.problems)


@dataclass(slots=True)
class _BoxScan(BoxWalk):
    """A bounded search of a file's boxes for EXIF.

    Args:
        blocks: The TIFF structures found.
    """

    blocks: list[bytes] = field(default_factory=list)

    def add_block(self, name: str, data: bytes) -> None:
        """Keep the TIFF structure of an EXIF item or box.

        Its first four bytes say how far after them the TIFF header is;
        ``Exif\\0\\0``, or a whole JPEG ``APP1`` header, may come between.

        Args:
            name: What holds it, for the problem text.
            data: Its bytes.
        """
        start = 4 + int.from_bytes(data[:4], "big")
        if start >= len(data):
            self.note(f"{name}: no TIFF header inside its {len(data)} bytes")
        elif len(self.blocks) >= MAX_COPIES:
            self.note(f"{name}: not read, {MAX_COPIES} EXIF blocks came before it")
        else:
            self.blocks.append(data[start:].removeprefix(_EXIF_HEADER))

    def check_rest(self, start: int) -> None:
        """Report a second ``meta`` box, which is not read.

        Damage after the first one matters only when that gave no EXIF: it
        may hide the box that has it.

        Args:
            start: Where the first ``meta`` box ends.
        """
        rest = BoxWalk(self.reader, visited=self.visited)
        if any(box.kind == b"meta" for box in rest.boxes(start, self.reader.size)):
            self.note("a second b'meta' box was not read")
        elif not self.blocks:
            for problem in rest.problems:
                self.note(problem)

    def read_meta(self, meta: Box) -> None:
        """Read the primary image's EXIF items from a ``meta`` box.

        Args:
            meta: The box; four bytes of version and flags open it.
        """
        found: dict[bytes, Box] = {}
        for box in self.boxes(meta.start + 4, meta.end):
            if box.kind in _META_BOXES:
                if box.kind in found:
                    self.note(f"a second {box.kind!r} box was not read")
                found.setdefault(box.kind, box)
        if b"iinf" not in found:
            self.note("the meta box has no iinf box, which names the EXIF item")
            return
        items = own_exif_items(self, found)
        if len(items) > MAX_COPIES:
            self.note(f"{len(items)} EXIF items, {MAX_COPIES} read")
        wanted = items[:MAX_COPIES]
        if not wanted:
            return
        places = self._locations(found[b"iloc"], wanted) if b"iloc" in found else {}
        for item in wanted:
            if item not in places:
                self.note(f"EXIF item {item} has no location")
                continue
            data = self._item(item, places[item], found.get(b"idat"))
            if data is not None:
                self.add_block(f"EXIF item {item}", data)

    def _locations(self, iloc: Box, wanted: Collection[int]) -> dict[int, _Location]:
        """Find items in ``iloc``.

        Other items' extents are stepped over without a loop: they may
        declare 65535 extents of no bytes at all.

        Args:
            iloc: The ``iloc`` box.
            wanted: The ids to find.

        Returns:
            ``id -> location`` of those it holds completely.
        """
        data = self.payload(iloc)
        layout = _iloc_layout(data)
        if isinstance(layout, str):
            self.note(layout)
            return {}
        at = 6 + layout.wide
        count = uint(data[6:at])
        places: dict[int, _Location] = {}
        for _ in range(min(count, MAX_ITEMS)):
            entry = data[at : at + layout.fixed]
            if len(entry) < layout.fixed:
                self.note(f"the iloc box ends before its {count} items do")
                break
            item = uint(entry[: layout.wide])
            first = at + layout.fixed
            at = first + uint(entry[-2:]) * layout.width
            if item not in wanted:
                continue
            if item in places:
                self.note(f"a second location of EXIF item {item} was not read")
            elif at > len(data):
                self.note(f"the iloc box ends inside EXIF item {item}")
            else:
                places[item] = layout.location(entry, data[first:at])
        if count > MAX_ITEMS:
            self.note(f"the iloc box declares {count} items, {MAX_ITEMS} were read")
        return places

    def _item(self, item: int, place: _Location, idat: Box | None) -> bytes | None:
        """Read an EXIF item's extents.

        Args:
            item: Its id.
            place: Where it is.
            idat: The ``idat`` box, if any.

        Returns:
            Its bytes up to the first missing one; ``None`` when they are
            kept in a way that is not supported.
        """
        name = f"EXIF item {item}"
        if place.method not in (_IN_FILE, _IN_IDAT):
            self.note(f"{name}: construction method {place.method} is not supported")
            return None
        if place.reference:
            self.note(f"{name}: data reference {place.reference} is not supported")
            return None
        low, high = 0, self.reader.size
        if place.method == _IN_IDAT:
            if idat is None:
                self.note(f"{name} is in an idat box, and there is none")
                return None
            low, high = idat.start, idat.end
        if place.declared > MAX_EXTENTS:
            self.note(f"{name} has {place.declared} extents, {MAX_EXTENTS} were read")
        parts: list[bytes] = []
        for offset, length in place.extents:
            start = low + offset
            part = self.reader.read_at(start, min(length, max(high - start, 0)))
            parts.append(part)
            if not length:
                self.note(f"{name} has an extent without a length")
            if len(part) < length:
                self.note(
                    f"{name} declares {length} bytes at {start},"
                    f" only {len(part)} were read"
                )
                break
        return b"".join(parts)


__all__ = [
    "MAX_BOXES",
    "MAX_EXTENTS",
    "MAX_ITEMS",
    "MAX_PROBLEMS",
    "MAX_REFERENCES",
    "is_bmff",
    "scan_bmff",
]
