"""Bounded search for the EXIF of an ISO-BMFF image (#559).

HEIC, HEIF and AVIF keep EXIF as an *item* (ISO/IEC 14496-12, 8.11): the
file's ``meta`` box names it in ``iinf`` and says where its bytes are in
``iloc``; the bytes lie in ``mdat`` or in ``meta``'s own ``idat``, in one or
more extents. A JPEG XL container keeps the same bytes in a top-level
``Exif`` box (ISO/IEC 18181-2). :func:`scan_bmff` reads both.

It is the only reader these files get besides Pillow: exifread follows a box
that declares no size forever. Here every box must lie in its parent and
move the walk forward, the boxes, items and extents visited are limited, and
all bytes read count against
:data:`~winnow.media.readers._segments.SCAN_BUDGET`. Damage, and anything
valid that is not supported, is named and never passed over.
"""

from __future__ import annotations

import struct
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from typing import BinaryIO, Final, NamedTuple

from winnow.media.readers._segments import MAX_COPIES, SCAN_BUDGET, _Budgeted

MAX_BOXES: Final[int] = 65536
"""Most box headers read in one file, at all depths together."""

MAX_ITEMS: Final[int] = 65536
"""Most ``iloc`` entries walked."""

MAX_EXTENTS: Final[int] = 1024
"""Most extents read of one EXIF item."""

MAX_PROBLEMS: Final[int] = 16
"""Most problems named; a crafted file could otherwise fill a report."""

_EXIF: Final[bytes] = b"Exif"
_EXIF_HEADER: Final[bytes] = b"Exif\x00\x00"
_JPEG_XL: Final[bytes] = b"JXL "
_FIRST_BOXES: Final[frozenset[bytes]] = frozenset(
    {
        *(b"ftyp", b"styp", b"meta", b"moov", b"moof", b"sidx", b"mdat"),
        *(b"free", b"skip", b"wide", b"pnot", b"uuid", _JPEG_XL),
    },
)
"""Box types an ISO-BMFF, QuickTime or JPEG XL file opens with."""

_ITEM_ID_BYTES: Final[dict[int, int]] = {2: 2, 3: 4}
"""Size of the item id in each ``infe`` version that names an item type."""

_FIELD_SIZES: Final[frozenset[int]] = frozenset({0, 4, 8})
"""Sizes ``iloc`` may declare for its offsets, lengths and indexes."""

_IN_FILE: Final[int] = 0
_IN_IDAT: Final[int] = 1


class _Box(NamedTuple):
    """One box.

    Args:
        kind: Its four-byte type.
        start: Offset of its payload.
        end: Offset just past it, never past its parent's.
    """

    kind: bytes
    start: int
    end: int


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
        base, declared = _uint(entry[base_at:-2]), _uint(entry[-2:])
        found: list[tuple[int, int]] = []
        for number in range(min(declared, MAX_EXTENTS)):
            start = number * self.width + self.order
            middle = start + self.offset
            offset = _uint(extents[start:middle])
            length = _uint(extents[middle : middle + self.length])
            found.append((base + offset, length))
        return _Location(
            method=_uint(entry[self.wide : reference_at]) & 15,
            reference=_uint(entry[reference_at:base_at]),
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
    """Find every EXIF block of an ISO-BMFF or JPEG XL image.

    Args:
        handle: The file.

    Returns:
        The TIFF structures in item order, and each reason EXIF may be
        missing or incomplete. An item cut short is returned as far as the
        file holds it. A sound image without EXIF gives neither.
    """
    scan = _BoxScan(_Budgeted(handle))
    needs_meta = True
    for box in scan.boxes(0, scan.reader.size):
        if box.kind == b"meta":
            scan.read_meta(box)
            needs_meta = False
            break
        if box.kind == _JPEG_XL:
            needs_meta = False
        elif box.kind == _EXIF:
            scan.add_block("Exif box", scan.payload(box))
        elif box.kind == b"brob" and scan.payload(box, 4) == _EXIF:
            scan.note("the Exif box is Brotli-compressed, which is not supported")
    if needs_meta:
        scan.note("no meta box was found; EXIF in other boxes, as in CR3, is not read")
    if scan.reader.exhausted:
        scan.note(f"scan stopped after {SCAN_BUDGET} bytes")
    return tuple(scan.blocks), tuple(scan.problems)


@dataclass(slots=True)
class _BoxScan:
    """A bounded walk over a file's boxes.

    Args:
        reader: The file.
        blocks: The TIFF structures found.
        problems: The damage seen and what is not supported.
        visited: Box headers read.
    """

    reader: _Budgeted
    blocks: list[bytes] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    visited: int = 0

    def note(self, problem: str) -> None:
        """Record a problem, up to :data:`MAX_PROBLEMS`.

        Args:
            problem: What is wrong.
        """
        if len(self.problems) < MAX_PROBLEMS:
            self.problems.append(problem)
        elif len(self.problems) == MAX_PROBLEMS:
            self.problems.append("further problems are not listed")

    def boxes(self, start: int, end: int) -> Iterator[_Box]:
        """Walk the boxes of a parent, up to the first that has no valid size.

        Args:
            start: Offset of the first box.
            end: Offset the boxes may not pass.

        Yields:
            Each box; one that runs past its parent is cut there and noted.
        """
        while start < end:
            if self.visited >= MAX_BOXES:
                self.note(f"scan stopped after {MAX_BOXES} boxes")
                return
            self.visited += 1
            head = self.reader.read_at(start, min(16, end - start))
            if len(head) < 8:
                self.note(f"box header at {start} cut short")
                return
            size, kind = struct.unpack(">I4s", head[:8])
            header = 8
            if size == 1:
                size, header = int.from_bytes(head[8:], "big"), 16
            elif size == 0:
                size = end - start
            if size < header or len(head) < header:
                self.note(f"box {kind!r} at {start} declares no valid size")
                return
            if size > end - start:
                self.note(f"box {kind!r} at {start} runs past the end of its parent")
            stop = min(start + size, end)
            yield _Box(kind, start + header, stop)
            start = stop

    def payload(self, box: _Box, limit: int | None = None) -> bytes:
        """Read a box's payload within the budget.

        Args:
            box: The box.
            limit: Most bytes to read; all when ``None``.

        Returns:
            The bytes.
        """
        size = box.end - box.start
        return self.reader.read_at(
            box.start, size if limit is None else min(size, limit)
        )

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

    def read_meta(self, meta: _Box) -> None:
        """Read the EXIF items a ``meta`` box describes.

        Args:
            meta: The box; four bytes of version and flags open it.
        """
        found: dict[bytes, _Box] = {}
        for box in self.boxes(meta.start + 4, meta.end):
            if box.kind in (b"iinf", b"iloc", b"idat"):
                if box.kind in found:
                    self.note(f"a second {box.kind!r} box was not read")
                found.setdefault(box.kind, box)
        if b"iinf" not in found:
            self.note("the meta box has no iinf box, which names the EXIF item")
            return
        items = self._exif_items(found[b"iinf"])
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

    def _exif_items(self, iinf: _Box) -> list[int]:
        """List the ids of the items of type ``Exif``.

        Args:
            iinf: The ``iinf`` box.

        Returns:
            Each different id, in order.
        """
        head = self.payload(iinf, 8)
        start = 6 if head[:1] == b"\0" else 8
        if len(head) < start:
            self.note("the iinf box is cut short")
            return []
        declared, held = int.from_bytes(head[4:start], "big"), 0
        items: dict[int, None] = {}
        for box in self.boxes(iinf.start + start, iinf.end):
            if box.kind == b"infe":
                held += 1
                item = self._exif_item(box)
                if item is not None:
                    items[item] = None
        if held != declared:
            self.note(f"the iinf box declares {declared} items and holds {held}")
        return list(items)

    def _exif_item(self, infe: _Box) -> int | None:
        """Read one ``infe`` entry.

        Args:
            infe: The box.

        Returns:
            The item's id when its type is ``Exif`` and it can be read.
        """
        head = self.payload(infe, 14)
        width = _ITEM_ID_BYTES.get(head[0]) if head else 0
        if width is None:
            self.note(f"infe version {head[0]} is not supported")
            return None
        body = head[4:]
        if not width or len(body) < width + 6:
            self.note(f"the infe box at {infe.start} is cut short")
            return None
        if body[width + 2 : width + 6] != _EXIF:
            return None
        item = int.from_bytes(body[:width], "big")
        if any(body[width : width + 2]):
            self.note(f"EXIF item {item} is protected, which is not supported")
            return None
        return item

    def _locations(self, iloc: _Box, wanted: Collection[int]) -> dict[int, _Location]:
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
        count = _uint(data[6:at])
        places: dict[int, _Location] = {}
        for _ in range(min(count, MAX_ITEMS)):
            entry = data[at : at + layout.fixed]
            if len(entry) < layout.fixed:
                self.note(f"the iloc box ends before its {count} items do")
                break
            item = _uint(entry[: layout.wide])
            first = at + layout.fixed
            at = first + _uint(entry[-2:]) * layout.width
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

    def _item(self, item: int, place: _Location, idat: _Box | None) -> bytes | None:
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


def _uint(data: bytes) -> int:
    """Read a big-endian unsigned integer of any size.

    Args:
        data: Its bytes; none read as 0.

    Returns:
        The integer.
    """
    return int.from_bytes(data, "big")


__all__ = [
    "MAX_BOXES",
    "MAX_EXTENTS",
    "MAX_ITEMS",
    "MAX_PROBLEMS",
    "is_bmff",
    "scan_bmff",
]
