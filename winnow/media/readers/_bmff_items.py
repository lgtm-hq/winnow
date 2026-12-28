"""Choice of the EXIF items that belong to an ISO-BMFF image file (#559).

A HEIF may hold several images, each with its own EXIF. ``pitm`` names the
primary image, the one a viewer shows, and a ``cdsc`` reference in ``iref``
leads from an EXIF item to the images it describes (ISO/IEC 14496-12, 8.11).
Only EXIF that describes the primary image is the file's own.

Some writers leave the references out. When no EXIF item has one, or the
primary image is not known, a single EXIF item is kept. Several items may
belong to different images then, so none is read rather than a wrong one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple

from winnow.media.readers._bmff_boxes import Box, BoxWalk, uint

MAX_REFERENCES: Final[int] = 65536
"""Most images read from the ``cdsc`` references of EXIF items."""

EXIF: Final[bytes] = b"Exif"
"""Type of an EXIF item, and of JPEG XL's EXIF box."""

_NOT_IMAGES: Final[frozenset[bytes]] = frozenset({EXIF, b"mime", b"uri "})
_INFE_ID_BYTES: Final[dict[int, int]] = {2: 2, 3: 4}
"""Size of the item id in each ``infe`` version that names an item type."""

_ID_BYTES: Final[dict[int, int]] = {0: 2, 1: 4}
"""Size of an item id in each version of ``pitm`` and ``iref``."""


class _Item(NamedTuple):
    """One ``infe`` entry.

    Args:
        item: The item's id.
        kind: Its four-byte type.
        protected: Whether it is stored protected.
    """

    item: int
    kind: bytes
    protected: bool


def own_exif_items(walk: BoxWalk, found: Mapping[bytes, Box]) -> list[int]:
    """List the EXIF items that describe a file's primary image.

    Args:
        walk: The file; receives the problems.
        found: The children of its ``meta`` box by type, ``iinf`` included.

    Returns:
        The id of each that can be read, in ``iinf`` order.
    """
    items = _items(walk, found[b"iinf"])
    exif = {entry.item: entry for entry in items if entry.kind == EXIF}
    if not exif:
        return []
    images = {entry.item for entry in items if entry.kind not in _NOT_IMAGES}
    own: list[int] = []
    for item in _describing_primary(walk, found, list(exif), images):
        if exif[item].protected:
            walk.note(f"EXIF item {item} is protected, which is not supported")
        else:
            own.append(item)
    return own


def _describing_primary(
    walk: BoxWalk,
    found: Mapping[bytes, Box],
    exif: list[int],
    images: set[int],
) -> list[int]:
    """Choose the EXIF items that describe the primary image.

    Args:
        walk: The file; receives the problems.
        found: The children of its ``meta`` box by type.
        exif: The ids of its EXIF items.
        images: The ids of its images.

    Returns:
        The chosen ids. When nothing says which image they describe, all if
        that leaves no doubt, otherwise none.
    """
    described = _described(walk, found.get(b"iref"), exif)
    if not described:
        return _only_if_certain(walk, exif, images)
    primary = _primary(walk, found.get(b"pitm"))
    if primary is None:
        return _only_if_certain(walk, exif, images)
    if primary not in images:
        walk.note(f"the pitm box names item {primary}, which is no image of this file")
    own: list[int] = []
    for item in exif:
        targets = described.get(item, set())
        if primary in targets:
            own.append(item)
        elif images.isdisjoint(targets):
            walk.note(f"EXIF item {item} describes no image of this file; not read")
    return own


def _only_if_certain(walk: BoxWalk, exif: list[int], images: set[int]) -> list[int]:
    """Keep EXIF items of unknown ownership unless they may be another image's.

    Args:
        walk: The file; receives the problem.
        exif: The ids of its EXIF items.
        images: The ids of its images.

    Returns:
        All ids when there is one item or at most one image, otherwise none.
    """
    if len(exif) == 1 or len(images) <= 1:
        return exif
    walk.note(
        f"{len(exif)} EXIF items, and nothing says which describes the primary"
        " image; none was read"
    )
    return []


def _items(walk: BoxWalk, iinf: Box) -> list[_Item]:
    """List a file's items.

    Args:
        walk: The file; receives the problems.
        iinf: The ``iinf`` box.

    Returns:
        Each entry that can be read, in order.
    """
    head = walk.payload(iinf, 8)
    start = 6 if head[:1] == b"\0" else 8
    if len(head) < start:
        walk.note("the iinf box is cut short")
        return []
    declared, held = uint(head[4:start]), 0
    items: list[_Item] = []
    for box in walk.boxes(iinf.start + start, iinf.end):
        if box.kind == b"infe":
            held += 1
            entry = _item(walk, box)
            if entry is not None:
                items.append(entry)
    if held != declared:
        walk.note(f"the iinf box declares {declared} items and holds {held}")
    return items


def _item(walk: BoxWalk, infe: Box) -> _Item | None:
    """Read one ``infe`` entry.

    Args:
        walk: The file; receives the problems.
        infe: The box.

    Returns:
        The entry; ``None`` when it cannot be read.
    """
    head = walk.payload(infe, 14)
    width = _INFE_ID_BYTES.get(head[0]) if head else 0
    if width is None:
        walk.note(f"infe version {head[0]} is not supported")
        return None
    body = head[4:]
    if not width or len(body) < width + 6:
        walk.note(f"the infe box at {infe.start} is cut short")
        return None
    kind = body[width + 2 : width + 6]
    return _Item(uint(body[:width]), kind, any(body[width : width + 2]))


def _primary(walk: BoxWalk, pitm: Box | None) -> int | None:
    """Read which item is the primary image.

    Args:
        walk: The file; receives the problems.
        pitm: The ``pitm`` box, if any.

    Returns:
        Its id; ``None`` when the file does not say.
    """
    if pitm is None:
        walk.note("no pitm box says which image is the primary one")
        return None
    width = _id_bytes(walk, "pitm", pitm)
    if width is None:
        return None
    data = walk.payload(pitm, 4 + width)
    if len(data) < 4 + width:
        walk.note("the pitm box is cut short")
        return None
    return uint(data[4:])


def _described(
    walk: BoxWalk,
    iref: Box | None,
    exif: list[int],
) -> dict[int, set[int]]:
    """Read which images the EXIF items describe.

    Args:
        walk: The file; receives the problems.
        iref: The ``iref`` box, if any.
        exif: The ids of the EXIF items.

    Returns:
        ``EXIF item -> images`` for each item with a ``cdsc`` reference.
    """
    width = None if iref is None else _id_bytes(walk, "iref", iref)
    if iref is None or width is None:
        return {}
    wanted, left = set(exif), MAX_REFERENCES
    found: dict[int, set[int]] = {}
    for box in walk.boxes(iref.start + 4, iref.end):
        if box.kind != b"cdsc":
            continue
        head = walk.payload(box, width + 2)
        if len(head) < width + 2:
            walk.note(f"the cdsc reference at {box.start} is cut short")
            continue
        item, count = uint(head[:width]), uint(head[width:])
        if item not in wanted:
            continue
        if count > left:
            walk.note(f"EXIF items describe more than {MAX_REFERENCES} images")
            count = left
        left -= count
        data = walk.payload(box, width + 2 + count * width)[width + 2 :]
        if len(data) < count * width:
            walk.note(f"the cdsc reference of EXIF item {item} is cut short")
        held = range(0, len(data) - width + 1, width)
        images = {uint(data[at : at + width]) for at in held}
        if images:
            found.setdefault(item, set()).update(images)
    return found


def _id_bytes(walk: BoxWalk, name: str, box: Box) -> int | None:
    """Read how wide the item ids of a ``pitm`` or ``iref`` box are.

    Args:
        walk: The file; receives the problems.
        name: The box's type, for the problem text.
        box: The box.

    Returns:
        The size of an id; ``None`` when the box cannot be read.
    """
    head = walk.payload(box, 4)
    if len(head) < 4:
        walk.note(f"the {name} box is cut short")
        return None
    width = _ID_BYTES.get(head[0])
    if width is None:
        walk.note(f"{name} version {head[0]} is not supported")
    return width


__all__ = ["EXIF", "MAX_REFERENCES", "own_exif_items"]
