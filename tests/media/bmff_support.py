"""Builders for tiny hand-made ISO-BMFF and QuickTime files used in tests."""

from __future__ import annotations

import io
import random
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from winnow.media._detect import CANON_UUID, TRACK_BOX


def box(kind: bytes, payload: bytes = b"") -> bytes:
    """Build a box with a 32-bit size.

    Args:
        kind: Four-byte box type.
        payload: Box payload.

    Returns:
        The encoded box.
    """
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def large_box(kind: bytes, payload: bytes = b"") -> bytes:
    """Build a box with a 64-bit (extended) size.

    Args:
        kind: Four-byte box type.
        payload: Box payload.

    Returns:
        The encoded box.
    """
    return struct.pack(">I", 1) + kind + struct.pack(">Q", 16 + len(payload)) + payload


def brands(names: Sequence[str]) -> bytes:
    """Encode brands, four bytes each.

    Args:
        names: Brands, spaces included.

    Returns:
        The concatenated brand bytes.

    Raises:
        ValueError: If a brand is not four bytes long.
    """
    encoded = b"".join(name.encode("latin-1") for name in names)
    if len(encoded) % 4:
        raise ValueError(f"brands must be four bytes each: {list(names)!r}")
    return encoded


def ftyp(major: str, compatible: Sequence[str] = ()) -> bytes:
    """Build an ``ftyp`` box.

    Args:
        major: Major brand.
        compatible: Compatible brands in order.

    Returns:
        The encoded box.
    """
    return box(b"ftyp", brands([major]) + b"\x00\x00\x00\x00" + brands(compatible))


def hdlr(handler: str) -> bytes:
    """Build an ``hdlr`` box for ``handler``.

    Args:
        handler: Handler type such as ``"vide"`` or ``"soun"``.

    Returns:
        The encoded box.
    """
    payload = b"\x00" * 8 + brands([handler]) + b"\x00" * 12 + b"\x00"
    return box(b"hdlr", payload)


def track(handler: str) -> bytes:
    """Build a track box holding ``mdia/hdlr``.

    Args:
        handler: Handler type.

    Returns:
        The encoded box.
    """
    return box(TRACK_BOX, box(b"tkhd", b"\x00" * 8) + box(b"mdia", hdlr(handler)))


def canon_uuid(profile: bytes) -> bytes:
    """Build Canon's ``moov/uuid`` box holding a ``CNCV`` profile.

    Args:
        profile: ``CNCV`` payload, such as ``b"CanonCR3_001/00.09.00/00.00.00"``.

    Returns:
        The encoded box.
    """
    return box(b"uuid", CANON_UUID + box(b"CNCV", profile) + box(b"CCTP", b"\x00" * 8))


def moov(handlers: Sequence[str] = ("vide",), *, extra: bytes = b"") -> bytes:
    """Build a ``moov`` with one track per handler.

    Args:
        handlers: Handler type of each track, in order.
        extra: Further child boxes placed before the tracks.

    Returns:
        The encoded box.
    """
    body = box(b"mvhd", b"\x00" * 16) + extra
    body += b"".join(track(handler) for handler in handlers)
    return box(b"moov", body)


def write_ftyp(
    path: Path,
    major: str,
    compatible: Sequence[str],
    tracks: Sequence[str] | None = ("vide",),
) -> Path:
    """Write ``ftyp`` plus a minimal ``moov/trak/mdia/hdlr`` to ``path``.

    Args:
        path: Destination file.
        major: Major brand.
        compatible: Compatible brands.
        tracks: Handler of each track; ``None`` writes no ``moov``.

    Returns:
        ``path``.
    """
    data = ftyp(major, compatible)
    if tracks is not None:
        data += moov(tracks)
    data += box(b"mdat", b"\x00" * 16)
    path.write_bytes(data)
    return path


@dataclass(frozen=True)
class Heic:
    """A hand-made HEIC that holds an EXIF item and no picture.

    Nothing can decode it, so every reader takes its fallback path.

    Args:
        item: The EXIF item: four bytes of TIFF header offset, then its data.
        item_id: Its id.
        infe_version: 2 for 16-bit item ids, 3 for 32-bit ones.
        iloc_version: 0 to 2.
        method: Construction method: 0 puts the item in ``mdat``, 1 in ``idat``.
        reference: Its data reference index.
        protection: Its protection index.
        extents: How many pieces it is split into, stored last piece first.
        field_size: Size of the offset, length, base offset and, where the
            version has one, index fields: 4 or 8.
        base: Part of each offset stored as the base offset.
        brand: The major brand.
    """

    item: bytes
    item_id: int = 2
    infe_version: int = 2
    iloc_version: int = 0
    method: int = 0
    reference: int = 0
    protection: int = 0
    extents: int = 1
    field_size: int = 4
    base: int = 0
    brand: str = "heic"

    def build(self) -> bytes:
        """Encode the file.

        Returns:
            Its bytes.
        """
        head = ftyp(self.brand, ("mif1", "heic"))
        start = 0
        if self.method == 0:
            start = len(head) + len(self._meta(0)) + 8
        data = head + self._meta(start)
        return data if self.method == 1 else data + box(b"mdat", self._stored())

    def _pieces(self) -> list[bytes]:
        """Split the item into its extents.

        Returns:
            The pieces, in item order.
        """
        size = -(-len(self.item) // self.extents)
        return [self.item[n * size : (n + 1) * size] for n in range(self.extents)]

    def _stored(self) -> bytes:
        """Lay the pieces out, last first.

        Returns:
            The bytes.
        """
        return b"".join(reversed(self._pieces()))

    def _number(self, value: int) -> bytes:
        """Encode an ``iloc`` offset, length or index.

        Args:
            value: The number.

        Returns:
            Its bytes.
        """
        return value.to_bytes(self.field_size, "big")

    def _iloc(self, start: int) -> bytes:
        """Build the ``iloc`` box: a picture item without extents, then EXIF.

        Args:
            start: Where the pieces begin.

        Returns:
            The encoded box.
        """
        wide = 4 if self.iloc_version == 2 else 2
        method = struct.pack(">H", self.method) if self.iloc_version else b""
        size = self.field_size
        body = bytes([self.iloc_version, 0, 0, 0, size << 4 | size])
        body += bytes([size << 4 | (size if self.iloc_version else 0)])
        body += (2).to_bytes(wide, "big")
        body += (1).to_bytes(wide, "big") + bytes(len(method) + 2) + self._number(0)
        body += b"\0\0"
        body += self.item_id.to_bytes(wide, "big") + method
        body += struct.pack(">H", self.reference) + self._number(self.base)
        body += struct.pack(">H", self.extents)
        at = start + len(self.item)
        for number, piece in enumerate(self._pieces()):
            at -= len(piece)
            if self.iloc_version:
                body += self._number(number)
            body += self._number(at - self.base if start else at)
            body += self._number(len(piece))
        return box(b"iloc", body)

    def _meta(self, start: int) -> bytes:
        """Build the ``meta`` box.

        Args:
            start: Where the pieces begin, in the file or in ``idat``.

        Returns:
            The encoded box.
        """
        entries = b""
        for item_id, kind in ((1, b"hvc1"), (self.item_id, b"Exif")):
            wide = 4 if self.infe_version == 3 else 2
            protection = self.protection if kind == b"Exif" else 0
            entries += box(
                b"infe",
                bytes([self.infe_version, 0, 0, 0])
                + item_id.to_bytes(wide, "big")
                + struct.pack(">H", protection)
                + kind
                + b"\0",
            )
        body = b"\0" * 4 + hdlr("pict") + self._iloc(start)
        body += box(b"iinf", struct.pack(">IH", 0, 2) + entries)
        return box(
            b"meta", body + (box(b"idat", self._stored()) if self.method else b"")
        )


def looping_heic(item: bytes) -> bytes:
    """Build a HEIC whose ``hdlr`` box declares a 64-bit size of 0 (#559).

    exifread follows such a box to its own start, again and again.

    Args:
        item: The EXIF item.

    Returns:
        The file.
    """
    data = Heic(item).build()
    at = data.index(b"hdlr") - 4
    return data[:at] + struct.pack(">I", 1) + data[at + 4 :]


def two_image_heif(first: bytes, second: bytes, *, primary: int) -> bytes:
    """Encode a real HEIF with two images, each with its own EXIF.

    The first is 64x64 pixels, the second 80x48. Needs pillow-heif's encoder.

    Args:
        first: EXIF of the first image.
        second: EXIF of the second image.
        primary: Position of the primary image, 0 or 1.

    Returns:
        The file.
    """
    import pillow_heif

    heif = pillow_heif.from_pillow(Image.new("RGB", (64, 64), "red"))
    heif.add_from_pillow(Image.new("RGB", (80, 48), "blue"))
    heif[0].info["exif"], heif[1].info["exif"] = first, second
    data = io.BytesIO()
    heif.save(data, primary_index=primary, quality=50)
    return data.getvalue()


def damaged(data: bytes, count: int, seed: int) -> Iterator[bytes]:
    """Damage a file in many ways: changed bytes, box sizes and cuts.

    Args:
        data: The healthy file.
        count: How many damaged copies to make.
        seed: Seed of the random choices.

    Yields:
        The copies.
    """
    rng = random.Random(seed)  # nosec B311 - repeatable test data, not a secret
    kinds = (b"ftyp", b"meta", b"hdlr", b"iinf", b"infe", b"iloc", b"mdat", b"Exif")
    linked = [kind for kind in (b"pitm", b"iref", b"cdsc") if kind in data]
    sizes = [data.index(kind) - 4 for kind in (*kinds, *linked)]
    for _ in range(count):
        copy = bytearray(data)
        for _ in range(rng.randint(1, 4)):
            copy[rng.randrange(len(copy))] = rng.choice(
                (0, 1, 0xFF, rng.randrange(256))
            )
        if rng.random() < 0.5:
            at = rng.choice(sizes)
            copy[at : at + 4] = struct.pack(
                ">I", rng.choice((0, 1, 2, 7, 8, 2**32 - 1))
            )
        if rng.random() < 0.25:
            del copy[rng.randrange(len(copy)) :]
        yield bytes(copy)
