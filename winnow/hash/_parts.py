"""Ordered, length-delimited evidence for content outside the displayed samples."""

from __future__ import annotations

import hashlib
import re
import struct
import zlib
from fractions import Fraction
from typing import IO

BLOCK = 256 * 1024
# Namespaces of further pictures, depth and 360 degree views, not mere words.
_SPATIAL = re.compile(rb"(?:depth|container|gimage|gpano|gaudio)\w*:\w", re.I)
# Captions, their checksum, copyright, address, XMP, resolution and thumbnails.
_CAPTIONS = {0x0404, 0x0425, 0x03ED, 0x0409, 0x040A, 0x040B, 0x040C, 0x0424}


class Unsupported(Exception):
    """The main picture cannot be verified under this profile."""


def require(condition: bool) -> None:
    """Refuse an ambiguous inventory or exhausted read budget."""
    if not condition:
        raise Unsupported


class Parts:
    """Record each additional component in order without retaining its bytes."""

    def __init__(self) -> None:
        self.fields: dict[str, str] = {}
        self.digest = hashlib.sha256()
        self.gain = False

    def add(self, kind: bytes, data: bytes) -> None:
        """Frame the kind and value separately to prevent ambiguous concatenation."""
        self.digest.update(struct.pack(">II", len(kind), len(data)))
        self.digest.update(kind)
        self.digest.update(data)

    def extent(
        self,
        fp: IO[bytes],
        kind: bytes,
        size: int,
        *,
        padding: bool = False,
        png: bytes = b"",
    ) -> bytes:
        """Stream a component or check a PNG chunk, returning its last block."""
        require(size >= 0)
        digest = hashlib.sha256()
        crc = zlib.crc32(png)
        block = b""
        nonzero = False
        while size:
            block = fp.read(min(size, BLOCK))
            require(bool(block))
            size -= len(block)
            if png:
                crc = zlib.crc32(block, crc)
            if kind:
                nonzero |= padding and block.count(0) != len(block)
                digest.update(block)
        if png and struct.pack(">I", crc) != fp.read(4):
            raise ValueError("damaged PNG")
        if kind and (not padding or nonzero):
            self.add(kind, digest.digest())
        return block

    def aspect(self, width: int, height: int) -> None:
        """Normalize ratios independently of their physical unit."""
        if width and height and width != height:
            self.fields["pixel_aspect"] = str(Fraction(width, height))

    def xmp(self, packet: bytes) -> None:
        """Keep packets describing other images or their interpretation."""
        gain = re.search(rb"gain.?map|hdrgm|21496", packet, re.I)
        if gain or _SPATIAL.search(packet):
            self.gain |= bool(gain)
            self.add(b"xmp", packet)

    def maker(self, note: bytes) -> None:
        """Keep the HDR strength in Apple's note. Editors rearrange the rest."""
        if not note.startswith(b"Apple iOS\0"):
            return
        order = "<" if note[12:14] == b"II" else ">"
        try:
            for i in range(struct.unpack_from(order + "H", note, 14)[0]):
                tag, _, _, pos = struct.unpack_from(order + "HHII", note, 16 + 12 * i)
                if tag in (0x21, 0x30):
                    value = struct.unpack_from(order + "ii", note, pos)
                    self.add(b"headroom", repr((tag, value)).encode())
        except struct.error:
            self.add(b"maker", note)

    def photoshop(self, data: bytes) -> None:
        """Keep Photoshop resources other than captions and thumbnails."""
        pos = len(b"Photoshop 3.0\0")
        while pos < len(data):
            name = pos + 7 + data[pos + 6] // 2 * 2 if pos + 6 < len(data) else pos
            tag, size = data[pos : pos + 6], data[name + 1 : name + 5]
            end = name + 5 + int.from_bytes(size, "big")
            if tag[:4] != b"8BIM" or len(size) < 4 or end > len(data):
                self.add(b"8BIM", data[pos:])
                return
            if int.from_bytes(tag[4:], "big") not in _CAPTIONS:
                self.add(tag, data[name + 5 : end])
            pos = end + (end - name - 5) % 2
