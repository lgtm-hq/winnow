"""Bounded walk over the boxes of an ISO-BMFF file (#559).

Every box must lie in its parent and move the walk forward, the boxes visited
are limited, and all bytes read count against
:data:`~winnow.media.readers._segments.SCAN_BUDGET`.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Final, NamedTuple

from winnow.media.readers._segments import _Budgeted

MAX_BOXES: Final[int] = 65536
"""Most box headers read in one file, at all depths together."""

MAX_PROBLEMS: Final[int] = 16
"""Most problems named; a crafted file could otherwise fill a report."""


class Box(NamedTuple):
    """One box.

    Args:
        kind: Its four-byte type.
        start: Offset of its payload.
        end: Offset just past it, never past its parent's.
    """

    kind: bytes
    start: int
    end: int


@dataclass(slots=True)
class BoxWalk:
    """A bounded walk over a file's boxes.

    Args:
        reader: The file.
        problems: The damage seen and what is not supported.
        visited: Box headers read.
    """

    reader: _Budgeted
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

    def boxes(self, start: int, end: int) -> Iterator[Box]:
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
            yield Box(kind, start + header, stop)
            start = stop

    def payload(self, box: Box, limit: int | None = None) -> bytes:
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


def uint(data: bytes) -> int:
    """Read a big-endian unsigned integer of any size.

    Args:
        data: Its bytes; none read as 0.

    Returns:
        The integer.
    """
    return int.from_bytes(data, "big")


__all__ = ["MAX_BOXES", "MAX_PROBLEMS", "Box", "BoxWalk", "uint"]
