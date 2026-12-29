"""Open a file for reading without ever waiting for one that is no file."""

from __future__ import annotations

import os
import stat
from io import BufferedReader
from pathlib import Path

_FLAGS = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def open_regular(path: Path) -> BufferedReader:
    """Open a regular file. A pipe put in its place is refused, not waited for.

    The stream keeps the path as its name, which some decoders need.

    Raises:
        OSError: If the file cannot be opened or is not a regular file.
    """
    stream = open(path, "rb", opener=lambda name, flags: os.open(name, flags | _FLAGS))
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        stream.close()
        raise OSError(f"not a regular file: {path}")
    return stream
