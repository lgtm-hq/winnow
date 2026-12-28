"""Read many damaged HEIC files; run by a test under a time limit (#559).

Usage: ``python -m tests.media.readers.read_damaged_heic DIRECTORY COUNT SEED``.
A reader that never returns can only be stopped from outside its process.
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from tests.media.bmff_support import Heic, damaged
from winnow.media import detect
from winnow.media.image import read_exif, read_maker_note_tags
from winnow.media.readers import ExifReader
from winnow.models.media import MediaType


def main(directory: Path, count: int, seed: int) -> None:
    """Read each damaged file through every path and print how many were read.

    Args:
        directory: Holds ``item.bin``, the healthy EXIF item; files go here.
        count: How many damaged files to read.
        seed: Seed of the damage.
    """
    logger.remove()
    healthy = Heic((directory / "item.bin").read_bytes()).build()
    path = directory / f"damaged-{seed}.heic"
    path.write_bytes(healthy)
    detection = detect(path).model_copy(update={"media_type": MediaType.IMAGE})
    done = 0
    for data in damaged(healthy, count, seed):
        path.write_bytes(data)
        ExifReader().read(path, detection=detection)
        read_exif(path)
        read_maker_note_tags(path)
        done += 1
    print(done)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
