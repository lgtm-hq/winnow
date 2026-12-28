"""The one place winnow opens an image file (#540).

:func:`open_image_file` makes HEIC files readable whatever was imported before,
and turns Pillow's refusal of an oversized image, which is neither an
:class:`OSError` nor a :class:`ValueError`, into :class:`ImageTooLargeError`.
Each caller maps that to its own documented result. Pillow's pixel limit is never
changed.

This module imports nothing else from winnow but its exceptions, so any package
can use it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from threading import Lock
from typing import Final

from loguru import logger
from PIL import Image, ImageFile

from winnow.exceptions import WinnowError


class ImageTooLargeError(WinnowError):
    """Raised when an image has more pixels than Pillow agrees to decode."""


_HEIF_LOCK: Final[Lock] = Lock()


def register_heif_decoder() -> bool:
    """Let Pillow open HEIF/HEIC files, once per process.

    ``pillow-heif`` is imported here, on first use, because it is optional and
    slow to load. Any failure to load it disables HEIF/HEIC only.

    Returns:
        ``True`` when HEIF/HEIC files can be decoded.
    """
    with _HEIF_LOCK:
        return _load_heif_decoder()


@cache
def _load_heif_decoder() -> bool:
    """Load ``pillow-heif`` and register it, if it works.

    It imports without an error when its compiled part is broken, and would then
    fail on every image Pillow is asked to open. So that part is called first.

    Returns:
        ``True`` when the decoder is registered.
    """
    try:
        import pillow_heif

        pillow_heif.libheif_info()
        pillow_heif.register_heif_opener()
    except Exception as exc:
        logger.debug("pillow-heif unavailable; HEIF/HEIC support disabled: {}", exc)
        return False
    return True


@contextmanager
def open_image_file(
    path: Path,
    *,
    load: bool = False,
) -> Iterator[ImageFile.ImageFile]:
    """Open an image file, and close it when the ``with`` block ends.

    Everything else Pillow raises while opening or decoding passes through, so a
    caller can still tell "not an image" (``UnidentifiedImageError``) apart. So
    does whatever is raised inside the ``with`` block.

    Args:
        path: Filesystem path to the image.
        load: Decode the pixels before yielding. A caller that needs them asks
            for it here, because an icon can hide its real size until then.

    Yields:
        The opened image.

    Raises:
        ImageTooLargeError: If the image is over Pillow's pixel limit.
    """
    register_heif_decoder()
    with ExitStack() as stack:
        try:
            image = stack.enter_context(Image.open(path))
            if load:
                image.load()
        except Image.DecompressionBombError as error:
            raise ImageTooLargeError(
                f"image is over the pixel limit: {error}",
                operation="open_image_file",
                file_path=path,
            ) from error
        yield image
