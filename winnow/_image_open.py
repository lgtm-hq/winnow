"""The one place winnow opens an image file (#540).

:func:`open_image_file` makes HEIC files readable whatever was imported before.
Pillow and its plugins report most bad files as an :class:`OSError` or a
:class:`ValueError`, but not all: an oversized image and a failing decoder raise
other types. Those become :class:`ImageReadError`, so one file cannot stop a
batch. Each caller maps it to its own documented result. Pillow's pixel limit is
never changed.

This module imports nothing else from winnow but its exceptions, so any package
can use it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from typing import Final

from loguru import logger
from PIL import Image, ImageFile

from winnow.exceptions import WinnowError


class ImageReadError(WinnowError):
    """Raised when an image is over the pixel limit or its decoder fails."""


_UNREPORTED: Final[Iterator[bool]] = iter((True,))
"""Yields ``True`` once, so that a missing decoder is logged once."""


def register_heif_decoder() -> bool:
    """Let Pillow open HEIF/HEIC files.

    ``pillow-heif`` is imported here, on first use, because it is optional and
    slow to load. Any failure to load it disables HEIF/HEIC only.

    No lock is held: threads that arrive together may each register the decoder,
    which is harmless, while a lock could block a forked process or a log sink
    that calls back.

    Returns:
        ``True`` when HEIF/HEIC files can be decoded.
    """
    failure = _load_heif_decoder()
    if failure is not None and next(_UNREPORTED, False):
        logger.debug("pillow-heif unavailable; HEIF/HEIC support disabled: {}", failure)
    return failure is None


@cache
def _load_heif_decoder() -> str | None:
    """Load ``pillow-heif`` and register it, if it works.

    It imports without an error when its compiled part is broken, and registering
    it then leaves a handler that fails behind. So that part is called first.

    Pillow asks its handlers in the order they were added. Its own are all added
    first, so that this one only gets what they decline: it would also claim an
    AVIF that starts with the general ``mif1`` brand. A program that registered
    ``pillow-heif`` itself keeps its own order.

    Returns:
        Why the decoder cannot be used, or ``None`` when it is registered.
    """
    try:
        import pillow_heif

        pillow_heif.libheif_info()
        Image.init()
        pillow_heif.register_heif_opener()
    except MemoryError:
        raise  # Not cached, so the next image tries again.
    except Exception as exc:
        return repr(exc)
    return None


@contextmanager
def open_image_file(
    path: Path,
    *,
    load: bool = False,
) -> Iterator[ImageFile.ImageFile]:
    """Open an image file, and close it when the ``with`` block ends.

    An ``OSError`` or ``ValueError`` from opening or decoding passes through, so a
    caller can still tell "not an image" (``UnidentifiedImageError``) apart. So
    does a ``MemoryError``, which says nothing about the file, and whatever is
    raised inside the ``with`` block.

    Args:
        path: Filesystem path to the image.
        load: Decode the pixels before yielding. A caller that needs them asks
            for it here, because an icon can hide its real size until then.

    Yields:
        The opened image.

    Raises:
        ImageReadError: If the image is over Pillow's pixel limit, or opening or
            decoding it fails with anything not named above.
    """
    register_heif_decoder()
    with ExitStack() as stack:
        try:
            image = stack.enter_context(Image.open(path))
            if load:
                image.load()
        except (OSError, ValueError, MemoryError):
            raise
        except Exception as error:
            reason = (
                "image is over the pixel limit"
                if isinstance(error, Image.DecompressionBombError)
                else "image decoder failed"
            )
            raise ImageReadError(
                f"{reason}: {error!r}",
                operation="open_image_file",
                file_path=path,
            ) from error
        yield image
