"""The one place winnow opens an image file (#540).

:func:`open_image_file` makes HEIC files readable whatever was imported before.
Pillow and its plugins report most bad files as an :class:`OSError` or a
:class:`ValueError`, but not all: an oversized image and a failing decoder raise
other types. Those become :class:`ImageReadError`, so one file cannot stop a
batch. Each caller maps it to its own documented result. Pillow's pixel limit is
never changed.

:func:`read_exif` reads the EXIF of an opened image and survives damage to it.

This module imports nothing else from winnow but its exceptions, so any package
can use it.
"""

from __future__ import annotations

import errno
import os
import stat
import struct
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from typing import Final

from loguru import logger
from PIL import Image, ImageFile, PngImagePlugin, TiffImagePlugin, TiffTags

from winnow.exceptions import WinnowError


class ImageReadError(WinnowError):
    """Raised when an image is over the pixel limit or its decoder fails."""


EXIF_READ_ERRORS: Final[tuple[type[Exception], ...]] = (
    OSError,
    ValueError,
    SyntaxError,
    KeyError,
    TypeError,
    OverflowError,
    struct.error,
)
"""What Pillow raises for damaged EXIF. ``MemoryError`` is not about the file.

An ``OSError`` can also come from the disk, so whoever catches these hands the error
to :func:`report_damaged_exif`, which raises it again if it does.
"""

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
        Image.preinit()  # Common formats first; ``init`` adds the others.
        Image.init()
        pillow_heif.register_heif_opener()
    except MemoryError:
        raise  # Not cached, so the next image tries again.
    except Exception as exc:
        return repr(exc)
    return None


def png_cicp(image: Image.Image) -> bytes | None:
    """Recover the PNG colour declaration Pillow discards before closing the file.

    Inspect only chunk headers before the palette or pixels. Pillow already read
    those chunks and checked their CRCs. Never reopen the file.
    """
    value = image.info.get("cICP")
    if isinstance(value, bytes):
        return value
    if not isinstance(image, PngImagePlugin.PngImageFile) or image.fp is None:
        return None
    fp = image.fp
    position = fp.tell()
    try:
        fp.seek(33)  # signature and IHDR
        while True:
            header = fp.read(8)
            if len(header) != 8 or header[4:] in (b"PLTE", b"IDAT", b"IEND"):
                return None
            size = int.from_bytes(header[:4], "big")
            if header[4:] == b"cICP":
                # Keep the declaration on the decoded image for later consumers.
                value = fp.read(4) if size == 4 else b""
                image.info["cICP"] = value
                return value
            fp.seek(size + 4, 1)
    finally:
        fp.seek(position)


def holds_other_pictures(image: Image.Image) -> bool:
    """Tell whether an opened file holds more than the picture that is shown.

    Such as a brightness map, a depth plane or a second view. Pillow opens a JPEG
    with a brightness map as a plain one, but keeps the index of its pictures.
    """
    return getattr(image, "n_frames", 1) != 1 or any(
        image.info.get(key) for key in ("mp", "aux", "depth_images")
    )


def keep_metadata(image: Image.Image) -> None:
    """Read what Pillow loses or damages when it decodes the pixels.

    Call it on an opened picture before the first load.
    """
    _settle_tiff_metadata(image)
    png_cicp(image)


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
            if load:
                # A FIFO can replace a file even after the batch precheck.
                flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                fd = os.open(path, flags | getattr(os, "O_BINARY", 0))
                stream = stack.enter_context(os.fdopen(fd, "rb"))
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise OSError("not a regular file")
                image = stack.enter_context(Image.open(stream))
                keep_metadata(image)
                image.load()
                image.filename = str(path)
            else:
                image = stack.enter_context(Image.open(path))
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


def read_exif(image: Image.Image) -> Image.Exif:
    """Read an image's EXIF, or as much of it as is not damaged.

    Pillow keeps what it read before an error and returns that when asked again,
    without reading again. Damage is logged as one debug line.

    Args:
        image: Opened Pillow image.

    Returns:
        The EXIF; empty when there is none or its start is damaged.
    """
    try:
        return image.getexif()
    except EXIF_READ_ERRORS as error:
        report_damaged_exif(image, error)
    try:
        return image.getexif()
    except EXIF_READ_ERRORS as error:
        report_damaged_exif(image, error)
        return Image.Exif()


def report_damaged_exif(
    image: Image.Image,
    error: Exception,
    *,
    from_pointer: bool = False,
) -> None:
    """Log that part of an image's EXIF is left out, unless the disk is to blame.

    An ``OSError`` that Pillow raises itself has no ``errno``. One from the system
    has, and says nothing about the EXIF. The exception is ``EINVAL`` while following
    a pointer: that is what seeking to a damaged, impossible offset gives.

    Args:
        image: The image. Its file is named, or its format if it has none.
        error: One of :data:`EXIF_READ_ERRORS`, raised while reading the EXIF.
        from_pointer: The error came from reading the block a pointer names.

    Raises:
        OSError: The error itself, if reading the file failed.
    """
    damage = (None, errno.EINVAL) if from_pointer else (None,)
    if isinstance(error, OSError) and error.errno not in damage:
        raise error
    logger.debug("ignoring damaged EXIF in {}: {!r}", _source_name(image), error)


def _source_name(image: Image.Image) -> str:
    """Return what to call an image in a log line.

    Args:
        image: The image.

    Returns:
        Its file, or its format if it has none.
    """
    return str(getattr(image, "filename", "") or f"{image.format} image")


def _settle_tiff_metadata(image: Image.Image) -> None:
    """Read a TIFF's metadata before its pixels, and drop what is damaged.

    Pillow reads it at the end of decoding a TIFF, before it checks whether the
    decoder failed. An error there would pass for damaged pixels. Pillow reads it
    only once, so doing it here first costs nothing extra, and a failing decoder is
    still reported.

    Args:
        image: Opened image that is not decoded yet. Other formats are left alone.
    """
    if not isinstance(image, TiffImagePlugin.TiffImageFile):
        return
    xmp = image.info.get("xmp")
    if isinstance(xmp, str):
        # Stored as text, not bytes. Pillow decodes that as Latin-1 and then fails.
        image.info["xmp"] = xmp.encode("latin-1")
    elif xmp is not None and not isinstance(xmp, bytes):
        logger.debug("ignoring XMP stored as numbers in {}", _source_name(image))
        del image.info["xmp"]
    exif = read_exif(image)
    for pointer in TiffTags.TAGS_V2_GROUPS:
        if pointer not in exif:
            continue
        try:
            exif.get_ifd(pointer)
        except EXIF_READ_ERRORS as error:
            report_damaged_exif(image, error, from_pointer=True)
            del exif[pointer]
