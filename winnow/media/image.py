"""Image metadata extraction, EXIF parsing, and thumbnail generation.

Covers common raster formats (JPEG, PNG, WEBP, TIFF, GIF, BMP) plus HEIF/HEIC
when the optional ``pillow-heif`` codec can be loaded. RAW formats are handled on
a best-effort basis: when Pillow cannot decode the pixels, dimensions are
recovered from embedded EXIF tags where possible.

Capture dates are read through Pillow's ``Image.getexif()`` for every format
Pillow can open (including HEIF/HEIC via ``pillow-heif``); :func:`read_exif` is
only consulted for files Pillow cannot decode. Only the naive ``DateTimeOriginal`` /
``DateTime`` strings are read; the ``OffsetTimeOriginal`` timezone tag is not.

Apple MakerNote tags (which carry the Live Photo content identifier) are likewise
read from Pillow's EXIF first and parsed in-process; ``exifread`` is the fallback.

``exifread`` is never given a file made of ISO-BMFF boxes (HEIC, AVIF, CR3, JPEG
XL): it can follow a damaged box forever (#559). winnow's own bounded reader finds
the EXIF of those.
"""

from __future__ import annotations

import io
import struct
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

import exifread
from exifread.tags.exif import EXIF_TAGS, GPS_TAGS
from loguru import logger
from PIL import Image, UnidentifiedImageError

from winnow.exceptions import MediaError
from winnow.media._dates import parse_exif_datetime
from winnow.models.media import MediaMetadata

if TYPE_CHECKING:
    from winnow.media.readers._segments import TiffBlock

_HEIF_AVAILABLE: bool = False
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    _HEIF_AVAILABLE = True
except Exception as exc:  # noqa: BLE001 - optional codec, any failure degrades
    logger.debug("pillow-heif unavailable; HEIF/HEIC support disabled: {}", exc)

DEFAULT_THUMBNAIL_SIZE: Final[tuple[int, int]] = (256, 256)

_EXIF_WIDTH_TAGS: Final[tuple[str, ...]] = (
    "EXIF ExifImageWidth",
    "Image ImageWidth",
)
_EXIF_HEIGHT_TAGS: Final[tuple[str, ...]] = (
    "EXIF ExifImageLength",
    "Image ImageLength",
)
_EXIF_CAPTURED_AT_TAGS: Final[tuple[str, ...]] = (
    "EXIF DateTimeOriginal",
    "Image DateTime",
)
_EXIF_IFD_POINTER: Final[int] = 0x8769
_EXIF_TAG_DATETIME_ORIGINAL: Final[int] = 0x9003
_EXIF_TAG_DATETIME: Final[int] = 0x0132
_EXIF_TAG_MAKER_NOTE: Final[int] = 0x927C
_BINARY_OR_POINTER_TAGS: Final[frozenset[int]] = frozenset(
    {0x014A, 0x02BC, 0x8769, 0x8825, 0x9286, 0xA005, _EXIF_TAG_MAKER_NOTE},
)
"""Tags left out of :func:`read_exif` for ISO-BMFF files: directory offsets, which
mean nothing outside the file, and the blobs exifread skips."""

_BMFF_TAGS: Final[tuple[tuple[str, int], ...]] = (
    *(
        (directory, tag)
        for directory in ("IFD0", "ExifIFD")
        for tag in EXIF_TAGS
        if tag not in _BINARY_OR_POINTER_TAGS
    ),
    *(("GPS", tag) for tag in GPS_TAGS),
)
_MAX_NAMED_PROBLEMS: Final[int] = 16
_APPLE_MAKER_NOTE_SIGNATURE: Final[bytes] = b"Apple iOS\x00"
_APPLE_MAKER_NOTE_IFD_OFFSET: Final[int] = 14
_TIFF_TYPE_ASCII: Final[int] = 2
_TIFF_TYPE_UNDEFINED: Final[int] = 7
_TIFF_ENTRY_SIZE: Final[int] = 12
_TIFF_INLINE_VALUE_SIZE: Final[int] = 4
_EXIF_READ_ERRORS: Final[tuple[type[Exception], ...]] = (
    OSError,
    ValueError,
    SyntaxError,
    KeyError,
    TypeError,
)

_MODE_BIT_DEPTH: Final[dict[str, int]] = {
    "1": 1,
    "L": 8,
    "LA": 8,
    "La": 8,
    "P": 8,
    "PA": 8,
    "RGB": 8,
    "RGBX": 8,
    "RGBA": 8,
    "RGBa": 8,
    "CMYK": 8,
    "YCbCr": 8,
    "LAB": 8,
    "HSV": 8,
    "I;16": 16,
    "I;16L": 16,
    "I;16B": 16,
    "I;16N": 16,
    "I": 32,
    "F": 32,
}


def heif_supported() -> bool:
    """Report whether HEIF/HEIC decoding is available.

    Returns:
        ``True`` when the optional ``pillow-heif`` codec loaded successfully.
    """
    return _HEIF_AVAILABLE


def heif_encoding_supported() -> bool:
    """Report whether Pillow can save HEIF/HEIC files.

    ``pillow-heif`` may be built decoder-only, in which case
    :func:`heif_supported` is ``True`` but ``Image.save(format="HEIF")`` fails.

    Returns:
        ``True`` when a tiny in-memory HEIF encode succeeds.
    """
    if not _HEIF_AVAILABLE:
        return False
    try:
        Image.new("RGB", (2, 2)).save(io.BytesIO(), format="HEIF")
    except Exception:  # noqa: BLE001 - codec plugins may raise anything
        return False
    return True


def extract_image_metadata(path: Path) -> MediaMetadata:
    """Extract structural metadata from an image file.

    Args:
        path: Filesystem path to the image.

    Returns:
        Metadata populated with dimensions, format, color mode, bit depth,
        alpha presence, and the EXIF capture time when present. RAW files that
        Pillow cannot decode return partial metadata recovered from EXIF when
        available.

    Raises:
        MediaError: If the file is missing, unreadable, or cannot be decoded and
            has no usable EXIF fallback.
    """
    if not path.is_file():
        raise MediaError(
            "image file does not exist",
            operation="extract_image_metadata",
            file_path=path,
        )

    try:
        with Image.open(path) as image:
            width, height = image.size
            return MediaMetadata(
                width=width,
                height=height,
                image_format=image.format,
                color_mode=image.mode,
                bit_depth=_mode_bit_depth(image.mode),
                has_alpha=_mode_has_alpha(image=image),
                captured_at=_captured_at_from_pillow(image),
            )
    except UnidentifiedImageError:
        logger.debug("Pillow could not identify {}; trying EXIF fallback", path)
        return _metadata_from_exif(path=path, tags=read_exif(path))
    except (OSError, ValueError) as exc:
        raise MediaError(
            "failed to read image",
            operation="extract_image_metadata",
            file_path=path,
        ) from exc


def read_exif(path: Path) -> dict[str, str]:
    """Read EXIF tags from an image file.

    Thumbnail and MakerNote binary blobs are skipped to keep the result
    JSON-friendly. Failures degrade to an empty mapping rather than raising, so
    callers can treat missing EXIF as a normal, expected outcome.

    HEIC, AVIF and JPEG XL: the tags exifread knows by name in IFD0, the ExifIFD
    and the GPS directory of the primary image's first EXIF item, found by
    winnow's bounded reader. EXIF that is damaged there is logged as a warning.

    Args:
        path: Filesystem path to the image.

    Returns:
        Mapping of EXIF tag name to its stringified value. Empty when the file
        has no EXIF or cannot be parsed.
    """
    try:
        blocks = _bmff_blocks(path, _BMFF_TAGS)
        if blocks is None:
            with path.open("rb") as handle:
                tags = exifread.process_file(handle, details=False)
        else:
            tags = _named_tags(blocks)
    except Exception as exc:  # noqa: BLE001 - exifread may raise struct.error etc.
        logger.debug("EXIF read failed for {}: {}", path, exc)
        return {}

    return {
        name: str(value)
        for name, value in tags.items()
        if name != "JPEGThumbnail" and not name.startswith("MakerNote")
    }


def _bmff_blocks(
    path: Path,
    wanted: Sequence[tuple[str, int]],
) -> list[TiffBlock] | None:
    """Read tags from the EXIF items of a file made of ISO-BMFF boxes.

    Logs a warning when EXIF is damaged or kept in a way that is not supported.

    Args:
        path: Filesystem path to the image.
        wanted: ``(directory name, tag)`` pairs to read.

    Returns:
        One block per EXIF item; ``None`` when the file is not made of boxes.
    """
    # Imported here because the readers package itself imports this module.
    from winnow.media.readers._bmff import is_bmff, scan_bmff
    from winnow.media.readers._segments import read_tiff_block

    with path.open("rb") as handle:
        if not is_bmff(handle.read(8)):
            return None
        found, problems = scan_bmff(handle)
    blocks = [read_tiff_block(io.BytesIO(data), wanted) for data in found]
    damage = [*problems, *(detail for block in blocks for _, detail in block.problems)]
    if damage:
        state = "may be incomplete" if found else "could not be read"
        named = "; ".join(damage[:_MAX_NAMED_PROBLEMS])
        logger.warning("EXIF of {} {}: {}", path, state, named)
    return blocks


def _named_tags(blocks: Sequence[TiffBlock]) -> dict[str, object]:
    """Name and render the tags of the first EXIF block the way exifread does.

    Args:
        blocks: The blocks of one file.

    Returns:
        exifread's tags, read from a small clean copy of the values.
    """
    from winnow.media.readers._segments import tiff_block_bytes

    if not blocks:
        return {}
    directories = {
        directory.name: {
            tag: copies[0] for tag, copies in directory.values.items() if copies
        }
        for directory in reversed(blocks[0].directories)
    }
    clean = io.BytesIO(tiff_block_bytes(blocks[0].endian, directories))
    tags: dict[str, object] = exifread.process_file(clean, details=False)
    return tags


_MAKER_NOTE_PREFIX: Final[str] = "MakerNote "


def read_maker_note_tags(path: Path) -> dict[str, str]:
    """Read decoded MakerNote tags from an image file.

    The Apple MakerNote (which carries the Live Photo content identifier in
    ``Tag 0x0011``) is read through Pillow's ``getexif()`` first, so every
    format Pillow can open, HEIF/HEIC included, is covered. When Pillow cannot
    open the file or finds no Apple MakerNote, exifread runs with
    ``details=True`` so vendor MakerNote IFDs are decoded. A file made of
    ISO-BMFF boxes, such as a HEIC, is read by winnow's bounded reader instead,
    which decodes Apple's MakerNote only. Only MakerNote keys are returned, with
    the ``"MakerNote "`` prefix stripped. Failures degrade to an empty mapping,
    matching the :func:`read_exif` policy.

    Args:
        path: Filesystem path to the image.

    Returns:
        Mapping of MakerNote tag name (for example ``"Tag 0x0011"``) to its
        stringified value. Empty when the file has no MakerNote or cannot be
        parsed.
    """
    try:
        with Image.open(path) as image:
            tags = _maker_note_tags_from_pillow(path, image)
    except Exception as exc:  # noqa: BLE001 - codec plugins may raise anything
        logger.debug("Pillow MakerNote read failed for {}: {}", path, exc)
        tags = None
    if tags is not None:
        # A recognised Apple MakerNote, even a malformed or empty one, is
        # authoritative: exifread mis-reads Apple value offsets by 14 bytes and
        # can yield a truncated, non-empty ``Tag 0x0011`` for the same blob.
        return tags

    try:
        blocks = _bmff_blocks(path, (("ExifIFD", _EXIF_TAG_MAKER_NOTE),))
        if blocks is not None:
            return _apple_tags(path, blocks)
        with path.open("rb") as handle:
            raw = exifread.process_file(handle, details=True)
    except Exception as exc:  # noqa: BLE001 - exifread may raise struct.error etc.
        logger.debug("MakerNote read failed for {}: {}", path, exc)
        return {}

    return {
        name.removeprefix(_MAKER_NOTE_PREFIX): str(value)
        for name, value in raw.items()
        if name.startswith(_MAKER_NOTE_PREFIX)
    }


def _apple_tags(path: Path, blocks: Sequence[TiffBlock]) -> dict[str, str]:
    """Decode the first Apple MakerNote of a file's EXIF blocks.

    Logs a warning when it is damaged.

    Args:
        path: The file, for the warning.
        blocks: The blocks.

    Returns:
        Its tags; empty when no block holds one or it is damaged.
    """
    decoded = (
        decode_apple_maker_note(value.data)
        for block in blocks
        for _, value in block.copies("ExifIFD", _EXIF_TAG_MAKER_NOTE)
    )
    try:
        return next((tags for tags in decoded if tags is not None), {})
    except (ValueError, struct.error) as exc:
        logger.warning("EXIF of {} may be incomplete: Apple MakerNote: {}", path, exc)
        return {}


def _maker_note_tags_from_pillow(
    path: Path,
    image: Image.Image,
) -> dict[str, str] | None:
    """Decode the Apple MakerNote from an opened Pillow image's EXIF.

    The Apple MakerNote is a 12-byte header (``Apple iOS\\0`` plus a 2-byte
    version), a 2-byte TIFF byte order mark, then a TIFF IFD at offset 14 whose
    value offsets are relative to the start of the MakerNote blob. Only ASCII
    (type 2) and UNDEFINED (type 7) entries are decoded, as NUL-stripped ASCII
    strings; other types, and UNDEFINED entries holding binary data (such as
    Apple's bplist payloads), are skipped. A damaged note is logged as a warning.

    Args:
        path: The file, for the warning.
        image: Opened Pillow image.

    Returns:
        Mapping of ``"Tag 0xNNNN"`` to its decoded string value; empty when the
        Apple MakerNote is malformed or holds no string entries. ``None`` when
        the EXIF cannot be read or the MakerNote is absent or not Apple's, so
        the caller may try another reader.
    """
    try:
        raw = image.getexif().get_ifd(_EXIF_IFD_POINTER).get(_EXIF_TAG_MAKER_NOTE)
    except _EXIF_READ_ERRORS:
        return None
    if not isinstance(raw, bytes) or not raw.startswith(_APPLE_MAKER_NOTE_SIGNATURE):
        return None
    try:
        return _parse_apple_maker_note(raw)
    except Exception as exc:  # noqa: BLE001 - an Apple note never falls back
        logger.warning("EXIF of {} may be incomplete: Apple MakerNote: {}", path, exc)
        return {}


def decode_apple_maker_note(note: bytes) -> dict[str, str] | None:
    """Decode a MakerNote blob if it is Apple's, reporting damage.

    Unlike :func:`read_maker_note_tags`, a recognised but damaged Apple note
    raises instead of reading as empty, so an evidence reader can tell the
    two apart (#395).

    Args:
        note: The raw MakerNote bytes.

    Returns:
        ``"Tag 0xNNNN"`` to decoded ASCII value, as
        :func:`read_maker_note_tags` gives them; ``None`` when the note is not
        Apple's.

    Raises:
        ValueError: If the Apple note's byte order or an entry is damaged.
        struct.error: If it is too short for the directory it declares.
    """
    if not note.startswith(_APPLE_MAKER_NOTE_SIGNATURE):
        return None
    return _parse_apple_maker_note(note)


def _parse_apple_maker_note(note: bytes) -> dict[str, str]:
    """Parse the TIFF IFD embedded in an Apple MakerNote blob.

    Args:
        note: Raw MakerNote bytes starting with the ``Apple iOS\\0`` header.

    Returns:
        Mapping of ``"Tag 0xNNNN"`` to its decoded ASCII value for every ASCII
        or UNDEFINED entry.

    Raises:
        ValueError: If the byte order mark is neither ``MM`` nor ``II``, a
            value runs past the blob, or the entries together reference more
            than twice the blob's size, so a small blob cannot be expanded
            by naming one value many times.
        struct.error: If the blob is too short for the IFD it declares.
    """
    order = note[_APPLE_MAKER_NOTE_IFD_OFFSET - 2 : _APPLE_MAKER_NOTE_IFD_OFFSET]
    if order == b"MM":
        endian = ">"
    elif order == b"II":
        endian = "<"
    else:
        raise ValueError(f"unknown MakerNote byte order {order!r}")

    (count,) = struct.unpack_from(f"{endian}H", note, _APPLE_MAKER_NOTE_IFD_OFFSET)
    tags: dict[str, str] = {}
    referenced = 0
    for index in range(count):
        entry_offset = _APPLE_MAKER_NOTE_IFD_OFFSET + 2 + index * _TIFF_ENTRY_SIZE
        tag, kind, length = struct.unpack_from(f"{endian}HHI", note, entry_offset)
        if kind not in (_TIFF_TYPE_ASCII, _TIFF_TYPE_UNDEFINED):
            continue
        if length <= _TIFF_INLINE_VALUE_SIZE:
            start = entry_offset + 8
        else:
            (start,) = struct.unpack_from(f"{endian}I", note, entry_offset + 8)
        value = note[start : start + length]
        if len(value) != length:
            raise ValueError("MakerNote value runs past the end of the blob")
        referenced += length
        if referenced > 2 * len(note):
            raise ValueError("MakerNote entries reference the same bytes repeatedly")
        try:
            tags[f"Tag 0x{tag:04X}"] = value.decode("ascii").strip("\x00")
        except UnicodeDecodeError:
            continue
    return tags


def generate_thumbnail(
    path: Path,
    destination: Path,
    *,
    size: tuple[int, int] = DEFAULT_THUMBNAIL_SIZE,
) -> Path:
    """Generate a downscaled thumbnail for an image.

    The aspect ratio is preserved; ``size`` is treated as a bounding box. The
    output format is inferred from the destination suffix.

    Args:
        path: Source image path.
        destination: Path where the thumbnail is written.
        size: Maximum ``(width, height)`` bounding box for the thumbnail.

    Returns:
        The destination path that was written.

    Raises:
        MediaError: If the source cannot be decoded or the thumbnail cannot be
            written.
    """
    try:
        with Image.open(path) as image:
            thumbnail = image.copy()
            thumbnail.thumbnail(size)
            destination.parent.mkdir(parents=True, exist_ok=True)
            thumbnail.save(destination)
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise MediaError(
            "failed to generate thumbnail",
            operation="generate_thumbnail",
            file_path=path,
            details={"destination": str(destination)},
        ) from exc
    return destination


def _metadata_from_exif(*, path: Path, tags: dict[str, str]) -> MediaMetadata:
    """Recover partial image metadata from EXIF when decoding fails.

    Args:
        path: Filesystem path to the image.
        tags: Stringified EXIF tag mapping already read from ``path``.

    Returns:
        Metadata with dimensions and capture time filled from EXIF where
        present.

    Raises:
        MediaError: If no usable EXIF dimensions are available.
    """
    width = _first_int_tag(tags=tags, names=_EXIF_WIDTH_TAGS)
    height = _first_int_tag(tags=tags, names=_EXIF_HEIGHT_TAGS)
    if width is None and height is None:
        raise MediaError(
            "unsupported or corrupt image",
            operation="extract_image_metadata",
            file_path=path,
        )
    return MediaMetadata(
        width=width,
        height=height,
        image_format=_format_from_suffix(path),
        captured_at=_captured_at_from_exif(tags=tags),
    )


def _captured_at_from_pillow(image: Image.Image) -> datetime | None:
    """Resolve the capture time from an opened Pillow image's EXIF.

    Reads ``DateTimeOriginal`` (ExifIFD ``0x9003``), falling back to IFD0
    ``DateTime`` (``0x0132``) when the former is absent or does not parse, via
    ``image.getexif()``. This is the capture date read point for every format
    Pillow can open, HEIF/HEIC included.

    Args:
        image: Opened Pillow image.

    Returns:
        Naive capture datetime, or ``None`` when neither tag is present, the
        value is not a parseable string, or the EXIF block is malformed.
    """
    try:
        exif = image.getexif()
    except _EXIF_READ_ERRORS:
        return None
    try:
        original = exif.get_ifd(_EXIF_IFD_POINTER).get(_EXIF_TAG_DATETIME_ORIGINAL)
    except _EXIF_READ_ERRORS:
        # A malformed ExifIFD must not hide a still-valid IFD0 ``DateTime``.
        original = None
    candidates = (original, exif.get(_EXIF_TAG_DATETIME))
    return next(
        (
            parsed
            for raw in candidates
            if isinstance(raw, str) and (parsed := parse_exif_datetime(raw)) is not None
        ),
        None,
    )


def _captured_at_from_exif(*, tags: dict[str, str]) -> datetime | None:
    """Resolve the capture time from exifread date tags.

    Used only by the RAW fallback for files Pillow cannot open; the candidate
    order is ``EXIF DateTimeOriginal`` then ``Image DateTime``.

    Args:
        tags: Stringified EXIF tag mapping.

    Returns:
        Naive capture datetime, or ``None`` when no candidate tag parses.
    """
    return next(
        (
            parsed
            for name in _EXIF_CAPTURED_AT_TAGS
            if (raw := tags.get(name)) is not None
            and (parsed := parse_exif_datetime(raw)) is not None
        ),
        None,
    )


def _format_from_suffix(path: Path) -> str | None:
    """Derive an uppercase format label from a file suffix.

    TODO(#155): route this EXIF-fallback format inference through the
    content-sniffing detection layer once it lands, instead of trusting
    the file suffix.

    Keeps the EXIF fallback consistent with Pillow, which reports uppercase
    format names such as ``"JPEG"`` or ``"TIFF"``.

    Args:
        path: Filesystem path whose suffix identifies the format.

    Returns:
        Uppercase format label, or ``None`` when the path has no suffix.
    """
    return path.suffix.lstrip(".").upper() or None


def _first_int_tag(*, tags: dict[str, str], names: tuple[str, ...]) -> int | None:
    """Return the first parseable positive integer among candidate EXIF tags.

    Args:
        tags: Stringified EXIF tag mapping.
        names: Ordered candidate tag names to inspect.

    Returns:
        Parsed integer value, or ``None`` when no candidate is a valid integer.
    """
    for name in names:
        raw = tags.get(name)
        if raw is None:
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    return None


def _mode_bit_depth(mode: str) -> int | None:
    """Compute the bit depth per channel for a Pillow image mode.

    Uses a static mapping of documented Pillow modes rather than the
    non-public ``PIL.ImageMode`` internals.

    Args:
        mode: Pillow image mode string (for example ``"RGB"`` or ``"I;16"``).

    Returns:
        Bits per channel, or ``None`` when the mode is not recognized.
    """
    return _MODE_BIT_DEPTH.get(mode)


def _mode_has_alpha(*, image: Image.Image) -> bool:
    """Report whether an image carries an alpha or transparency channel.

    Args:
        image: Opened Pillow image.

    Returns:
        ``True`` when the image has an alpha band or transparency metadata.
    """
    return "A" in image.getbands() or "transparency" in image.info
