"""Generated pictures whose stored pixels and EXIF Orientation disagree.

Every picture is drawn at test time. ``store_with_orientation`` is the inverse of
what a viewer does: it moves the pixels so that applying the tag shows the upright
picture again.
"""

from __future__ import annotations

from typing import Final

from PIL import ExifTags, Image, ImageDraw

ORIENTATION_TAG: Final[int] = ExifTags.Base.Orientation.value

_STORE_TRANSPOSE: Final[dict[int, Image.Transpose | None]] = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def upright_picture() -> Image.Image:
    """Draw the asymmetric 640x480 picture used by the orientation tests.

    Returns:
        An RGB picture that differs from all seven of its other orientations.
    """
    width, height = 640, 480
    picture = Image.new("RGB", (width, height))
    picture.putdata(
        [
            (x * 255 // width, y * 255 // height, (x * y // 97) % 256)
            for y in range(height)
            for x in range(width)
        ],
    )
    draw = ImageDraw.Draw(picture)
    draw.ellipse((64, 48, 256, 240), fill="yellow")
    draw.rectangle((384, 264, 608, 432), fill="blue")
    draw.polygon([(320, 24), (576, 144), (352, 192)], fill="green")
    return picture


def store_with_orientation(picture: Image.Image, orientation: int) -> Image.Image:
    """Return the pixels a camera stores beside ``orientation``.

    Args:
        picture: Upright picture.
        orientation: EXIF Orientation, 1 to 8.

    Returns:
        Pixels that show ``picture`` once ``orientation`` is applied.
    """
    transpose = _STORE_TRANSPOSE[orientation]
    return picture.copy() if transpose is None else picture.transpose(transpose)


def orientation_exif(value: int) -> Image.Exif:
    """Build EXIF holding only an Orientation tag.

    Args:
        value: Tag value; it need not be a valid orientation.

    Returns:
        EXIF to pass to ``Image.save``.
    """
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = value
    return exif
