"""Generate small copies of drawn pictures whose relationship is known (#406).

:func:`generate_relationship_cases` draws one detailed picture per family seed, makes
every row of :mod:`scripts.relationship_rows` from it and writes ``manifest.json``.
The steps in the manifest are the steps that ran. Nothing here compares pictures, and
no generated picture is ever committed.

The same arguments give the same manifest and the same pictures on every platform.
Encoded bytes, and what a lossy file decodes to, may differ between library versions.
The camera, the dates and the position in the metadata are invented.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Final

import PIL
from PIL import (
    ExifTags,
    Image,
    ImageChops,
    ImageCms,
    ImageDraw,
    ImageFont,
    ImageOps,
    PngImagePlugin,
    features,
)

from scripts.relationship_rows import (
    _NOT_A_COPY,
    _NOTHING,
    _WINDOW,
    ALREADY_DRAWN,
    CAMERAS,
    HEIGHT,
    OTHER_TEXT,
    ROWS,
    SIMULATIONS,
    WIDTH,
    Case,
    CaseManifest,
    Row,
    Source,
    Step,
    _stripped,
    unrelated_row,
)
from winnow._image_open import register_heif_decoder

PINNED: Final = "issue-403"
"""The family of the picture that the issue's Problem table was measured with."""


class CaseLimitError(RuntimeError):
    """Raised when generation would use more than it is allowed to."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """What one generation may use.

    Args:
        max_bytes: Bytes written in total, the manifest included.
        max_seconds: Time in total, checked before each picture.
        max_pixels: Size of one picture. Up to three sources are cached.
    """

    max_bytes: int = 256_000_000
    max_seconds: float = 120.0
    max_pixels: int = 4_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class Capabilities:
    """Which optional formats can be written.

    Args:
        heic: Whether ``pillow-heif`` has an HEVC encoder.
        webp: Whether Pillow has WebP.
    """

    heic: bool
    webp: bool

    @classmethod
    def detect(cls) -> Capabilities:
        """Ask the installed libraries.

        Returns:
            What they can write.
        """
        heic = register_heif_decoder()
        if heic:
            import pillow_heif

            heic = bool(pillow_heif.libheif_info()["HEIF"])
        return cls(heic=heic, webp=bool(features.check("webp")))


def plan_relationship_cases(
    *,
    capabilities: Capabilities,
    seeds: Sequence[int] = (1,),
    negative_seeds: Sequence[int] = (2,),
) -> CaseManifest:
    """Describe every picture without making one.

    Args:
        capabilities: Which optional formats can be written.
        seeds: One family per seed; each gets every row.
        negative_seeds: Families of another subject, never a copy of the others.

    Returns:
        The manifest. A case that cannot be made says why.

    Raises:
        ValueError: If a seed is used twice.
    """
    if len({*seeds, *negative_seeds}) != len(seeds) + len(negative_seeds):
        raise ValueError("every family needs its own seed")
    families, others = (
        {f"family-{seed}": ("family", seed) for seed in group}
        for group in (seeds, negative_seeds)
    )
    receipt: Step = ("page", "Receipt", "Total 12.00")
    boarding: Step = ("page", "Boarding pass", "Seat 14C", "Gate B7")
    png: Step = ("png", 1)
    sources = [
        Source(path=f"{family}/{name}", recipe=(draw, step))
        for family, draw in {PINNED: ("pinned",), **families, **others}.items()
        for name, step in (("source.png", png), ("source.jpg", ("jpeg", 85, 2)))
        if step == png or family not in others
    ]
    sources += [
        Source(
            path=f"pages/{name}.png",
            recipe=(draw, png),
            metadata="none",
            orientation_tag=None,
        )
        for name, draw in (("receipt", receipt), ("boarding", boarding))
    ]
    for family, draw in families.items():
        for folder, first, second in CAMERAS:
            save = ("heic", 85) if folder == "heic" else ("jpeg", 85, 2)
            if folder == "heic" and not capabilities.heic:
                continue
            for tag, name in zip((1, 6), (first, second), strict=True):
                turn = (("turn", "ROTATE_90"),) if tag == 6 else ()
                sources.append(
                    Source(
                        path=f"{family}/{folder}/{name}",
                        recipe=(draw, *turn, save),
                        metadata="wide" if folder == "heic" else "second",
                        orientation_tag=tag,
                    )
                )
        sources.append(Source(path=f"{family}/dual.jpg", recipe=(draw, ("mpo", 90))))
    sources.extend(
        Source(
            path=f"{other}/window.png",
            recipe=(draw, *_WINDOW, png),
            metadata="none",
            orientation_tag=None,
        )
        for other, draw in others.items()
    )
    cases = [
        _case(row, family, capabilities=capabilities)
        for family in (PINNED, *families)
        for row in (*ROWS, *SIMULATIONS)
        if row.problem or family != PINNED
    ]
    cases += [
        _case(unrelated_row(other), family, derived=f"{other}/source.png")
        for family in families
        for other in others
    ]
    cases.extend(
        _case(
            _stripped(
                f"other-window-{other}",
                _NOT_A_COPY,
                ALREADY_DRAWN,
                source="window-screenshot.png",
                truth=_NOTHING,
                why="same interface around different pictures",
            ),
            family,
            derived=f"{other}/window.png",
        )
        for family in families
        for other in others
    )
    cases.append(_case(OTHER_TEXT, "pages", derived="pages/boarding.png"))
    return CaseManifest(sources=tuple(sources), cases=tuple(cases))


def _case(
    row: Row,
    family: str,
    *,
    capabilities: Capabilities | None = None,
    derived: str | None = None,
) -> Case:
    """Apply a row to a family; ``derived`` is given when that picture is a source."""
    kind = str(row.recipe[-1][0])
    suffix = Path(row.source).suffix if kind == "copy" else f".{kind}"
    missing = row.requires and not getattr(capabilities, row.requires)
    tools = {} if missing else {"pillow": PIL.__version__}
    # PNG and TIFF keep the samples whatever library packs them.
    if tools and row.source.lower().endswith(".jpg"):
        tools.update({"libjpeg_turbo": str(features.version("libjpeg_turbo"))})
    codec = {"jpeg": "libjpeg_turbo", "webp": "webp"}.get(kind)
    if tools and codec is not None:
        tools[codec] = str(features.version(codec))
    if tools and row.requires == "heic":
        import pillow_heif

        tools["pillow-heif"] = pillow_heif.__version__
    fields: dict[str, Any] = {name: getattr(row, name) for name in Row.model_fields}
    fields["source"] = f"{family}/{row.source}"
    filename = row.filename or f"{row.name}{suffix}"
    return Case(
        **fields,
        case_id=f"{family}/{row.name}",
        derived=derived or f"{family}/{filename}",
        unavailable=f"{row.requires} cannot be written here" if missing else None,
        tools=tools,
    )


def generate_relationship_cases(
    output: Path,
    *,
    capabilities: Capabilities,
    seeds: Sequence[int] = (1,),
    negative_seeds: Sequence[int] = (2,),
    limits: Limits | None = None,
) -> CaseManifest:
    """Write every picture and ``manifest.json`` into an empty directory.

    Args:
        output: Existing empty directory; nothing is written outside it.
        capabilities: Which optional formats can be written.
        seeds: One family per seed; each gets every row.
        negative_seeds: Families of another subject.
        limits: What the generation may use.

    Returns:
        The manifest that was written.

    Raises:
        ValueError: If the directory is not empty, a seed is used twice, or HEIC is
            asked for and cannot be written.
        CaseLimitError: If a limit is reached. What was written stays.
    """
    if capabilities.heic and not register_heif_decoder():
        raise ValueError("HEIC cannot be written here")
    manifest = plan_relationship_cases(
        capabilities=capabilities,
        seeds=seeds,
        negative_seeds=negative_seeds,
    )
    if any(output.iterdir()):
        raise ValueError("the output directory must be empty")
    allowed = limits or Limits()
    deadline = time.monotonic() + allowed.max_seconds
    text = manifest.model_dump_json(indent=2).encode()
    written = len(text)
    jobs: list[tuple[str | None, str, tuple[Step, ...], str, int | None]] = [
        (None, item.path, item.recipe, item.metadata, item.orientation_tag)
        for item in manifest.sources
    ]
    jobs += [
        (case.source, case.derived, case.recipe, case.metadata, case.orientation_tag)
        for case in manifest.cases
        if not case.unavailable and case.recipe[0] != ALREADY_DRAWN
    ]

    @lru_cache(maxsize=3)
    def opened(name: str) -> Image.Image:
        with Image.open(output / name) as image:
            return ImageOps.exif_transpose(image)

    for source, target, recipe, metadata, tag in jobs:
        if time.monotonic() >= deadline:
            raise CaseLimitError("generation takes too long")
        path = output / target
        path.parent.mkdir(parents=True, exist_ok=True)
        if recipe[0][0] == "copy":
            shutil.copyfile(output / str(source), path)
        elif recipe[0][0] == "rewrite":
            data = (output / str(source)).read_bytes()
            old = opened(str(source)).info["exif"]
            new = _export_exif().ljust(len(old), b"\0")
            if len(new) != len(old) or data.count(old) != 1:
                raise ValueError("expected one fixed-size EXIF block")
            path.write_bytes(data.replace(old, new))
        else:
            start = opened(source).copy() if source else Image.new("RGB", (1, 1))
            picture = _picture(start, recipe[:-1], max_pixels=allowed.max_pixels)
            _save(picture, path, recipe[-1], metadata=metadata, orientation_tag=tag)
        written += path.stat().st_size
        if written > allowed.max_bytes:
            raise CaseLimitError("the generated pictures are too large")
    (output / "manifest.json").write_bytes(text)
    return manifest


def _picture(
    picture: Image.Image,
    steps: Sequence[Step],
    *,
    max_pixels: int,
) -> Image.Image:
    """Run the recipe on a private copy of the input."""
    for name, *arguments in steps:
        picture = _STEPS[str(name)](picture, *arguments)
        if picture.width * picture.height > max_pixels:
            raise CaseLimitError("a generated picture has too many pixels")
    return picture


def _save(
    picture: Image.Image,
    path: Path,
    step: Step,
    *,
    metadata: str,
    orientation_tag: int | None,
) -> None:
    """Write a picture in the format of its last step, with the metadata asked for."""
    # A fresh image, so that no metadata of the source is written unasked.
    clean = Image.frombytes("RGB", picture.size, picture.tobytes())
    kind, *arguments = step
    name, *settings = _ENCODERS[str(kind)]
    options: dict[str, Any] = dict(zip(settings, arguments, strict=True))
    if kind == "mpo":
        options.update(
            save_all=True, append_images=[clean.convert("L").resize((64, 48))]
        )
    if metadata == "screen":
        note = PngImagePlugin.PngInfo()
        note.add_text("Software", "Screen Capture")
        options["pnginfo"] = note
    elif metadata == "export":
        options.update(exif=_export_exif(), icc_profile=picture.info["icc_profile"])
    elif metadata in ("wide", "second"):
        camera = _exif(orientation_tag, camera=True)
        if metadata == "second":
            camera[271], camera[272] = "Imaginary Mobile", "Pocket Two"
        options.update(exif=camera.tobytes(), icc_profile=_p3())
    elif metadata != "none":
        options["icc_profile"] = _icc_profile()
    if metadata in ("kept", "orientation+icc"):
        exif = _exif(orientation_tag, camera=metadata == "kept")
        options["exif"] = exif.tobytes()
    clean.save(path, format=name, **options)


_ENCODERS: Final[dict[str, tuple[str, ...]]] = {
    "mpo": ("MPO", "quality"),
    "png": ("PNG", "compress_level"),
    "tiff": ("TIFF",),
    "jpeg": ("JPEG", "quality", "subsampling"),
    "webp": ("WEBP", "lossless", "quality"),
    "heic": ("HEIF", "quality"),
}
"""Pillow's name of each format, and what the arguments of its step are."""


def _exif(orientation: int | None, *, camera: bool) -> Image.Exif:
    """Build EXIF with what is asked for: an Orientation tag, an invented camera."""
    exif = Image.Exif()
    if orientation is not None:
        exif[ExifTags.Base.Orientation] = orientation
    if camera:
        exif[ExifTags.Base.Make] = "Example Optics"
        exif[ExifTags.Base.Model] = "Sample One"
        taken = exif.get_ifd(ExifTags.IFD.Exif)
        taken[ExifTags.Base.DateTimeOriginal] = "2019:07:04 10:10:10"
        taken[ExifTags.Base.OffsetTimeOriginal] = "+02:00"
        position = exif.get_ifd(ExifTags.IFD.GPSInfo)
        position[ExifTags.GPS.GPSLatitudeRef] = "S"
        position[ExifTags.GPS.GPSLatitude] = (12.0, 30.0, 0.0)
        position[ExifTags.GPS.GPSLongitudeRef] = "W"
        position[ExifTags.GPS.GPSLongitude] = (123.0, 15.0, 0.0)
    return exif


@cache
def _icc_profile() -> bytes:
    """Build an sRGB profile, with a fixed date where LittleCMS writes the clock."""
    made = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    profile: bytes = made.tobytes()
    return profile[:24] + struct.pack(">6H", 2019, 1, 1, 0, 0, 0) + profile[36:]


@cache
def _p3() -> bytes:
    """Give Pillow's sRGB profile the D50-adapted Display P3 primaries."""
    data = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    data[24:36] = bytes(12)  # The time in seconds. Two calls must give equal files.
    for name, xyz in (
        (b"rXYZ", (33759, 15807, -69)),
        (b"gXYZ", (19135, 45367, 2745)),
        (b"bXYZ", (10296, 4363, 51385)),
    ):
        offset = struct.unpack_from(">I", data, data.index(name) + 4)[0]
        struct.pack_into(">iii", data, offset + 8, *xyz)
    return bytes(data)


def _export_exif() -> bytes:
    """Export date and keywords, without GPS."""
    tags = _exif(1, camera=False)
    taken = tags.get_ifd(ExifTags.IFD.Exif)
    taken[ExifTags.Base.DateTimeOriginal] = "2020:03:04 12:00:00"
    tags[ExifTags.Base.XPKeywords] = "holiday".encode("utf-16le")
    return bytes(tags.tobytes())


def _srgb(image: Image.Image) -> Image.Image:
    """Render a wide-colour photo for an ordinary screen."""
    ImageCms.profileToProfile(
        image,
        BytesIO(image.info["icc_profile"]),
        ImageCms.createProfile("sRGB"),
        inPlace=True,
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
    )
    image.info["icc_profile"] = _icc_profile()
    return image


def _pinned_picture() -> Image.Image:
    """Draw the 640x480 picture of #403, pixel for pixel as the issue gives it."""
    picture = Image.new("RGB", (WIDTH, HEIGHT))
    picture.putdata(
        [
            (x * 255 // WIDTH, y * 255 // HEIGHT, (x * y // 97) % 256)
            for y in range(HEIGHT)
            for x in range(WIDTH)
        ],
    )
    draw = ImageDraw.Draw(picture)
    draw.ellipse((64, 48, 256, 240), fill="yellow")
    draw.rectangle((384, 264, 608, 432), fill="blue")
    draw.polygon([(320, 24), (576, 144), (352, 192)], fill="green")
    return picture


def _numbers(seed: int) -> Iterator[int]:
    """Yield the same bytes for a seed on every platform and Python version."""
    block = 0
    while True:
        yield from hashlib.sha256(f"{seed}/{block}".encode()).digest()
        block += 1


def _family_picture(seed: int) -> Image.Image:
    """Draw gradients, shapes and fine text that no other seed gives."""
    stream = _numbers(seed)

    def pick(low: int, high: int) -> int:
        return low + (next(stream) * 256 + next(stream)) % (high - low)

    # Few random colours, smoothly enlarged: no two seeds share a background.
    colours = Image.frombytes("RGB", (5, 4), bytes(next(stream) for _ in range(60)))
    picture = colours.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default_imagefont()  # Bitmaps: the same without FreeType.
    for index in range(70):
        x, y = pick(-20, WIDTH - 10), pick(-20, HEIGHT - 10)
        box = (x, y, x + pick(12, 110), y + pick(12, 110))
        colour = (pick(0, 256), pick(0, 256), pick(0, 256))
        (draw.ellipse if index % 2 else draw.rectangle)(box, fill=colour)
    for line in range(16):
        words = " ".join(f"{pick(0, 65536):04x}" for _ in range(8))
        place = (pick(0, WIDTH // 2), 8 + line * 29)
        draw.text(place, words, font=font, fill="white" if line % 2 else "black")
    return picture


def _page(*lines: str) -> Image.Image:
    """Draw a text page of #405, exactly as that issue gives it."""
    page = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(page)
    for index, line in enumerate(lines):
        draw.text((60, 60 + index * 28), line, fill="black")
    return page


def _levels(picture: Image.Image, gain: float, offset: float) -> Image.Image:
    """Scale and shift every channel, clipped to 8 bits."""
    curve = [min(255, max(0, round(v * gain + offset))) for v in range(256)]
    return picture.point(curve * 3)


def _sepia(picture: Image.Image) -> Image.Image:
    """Apply the usual sepia matrix with whole-number arithmetic."""
    matrix = ((393, 769, 189), (349, 686, 168), (272, 534, 131))
    mixed = []
    for row in matrix:
        parts = [
            channel.point([round(v * weight / 1000) for v in range(256)])
            for channel, weight in zip(picture.split(), row, strict=True)
        ]
        mixed.append(ImageChops.add(ImageChops.add(parts[0], parts[1]), parts[2]))
    return Image.merge("RGB", mixed)


def _fill(picture: Image.Image, *values: int) -> Image.Image:
    """Paint a box: red, green, blue, left, top, right, bottom."""
    red, green, blue, *box = values
    picture.paste((red, green, blue), (box[0], box[1], box[2], box[3]))
    return picture


def _phone(picture: Image.Image) -> Image.Image:
    """Centre a picture on a black phone screen."""
    screen = Image.new("RGB", (1170, 2532))
    screen.paste(picture, (0, (screen.height - picture.height) // 2))
    return screen


def _window(picture: Image.Image) -> Image.Image:
    """Put a picture into a window with a title bar and a side panel."""
    screen = Image.new("RGB", (1440, 900), (236, 236, 236))
    screen.paste((200, 200, 200), (0, 0, 1440, 28))
    screen.paste((220, 220, 220), (0, 28, 240, 900))
    screen.paste(picture, (360, 104))
    return screen


_STEPS: Final[dict[str, Callable[..., Image.Image]]] = {
    "pinned": lambda _: _pinned_picture(),
    "family": lambda _, seed: _family_picture(seed),
    "page": lambda _, *lines: _page(*lines),
    "turn": lambda picture, name: picture.transpose(Image.Transpose[name]),
    "resize": lambda picture, width, height, how: picture.resize(
        (width, height),
        Image.Resampling[how],
    ),
    "crop": lambda picture, *box: picture.crop(box),
    "border": lambda picture, size: ImageOps.expand(picture, size, "white"),
    "levels": _levels,
    "greyscale": lambda picture: picture.convert("L").convert("RGB"),
    "sepia": _sepia,
    "fill": _fill,
    "balance": lambda p, r, b: p.convert("RGB", (r, 0, 0, 0, 0, 1, 0, 0, 0, 0, b, 0)),
    "srgb": _srgb,
    "phone": _phone,
    "window": _window,
}
"""What each step does to a picture."""
