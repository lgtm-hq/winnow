"""Upright content-region and fixed sub-region tile candidate keys (#405 PR A)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from PIL import Image, ImageChops, ImageStat

if TYPE_CHECKING:
    from winnow.hash.image_hasher import PerceptualHash

CONTENT_REGION_KEY_VERSION: Final[int] = 1
TILE_KEY_VERSION: Final[int] = 2

TILE_BOXES: Final[tuple[tuple[str, tuple[float, float, float, float]], ...]] = (
    ("c90", (0.05, 0.05, 0.95, 0.95)),
    ("c80", (0.10, 0.10, 0.90, 0.90)),
    ("c70", (0.15, 0.15, 0.85, 0.85)),
    ("l92", (0.0, 0.0, 0.92, 1.0)),
    ("r92", (0.08, 0.0, 1.0, 1.0)),
    ("t92", (0.0, 0.0, 1.0, 0.92)),
    ("b92", (0.0, 0.08, 1.0, 1.0)),
    ("tl86", (0.0, 0.0, 0.865, 0.865)),
    ("tr86", (0.135, 0.0, 1.0, 0.865)),
    ("bl86", (0.0, 0.135, 0.865, 1.0)),
    ("br86", (0.135, 0.135, 1.0, 1.0)),
    ("tl70", (0.0, 0.0, 0.70, 0.70)),
    ("tr70", (0.30, 0.0, 1.0, 0.70)),
    ("bl70", (0.0, 0.30, 0.70, 1.0)),
    ("br70", (0.30, 0.30, 1.0, 1.0)),
)
"""Fixed upright sub-regions (centres, edges and corners; 15 tiles)."""

TILE_NAMES: Final[tuple[str, ...]] = tuple(name for name, _ in TILE_BOXES)
TILE_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(TILE_NAMES)}


@dataclass(frozen=True, slots=True)
class SquareKey:
    """Displayed size and centred pHash. Square exports use their upright hash."""

    size: tuple[int, int]
    digest: PerceptualHash | None = None

    @property
    def box(self) -> tuple[int, int, int, int] | None:
        """Allow one rounding pixel (1080 by 1079), independent of resolution."""
        w, h = self.size
        if abs(w - h) <= 1:
            return None
        side = min(w, h)
        x, y = (w - side) // 2, (h - side) // 2
        return x, y, x + side, y + side


@dataclass(frozen=True, slots=True)
class CandidateHashes:
    """Candidate perceptual hashes computed from one decoded image."""

    upright: PerceptualHash
    orientations: tuple[tuple[int, PerceptualHash], ...] = ()
    content_region: PerceptualHash | None = None
    tiles: tuple[tuple[str, PerceptualHash], ...] = ()
    square: SquareKey | None = None


def _shrink_gray(
    image: Image.Image, full_size: tuple[int, int] | None = None
) -> Image.Image:
    """Convert to greyscale if needed and downscale once to at most 256 px."""
    g = image if image.mode == "L" else image.convert("L")
    w, h = g.size
    if max(w, h) <= 256:
        return g
    if full_size is not None and g.size != full_size:
        # Keep BOX boundaries on the original grid. Expand one grey axis at
        # a time so there is never another full-size frame.
        width, height = full_size
        scale = 256 / max(full_size)
        sw, sh = max(1, round(width * scale)), max(1, round(height * scale))
        # A partial last block represents only the remaining source pixels.
        factor = (width + w - 1) // w
        nearest = Image.Resampling.NEAREST
        rows = g.resize((width, h), nearest, box=(0, 0, width / factor, h))
        small = rows.resize((sw, h), Image.Resampling.BOX)
        columns = small.resize((sw, height), nearest, box=(0, 0, sw, height / factor))
        return columns.resize((sw, sh), Image.Resampling.BOX)
    s = 256 / max(w, h)
    return g.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BOX)


def _peel_box(
    px: bytes, sw: int, sh: int, tol: int, frac: float
) -> tuple[int, int, int, int] | None:
    """Iteratively peel uniform edge strips from a small greyscale buffer."""
    x0, y0, x1, y1 = 0, 0, sw, sh
    mw, mh = max(8, int(sw * frac)), max(8, int(sh * frac))

    def _flat(s: bytes) -> bool:
        return max(s) - min(s) <= tol

    prev = None
    while prev != (x0, y0, x1, y1):
        prev = (x0, y0, x1, y1)
        while y1 - y0 > mh and _flat(px[y0 * sw + x0 : y0 * sw + x1]):
            y0 += 1
        while y1 - y0 > mh and _flat(px[(y1 - 1) * sw + x0 : (y1 - 1) * sw + x1]):
            y1 -= 1
        while x1 - x0 > mw and _flat(px[y0 * sw + x0 : y1 * sw + x0 : sw]):
            x0 += 1
        while x1 - x0 > mw and _flat(px[y0 * sw + x1 - 1 : y1 * sw + x1 - 1 : sw]):
            x1 -= 1
    if (x0, y0, x1, y1) == (0, 0, sw, sh) or (x1 - x0 <= mw and y1 - y0 <= mh):
        return None
    return (x0, y0, x1, y1)


def trim_uniform_borders(
    image: Image.Image, *, tolerance: int = 12, min_fraction: float = 0.2
) -> tuple[int, int, int, int] | None:
    """Locate the inner content box after peeling uniform borders or bars."""
    w, h = image.size
    if min(w, h) < 16:
        return None
    small = _shrink_gray(image)
    sw, sh = small.size
    box = _peel_box(small.tobytes(), sw, sh, tolerance, min_fraction)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if (sw, sh) != (w, h):
        x0, y0 = round(x0 * w / sw), round(y0 * h / sh)
        x1, y1 = round(x1 * w / sw), round(y1 * h / sh)
    if min(x1 - x0, y1 - y0) < 16 or max(x0, y0, w - x1, h - y1) < 2:
        return None
    return (x0, y0, x1, y1)


def _detail_sample(image: Image.Image) -> Image.Image:
    """Return the 32x32 grey copy on which detail is judged."""
    g = image if image.mode == "L" else image.convert("L")
    return g.resize((32, 32), Image.Resampling.BOX)


def _curvatures(p: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Return how far each inner pixel is from its horizontal and vertical trend."""
    ah = ImageChops.blend(p.crop((0, 0, 30, 32)), p.crop((2, 0, 32, 32)), 0.5)
    av = ImageChops.blend(p.crop((0, 0, 32, 30)), p.crop((0, 2, 32, 32)), 0.5)
    dh = ImageChops.difference(p.crop((1, 0, 31, 32)), ah).crop((3, 4, 27, 28))
    dv = ImageChops.difference(p.crop((0, 1, 32, 31)), av).crop((4, 3, 28, 27))
    return dh, dv


def has_sufficient_detail(image: Image.Image) -> bool:
    """Return whether ``image`` holds enough non-linear detail to emit a key."""
    if min(image.size) < 4:
        return False
    p = _detail_sample(image)
    if ImageStat.Stat(p).stddev[0] < 8.0:
        return False
    dh, dv = _curvatures(p)
    # Inner 24x24 excludes a 4 px rim so a thin frame around a flat box fails.
    curv = ImageChops.lighter(dh, dv)
    return ImageStat.Stat(curv).mean[0] >= 1.5 and sum(curv.histogram()[3:]) >= 116


def _has_detail_both_ways(image: Image.Image) -> bool:
    """Return whether a tile holds detail across and down.

    Stricter than :func:`has_sufficient_detail`: a file has many tiles, and stripes
    or a few words would otherwise propose every other striped or written page.
    """
    p = _detail_sample(image)
    if ImageStat.Stat(p).stddev[0] < 10.0:
        return False
    for curve in _curvatures(p):
        counts = curve.histogram()
        total = sum(value * count for value, count in enumerate(counts))
        if total < 1.5 * sum(counts) or sum(counts[3:]) < 116:
            return False
    return True


def extract_content_region_hash(
    gray: Image.Image, hash_fn: Callable[[Image.Image], PerceptualHash]
) -> PerceptualHash | None:
    """Compute the upright content-region hash after one cheap downscale."""
    small = _shrink_gray(gray)
    box = trim_uniform_borders(small)
    if box is None or not has_sufficient_detail(reg := small.crop(box)):
        return None
    return hash_fn(reg)


def extract_tile_hashes(
    gray: Image.Image, hash_fn: Callable[[Image.Image], PerceptualHash]
) -> tuple[tuple[str, PerceptualHash], ...]:
    """Compute detailed upright fixed-tile hashes after one cheap downscale."""
    if min(gray.size) < 16:
        return ()
    small = _shrink_gray(gray)
    w, h = small.size
    out: list[tuple[str, PerceptualHash]] = []
    for name, (bx0, by0, bx1, by1) in TILE_BOXES:
        x0, y0 = round(bx0 * w), round(by0 * h)
        x1, y1 = round(bx1 * w), round(by1 * h)
        if min(x1 - x0, y1 - y0) >= 8 and _has_detail_both_ways(
            sub := small.crop((x0, y0, x1, y1))
        ):
            out.append((name, hash_fn(sub)))
    return tuple(out)
