"""Upright border-trimmed content-region candidate key (#405 PR A)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from PIL import Image, ImageChops, ImageStat

if TYPE_CHECKING:
    from winnow.hash.image_hasher import PerceptualHash

CONTENT_REGION_KEY_VERSION: Final[int] = 1


@dataclass(frozen=True, slots=True)
class CandidateHashes:
    """Candidate perceptual hashes computed from one decoded image."""

    upright: PerceptualHash
    orientations: tuple[tuple[int, PerceptualHash], ...] = ()
    content_region: PerceptualHash | None = None


def _shrink_gray(image: Image.Image) -> Image.Image:
    """Convert to greyscale if needed and downscale once to at most 256 px."""
    g = image if image.mode == "L" else image.convert("L")
    w, h = g.size
    if max(w, h) <= 256:
        return g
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


def has_sufficient_detail(image: Image.Image) -> bool:
    """Return whether ``image`` holds enough non-linear detail to emit a key."""
    if min(image.size) < 4:
        return False
    g = image if image.mode == "L" else image.convert("L")
    p = g.resize((32, 32), Image.Resampling.BOX)
    if ImageStat.Stat(p).stddev[0] < 8.0:
        return False
    ah = ImageChops.blend(p.crop((0, 0, 30, 32)), p.crop((2, 0, 32, 32)), 0.5)
    av = ImageChops.blend(p.crop((0, 0, 32, 30)), p.crop((0, 2, 32, 32)), 0.5)
    dh = ImageChops.difference(p.crop((1, 0, 31, 32)), ah).crop((3, 4, 27, 28))
    dv = ImageChops.difference(p.crop((0, 1, 32, 31)), av).crop((4, 3, 28, 27))
    # Inner 24x24 excludes a 4 px rim so a thin frame around a flat box fails.
    curv = ImageChops.lighter(dh, dv)
    return ImageStat.Stat(curv).mean[0] >= 1.5 and sum(curv.histogram()[3:]) >= 116


def extract_content_region_hash(
    gray: Image.Image, hash_fn: Callable[[Image.Image], PerceptualHash]
) -> PerceptualHash | None:
    """Compute the upright content-region hash after one cheap downscale."""
    small = _shrink_gray(gray)
    box = trim_uniform_borders(small)
    if box is None or not has_sufficient_detail(reg := small.crop(box)):
        return None
    return hash_fn(reg)
