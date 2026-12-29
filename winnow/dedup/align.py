"""Deterministic alignment of decoded, orientation-normalized picture pairs (#405)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from PIL import Image

from winnow.dedup import _align_search as _search
from winnow.hash.normalize import INVERSE_ORIENTATION, ORIENTATION_TRANSFORMS
from winnow.models.relations import PictureTransform

ALIGNMENT_TOLERANCE_PX: Final[float] = 2.0
"""Exactness in pixels at the working size of 640; larger pictures scale it up."""
_WORK_SIDE: Final = 640
_MIN_OVERLAP_PX: Final = 16
_MAX_ELONGATION: Final = 16
"""A strip this long keeps too few pixels across on the small search copies."""
_BIL: Final = Image.Resampling.BILINEAR
_Size = tuple[int, int]


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    """Geometry and shared-region verdict of aligning two decoded pictures."""

    complete: bool
    shared_region: bool
    transform: PictureTransform | None = None
    coverage_a: float | None = None
    coverage_b: float | None = None
    axis_scale_ratio: float | None = None
    flat_sides: tuple[bool, bool] = (False, False)


def coverage_tolerance(width: int, height: int) -> float:
    """Derive coverage tolerance from :data:`ALIGNMENT_TOLERANCE_PX`."""
    return 2.0 * ALIGNMENT_TOLERANCE_PX * (1.0 / width + 1.0 / height)


def axis_scale_tolerance(width: int, height: int) -> float:
    """Derive ``axis_scale_ratio`` tolerance from :data:`ALIGNMENT_TOLERANCE_PX`."""
    return 2.0 * ALIGNMENT_TOLERANCE_PX / float(min(width, height))


def invert_transform(tr: PictureTransform, sa: _Size, sb: _Size) -> PictureTransform:
    """Invert a mapping from ``a -> b`` into the exact mapping from ``b -> a``."""
    (wa, ha), (wb, hb) = sa, sb
    o, sx, sy = tr.orientation, tr.scale_x, tr.scale_y
    tx, ty = tr.translate_x, tr.translate_y
    if o <= 4:
        nsx, nsy = 1.0 / sx, 1.0 / sy
        ntx = wa - (wb - tx) / sx if o in (2, 3) else -tx / sx
        nty = ha - (hb - ty) / sy if o in (3, 4) else -ty / sy
    else:
        nsx, nsy = 1.0 / sy, 1.0 / sx
        ntx = wa - (hb - ty) / sy if o in (7, 8) else -ty / sy
        nty = ha - (wb - tx) / sx if o in (6, 7) else -tx / sx
    inv_o = INVERSE_ORIENTATION[o]
    return PictureTransform(
        orientation=inv_o, scale_x=nsx, scale_y=nsy, translate_x=ntx, translate_y=nty
    )


def _canonical_swap(first: Image.Image, second: Image.Image) -> bool | None:
    """Order smaller/less-clipped picture first. None means equal pixels."""
    ka = (first.width * first.height, first.width, first.height)
    kb = (second.width * second.height, second.width, second.height)
    if ka != kb:
        return ka > kb

    def digest(arr: Any) -> bytes:
        return hashlib.blake2b(arr.data, digest_size=16).digest()

    def key(img: Image.Image) -> tuple[int, bytes]:
        work = img.convert("RGB") if img.mode in ("P", "1") else img
        sm = work.resize((64, 64), _BIL, reducing_gap=3.0)
        arr = np.asarray(sm if sm.mode == "RGB" else sm.convert("RGB"))
        return int(np.count_nonzero((arr <= 2) | (arr >= 253))), digest(arr)

    sa, sb = key(first), key(second)
    if sa != sb:
        return sa > sb
    fa = first if first.mode == "RGB" else first.convert("RGB")
    fb = second if second.mode == "RGB" else second.convert("RGB")
    da, db = digest(np.asarray(fa)), digest(np.asarray(fb))
    return None if da == db else da > db


def _align_ordered(first: Image.Image, second: Image.Image) -> AlignmentResult:
    """Align an already-ordered pair and verify non-flat overlap agreement."""
    work_a, arr_a = _search.prepare_working(first, _WORK_SIDE)
    work_b, arr_b = _search.prepare_working(second, _WORK_SIDE)
    flat_a, flat_b = _search.is_flat(arr_a), _search.is_flat(arr_b)
    if flat_a or flat_b:
        return AlignmentResult(False, False, flat_sides=(flat_a, flat_b))
    hi = (_search.luma_of(arr_a), _search.luma_of(arr_b))
    tr = _search.find_transform((work_a, work_b), (first.size, second.size), hi)
    if tr is None:
        return AlignmentResult(True, False)
    (wa, ha), (wb, hb) = first.size, second.size
    ar_w, ar_h = (wa, ha) if tr.orientation <= 4 else (ha, wa)
    sx, sy, tx, ty = tr.scale_x, tr.scale_y, tr.translate_x, tr.translate_y
    bx0, by0 = max(0.0, tx), max(0.0, ty)
    bx1, by1 = min(float(wb), tx + ar_w * sx), min(float(hb), ty + ar_h * sy)
    if bx1 - bx0 < _MIN_OVERLAP_PX or by1 - by0 < _MIN_OVERLAP_PX:
        return AlignmentResult(True, False)
    ax0, ay0 = (bx0 - tx) / sx, (by0 - ty) / sy
    ax1, ay1 = (bx1 - tx) / sx, (by1 - ty) / sy
    ow_r, oh_r = min(ax1 - ax0, bx1 - bx0), min(ay1 - ay0, by1 - by0)
    cap = min(1.0, float(_WORK_SIDE) / max(ow_r, oh_r))
    ov_sz = (max(8, round(ow_r * cap)), max(8, round(oh_r * cap)))
    t_op = ORIENTATION_TRANSFORMS.get(tr.orientation)
    src_a = work_a if t_op is None else work_a.transpose(t_op)
    fa_x, fa_y = src_a.width / ar_w, src_a.height / ar_h
    fb_x, fb_y = work_b.width / wb, work_b.height / hb

    def warp(im: Image.Image, x0: float, y0: float, x1: float, y1: float) -> Any:
        aff = ((x1 - x0) / ov_sz[0], 0.0, x0, 0.0, (y1 - y0) / ov_sz[1], y0)
        w_im = im.transform(ov_sz, Image.Transform.AFFINE, aff, _BIL)
        return np.asarray(w_im, dtype=np.float32) * (1.0 / 255.0)

    ov_a = warp(src_a, ax0 * fa_x, ay0 * fa_y, ax1 * fa_x, ay1 * fa_y)
    ov_b = warp(work_b, bx0 * fb_x, by0 * fb_y, bx1 * fb_x, by1 * fb_y)
    if _search.is_flat(ov_a) or _search.is_flat(ov_b):
        return AlignmentResult(False, False)
    gn, ln = _search.overlap_ncc(_search.luma_of(ov_a), _search.luma_of(ov_b))
    if gn < 0.40 or max(gn, 0.5 * (gn + ln)) < 0.45:
        return AlignmentResult(True, False)
    low, high = sorted((sx, sy))
    cov_a = min(1.0, max(0.0, ((ax1 - ax0) * (ay1 - ay0)) / float(ar_w * ar_h)))
    cov_b = min(1.0, max(0.0, ((bx1 - bx0) * (by1 - by0)) / float(wb * hb)))
    return AlignmentResult(True, True, tr, cov_a, cov_b, high / low)


def align_picture_pair(first: Image.Image, second: Image.Image) -> AlignmentResult:
    """Align two decoded, orientation-normalized pictures deterministically.

    An alignment is not a verdict: pages of one layout with other words, and other
    photos inside equal borders, align too. What changed has to be measured next.

    Args:
        first: First decoded, orientation-normalized picture.
        second: Second decoded, orientation-normalized picture.

    Returns:
        Fitted alignment, coverages, axis stretch and shared-region verdict.

    Raises:
        ValueError: If either picture has non-positive width or height.
    """
    if first.width < 1 or first.height < 1 or second.width < 1 or second.height < 1:
        raise ValueError("images must have positive width and height")
    first, second = _search.opaque_8bit(first), _search.opaque_8bit(second)
    if any(max(p.size) >= _MAX_ELONGATION * min(p.size) for p in (first, second)):
        return AlignmentResult(False, False)
    if not _canonical_swap(first, second):
        return _align_ordered(first, second)
    res = _align_ordered(second, first)
    fl = (res.flat_sides[1], res.flat_sides[0])
    if res.transform is None:
        return AlignmentResult(res.complete, res.shared_region, flat_sides=fl)
    inv = invert_transform(res.transform, second.size, first.size)
    ca, cb, asr = res.coverage_b, res.coverage_a, res.axis_scale_ratio
    return AlignmentResult(res.complete, res.shared_region, inv, ca, cb, asr, fl)


__all__ = [
    "ALIGNMENT_TOLERANCE_PX",
    "AlignmentResult",
    "align_picture_pair",
    "axis_scale_tolerance",
    "coverage_tolerance",
    "invert_transform",
]
