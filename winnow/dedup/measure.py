"""Measure an aligned picture pair and check uncertain frames (#405)."""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
from PIL import Image

from winnow.dedup import _align_search as _search
from winnow.dedup import _tone_map as _tone
from winnow.dedup import align as _al
from winnow.hash.normalize import ORIENTATION_TRANSFORMS
from winnow.models import relations as rel
from winnow.models.relations import PictureMeasurements, PictureTransform, PixelBox

DEFAULT_TONE_CURVE_POINTS: Final[int] = _tone.DEFAULT_TONE_CURVE_POINTS
CHANGED_AREA_TOLERANCE: Final[float] = 0.002
"""Area accuracy for the 640x480 patch control, never a floor for edits."""
_MEASURE_SIDE: Final = 1024
# The first pass already measures broad and colour-only changes. At full
# resolution look for fine strokes. On the generated copies even sharpening
# reached only 87 levels where the blurred seed also fired, against at least
# 231 at three pixels for one changed 24px digit.
_DETAIL_PEAK: Final = 102
_ISOLATED_PEAK: Final = 70
_TILE: Final = 512
_HALO: Final = 16
_LUMA_SEED: Final = 0.18
_BIL: Final = Image.Resampling.BILINEAR
_AFF: Final = Image.Transform.AFFINE
_YCBCR_T: Final = np.array(
    ((0.299, -0.168736, 0.5), (0.587, -0.331264, -0.418688), (0.114, 0.5, -0.081312)),
    dtype=np.float32,
)
_BoxF = tuple[float, float, float, float]


def _win3(arr: Any, op: Any | None) -> Any:
    """Apply separable 3x3 binomial blur (``op=None``) or reduction ``op``."""
    pw = ((1, 1), (1, 1)) if arr.ndim == 2 else ((1, 1), (1, 1), (0, 0))
    p = np.pad(arr, pw, mode="edge")
    if op is None:
        h = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
        return 0.25 * h[:-2] + 0.5 * h[1:-1] + 0.25 * h[2:]
    h = op(op(p[:, :-2], p[:, 1:-1]), p[:, 2:])
    return op(op(h[:-2], h[1:-1]), h[2:])


def _sym_box_dist(a: Any, b: Any, radius: int) -> Any:
    """Compute symmetric distance to each other's local ``[min, max]`` window."""
    la, ha, lb, hb = a, a, b, b
    for _ in range(radius):
        la, ha = _win3(la, np.minimum), _win3(ha, np.maximum)
        lb, hb = _win3(lb, np.minimum), _win3(hb, np.maximum)
    da, db = np.maximum(lb - a, a - hb), np.maximum(la - b, b - ha)
    dist = np.maximum(0.0, np.maximum(da, db))
    return dist if a.ndim == 2 else np.maximum(dist[..., 0], dist[..., 1])


def _has_enough_info(ov_a: Any, ov_b: Any) -> bool:
    """Reject smooth gradients, skies and pure 1D stripes lacking 2D structure."""
    stats: list[tuple[bool, bool]] = []
    for rgb in (ov_a, ov_b):
        bl = _win3(rgb, None)
        gx = 0.5 * (bl[:, 2:] - bl[:, :-2])[1:-1]
        gy = 0.5 * (bl[2:] - bl[:-2])[:, 1:-1]
        jxx, jyy = float((gx * gx).sum()), float((gy * gy).sum())
        jxy = float((gx * gy).sum())
        tr, d = jxx + jyy, math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
        l1, l2 = 0.5 * (tr + d), 0.5 * (tr - d)
        st = int(np.count_nonzero(np.max(np.hypot(gx, gy), axis=-1) > 0.025))
        r = l2 / max(l1, 1e-9)
        stats.append((st >= 24 and l2 >= 1.0 and r >= 0.01, l2 < 0.5 and r < 0.01))
    return (stats[0][0] or stats[1][0]) and not (stats[0][1] or stats[1][1])


def _crop_and_warp(im: Image.Image, box: _BoxF, sz: tuple[int, int]) -> Any:
    """Resample the fractional overlap directly onto the comparison grid."""
    left, top, right, bottom = box
    bounds = (left, top, min(right, im.width), min(bottom, im.height))
    # Prefer the exact pixel grid to blending a surround into an unscaled crop.
    if (round(right) - round(left), round(bottom) - round(top)) == sz:
        bounds = (round(left), round(top), round(right), round(bottom))
    rgb = im if im.mode == "RGB" else im.convert("RGB")
    crop = rgb.resize(sz, _BIL, box=bounds, reducing_gap=2.0)
    return np.asarray(crop, "f4") / 255.0


def _refine_target(src: Any, dst: Any) -> Any:
    """Snap sub-2.5px alignment residual on ``dst`` after tone matching."""
    h, w, _ = src.shape
    la, lb, p = _search.luma_of(src), _search.luma_of(dst), (1.0, 1.0, 0.0, 0.0)
    sx, sy, tx, ty = _search._refine_lk(la, lb, p, 6)
    dx = max(abs(tx), abs((sx - 1) * (w - 1) + tx))
    dy = max(abs(ty), abs((sy - 1) * (h - 1) + ty))
    if not 0.05 <= max(dx, dy) <= 2.5:
        return dst
    pad = np.pad(dst, ((3, 3), (3, 3), (0, 0)), mode="edge")
    im = Image.fromarray((pad * 255.0).round().astype("u1"))
    return (
        np.asarray(
            im.transform((w, h), _AFF, (sx, 0, tx + 3, 0, sy, ty + 3), _BIL), "f4"
        )
        / 255
    )


def _trim_plain_border(src: Any, dst: Any) -> tuple[int, int, int, int]:
    """Return ``(y0, y1, x0, x1)`` excluding uniform matching outer borders."""

    def trim(sa: Any, sb: Any, ax: int) -> tuple[int, int]:
        n = sa.shape[1 - ax]

        def plain(ra: Any, rb: Any) -> Any:
            a_ok = (np.max(np.abs(sa - ra), -1) <= 0.045).all(ax)
            return a_ok & (np.max(np.abs(sb - rb), -1) <= 0.045).all(ax)

        m0 = plain(sa[0, 0], sb[0, 0])
        m1 = plain(sa[-1, 0], sb[-1, 0]) if ax else plain(sa[0, -1], sb[0, -1])
        lo = 0 if bool(m0.all()) else int(np.argmin(m0))
        hi = n if bool(m1.all()) else n - int(np.argmin(m1[::-1]))
        return (lo, hi) if hi - lo >= 4 else (0, n)

    y0, y1 = trim(src, dst, 1)
    return y0, y1, *trim(src[y0:y1], dst[y0:y1], 0)


def _shifted_patch(a: Any, b: Any, box: PixelBox) -> bool:
    """Check whether one rigid shift explains an entire small mark and its rim."""
    x, y, right, bottom = box
    h, w = a.shape
    if max(right - x, bottom - y) > _HALO or min(x, y, w - right, h - bottom) < 4:
        return False
    # Keep two pixels around the mark in the reference so a shift cannot
    # simply push new ink out of view. Match the shape, not individual pixels.
    patch = a[y - 2 : bottom + 2, x - 2 : right + 2].astype("i2")
    nearby = b[y - 4 : bottom + 4, x - 4 : right + 4]
    windows = np.lib.stride_tricks.sliding_window_view(nearby, patch.shape)
    return bool(np.any(np.abs(windows - patch).max(axis=(-2, -1)) < _ISOLATED_PEAK / 2))


def _group_boxes(
    grow: Any,
    seed: Any,
    *,
    core: PixelBox | None = None,
    support: int = 10,
    luma: tuple[Any, Any] | None = None,
) -> tuple[int, list[PixelBox]]:
    """Group 8-connected 4x4 blocks and keep components with enough support."""
    h, w = grow.shape
    bh, bw = (h + 3) // 4, (w + 3) // 4
    pw = ((0, bh * 4 - h), (0, bw * 4 - w))
    gc = np.pad(grow, pw).reshape(bh, 4, bw, 4).sum((1, 3))
    sc = np.pad(seed, pw).reshape(bh, 4, bw, 4).sum((1, 3))
    # Neighbouring tiles can support the same component across a seam.
    # Only pixels inside the disjoint core contribute to area and boxes.
    visible = gc
    if core is not None:
        x, y, r, b = core
        grow = grow.copy()
        grow[: max(y, 0)] = grow[b:] = False
        grow[:, : max(x, 0)] = grow[:, r:] = False
        visible = np.pad(grow, pw).reshape(bh, 4, bw, 4).sum((1, 3))
    seen, kept, boxes = gc > 0, 0, []
    ys, xs = np.nonzero(seen)
    for sy, sx in zip(ys.tolist(), xs.tolist(), strict=True):
        if not seen[sy, sx]:
            continue
        stack, seen[sy, sx], cg, cs = [(sy, sx)], False, 0, 0
        y0, y1, x0, x1 = sy, sy, sx, sx
        reported = 0
        while stack:
            cy, cx = stack.pop()
            reported += int(visible[cy, cx])
            cg, cs = cg + int(gc[cy, cx]), cs + int(sc[cy, cx])
            y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
            for ny in range(max(0, cy - 1), min(bh, cy + 2)):
                for nx in range(max(0, cx - 1), min(bw, cx + 2)):
                    if seen[ny, nx]:
                        seen[ny, nx] = False
                        stack.append((ny, nx))
        if cg >= support and cs >= 3 and reported:
            bx0, by0 = x0 * 4, y0 * 4
            bx1, by1 = min(w, (x1 + 1) * 4), min(h, (y1 + 1) * 4)
            ry, rx = np.nonzero(grow[by0:by1, bx0:bx1])
            lx, ty = bx0 + int(rx.min()), by0 + int(ry.min())
            box = (lx, ty, bx0 + int(rx.max()) + 1, by0 + int(ry.max()) + 1)
            if luma is not None and _shifted_patch(*luma, box):
                continue
            kept += reported
            boxes.append(box)
    return kept, boxes


def _coherent_change(delta: Any, *, mapped: bool) -> Any:
    """Average signed residuals over 16px tiles, wider for subsampled chroma.

    A tone map leaves small colour errors in wide areas. Without one, compression
    moves no block by more than 3 levels, so a much smaller shift is an edit.
    """
    h, w = delta.shape[:2]

    def blocks(values: Any, step: int) -> Any:
        y, x = np.arange(0, h, step), np.arange(0, w, step)
        sums = np.add.reduceat(np.add.reduceat(values, y, axis=0), x, axis=1)
        sizes = np.outer(np.diff(y, append=h), np.diff(x, append=w))
        return sums / sizes[..., None]

    def expand(mask: Any, step: int) -> Any:
        return mask.repeat(step, 0).repeat(step, 1)[:h, :w]

    # Limit the contribution of sharp edges that fall between pixel centres.
    clipped = np.clip(delta, -24 / 255, 24 / 255)
    luma = np.abs(blocks(clipped[..., :1], 16)[..., 0]) > 8.5 / 255
    step, limit = (48, 13) if mapped else (24, 6)
    chroma = np.abs(blocks(clipped[..., 1:], step)).max(-1) > limit / 255
    return expand(luma, 16) | expand(chroma, step)


def _luma_support(dy3: Any, dy5: Any) -> Any:
    """Include the softer edge around a sharp stroke at either resolution."""
    return (dy3 > 0.11) | (dy5 > 0.07)


def _changed_regions(
    src: Any, dst: Any, *, mapped: bool = True
) -> tuple[int, list[PixelBox]]:
    """Count changed pixels and locate them on the overlap grid."""
    yca, ycb = src @ _YCBCR_T, dst @ _YCBCR_T
    y3a, y3b = _win3(yca[..., 0], None), _win3(ycb[..., 0], None)
    dy3 = _sym_box_dist(y3a, y3b, 1)
    dy5 = _sym_box_dist(_win3(y3a, None), _win3(y3b, None), 1)
    # Radius-2 chroma window absorbs 4:2:0 subsampling bleed on sharp edges.
    c5a = _win3(_win3(yca[..., 1:], None), None)
    c5b = _win3(_win3(ycb[..., 1:], None), None)
    dc5 = _sym_box_dist(c5a, c5b, 2)
    # Isolated chroma spikes are common in strongly compressed JPEG.
    seed = (dy3 > _LUMA_SEED) | (dy5 > 0.115) | (_win3(dc5, np.minimum) > 0.135)
    # Keep precise boxes when possible. A weak, coherent edit needs a wider view.
    if np.any(seed):
        grow = _luma_support(dy3, dy5) | (dc5 > 0.085)
        count, boxes = _group_boxes(grow, seed)
        if count:
            return count, boxes
    coarse = _coherent_change(yca - ycb, mapped=mapped)
    return _group_boxes(coarse, coarse) if np.any(coarse) else (0, [])


def _detail_tile(
    image: Image.Image, box: _BoxF, size: tuple[int, int], tile: PixelBox
) -> Image.Image:
    """Read one part of the shared grid without resizing the whole picture."""
    x, y, right, bottom = tile
    left, top, end_x, end_y = box
    if round(end_x) - round(left) == size[0]:
        left, end_x = round(left), round(end_x)
    if round(end_y) - round(top) == size[1]:
        top, end_y = round(top), round(end_y)
    sx, sy = (end_x - left) / size[0], (end_y - top) / size[1]
    if sx == sy == 1:
        dx, dy = round(left), round(top)
        patch = image.crop((x + dx, y + dy, right + dx, bottom + dy))
    else:
        bounds = (
            left + x * sx,
            top + y * sy,
            min(image.width, left + right * sx),
            min(image.height, top + bottom * sy),
        )
        patch = image.resize(
            (right - x, bottom - y),
            Image.Resampling.BICUBIC,
            box=bounds,
            reducing_gap=2.0,
        )
    return patch if patch.mode == "RGB" else patch.convert("RGB")


def _local_shift(a: Any, b: Any) -> tuple[int, int]:
    """Estimate a remaining integer shift from the surrounding detail.

    Work on projections first. Accept the offset only if it reduces the
    actual residual over the same interior, never by dropping an edge.
    """
    h, w = a.shape
    pad = min(_HALO // 2, min(h, w) // 4)
    if pad < 2:
        return 0, 0

    def offset(axis: int) -> int:
        x, y = a.mean(axis), b.mean(axis)
        n = len(x) - 2 * pad
        err = [np.abs(x[pad:-pad] - y[i : i + n]).sum() for i in range(2 * pad + 1)]
        return int(np.argmin(err)) - pad if min(err) < err[pad] else 0

    dy, dx = offset(1), offset(0)
    if not (dx or dy):
        return 0, 0

    # A new dot near a tile edge can leave one interior when shifted.
    # Require improvement in both, so a plain background cannot erase it.
    def middle(z: Any, row: int = 0, col: int = 0) -> Any:
        return z[pad + row : h - pad + row, pad + col : w - pad + col].astype("i2")

    ma, mb = middle(a), middle(b)
    before = np.abs(ma - mb).sum()
    if (
        np.abs(ma - middle(b, dy, dx)).sum() < before
        and np.abs(middle(a, -dy, -dx) - mb).sum() < before
    ):
        return dy, dx
    return 0, 0


def _strokes(
    a: Any, b: Any, core: PixelBox, *, finer: bool = True
) -> tuple[int, list[PixelBox]]:
    """Find both broad strokes and isolated peaks that survive a change of focus."""
    delta = np.abs(a.astype("i2") - b)
    peak = int(delta.max())
    if peak <= _ISOLATED_PEAK:
        return 0, []
    ya, yb = (_win3(z.astype("f4"), None) for z in (a, b))
    # Measure compression on shared edges. A few new strokes must not
    # estimate their own noise, even if they occupy hundreds of pixels.
    # Ignore weak gradients from resampling a smooth background.
    edges = np.minimum(np.abs(a - ya), np.abs(b - yb)) > 8
    residual = delta[edges]
    rank = 2 * residual.size // 3
    noise = int(np.partition(residual, rank)[rank]) if residual.size else 0
    # The upper third can contain edited strokes. The displaced receipt
    # reached 145 levels with edge noise 11. The cap sits between the
    # screenshot boundary (203) and the weakest clean 24px stroke (231).
    limit = max(_ISOLATED_PEAK, min(208, 16 * noise))
    # The first pass already tested broad strokes on an uncapped grid.
    broad = finer and peak > _DETAIL_PEAK
    if broad:
        dist = _sym_box_dist(ya, yb, 1) / 255
        seed = (dist > _LUMA_SEED) & (delta > _DETAIL_PEAK)
        if np.any(seed):
            wide = _sym_box_dist(_win3(ya, None), _win3(yb, None), 1) / 255
            count, boxes = _group_boxes(
                _luma_support(dist, wide), seed, core=core, luma=(a, b)
            )
            if count:
                return count, boxes
    if peak <= limit:
        return 0, []
    # One pixel of neighbourhood tolerance can hide the entire stroke.
    # Require the same sign and half the contrast when either side is blurred.
    da, db = a - yb, ya - b
    contrast = np.maximum(np.minimum(da, db), np.minimum(-da, -db))
    seed = (delta > limit) & (contrast > limit / 2)
    if not np.any(seed):
        return 0, []
    return _group_boxes(delta > limit / 2, seed, core=core, support=3, luma=(a, b))


def _detail_changes(
    first: Image.Image,
    second: Image.Image,
    box_a: _BoxF,
    box_b: _BoxF,
    size: tuple[int, int],
    mapping: list[Any],
    full: bool = False,
) -> tuple[int, int, list[PixelBox]]:
    """Check all tiles for small edits, counting each pixel only in its core."""
    width, height = size
    finer = max(size) > _MEASURE_SIDE
    count = unmapped = 0
    boxes: list[PixelBox] = []
    for y in range(0, height, _TILE):
        for x in range(0, width, _TILE):
            x0, y0 = max(x - _HALO, 0), max(y - _HALO, 0)
            x1 = min(x + _TILE + _HALO, width)
            y1 = min(y + _TILE + _HALO, height)
            tile = (x0, y0, x1, y1)
            src = _detail_tile(first, box_a, size, tile)
            dst = _detail_tile(second, box_b, size, tile)
            a, b = np.asarray(src.convert("L")), np.asarray(dst.convert("L"))
            if np.abs(a.astype("i2") - b).max() <= _ISOLATED_PEAK:
                continue
            dy, dx = (0, 0) if full else _local_shift(a, b)
            left, top = max(0, -dx), max(0, -dy)
            right, bottom = x1 - x0 - max(0, dx), y1 - y0 - max(0, dy)
            a = a[top:bottom, left:right]
            b = b[top + dy : bottom + dy, left + dx : right + dx]
            ox, oy = x0 + left, y0 + top
            core = (x - ox, y - oy, x + _TILE - ox, y + _TILE - oy)
            n, _ = _strokes(a, b, core, finer=finer)
            if not n:
                continue
            unmapped += n
            rgb = np.asarray(src, "f4")[top:bottom, left:right] / 255
            mapped = _search.luma_of(_tone.apply_tone_map(rgb, *mapping))
            n, local = _strokes(
                (mapped * 255).round().astype("u1"), b, core, finer=finer
            )
            count += n
            boxes.extend(
                (x0 + ox, y0 + oy, x1 + ox, y1 + oy) for x0, y0, x1, y1 in local
            )
    return count, unmapped, boxes


def _structure_retained(ov_a: Any, ov_b: Any, changed: bool) -> float | None:
    """Measure how much of the more detailed picture's edge structure survives."""
    gx_a, gy_a = _search.gradients(_search.luma_of(ov_a), blur=True)
    gx_b, gy_b = _search.gradients(_search.luma_of(ov_b), blur=True)
    # A single common horizon can explain an otherwise unrelated thumbnail.
    if not changed:
        for a, b in ((gx_a, gx_b), (gy_a, gy_b)):
            energy = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
            if float((a * b).sum()) <= 0.1 * energy:
                return None
    ma, mb = np.hypot(gx_a, gy_a), np.hypot(gx_b, gy_b)
    ea, eb = float(ma.sum()), float(mb.sum())
    if ea >= eb:
        rx, ry, rm, ox, oy = gx_a, gy_a, ma, gx_b, gy_b
    else:
        rx, ry, rm, ox, oy = gx_b, gy_b, mb, gx_a, gy_a
    active = rm > max(0.015, float(np.percentile(rm, 90)) * 0.2)
    if not np.any(active):
        return 0.0
    inv = np.where(active, 1.0 / np.maximum(rm, 1e-6), 0.0)
    rx_u, ry_u, pox, poy = rx * inv, ry * inv, np.pad(ox, 1), np.pad(oy, 1)
    best, (h, w) = np.zeros_like(rm), rm.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            s = (slice(dy, dy + h), slice(dx, dx + w))
            best = np.maximum(best, rx_u * pox[s] + ry_u * poy[s])
    ref_m, got_p = rm[active], best[active]
    pos = got_p > 0.008
    if not np.any(pos):
        return 0.0
    gain = min(3.0, max(1.0, 1.0 / max(float(np.median(got_p[pos] / ref_m[pos])), 0.1)))
    kept = np.where(pos, np.minimum(1.0, (got_p * gain) / ref_m), 0.0)
    return min(1.0, max(0.0, float(np.sum(ref_m * kept) / np.sum(ref_m))))


def _map_boxes(
    boxes: list[PixelBox],
    sz: tuple[int, int],
    t_box: _BoxF,
    t_sz: tuple[int, int],
    ori: int = 0,
) -> tuple[PixelBox, ...]:
    """Convert overlap-grid boxes into valid ``PixelBox`` coordinates of ``second``."""
    (ow, oh), (tx0, ty0, tx1, ty1), (tw, th) = sz, t_box, t_sz
    sx, sy = (tx1 - tx0) / ow, (ty1 - ty0) / oh
    mapped: set[PixelBox] = set()
    for x0, y0, x1, y1 in boxes:
        u0, v0, u1, v1 = tx0 + x0 * sx, ty0 + y0 * sy, tx0 + x1 * sx, ty0 + y1 * sy
        if ori:
            aw, ah = (tw, th) if ori <= 4 else (th, tw)
            if ori in (2, 3, 6, 7):
                u0, u1 = aw - u1, aw - u0
            if ori in (3, 4, 7, 8):
                v0, v1 = ah - v1, ah - v0
            if ori >= 5:
                u0, v0, u1, v1 = v0, u0, v1, u1
        lx = max(0, min(tw - 1, math.floor(u0)))
        ty = max(0, min(th - 1, math.floor(v0)))
        rx = max(lx + 1, min(tw, math.ceil(u1)))
        by = max(ty + 1, min(th, math.ceil(v1)))
        mapped.add((lx, ty, rx, by))
    return tuple(sorted(mapped))


def _overlap_boxes(
    src_a: Image.Image, b_img: Image.Image, tr: PictureTransform
) -> tuple[_BoxF, _BoxF]:
    """Use the same overlap and pixel snapping for both comparison grids."""
    (aw, ah), (wb, hb) = src_a.size, b_img.size
    sx, sy, tx, ty = tr.scale_x, tr.scale_y, tr.translate_x, tr.translate_y
    bx0, by0 = max(0.0, tx), max(0.0, ty)
    bx1, by1 = min(float(wb), tx + aw * sx), min(float(hb), ty + ah * sy)
    box_a: _BoxF = ((bx0 - tx) / sx, (by0 - ty) / sy, (bx1 - tx) / sx, (by1 - ty) / sy)
    box_b: _BoxF = (bx0, by0, bx1, by1)
    # Avoid interpolating across clipped highlights for subpixel alignment drift.
    drift = max(abs(tx), abs(ty), abs(aw * sx + tx - wb), abs(ah * sy + ty - hb))
    if (
        src_a.size == b_img.size
        and drift <= _al.ALIGNMENT_TOLERANCE_PX * max(wb, hb) / 640
    ):
        # Compare residuals at corresponding pixel centres before discarding a shift.
        def sample(im: Image.Image, box: _BoxF) -> Any:
            thumb = im.resize((128, 128), Image.Resampling.NEAREST, box=box)
            return np.asarray(thumb.convert("RGB"), "f4")

        full = (0.0, 0.0, float(wb), float(hb))
        found = sample(src_a, box_a) - sample(b_img, box_b)
        snapped = sample(src_a, full) - sample(b_img, full)
        if np.abs(snapped).mean() <= np.abs(found).mean():
            box_a = box_b = full
    return box_a, box_b


def _smooth_residual(
    a: Image.Image, b: Image.Image, box_a: _BoxF, box_b: _BoxF
) -> float:
    """Compare smooth pixels from the whole overlap.

    A sparse look also likes a whole-pixel shift for a copy that was really
    rescaled by a fraction of a percent.
    """
    x, y, r, d = box_a
    cap = min(1.0, _MEASURE_SIDE / max(r - x, d - y))
    size = (max(1, round((r - x) * cap)), max(1, round((d - y) * cap)))

    def sample(im: Image.Image, box: _BoxF) -> Any:
        return np.asarray(im.convert("L").resize(size, _BIL, box=box), "i2")

    return float(np.abs(sample(a, box_a) - sample(b, box_b)).mean())


def _integer_overlap(
    a: Image.Image, b: Image.Image, box_a: _BoxF, box_b: _BoxF
) -> tuple[_BoxF, _BoxF]:
    """Check for a pure crop before resampling the high-resolution tiles."""
    if box_a == box_b:
        return box_a, box_b
    x, y, r, d = box_a
    u, v, s, t = box_b
    tol = _al.ALIGNMENT_TOLERANCE_PX * max(r - x, d - y) / 640
    if max(abs(r - x - (s - u)), abs(d - y - (t - v))) > tol:
        return box_a, box_b

    def sample(im: Image.Image, box: _BoxF) -> Any:
        thumb = im.resize((128, 128), Image.Resampling.NEAREST, box=box)
        return np.asarray(thumb.convert("L"), "i2")

    # Test every integer between the offsets at the two ends of each axis,
    # allowing one extra pixel for translation error. Bound work on panoramas.
    def shifts(lo: float, hi: float) -> range:
        mid = round((lo + hi) / 2)
        start = max(mid - 8, math.floor(min(lo, hi)) - 1)
        end = min(mid + 8, math.ceil(max(lo, hi)) + 1)
        return range(start, end + 1)

    fitted = box_a, box_b
    best = np.abs(sample(a, box_a) - sample(b, box_b)).sum()
    for dx in shifts(u - x, s - r):
        for dy in shifts(v - y, t - d):
            left, top = max(0, -dx), max(0, -dy)
            right, bottom = min(a.width, b.width - dx), min(a.height, b.height - dy)
            if right <= left or bottom <= top:
                continue
            ca = (left, top, right, bottom)
            cb = (left + dx, top + dy, right + dx, bottom + dy)
            error = np.abs(sample(a, ca) - sample(b, cb)).sum()
            if error < best:
                best, box_a, box_b = error, ca, cb
    if (box_a, box_b) == fitted or _smooth_residual(
        a, b, box_a, box_b
    ) < _smooth_residual(a, b, *fitted):
        return box_a, box_b
    return fitted


def _corner_error(a: Image.Image, b: Image.Image, tr: PictureTransform) -> float:
    """Compare oriented frames in the same order used to fit the transform."""

    def error(src: int, dst: int, scale: float, shift: float) -> float:
        # Both signed endpoint errors are in b. Divide by the scale when
        # a is smaller so that reversing the transform gives the same error.
        return max(abs(shift), abs(shift + scale * src - dst)) / max(1.0, scale)

    return max(
        error(a.width, b.width, tr.scale_x, tr.translate_x),
        error(a.height, b.height, tr.scale_y, tr.translate_y),
    )


def _measure_ordered(
    a_img: Image.Image,
    b_img: Image.Image,
    al: _al.AlignmentResult,
    *,
    points: int,
    swapped: bool | None,
    full: bool = False,
) -> PictureMeasurements:
    """Measure an already-ordered pair, mirroring when ``swapped``."""
    if not al.complete or not al.shared_region or al.transform is None:
        return PictureMeasurements(complete=al.complete, shared_region=False)
    tr: PictureTransform = al.transform
    t_op = ORIENTATION_TRANSFORMS.get(tr.orientation)
    src_a = a_img if t_op is None else a_img.transpose(t_op)
    if not full:
        box_a, box_b = _overlap_boxes(src_a, b_img, tr)
    else:
        box_a = (0.0, 0.0, float(src_a.width), float(src_a.height))
        box_b = (0.0, 0.0, float(b_img.width), float(b_img.height))
    ow_r = min(box_a[2] - box_a[0], box_b[2] - box_b[0])
    oh_r = min(box_a[3] - box_a[1], box_b[3] - box_b[1])
    cap = min(1.0, float(_MEASURE_SIDE) / max(ow_r, oh_r))
    sz = (max(8, round(ow_r * cap)), max(8, round(oh_r * cap)))
    ov_a, ov_b = _crop_and_warp(src_a, box_a, sz), _crop_and_warp(b_img, box_b, sz)
    if not _has_enough_info(ov_a, ov_b):
        return PictureMeasurements(complete=False, shared_region=False)
    tm, *mapping = _tone.fit_tone_map(ov_a, ov_b, points=points)
    from_a = tm.source == "a"
    ov_s, ov_d = (ov_a, ov_b) if from_a else (ov_b, ov_a)
    mapped = _tone.apply_tone_map(ov_s, *mapping)
    dst = ov_d if full else _refine_target(mapped, ov_d)
    count, raw = _changed_regions(mapped, dst)
    # The map can take a recoloured object for a new tone. Look without it too.
    unmapped, _ = _changed_regions(
        ov_s, ov_d if full else _refine_target(ov_s, ov_d), mapped=False
    )
    struct = _structure_retained(ov_s, dst, bool(raw))
    if struct is None:
        return PictureMeasurements(complete=False, shared_region=False)
    grid = sz
    # Either nonzero area already records a change. Do not mix resolutions.
    if not (count or unmapped):
        if not full:
            box_a, box_b = _integer_overlap(src_a, b_img, box_a, box_b)
        grid = (
            min(round(b[2]) - round(b[0]) for b in (box_a, box_b)),
            min(round(b[3]) - round(b[1]) for b in (box_a, box_b)),
        )
        src, target = (src_a, b_img) if from_a else (b_img, src_a)
        first, second = (box_a, box_b) if from_a else (box_b, box_a)
        count, unmapped, raw = _detail_changes(
            src, target, first, second, grid, mapping, full
        )
    area = unmapped_area = 0.0
    if count or unmapped:
        y0, y1, x0, x1 = _trim_plain_border(ov_a, ov_b)
        # Keep the first pass's plain-border estimate on the finer grid.
        scale = (grid[0] * grid[1]) / (sz[0] * sz[1])
        content = (y1 - y0) * (x1 - x0) * scale
        area, unmapped_area = min(1.0, count / content), min(1.0, unmapped / content)
    # Inverting twice loses low bits of the original fitted transform.
    inverse = _al.invert_transform(tr, a_img.size, b_img.size)
    if swapped:
        tr_o = inverse
        ca, cb = al.coverage_b, al.coverage_a
        tm_o = tm.model_copy(update={"source": "b" if from_a else "a"})
        boxes = _map_boxes(raw, grid, box_a, a_img.size, tr.orientation)
    else:
        tr_o, ca, cb, tm_o = tr, al.coverage_a, al.coverage_b, tm
        boxes = _map_boxes(raw, grid, box_b, b_img.size)
    corner_error = _corner_error(src_a, b_img, tr)
    return PictureMeasurements(
        frame_match="corners" if corner_error <= rel.MAX_CORNER_ERROR_PX else None,
        corner_error_px=corner_error,
        complete=True,
        shared_region=True,
        transform=tr_o,
        reverse_transform=(
            "equal_pixels" if swapped is None else tr if swapped else inverse
        ),
        coverage_a=ca,
        coverage_b=cb,
        tone_map=tm_o,
        changed_area=area,
        changed_area_unmapped=unmapped_area,
        changed_boxes=boxes,
        structure_retained=struct,
        axis_scale_ratio=al.axis_scale_ratio,
    )


def measure_picture_pair(
    first: Image.Image,
    second: Image.Image,
    *,
    tone_curve_points: int = DEFAULT_TONE_CURVE_POINTS,
    bounds: rel.PictureBounds | None = None,
) -> PictureMeasurements:
    """Align and measure two decoded, orientation-normalized pictures.

    Changed area excludes plain borders. Boxes are in the second picture.
    A first pass uses up to 1,024 samples on the long side. If both areas
    are zero, check for short strokes at the smaller overlap's resolution,
    even if the first pass already used every pixel. On generated totals,
    all digit pairs registered from a nominal 12 px in the default font
    (black, grey or blue on white), both clean and at matching JPEG quality
    down to 50. Differently compressed pairs can need larger type.
    A point becoming a comma, or l becoming I, may be missed up to 16 px. So can
    edits in pale text when each copy has its own grain. Halving and restoring
    text or shifting halftone by half a pixel can register as changes.
    Boxes can split at tile boundaries. Fine changes of hue alone, low-contrast
    marks, local blur and mosaics that preserve average colour may go unseen.
    Greyscale conversion can register as an edit if only one logo had colour.
    A recoloured half or object can be taken for a new tone: the changed area is
    then zero, but not the one measured without the map. Only both at zero mean
    unchanged. Pale marks on a pale ground stay unseen in both.
    The fit error is the median per-sample RGB root mean square on a unit scale.

    Args:
        first: First decoded, orientation-normalized picture.
        second: Second decoded, orientation-normalized picture.
        tone_curve_points: Knots per channel in the monotone tone curve.
        bounds: When verifying, check uncertain corners against the full frame
            only if the aligned result otherwise passes these bounds unchanged.

    Returns:
        Completed measurements, completed negative, or incomplete when flat.

    Raises:
        ValueError: If either image is empty or the knot count is outside 2..17.
    """
    if first.width < 1 or first.height < 1 or second.width < 1 or second.height < 1:
        raise ValueError("images must have positive width and height")
    if not 2 <= tone_curve_points <= DEFAULT_TONE_CURVE_POINTS:
        raise ValueError("tone_curve_points must be between 2 and 17")
    a_img, b_img = _search.opaque_8bit(first), _search.opaque_8bit(second)
    if any(max(p.size) >= _al._MAX_ELONGATION * min(p.size) for p in (a_img, b_img)):
        return PictureMeasurements(complete=False, shared_region=False)
    swapped = _al._canonical_swap(a_img, b_img)
    if swapped:
        a_img, b_img = b_img, a_img
    al = _al._align_ordered(a_img, b_img)
    points, same = tone_curve_points, rel.RelationTier.SAME_PICTURE
    result = _measure_ordered(a_img, b_img, al, points=points, swapped=swapped)
    if (
        bounds is not None
        and al.transform is not None
        and result.frame_match is None
        and result.covered_without_changes
        and rel.judge_picture(result, bounds=bounds).tier == same
    ):
        # Sparse detail can let the fit drift. Keep its measurements, and check
        # the full frames without allowing either pass to crop back to overlap.
        # Stretch is measured by the fit. Inferring it again from rounded
        # export dimensions would reject intact copies with matching pixels.
        check = _measure_ordered(
            a_img, b_img, al, points=points, swapped=swapped, full=True
        )
        if (
            check.covered_without_changes
            and rel.judge_picture(check, bounds=bounds).tier == same
        ):
            result = result.model_copy(update={"frame_match": "full_frame"})
    return result
