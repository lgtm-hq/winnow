"""Coarse-to-fine FFT and Huber Gauss-Newton alignment search (#405)."""

from __future__ import annotations

import math
from typing import Any, Final

import numpy as np
from PIL import Image, ImageFilter

from winnow.models.relations import PictureTransform

_COARSE: Final = 48
_FAST_STOP: Final = 0.92
_MIN_COARSE: Final = 0.25
_LADDER: Final = (
    *(0.36, 0.45, 0.56, 0.69, 0.76, 0.83, 0.91),
    *(1.09, 1.19, 1.30, 1.45, 1.76, 2.16, 2.66),
)
_HUBER: Final = 0.05
_LUMA_W: Final = np.array((0.299, 0.587, 0.114), dtype=np.float32)
_BIL: Final = Image.Resampling.BILINEAR
_Cand = tuple[float, int, float, float, float, float]
_Size = tuple[int, int]
_Params = tuple[float, float, float, float]


def opaque_8bit(image: Image.Image) -> Image.Image:
    """Return the picture as seen on white paper, with at most 8 bits a channel.

    Pillow cuts 16-bit greyscale at 255 when it converts it, and drops an alpha
    channel together with what it hides. Other pictures are returned as they are.
    """
    if image.mode == "I" or image.mode.startswith("I;16"):
        deep = np.asarray(image)
        shift = max(0, int(deep.max()).bit_length() - 8)
        return Image.fromarray(np.clip(deep >> shift, 0, 255).astype(np.uint8))
    if not image.has_transparency_data:
        return image
    paper = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(paper, image.convert("RGBA")).convert("RGB")


def prepare_working(image: Image.Image, max_side: int) -> tuple[Image.Image, Any]:
    """Return bounded RGB copy and float32 RGB array in ``[0, 1]``."""
    w, h = image.size
    work = image.convert("RGB") if image.mode in ("P", "1") else image
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        sz = (max(2, round(w * s)), max(2, round(h * s)))
        work = work.resize(sz, _BIL, reducing_gap=3.0)
    work = work if work.mode == "RGB" else work.convert("RGB")
    return work, np.asarray(work, dtype=np.float32) * (1.0 / 255.0)


def luma_of(rgb: Any) -> Any:
    """Convert float32 RGB ``(h, w, 3)`` to BT.601 luminance ``(h, w)``."""
    return np.asarray(rgb @ _LUMA_W, dtype=np.float32)


def _resize_luma(src: Any, target: int | _Size) -> Any:
    """Resize a Pillow RGB image or float32 luma array to a size or max side."""
    cur = src.size if isinstance(src, Image.Image) else (src.shape[1], src.shape[0])
    s = min(1.0, target / max(cur)) if isinstance(target, int) else 0.0
    sz = (max(2, round(cur[0] * s)), max(2, round(cur[1] * s))) if s else target
    if isinstance(src, Image.Image):
        im = src if cur == sz else src.resize(sz, _BIL)
        return luma_of(np.asarray(im, dtype=np.float32) * (1.0 / 255.0))
    if cur == sz:
        return src
    im = Image.fromarray((np.clip(src, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    return np.asarray(im.resize(sz, _BIL), dtype=np.float32) / 255


def gradients(luma: Any, *, blur: bool = False) -> tuple[Any, Any]:
    """Compute central-difference gradients ``(gx, gy)`` with a zero 1px border."""
    src = luma
    if blur and luma.shape[0] >= 3 and luma.shape[1] >= 3:
        t = luma.copy()
        t[:, 1:-1] = 0.25 * luma[:, :-2] + 0.5 * luma[:, 1:-1] + 0.25 * luma[:, 2:]
        src = t.copy()
        src[1:-1, :] = 0.25 * t[:-2, :] + 0.5 * t[1:-1, :] + 0.25 * t[2:, :]
    gx, gy = np.zeros_like(src), np.zeros_like(src)
    gx[:, 1:-1] = 0.5 * (src[:, 2:] - src[:, :-2])
    gy[1:-1, :] = 0.5 * (src[2:, :] - src[:-2, :])
    return gx, gy


def _cgrad(luma: Any) -> Any:
    """Return complex blurred gradient ``gx + 1j * gy``."""
    gx, gy = gradients(luma, blur=True)
    return gx + 1j * gy


def orient_array(arr: Any, o: int) -> Any:
    """Apply EXIF display orientation ``1..8`` to an array."""
    out = np.swapaxes(arr, 0, 1) if o >= 5 else arr
    if o in (3, 4, 7, 8):
        out = out[::-1, :]
    return out[:, ::-1] if o in (2, 3, 6, 7) else out


def is_flat(rgb: Any) -> bool:
    """Tell whether an RGB array has too little contrast to verify a match."""
    if rgb.shape[0] < 3 or rgb.shape[1] < 3:
        return True
    dx = np.max(np.abs(rgb[:, 1:, :] - rgb[:, :-1, :]), axis=-1)
    dy = np.max(np.abs(rgb[1:, :, :] - rgb[:-1, :, :]), axis=-1)
    if int(np.count_nonzero(np.hypot(dx[:-1, :], dy[:, :-1]) > 0.04)) >= 16:
        return False
    return float(np.max(np.std(rgb, axis=(0, 1)))) < 0.012


def _sample(arr: Any, xs: Any, ys: Any) -> Any:
    """Bilinear-sample a 2D float32 array at ``(xs, ys)``."""
    h, w = arr.shape
    x0, y0 = np.floor(xs).astype(np.int32), np.floor(ys).astype(np.int32)
    fx, fy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    x0, x1 = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    y0, y1 = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    a, b = (1 - fx) * (1 - fy) * arr[y0, x0], fx * (1 - fy) * arr[y0, x1]
    return a + b + (1 - fx) * fy * arr[y1, x0] + fx * fy * arr[y1, x1]


def overlap_ncc(la: Any, lb: Any) -> tuple[float, float]:
    """Return ``(gradient_ncc, luma_ncc)`` between two equal-sized luma crops."""
    gx_a, gy_a = gradients(la)
    gx_b, gy_b = gradients(lb)
    ea = float(np.sum(gx_a * gx_a + gy_a * gy_a))
    eb = float(np.sum(gx_b * gx_b + gy_b * gy_b))
    gn = 0.0
    if ea > 1e-4 and eb > 1e-4:
        gn = float(np.sum(gx_a * gx_b + gy_a * gy_b)) / math.sqrt(ea * eb)
    da, db = la - float(la.mean()), lb - float(lb.mean())
    va, vb = float(np.sum(da * da)), float(np.sum(db * db))
    ln = float(np.sum(da * db)) / math.sqrt(va * vb) if va > 1e-4 and vb > 1e-4 else 0.0
    return gn, ln


def _bounds(sa: _Size, sb: _Size, p: _Params, pad: int) -> tuple[int, int, int, int]:
    """Return ``(ax0, ax1, ay0, ay1)`` overlap slice in ``a`` coordinates."""
    (wa, ha), (wb, hb), (sx, sy, tx, ty) = sa, sb, p
    return (
        max(pad, math.ceil((pad - tx) / sx)),
        min(wa - pad, math.floor((wb - 2 * pad - tx) / sx)),
        max(pad, math.ceil((pad - ty) / sy)),
        min(ha - pad, math.floor((hb - 2 * pad - ty) / sy)),
    )


def _fft_shift(la: Any, lb: Any, gb: Any | None = None) -> tuple[float, int, int]:
    """Find translation maximizing masked blurred gradient correlation."""
    ga, gb = _cgrad(la), _cgrad(lb) if gb is None else gb
    (ha, wa), (hb, wb) = ga.shape, gb.shape
    pa = (ga.real**2 + ga.imag**2).astype(np.float64)
    pb = (gb.real**2 + gb.imag**2).astype(np.float64)
    ta, tb = float(pa.sum()), float(pb.sum())
    if ta < 1e-6 or tb < 1e-6:
        return 0.0, 0, 0
    sh, sw = ha + hb - 1, wa + wb - 1
    prod = np.fft.fft2(gb, (sh, sw)) * np.conj(np.fft.fft2(ga, (sh, sw)))
    corr = np.roll(np.fft.ifft2(prod).real, (ha - 1, wa - 1), axis=(0, 1))
    ia = np.pad(pa, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ib = np.pad(pb, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    dy, dx = np.arange(1 - ha, hb)[:, None], np.arange(1 - wa, wb)[None, :]
    by0, by1 = np.maximum(0, dy), np.minimum(hb, dy + ha)
    bx0, bx1 = np.maximum(0, dx), np.minimum(wb, dx + wa)
    ay0, ay1, ax0, ax1 = by0 - dy, by1 - dy, bx0 - dx, bx1 - dx
    oh, ow = by1 - by0, bx1 - bx0
    eb = ib[by1, bx1] - ib[by0, bx1] - ib[by1, bx0] + ib[by0, bx0]
    ea = ia[ay1, ax1] - ia[ay0, ax1] - ia[ay1, ax0] + ia[ay0, ax0]
    ok = (oh >= max(8, min(ha, hb) // 3)) & (ow >= max(8, min(wa, wb) // 3))
    ok &= (ea > 1e-3) & (eb > 1e-3) & (np.maximum(ea / ta, eb / tb) >= 0.25)
    if not np.any(ok):
        return 0.0, 0, 0
    cov = (oh * ow) / float(min(ha * wa, hb * wb))
    raw = np.where(ok, corr / np.sqrt(np.where(ok, ea * eb, 1.0)), -1.0)
    sc = np.where(ok, raw * np.minimum(1.0, 0.75 + 0.25 * cov), -1.0)
    py, px = divmod(int(np.argmax(sc)), sc.shape[1])
    return float(sc[py, px]), py - ha + 1, px - wa + 1


def _dedup(cands: list[_Cand], limit: int) -> list[_Cand]:
    """Keep different top candidates with at most two per orientation."""
    seen: dict[int, int] = {}
    known: set[tuple[float, ...]] = set()
    out: list[_Cand] = []
    for item in sorted(cands, key=lambda c: c[0], reverse=True):
        place = (item[1], *(round(v, 2) for v in item[2:4]), *map(round, item[4:]))
        if place not in known and seen.get(item[1], 0) < 2:
            known.add(place)
            out.append(item)
            seen[item[1]] = seen.get(item[1], 0) + 1
            if len(out) >= limit:
                break
    return out


def _coarse_search(
    works: tuple[Image.Image, Image.Image], sizes: tuple[_Size, _Size]
) -> list[_Cand]:
    """Search orientations and scales on small copies to propose alignments."""
    (wa_f, ha_f), (wb_f, hb_f) = sizes
    la0, lb0 = _resize_luma(works[0], _COARSE), _resize_luma(works[1], _COARSE)
    hb0, wb0 = lb0.shape
    fb_x, fb_y, gb0 = wb0 / wb_f, hb0 / hb_f, _cgrad(lb0)
    las = [orient_array(la0, o) for o in range(1, 9)]
    cands: list[_Cand] = []

    def probe(o: int, sx: float, sy: float) -> None:
        ar_w, ar_h = (wa_f, ha_f) if o <= 4 else (ha_f, wa_f)
        tw, th = max(8, round(ar_w * sx * fb_x)), max(8, round(ar_h * sy * fb_y))
        if max(tw, th) > 2 * _COARSE:
            sc = float(_COARSE) / max(tw, th)
            sz_a = (max(8, round(tw * sc)), max(8, round(th * sc)))
            sz_b = (max(8, round(wb0 * sc)), max(8, round(hb0 * sc)))
            la_s, lb_s = _resize_luma(las[o - 1], sz_a), _resize_luma(lb0, sz_b)
            score, dy, dx = _fft_shift(la_s, lb_s)
            ex, ey = lb_s.shape[1] / wb_f, lb_s.shape[0] / hb_f
        else:
            la_s = _resize_luma(las[o - 1], (tw, th))
            score, dy, dx = _fft_shift(la_s, lb0, gb0)
            ex, ey = fb_x, fb_y
        rsx, rsy = (la_s.shape[1] / ar_w) / ex, (la_s.shape[0] / ar_h) / ey
        cands.append((score, o, rsx, rsy, dx / ex, dy / ey))

    for o in range(1, 9):
        ar_w, ar_h = (wa_f, ha_f) if o <= 4 else (ha_f, wa_f)
        if (lff := overlap_ncc(_resize_luma(las[o - 1], (wb0, hb0)), lb0)[1]) > 0.35:
            cands.append((lff * 0.95, o, wb_f / ar_w, hb_f / ar_h, 0.0, 0.0))
        rx, ry = wb_f / ar_w, hb_f / ar_h
        for sx, sy in sorted({(rx, ry), (1.0, 1.0), (rx, rx), (ry, ry)}):
            probe(o, sx, sy)

    top = _dedup(cands, 4)
    if top and top[0][0] >= _FAST_STOP:
        return top
    base = max(wb_f, hb_f) / max(wa_f, ha_f)
    for ratio in _LADDER:
        for o in range(1, 9):
            probe(o, base * ratio, base * ratio)
    return _dedup(cands, 5)


def _eval_lk(
    a_v: Any, lb: Any, gx_g: Any, gy_g: Any, q: _Params
) -> tuple[Any, Any, Any, float] | None:
    """Evaluate robust Huber residual for a linear luminance match."""
    xb, yb = q[0] * gx_g + q[2], q[1] * gy_g + q[3]
    bv = _sample(lb, xb, yb)
    ma, mb = float(a_v.mean()), float(bv.mean())
    va = float(np.mean((a_v - ma) ** 2))
    if va < 1e-7:
        return None
    gain = max(0.05, float(np.mean((a_v - ma) * (bv - mb))) / va)
    res = bv - (gain * a_v + mb - gain * ma)
    ar = np.abs(res)
    h = np.where(ar <= _HUBER, 0.5 * res * res, _HUBER * (ar - 0.5 * _HUBER))
    return res, xb, yb, float(np.mean(h))


def _refine_lk(la: Any, lb: Any, p: _Params, iters: int) -> _Params:
    """Refine ``(sx, sy, tx, ty)`` with Levenberg-Marquardt Huber alignment."""
    sx, sy, tx, ty = p
    (ha, wa), (hb, wb) = la.shape, lb.shape
    gxb, gyb = gradients(lb)
    lam = 1e-2
    for _ in range(iters):
        ax0, ax1, ay0, ay1 = _bounds((wa, ha), (wb, hb), (sx, sy, tx, ty), 1)
        if ax1 - ax0 < 8 or ay1 - ay0 < 8:
            break
        st = max(1, int(math.sqrt(((ax1 - ax0) * (ay1 - ay0)) / 10000)))
        xs = np.arange(ax0, ax1, st, dtype=np.float32)
        ys = np.arange(ay0, ay1, st, dtype=np.float32)
        gx_g, gy_g = np.meshgrid(xs, ys)
        a_v = la[ay0:ay1:st, ax0:ax1:st]
        cur = _eval_lk(a_v, lb, gx_g, gy_g, (sx, sy, tx, ty))
        if cur is None:
            break
        res, xb, yb, cur_loss = cur
        gx, gy = _sample(gxb, xb, yb), _sample(gyb, xb, yb)
        w = np.minimum(1.0, _HUBER / np.maximum(np.abs(res), 1e-6))
        cx, cy = float(gx_g.mean()), float(gy_g.mean())
        c0, c1 = (gx * (gx_g - cx)).ravel(), (gy * (gy_g - cy)).ravel()
        jac = np.stack([c0, c1, gx.ravel(), gy.ravel()], axis=1)
        jw = jac * w.ravel()[:, None]
        hm = jw.T @ jac
        damped = hm + lam * np.diag(np.maximum(np.diag(hm), 1e-6))
        dp = -np.linalg.lstsq(damped, jw.T @ (w * res).ravel(), rcond=None)[0]
        dsx, dsy, dtx, dty = float(dp[0]), float(dp[1]), float(dp[2]), float(dp[3])
        nxt_p = (sx + dsx, sy + dsy, tx + dtx - dsx * cx, ty + dty - dsy * cy)
        if nxt_p[0] <= 0.05 or nxt_p[1] <= 0.05:
            lam *= 10.0
            continue
        nxt = _eval_lk(a_v, lb, gx_g, gy_g, nxt_p)
        if nxt is not None and nxt[3] < cur_loss:
            sx, sy, tx, ty = nxt_p
            lam = max(1e-5, lam * 0.5)
            if max(abs(dsx * wa), abs(dsy * ha), abs(dtx), abs(dty)) < 1e-2:
                break
        elif (lam := lam * 5.0) > 1e5:
            break
    return sx, sy, tx, ty


def find_transform(
    works: tuple[Image.Image, Image.Image],
    sizes: tuple[_Size, _Size],
    hi_luma: tuple[Any, Any],
) -> PictureTransform | None:
    """Run coarse FFT search and three-level LK refinement to find a transform."""
    cands = _coarse_search(works, sizes)
    if not cands or cands[0][0] < _MIN_COARSE:
        return None
    sa, sb = sizes
    pool = [c for c in cands if c[0] >= max(_MIN_COARSE, cands[0][0] - 0.25)]
    b1 = ImageFilter.GaussianBlur(1)
    f0, f1 = works[0].filter(b1), works[1].filter(b1)
    l1 = (_resize_luma(f0, 128), _resize_luma(f1, 128))
    l2 = (_resize_luma(works[0], 320), _resize_luma(works[1], 320))
    levels = ((*l1, 12, 2, 0.28), (*l2, 12, 1, 0.30), (*hi_luma, 6, 1, 0.0))
    for la_lvl, lb_lvl, iters, keep, min_sc in levels:
        # A stamp can dominate the coarse page while repeated rows match upside
        # down. Recheck the upright grid once the individual letters are visible.
        if min_sc == 0 and sa == sb and pool[0][1] != 1:
            score = min(overlap_ncc(la_lvl, lb_lvl))
            if score > pool[0][0]:
                pool = [(score, 1, 1.0, 1.0, 0.0, 0.0)]
        hb, wb = lb_lvl.shape
        fb_x, fb_y = wb / sb[0], hb / sb[1]
        next_pool: list[_Cand] = []
        for _, o, sx, sy, tx, ty in pool:
            ar_w, ar_h = sa if o <= 4 else (sa[1], sa[0])
            la_o = orient_array(la_lvl, o)
            ha, wa = la_o.shape
            fa_x, fa_y = wa / ar_w, ha / ar_h
            p0 = (sx * fb_x / fa_x, sy * fb_y / fa_y, tx * fb_x, ty * fb_y)
            lsx, lsy, ltx, lty = _refine_lk(la_o, lb_lvl, p0, iters)
            ax0, ax1, ay0, ay1 = _bounds((wa, ha), (wb, hb), (lsx, lsy, ltx, lty), 0)
            if ax1 - ax0 < 8 or ay1 - ay0 < 8:
                continue
            sc = 1.0
            if min_sc > 0:
                xs = np.arange(ax0, ax1, dtype=np.float32)
                ys = np.arange(ay0, ay1, dtype=np.float32)
                gx_g, gy_g = np.meshgrid(xs, ys)
                wb_s = _sample(lb_lvl, lsx * gx_g + ltx, lsy * gy_g + lty)
                gn, ln = overlap_ncc(la_o[ay0:ay1, ax0:ax1], wb_s)
                ca = ((ax1 - ax0) * (ay1 - ay0)) / float(wa * ha)
                cb = min(1.0, ((ax1 - ax0) * lsx * (ay1 - ay0) * lsy) / float(wb * hb))
                sc = (0.5 * gn + 0.5 * ln) * (0.5 + 0.5 * max(ca, cb))
            fsx, fsy = lsx * fa_x / fb_x, lsy * fa_y / fb_y
            next_pool.append((sc, o, fsx, fsy, ltx / fb_x, lty / fb_y))
        pool = _dedup(next_pool, keep)
        if not pool or pool[0][0] < min_sc:
            return None
    _, o, sx, sy, tx, ty = pool[0]
    return PictureTransform(
        orientation=o, scale_x=sx, scale_y=sy, translate_x=tx, translate_y=ty
    )
