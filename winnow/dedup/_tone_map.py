"""Robust global tone-map fitting: monotone per-channel curves then a 3x3 matrix."""

from __future__ import annotations

import math
from typing import Any, Final, Literal

import numpy as np

from winnow.models.relations import ToneMap

DEFAULT_TONE_CURVE_POINTS: Final[int] = 17
_SAMPLE_BUDGET: Final = 4096
_Side = Literal["a", "b"]


def _pava_unit(values: Any) -> Any:
    """Project a 1D sequence onto non-decreasing values in ``[0, 1]``."""
    blocks: list[tuple[float, int]] = []
    for raw in values:
        val, cnt = float(raw), 1
        while blocks and blocks[-1][0] > val:
            pv, pc = blocks.pop()
            val, cnt = (pv * pc + val * cnt) / (pc + cnt), pc + cnt
        blocks.append((val, cnt))
    vals, cnts = [v for v, _ in blocks], [c for _, c in blocks]
    return np.clip(np.repeat(vals, cnts), 0.0, 1.0)


def apply_tone_map(rgb: Any, curves: Any, matrix: Any) -> Any:
    """Apply monotone curves ``(3, K)`` then 3x3 matrix to float32 RGB in ``[0, 1]``."""
    knots = np.linspace(0.0, 1.0, curves.shape[1], dtype=np.float32)
    out = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(rgb[..., c], knots, curves[c].astype(np.float32))
    return np.clip(out @ matrix.T.astype(np.float32), 0.0, 1.0)


def _fit_irls(bases: list[Any], y: Any, ident: Any, init_m: Any) -> Any:
    """Run Huber-then-Tukey IRLS with block-coordinate monotone curves and 3x3 mat."""
    n, k = len(y), len(ident)
    d1 = np.diff(np.eye(k), 1, axis=0)
    # Penalizing slope deviation from 1 keeps unobserved ends (e.g. black ink) linear.
    prior = 1e-4 * (d1.T @ d1) + 1e-6 * np.eye(k)
    curves, mat = np.tile(ident, (3, 1)), init_m.copy()
    u = np.column_stack([bases[c] @ curves[c] for c in range(3)])
    w = np.ones(n, dtype=np.float64)
    for step in range(5):
        ws = max(float(w.sum()), 1.0)
        pen, mtm = ws * prior, mat.T @ mat
        for c in range(3):
            if float(mtm[c, c]) < 1e-6:
                continue
            other = sum(float(mtm[c, j]) * u[:, j] for j in range(3) if j != c)
            z = (y @ mat[:, c] - other) / float(mtm[c, c])
            bw = bases[c] * w[:, None]
            curves[c] = _pava_unit(
                np.linalg.solve(bw.T @ bases[c] + pen, bw.T @ z + pen @ ident)
            )
            u[:, c] = bases[c] @ curves[c]
        uw, eye = u * w[:, None], (1e-4 * ws) * np.eye(3)
        mat = np.linalg.solve(uw.T @ u + eye, uw.T @ y + eye).T
        err = np.sqrt(np.mean((np.clip(u @ mat.T, 0.0, 1.0) - y) ** 2, 1))
        med = float(np.median(err))
        huber = np.minimum(1.0, max(0.03, med * 2.5) / np.maximum(err, 1e-6))
        r = err / (4.685 * max(0.02, med * 1.4826))
        tukey = np.where(r < 1.0, (1.0 - r * r) ** 2, 0.0)
        w = huber if (step < 2 or float(tukey.sum()) < 0.05 * n) else tukey
    return curves, mat, med, float(np.sqrt(np.mean(err * err)))


def _fit_way(src: Any, dst: Any, k: int) -> tuple[Any, Any, float, float]:
    """Fit ``src -> dst`` from channel-wise and linear starts, keeping the better."""
    x, y, rows, bases = src.astype("f8"), dst.astype("f8"), np.arange(len(src)), []
    for c in range(3):
        sc = np.clip(x[:, c], 0.0, 1.0) * (k - 1)
        idx = np.minimum(np.floor(sc).astype(np.int32), k - 2)
        b = np.zeros((len(x), k), dtype=np.float64)
        b[rows, idx], b[rows, idx + 1] = 1.0 - (sc - idx), sc - idx
        bases.append(b)
    ident = np.linspace(0.0, 1.0, k, dtype=np.float64)
    best: tuple[Any, Any, float, float] = _fit_irls(bases, y, ident, np.eye(3))
    if best[2] < 0.015:
        return best
    eye = (1e-4 * len(y)) * np.eye(3)
    m0 = np.linalg.solve(x.T @ x + eye, x.T @ y + eye).T
    alt: tuple[Any, Any, float, float] = _fit_irls(bases, y, ident, m0)
    return alt if alt[2:] < best[2:] else best


def _best_dir(sa: Any, sb: Any, k: int) -> tuple[_Side, Any, Any, float, float]:
    """Pick the mapping direction with the lower total error.

    The median would hide highlights that one side has clipped and that no curve
    can bring back.
    """
    fa, fb = _fit_way(sa, sb, k), _fit_way(sb, sa, k)
    return ("a", *fa) if fa[3] <= fb[3] else ("b", *fb)


def fit_tone_map(
    ov_a: Any, ov_b: Any, *, points: int = DEFAULT_TONE_CURVE_POINTS
) -> tuple[ToneMap, Any, Any]:
    """Fit the better global tone map between aligned RGB overlaps."""
    sl = slice(3, -3) if min(ov_a.shape[:2]) > 12 else slice(None)
    ia, ib = ov_a[sl, sl], ov_b[sl, sl]
    st = max(1, int(math.sqrt((ia.shape[0] * ia.shape[1]) / _SAMPLE_BUDGET)))
    sa, sb = ia[::st, ::st].reshape(-1, 3), ib[::st, ::st].reshape(-1, 3)
    src, curves, mat, med, rms = _best_dir(sa, sb, 2)
    # Keep linear curves unless extra knots genuinely beat compression ringing.
    if points > 2 and (med > 0.004 or rms > 0.025):
        alt = _best_dir(sa, sb, points)
        if med - alt[3] > 0.004 or rms - alt[4] > 0.025:
            src, curves, mat, med, rms = alt
    if curves.shape[1] < points:
        curves = np.linspace(curves[:, 0], curves[:, 1], points, axis=1)
    tm = ToneMap(source=src, curves=curves.tolist(), matrix=mat.tolist(), fit_error=med)
    return tm, curves, mat
