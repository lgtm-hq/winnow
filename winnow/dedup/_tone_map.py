"""Robust global tone-map fitting: monotone per-channel curves then a 3x3 matrix."""

from __future__ import annotations

from typing import Any, Final, Literal

import numpy as np

from winnow.models.relations import ToneMap

DEFAULT_TONE_CURVE_POINTS: Final[int] = 17
_TILES: Final = 8
_SAMPLES: Final = 8  # per side of each tile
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


def apply_tone_map(rgb: Any, curves: Any, matrix: Any, offset: Any) -> Any:
    """Apply monotone curves ``(3, K)``, a 3x3 matrix and an offset to RGB."""
    knots = np.linspace(0.0, 1.0, curves.shape[1], dtype=np.float32)
    out = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(rgb[..., c], knots, curves[c].astype(np.float32))
    mixed = out @ matrix.T.astype(np.float32) + offset.astype(np.float32)
    return np.clip(mixed, 0.0, 1.0)


def _fit_way(x: Any, y: Any, k: int) -> tuple[Any, Any, Any, float, float]:
    """Fit monotone curves with robust weights, then check for global mixing."""
    n, ident = len(x), np.linspace(0, 1, k)
    bases = []
    for channel in x.T:
        sc = channel * (k - 1)
        idx = np.minimum(sc.astype(int), k - 2)
        b = np.zeros((n, k))
        b[np.arange(n), idx], b[np.arange(n), idx + 1] = 1 - (sc - idx), sc - idx
        bases.append(b)
    # A slope near one keeps unobserved ends (e.g. black ink) linear.
    d1 = np.diff(np.eye(k), axis=0)
    prior = 1e-4 * (d1.T @ d1) + 1e-6 * np.eye(k)
    curves, u = np.empty((3, k)), x.copy()
    # Cauchy weights start at the identity so even a large edit has little leverage.
    for _ in range(5):
        w = 1 / (1 + np.mean((u - y) ** 2, axis=1) / 0.03**2)
        pen = max(float(w.sum()), 1.0) * prior
        for c, basis in enumerate(bases):
            bw = basis * w[:, None]
            curves[c] = _pava_unit(
                np.linalg.solve(bw.T @ basis + pen, bw.T @ y[:, c] + pen @ ident)
            )
            u[:, c] = basis @ curves[c]
    err = np.sqrt(np.mean((u - y) ** 2, axis=1))

    def tiles(values: Any) -> Any:
        return values.reshape(_TILES, _SAMPLES, _TILES, _SAMPLES).mean((1, 3))

    # Require gains across the coloured part of the picture, not just one logo.
    mat, offset = np.eye(3), np.zeros(3)
    coloured = tiles(np.ptp(x, axis=1)) > 5 / 255
    if coloured.sum() >= 8 and err.mean() > 0.002:
        # Omit clipped levels (including a few levels of JPEG noise).
        mixing, wide = [], np.column_stack((x, np.ones(n)))
        for channel in y.T:
            keep = (channel > 3 / 255) & (channel < 252 / 255)
            a, b = wide[keep], channel[keep]
            row = np.linalg.lstsq(a, b, rcond=None)[0]
            for _ in range(3):
                weights = 1 / np.hypot(0.02, a @ row - b)
                row = np.linalg.lstsq(a * weights[:, None], b * weights, rcond=None)[0]
            mixing.append(row)
        fitted = np.array(mixing)
        mix, lift = fitted[:, :3], fitted[:, 3]
        alt = np.sqrt(np.mean((np.clip(wide @ fitted.T, 0, 1) - y) ** 2, axis=1))
        # A relative gain on flat paper can be much smaller than one RGB level.
        better = coloured & (tiles(err - alt) > 1 / 255)
        if (
            better.sum() >= max(8, 0.75 * coloured.sum())
            and min(better.any(0).sum(), better.any(1).sum()) >= 3
            and np.abs(mix).max() <= 3
            and alt @ alt < err @ err
        ):
            curves, mat, offset, err = np.tile(ident, (3, 1)), mix, lift, alt
    return curves, mat, offset, float(np.median(err)), float(np.sqrt(np.mean(err**2)))


def fit_tone_map(
    ov_a: Any, ov_b: Any, *, points: int = DEFAULT_TONE_CURVE_POINTS
) -> tuple[ToneMap, Any, Any, Any]:
    """Fit the better global tone map between aligned RGB overlaps."""
    side = _TILES * _SAMPLES
    rows, cols = (np.linspace(0, n - 1, side, dtype=int) for n in ov_a.shape[:2])
    grid = np.ix_(rows, cols)
    sa, sb = (a[grid].reshape(-1, 3).astype("f8") for a in (ov_a, ov_b))
    # Only total error reflects the cost of trying to recover clipped highlights.
    fa, fb = _fit_way(sa, sb, points), _fit_way(sb, sa, points)
    src: _Side = "a" if fa[4] <= fb[4] else "b"
    curves, mat, offset, med, _ = fa if src == "a" else fb
    tm = ToneMap(
        source=src,
        curves=curves.tolist(),
        matrix=mat.tolist(),
        offset=offset.tolist(),
        fit_error=med,
    )
    return tm, curves, mat, offset
