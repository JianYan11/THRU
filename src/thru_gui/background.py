"""Stage 4: polynomial background removal with automatic background selection.

Background pixels are chosen by iterative sigma clipping on a coarse grid:
fit, drop pixels more than `clip` robust standard deviations from the fit
(cells), refit. The robust sigma has a floor (`sigma_floor`, rad) so that a
very clean background does not shrink the kept set to a biased strip. The
final surface is evaluated on the full grid (CPU, or GPU for the CuPy back end).
"""
from __future__ import annotations

import numpy as np


def _design(y: np.ndarray, x: np.ndarray, order: int) -> np.ndarray:
    cols = [np.ones_like(x)]
    for n in range(1, order + 1):
        for i in range(n + 1):
            cols.append(x ** (n - i) * y ** i)
    return np.stack(cols, axis=-1)


def _fit(phase: np.ndarray, order: int, step: int, clip: float, iterations: int,
         sigma_floor: float):
    H, W = phase.shape
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    yn, xn = (ys / H - 0.5).ravel(), (xs / W - 0.5).ravel()
    z = np.asarray(phase)[::step, ::step].ravel().astype(np.float64)
    A = _design(yn, xn, order)
    keep = np.ones(z.size, bool)
    for _ in range(iterations):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        res = z - A @ coef
        centre = np.median(res[keep])
        sigma = max(1.4826 * np.median(np.abs(res[keep] - centre)), sigma_floor)
        new = np.abs(res - centre) < clip * sigma
        if new.sum() < A.shape[1] * 4:      # too few points left: stop clipping
            break
        keep = new
    coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
    return coef, keep


def _terms(order: int):
    for n in range(order + 1):
        for i in range(n + 1):
            yield n - i, i            # powers of x and y, same order as _design


def remove_background(phase: np.ndarray, order: int = 2, *, step: int = 8, clip: float = 2.5,
                      iterations: int = 5, sigma_floor: float = 0.05) -> tuple[np.ndarray, float]:
    """Return (phase - fitted surface, background fraction used in the fit)."""
    if order < 0:
        return np.asarray(phase, np.float32), 0.0
    coef, keep = _fit(phase, order, step, clip, iterations, sigma_floor)
    H, W = phase.shape
    # Broadcast 1-D axes (no H*W*terms design matrix).
    yv = (np.arange(H) / H - 0.5)[:, None]
    xv = (np.arange(W) / W - 0.5)[None, :]
    out = np.asarray(phase, np.float64).copy()
    for c, (px, py) in zip(coef, _terms(order)):
        out -= c * (xv ** px) * (yv ** py)
    out -= np.median(out[::step, ::step].ravel()[keep])
    return out.astype(np.float32), float(keep.mean())


def remove_background_gpu(phase: np.ndarray, order: int = 2, *, step: int = 8, clip: float = 2.5,
                          iterations: int = 5, sigma_floor: float = 0.05) -> tuple[np.ndarray, float]:
    """Same result as remove_background; the full-frame surface runs on the GPU."""
    if order < 0:
        return np.asarray(phase, np.float32), 0.0
    import cupy as cp
    coef, keep = _fit(phase, order, step, clip, iterations, sigma_floor)
    H, W = phase.shape
    g = cp.asarray(phase, dtype=cp.float64)
    yv = (cp.arange(H) / H - 0.5)[:, None]
    xv = (cp.arange(W) / W - 0.5)[None, :]
    for c, (px, py) in zip(coef, _terms(order)):
        g -= float(c) * (xv ** px) * (yv ** py)
    out = cp.asnumpy(g)
    out -= np.median(out[::step, ::step].ravel()[keep])
    return out.astype(np.float32), float(keep.mean())
