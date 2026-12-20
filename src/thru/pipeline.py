"""Two-stage interface around the preserved THRU research implementation.

Online: TIE + projection only (no routing or SNAPHU).
Offline: diagnostics + automatic/forced residual SNAPHU, reusing online state.
All public results own host arrays; returned timings include GPU synchronization.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .numerics import wrap
from .projection import project_to_measurement
from .tie import tie_unwrap


@dataclass(frozen=True)
class OnlineResult:
    wrapped: np.ndarray
    tie_raw: np.ndarray
    aligned: np.ndarray
    phase: np.ndarray
    offset_rad: float
    backend: str
    precision: str
    projection_backend: str
    elapsed_s: float


@dataclass(frozen=True)
class RefinedResult:
    phase: np.ndarray
    diagnostics: dict
    conncomp: np.ndarray | None
    elapsed_s: float


def _input(wrapped):
    a = np.asarray(wrapped)
    if a.ndim != 2 or min(a.shape) < 2 or np.iscomplexobj(a):
        raise ValueError("Expected a real 2-D phase image with both dimensions >= 2")
    a = np.array(a, dtype=np.float64, copy=True, order="C")
    if not np.isfinite(a).all():
        raise ValueError("NaN/Inf are unsupported; provide a finite full-frame phase image")
    if np.max(np.abs(a)) > np.pi + 1e-6:
        raise ValueError("Input must be wrapped radians in [-pi, pi]; wrap it explicitly first")
    return a


def online_unwrap(wrapped, *, backend="cpu", precision="float64", projection_backend="auto"):
    """Produce measurement-consistent preview and reusable offline state.

    `auto` runs projection on the TIE device (NumPy for CPU, CuPy for GPU).
    Explicit projection_backend='cpu' reproduces the original host projection.
    No quality/routing/SNAPHU is performed. float32 is a GPU preview option.
    Timing includes input validation/copy, transfers, and completion of results.
    """
    start = perf_counter()
    if backend not in ("cpu", "cupy"):
        raise ValueError("backend must be 'cpu' or 'cupy'")
    if precision not in ("float64", "float32") or (backend == "cpu" and precision != "float64"):
        raise ValueError("CPU requires float64; GPU supports float64 or float32")
    if projection_backend == "auto":
        projection_backend = backend
    if projection_backend not in ("cpu", "cupy") or (projection_backend == "cupy" and backend != "cupy"):
        raise ValueError("CuPy projection requires the CuPy TIE backend")
    w = _input(wrapped)
    if projection_backend == "cupy":
        from .tie_cupy import _cupy, tie_unwrap_device
        cp = _cupy()
        dw = cp.asarray(w)
        dr = tie_unwrap_device(dw, precision=precision)
        # Projection always uses float64, even for float32 TIE, as on CPU.
        da = dr.astype(cp.float64)
        offset = cp.angle(cp.mean(cp.exp(1j * (da - dw))))
        da -= offset
        dk = cp.rint((da - dw) / (2 * np.pi)).astype(cp.int32)
        dp = (dw + (2 * np.pi) * dk).astype(cp.float32)
        raw = cp.asnumpy(dr)
        aligned = cp.asnumpy(da.astype(cp.float32))
        phase = cp.asnumpy(dp)
        offset = float(offset.item())
    else:
        raw = tie_unwrap(w, backend=backend, precision=precision)
        aligned, phase, _, offset = project_to_measurement(raw, w, np.ones(w.shape, bool))
    # Snapshots must survive camera buffer reuse and cannot be edited accidentally.
    for a in (w, raw, aligned, phase):
        a.flags.writeable = False
    return OnlineResult(w, raw, aligned, phase, offset, backend, precision,
                        projection_backend, perf_counter() - start)


def refine_offline(preview: OnlineResult, *, force=False):
    """Route a saved preview and optionally solve its residual with SNAPHU.

    force=False preserves historical THRU routing. force=True applies SNAPHU
    to every frame for explicit offline inspection. Recompute a float64 preview
    first if the online preview used float32 and quantitative comparison matters.
    """
    from .routing import difficulty_diagnostics
    from .quality import tie_quality_map, integer_align, connected_component_stats
    if not isinstance(preview, OnlineResult):
        raise TypeError("Pass the OnlineResult returned by online_unwrap")
    start = perf_counter()
    w, aligned, projected = preview.wrapped, preview.aligned, preview.phase
    mask = np.ones(w.shape, dtype=bool)
    diagnostics, _, residue_pixels = difficulty_diagnostics(w, aligned, projected, mask)
    run = force or diagnostics["is_difficult"]
    conncomp = None
    if run:
        from .residual import run_snaphu
        quality, qstats = tie_quality_map(w, aligned, mask, residue_pixels)
        delta, conncomp, runtime_ms = run_snaphu(wrap(w - aligned), quality, mask)
        final = integer_align(projected, (aligned + delta).astype(np.float32), mask)
        diagnostics.update(qstats)
        diagnostics.update(connected_component_stats(conncomp, mask))
        diagnostics["snaphu_runtime_s"] = runtime_ms / 1000
    else:
        final = projected.copy()
        diagnostics["snaphu_runtime_s"] = 0.0
    final.flags.writeable = False
    diagnostics.update(route="difficult" if diagnostics["is_difficult"] else "simple",
                       refinement_applied=bool(run), forced=bool(force),
                       tie_backend=preview.backend, tie_precision=preview.precision,
                       projection_backend=preview.projection_backend,
                       circular_offset_rad=preview.offset_rad,
                       online_runtime_s=preview.elapsed_s)
    elapsed = perf_counter() - start
    diagnostics["offline_runtime_s"] = elapsed
    diagnostics["combined_runtime_s"] = preview.elapsed_s + elapsed
    return RefinedResult(final, diagnostics, conncomp, elapsed)


def unwrap(wrapped, *, backend="cpu", precision="float64", projection_backend="auto", force=False):
    """Run the complete two-stage pipeline and return RefinedResult."""
    return refine_offline(online_unwrap(wrapped, backend=backend, precision=precision,
                                       projection_backend=projection_backend), force=force)
