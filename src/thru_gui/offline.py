"""Offline path: routing and residual SNAPHU in a separate worker process.

A process (not a thread) keeps the long SNAPHU solve away from the capture
and display threads. The worker re-runs retrieval with the session's stored
peak and mask, recomputes a float64 online state, then calls refine_offline.
Results are saved next to the recording as refined/frame_XXXXXX.npz + .json.
"""
from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
import numpy as np


def refine_frame(frame_file: str, meta: dict, force: bool, out_dir: str) -> dict:
    """Runs in the worker process. Returns a small JSON-safe summary."""
    from thru import online_unwrap, refine_offline
    from .background import remove_background
    from .retrieval import OffAxisRetrieval, RetrievalParams

    t0 = perf_counter()
    raw = np.load(frame_file, allow_pickle=False)
    if meta.get("input_is_phase"):
        wrapped = np.angle(np.exp(1j * raw.astype(np.float64)))
    else:
        r = OffAxisRetrieval(RetrievalParams.from_dict(meta["retrieval"]))
        ref = meta.get("reference_file")
        if ref:
            r.set_reference(np.load(ref, allow_pickle=False))
        wrapped = r.wrapped_phase(raw)
    backend = meta.get("offline_backend", "cpu")
    preview = online_unwrap(wrapped, backend=backend, precision="float64")
    refined = refine_offline(preview, force=force)
    d = refined.diagnostics
    changed = int(np.count_nonzero(np.rint((refined.phase - preview.phase) / (2 * np.pi))))
    order = int(meta.get("background_order", 2))
    online_bg, _ = remove_background(preview.phase, order)
    refined_bg, _ = remove_background(refined.phase, order)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(frame_file).stem
    np.savez_compressed(out / f"{stem}.npz", wrapped=wrapped, online=online_bg,
                        refined=refined_bg,
                        conncomp=refined.conncomp if refined.conncomp is not None else np.zeros(0))
    summary = {
        "frame": stem,
        "route": d["route"],
        "triggers": d.get("difficulty_triggers", ""),
        "refinement_applied": bool(d["refinement_applied"]),
        "forced": bool(force),
        "snaphu_s": float(d.get("snaphu_runtime_s", 0.0)),
        "changed_pixels": changed,
        "residue_density": float(d["residue_density"]),
        "correction_ratio": float(d["projection_changed_over_pi_2_ratio"]),
        "jump_density": float(d["projected_jump_density"]),
        "total_s": perf_counter() - t0,
        "output": str(out / f"{stem}.npz"),
    }
    (out / f"{stem}.json").write_text(json.dumps({"summary": summary, "diagnostics": d},
                                                 indent=2, default=str))
    return summary


class OfflineQueue:
    """One worker process; jobs run in submission order."""

    def __init__(self, workers: int = 1):
        self._ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))

    def submit(self, frame_file, meta: dict, force: bool, out_dir) -> Future:
        return self._ex.submit(refine_frame, str(frame_file), meta, force, str(out_dir))

    def shutdown(self):
        self._ex.shutdown(wait=False, cancel_futures=True)
