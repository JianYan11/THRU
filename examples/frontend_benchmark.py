"""Headless benchmark of the live path on a hologram video (no GUI).

For each configuration (cpu/float64, cupy/float64, cupy/float32) every frame
goes through retrieval -> online_unwrap -> background, timed per stage after
warm-up. Also checks that GPU and CPU choose the same integer cycles k, times
the recorder's disk writes, and saves one frame's stages for Fig. 4.

    python examples/frontend_benchmark.py RBC.mp4 --output outputs/frontend_bench
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
from pathlib import Path
from time import perf_counter
import numpy as np

from thru import online_unwrap
from thru_gui.background import remove_background
from thru_gui.engine import Frame, ProcessingParams, Processor
from thru_gui.recording import Recorder
from thru_gui.sources import open_source


def load_frames(path, limit):
    src = open_source(path)
    src.open()
    frames = []
    while len(frames) < limit:
        item = src.read()
        if item is None:
            break
        frames.append(item[0])
    src.close()
    return src, frames


def stats(a):
    a = np.asarray(a, float)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "max": float(a.max()), "n": int(a.size)}


def gpu_name():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video")
    p.add_argument("--output", default="outputs/frontend_bench")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--configs", default="cpu:float64,cupy:float64,cupy:float32")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)

    src, frames = load_frames(args.video, args.frames)
    H, W = frames[0].shape[:2]
    report = {"video": Path(args.video).name, "frames": len(frames), "shape": [H, W],
              "source_fps": src.fps, "python": platform.python_version(),
              "machine": platform.platform(), "gpu": gpu_name(), "configs": {}}
    print(report, flush=True)

    # Wrapped phase per frame from one retrieval (identical input for every config).
    proc = Processor(ProcessingParams())
    wrapped = [proc.retrieval.wrapped_phase(f) for f in frames]
    report["retrieval"] = proc.retrieval.params.to_dict()

    k_ref = None
    for cfg in args.configs.split(","):
        backend, precision = cfg.split(":")
        try:
            pr = Processor(ProcessingParams(backend=backend, precision=precision))
            for f in frames[:args.warmup]:
                pr.process(Frame(0, perf_counter(), 0.0, f))
        except Exception as exc:
            print("skip", cfg, repr(exc), flush=True)
            report["configs"][cfg] = {"error": repr(exc)}
            continue
        rows = []
        for i, f in enumerate(frames):
            r = pr.process(Frame(i, perf_counter(), 0.0, f))
            rows.append(r.times_ms)
        times = {k: stats([r[k] for r in rows]) for k in rows[0]}
        # Integer cycles of the online result on identical wrapped input.
        ks = [np.rint((online_unwrap(w, backend=backend, precision=precision).phase - w) / (2 * np.pi))
              .astype(np.int16) for w in wrapped[::20]]
        entry = {"times_ms": times, "fps_from_median_algorithm": 1e3 / times["algorithm"]["median"]}
        if backend == "cupy":  # GPU retrieval vs CPU retrieval on the same frames
            d = [float(np.abs(np.angle(np.exp(1j * (pr.retrieval.wrapped_phase_gpu(f, precision) - w)))).max())
                 for f, w in zip(frames[::20], wrapped[::20])]
            entry["retrieval_gpu_vs_cpu_max_abs_rad"] = max(d)
        if k_ref is None and backend == "cpu":
            k_ref = ks
        elif k_ref is not None:
            diff = [int(np.count_nonzero(a != b)) for a, b in zip(ks, k_ref)]
            entry["k_vs_cpu_differing_pixels"] = diff
            entry["k_vs_cpu_frames_identical"] = int(sum(d == 0 for d in diff))
            entry["k_frames_checked"] = len(diff)
        report["configs"][cfg] = entry
        np.savetxt(out / f"times_{backend}_{precision}.csv",
                   np.array([[r[k] for k in ("retrieval", "unwrap", "background", "algorithm")] for r in rows]),
                   delimiter=",", header="retrieval_ms,unwrap_ms,background_ms,algorithm_ms", comments="")
        print(cfg, json.dumps(entry, indent=1), flush=True)

    # Disk: write every frame through the Recorder's I/O thread.
    tmp = Path(tempfile.mkdtemp(dir=out))
    rec = Recorder(tmp, {"test": True})
    t0 = perf_counter()
    for i, f in enumerate(frames):
        rec.submit(Frame(i, perf_counter(), i / (src.fps or 1), f))
    rec.close()
    wall = perf_counter() - t0
    mb = sum(f.nbytes for f in frames) / 1e6
    report["disk"] = {"frames": rec.saved, "dropped": rec.dropped, "MB": mb,
                      "write_MB_s_io_thread": rec.write_rate_mb_s, "wall_MB_s": mb / wall,
                      "frame_MB": frames[0].nbytes / 1e6,
                      "needed_MB_s_at_source_fps": frames[0].nbytes / 1e6 * (src.fps or 0)}
    shutil.rmtree(tmp)

    # One real frame's stages for the pipeline figure.
    f0 = frames[0]
    pr = Processor(ProcessingParams())
    spec = pr.retrieval.spectrum(f0)
    psi = pr.retrieval.wrapped_phase(f0)
    online = online_unwrap(psi)
    corrected, bg_frac = remove_background(online.phase, 2)
    np.savez_compressed(out / "fig4_frame0.npz", hologram=f0, spectrum=spec.astype(np.float32),
                        psi=psi.astype(np.float32), phi_P=online.phase, corrected=corrected,
                        peak=np.array(pr.retrieval.params.peak), radius=pr.retrieval.params.radius)
    report["fig4"] = {"background_fraction": bg_frac,
                      "rewrap_max_err": float(np.abs(np.angle(np.exp(1j * (online.phase - psi)))).max())}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("disk", "fig4")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
