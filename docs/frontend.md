# Real-time QPI front end (`thru_gui`)

A PySide6 + pyqtgraph application around the THRU back end. It turns
off-axis holograms into live unwrapped phase, records every raw frame, and
refines saved frames with routing and residual SNAPHU in a worker process.

```bash
pip install -e ".[gui,offline]"          # add [gpu] for CuPy
thru-gui path/to/RBC.mp4 --mode Recording --backend cupy --precision float32
```

## Design

```text
capture thread ──► LatestSlot (1 frame, overwritten) ──► processing thread ──► GUI
      │                                                   retrieval → THRU → background
      └──────────► Recorder queue (every frame) ──► I/O thread ──► session folder
                                                                  │
                         worker process: refine_offline (routing → SNAPHU) ◄┘
```

- **Live path:** the processing thread always takes the newest frame, so the
  display never falls behind; overwritten frames are counted ("skipped").
- **Saved path:** the I/O thread writes every frame; a full queue counts
  frames as "dropped" (never silently lost).
- **Offline path:** a separate process (spawn) re-runs retrieval with the
  stored peak and mask, recomputes a float64 online state and calls
  `refine_offline`. The frame index links live and refined results.

## Processing stages (`Processor`)

1. Retrieval (`retrieval.py`): no spatial window; mean subtraction and 64-px
   zero padding per side (`pad_px`), carrier demodulation and a circular
   low-pass, then crop. (Until 2026-11-15 the default was a 10 % Tukey taper,
   which drove the field to zero at the frame edge and filled the outer ~8 px
   with residues; it remains selectable as `window="tukey", pad_px=0`, and
   older sessions keep it.) The +1 order is found on a Tukey-tapered spectrum as the
   spectral peak outside the DC disc in the right half-plane, circular mask of
   radius |carrier|/3 (or a fixed radius). The DC disc and the mask are round in
   spatial frequency: distances are measured in FFT pixels of the longer side,
   so on a non-square frame the mask is an ellipse in FFT pixels (since
   2026-11-19, `mask_metric="frequency"`; before, it was a circle in FFT pixels and
   so narrower across than down on a 1280 x 960 frame. Sessions saved before then
   load with `mask_metric="fft_px"`, so offline refinement repeats their live
   retrieval exactly). Peak and mask are found on the
   first frame and reused. On the GPU back end the FFTs run in CuPy.
2. Optional reference: multiply by conj(U0)/|U0| of a sample-free hologram.
3. THRU live step: `thru.online_unwrap` (CPU float64 or GPU float32/64).
4. Background: polynomial (default 2nd order) fitted on an 8-pixel grid with
   iterative 2.5-sigma clipping (3 passes) that excludes cells; the surface is
   subtracted on the full grid (GPU when the back end is CuPy).

## Modes

| Mode | Input | Live path | Saved |
|---|---|---|---|
| Live | camera (PySpin), file or recorded session (original rate) | yes | snapshots |
| Recording | camera or file | yes | every raw frame + index.csv + session.json |
| Offline | recorded session | – | refined/frame_*.npz + .json |

## Session folder

```text
session_YYYYmmdd_HHMMSS/
  session.json        source, fps, wavelength, pixel size, magnification,
                      back end, precision, retrieval peak/radius, saved/dropped
  index.csv           index, timestamp_s, file, bytes
  frames/frame_000000.npy   raw frame exactly as captured
  refined/frame_000040.npz  wrapped, online, refined, conncomp
  refined/frame_000040.json route, indicators, SNAPHU time, changed pixels
```

## Scripted runs

`--autostart --screenshot out.png --grab-after-offline N --quit` starts the
chosen mode, waits for N offline results (and the end of the source), grabs
the window and exits. `examples/frontend_benchmark.py` times the live path
without the GUI (CPU64 / GPU64 / GPU32), checks GPU vs CPU cycles k and
measures disk write speed.

## Measured (RTX 4060 Laptop, WSL2, HoloStream RBC video, 960×1280, 15 fps)

Run `stream_20261115_221512` (zero-padded retrieval; `10_Experiments/stream_rerun_20261115/job_stream.sh`).
Medians over 200 frames after warm-up:

| Back end | Retrieval | THRU | Background | Total (p95) | Rate |
|---|---:|---:|---:|---:|---:|
| CPU float64 | 66 ms | 612 ms | 15 ms | 693 ms (798) | 1.4 fps |
| GPU float64 | 7.8 ms | 41 ms | 11 ms | 59 ms (61) | 16.9 fps |
| GPU float32 | 2.4 ms | 15 ms | 11 ms | 28 ms (30) | 35.7 fps |

- Cycles k on identical ψ (every 20th frame): GPU64 = CPU64 on 10/10 (RBC) and 7/7 (sperm).
- GUI, Live, GPU32: median display latency 34.3 ms (RBC) and 33.8 ms (sperm); 9 and 6 frames
  skipped, all in the first 0.7 s of warm-up.
- GUI, Recording, GPU32: 200/200 and 130/130 frames saved, 0 dropped, disk 35–39 MB/s
  (18.4 MB/s needed). The worker routed every 40th / 26th saved frame: all kept, no SNAPHU.
- Routing every saved frame: 0/200 RBC and 2/130 sperm frames flagged (a frame with a
  horizontal readout tear and one without fringe contrast).
- Before the retrieval fix (Tukey window, run `run_20261110_010653`) every frame of both videos
  was flagged and SNAPHU changed 834–4,120 pixels per frame, almost all at the frame edge.

The RBC video is public third-party data (HoloStream), not from our setup.
