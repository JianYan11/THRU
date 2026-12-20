# THRU: transport-of-intensity-guided hierarchical residual phase unwrapping

THRU unwraps the phase from interferometric quantitative phase imaging (QPI) in two steps:

- **Live:** a transport-of-intensity (TIE) estimate, computed with four FFTs on the CPU or GPU, is rounded onto the measured wrapped phase. The result rewraps exactly to the measurement and is fast enough for a live display.
- **Offline:** a correction-ratio indicator flags frames where rounding may have failed. Only those frames are refined, by running SNAPHU on the small TIE residual.

The repository contains the CPU reference implementation, a CuPy GPU implementation, and `thru_gui`, a PySide6 front end that reconstructs off-axis holograms, shows the live phase, records every frame and refines saved frames in a worker process.

This is the software accompanying the manuscript "Transport-of-intensity-guided hierarchical residual phase unwrapping for real-time and accurate quantitative phase imaging". Experimental data are not included.

## Install

Python 3.10 or later.

```bash
python -m pip install -e .                       # live path, CPU (NumPy)
python -m pip install -e ".[offline]"            # + SNAPHU refinement (snaphu 0.4.1)
python -m pip install -e ".[gpu,offline]"        # + CuPy for NVIDIA GPUs (CUDA 12)
python -m pip install -e ".[gui,gpu,offline]"    # + real-time front end
python -m unittest discover -s tests -v
```

The GPU path needs an NVIDIA GPU with a CUDA 12 runtime; see the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html). Apple GPUs are not supported, but the CPU path runs on macOS.

## Use

The input is a 2-D wrapped phase map in radians, in [-π, π].

```python
import numpy as np
from thru import online_unwrap, refine_offline, unwrap

wrapped = np.load("my_wrapped_phase.npy")

# Live: TIE estimate rounded onto the measured phase.
preview = online_unwrap(wrapped, backend="cupy", precision="float32")  # or backend="cpu"
live_phase = preview.phase

# Offline: refine only if the indicator flags the frame (force=True refines every frame).
state = online_unwrap(wrapped, backend="cupy", precision="float64")
refined = refine_offline(state)
print(refined.diagnostics["route"], refined.diagnostics["refinement_applied"])

# Both steps in one call.
result = unwrap(wrapped, backend="cpu")
```

Front end:

```bash
thru-gui path/to/holograms.mp4 --mode Recording --backend cupy --precision float32
```

Examples:

- `examples/live_preview.py`: replays a folder of `.npz` frames through the live path.
- `examples/frontend_benchmark.py`: times every stage of the live path on a hologram video.

## Documentation

- [docs/algorithm.md](docs/algorithm.md): equations and how they map to the code (in Chinese)
- [docs/integration.md](docs/integration.md): integrating THRU into an acquisition system (in Chinese)
- [docs/frontend.md](docs/frontend.md): design of the real-time front end

## Layout

```text
src/thru/        TIE (CPU/GPU), projection, routing indicator, quality maps, SNAPHU residual
src/thru_gui/    real-time front end: sources, hologram retrieval, recording, offline worker
tests/           CPU regression, GPU consistency and front-end tests
examples/        replay and benchmark scripts
docs/            algorithm, integration and front-end notes
```

## Third-party software

THRU calls NumPy, SciPy, CuPy, the `snaphu` Python package and SNAPHU, and the front end uses PySide6, pyqtgraph and OpenCV. None of their source code is redistributed here; each keeps its own license. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contact

Ziwei Chen (zwchen@bjtu.edu.cn) and Qihang Zhang (qhzhang@cuhk.edu.hk).
