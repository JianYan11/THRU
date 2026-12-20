"""Frame sources. Each yields (frame, timestamp_s) from read(); None at the end.

- SpinnakerCamera: FLIR cameras through PySpin (optional dependency).
- VideoFileSource: hologram videos (mp4/avi) through OpenCV.
- ImageFolderSource: a folder of images (bmp/png/tif) or NPZ/NPY frames.
- RecordingSource: a session written by Recorder (Live and Offline modes).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np

IMAGE_EXT = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}
ARRAY_EXT = {".npy", ".npz"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def spinnaker_available() -> bool:
    try:
        import PySpin  # noqa: F401
        return True
    except Exception:
        return False


class FrameSource:
    name = "source"
    fps: float | None = None
    is_phase = False          # True when frames are wrapped phase, not holograms
    length: int | None = None

    def open(self): ...
    def read(self): raise NotImplementedError
    def close(self): ...

    def describe(self) -> str:
        n = f", {self.length} frames" if self.length else ""
        r = f", {self.fps:g} fps" if self.fps else ""
        return f"{self.name}{n}{r}"


class SpinnakerCamera(FrameSource):
    """Continuous acquisition from the first FLIR camera found."""

    def __init__(self, serial: str | None = None, timeout_ms: int = 1000):
        self.serial, self.timeout_ms = serial, timeout_ms
        self.name = "FLIR camera"
        self._sys = self._cam = None

    def open(self):
        import PySpin
        self._sys = PySpin.System.GetInstance()
        cams = self._sys.GetCameras()
        if cams.GetSize() == 0:
            cams.Clear(); self._sys.ReleaseInstance()
            raise RuntimeError("No FLIR camera found")
        self._cam = cams.GetBySerial(self.serial) if self.serial else cams.GetByIndex(0)
        self._cams = cams
        self._cam.Init()
        self._cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
        try:
            self.fps = float(self._cam.AcquisitionResultingFrameRate.GetValue())
        except Exception:
            self.fps = None
        self._cam.BeginAcquisition()

    def read(self):
        img = self._cam.GetNextImage(self.timeout_ms)
        try:
            if img.IsIncomplete():
                return self.read()
            data = np.array(img.GetNDArray(), copy=True)   # camera reuses its buffer
            ts = img.GetTimeStamp() * 1e-9
        finally:
            img.Release()
        return data, ts

    def close(self):
        try:
            if self._cam is not None:
                self._cam.EndAcquisition(); self._cam.DeInit(); del self._cam
                self._cam = None
            if self._sys is not None:
                self._cams.Clear(); self._sys.ReleaseInstance(); self._sys = None
        except Exception:
            pass


class VideoFileSource(FrameSource):
    def __init__(self, path, loop: bool = False):
        self.path, self.loop = Path(path), loop
        self.name = self.path.name
        import cv2
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {self.path}")
        self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or None
        self.length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        cap.release()
        self._cap = None
        self._i = 0

    def open(self):
        import cv2
        self._cap = cv2.VideoCapture(str(self.path))
        self._i = 0

    def read(self):
        import cv2
        ok, frame = self._cap.read()
        if not ok and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            return None
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ts = self._i / self.fps if self.fps else perf_counter()
        self._i += 1
        return frame, ts

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as z:
        key = "wrapped" if "wrapped" in z.files else ("raw" if "raw" in z.files else z.files[0])
        return z[key]


def _load_image(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("F"), dtype=np.float32)


class ImageFolderSource(FrameSource):
    def __init__(self, folder, fps: float | None = None, loop: bool = False):
        self.folder, self.loop = Path(folder), loop
        files = sorted(p for p in self.folder.iterdir() if p.suffix.lower() in IMAGE_EXT | ARRAY_EXT)
        if not files:
            raise RuntimeError(f"No images or arrays in {self.folder}")
        self.files = files
        self.name, self.fps, self.length = self.folder.name, fps, len(files)
        # NPZ with a 'wrapped' key (e.g. examples/data) is phase, not holograms.
        if files[0].suffix == ".npz":
            with np.load(files[0], allow_pickle=False) as z:
                self.is_phase = "wrapped" in z.files
        self._i = 0

    def open(self):
        self._i = 0

    def read(self):
        if self._i >= len(self.files):
            if not self.loop:
                return None
            self._i = 0
        p = self.files[self._i]
        data = _load_array(p) if p.suffix in ARRAY_EXT else _load_image(p)
        ts = self._i / self.fps if self.fps else float(self._i)
        self._i += 1
        return data, ts


class RecordingSource(FrameSource):
    """Reads a Recorder session folder at its original rate."""

    def __init__(self, folder, loop: bool = False):
        self.folder, self.loop = Path(folder), loop
        self.meta = json.loads((self.folder / "session.json").read_text())
        with open(self.folder / "index.csv", newline="") as f:
            self.rows = list(csv.DictReader(f))
        self.name = self.folder.name
        self.length = len(self.rows)
        self.is_phase = bool(self.meta.get("input_is_phase", False))
        ts = [float(r["timestamp_s"]) for r in self.rows]
        self.fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else self.meta.get("source_fps")
        self._i = 0

    def frame_path(self, i: int) -> Path:
        return self.folder / self.rows[i]["file"]

    def open(self):
        self._i = 0

    def read(self):
        if self._i >= self.length:
            if not self.loop:
                return None
            self._i = 0
        row = self.rows[self._i]
        self._i += 1
        return np.load(self.folder / row["file"], allow_pickle=False), float(row["timestamp_s"])


def open_source(path: str | Path, loop: bool = False) -> FrameSource:
    p = Path(path)
    if p.is_dir() and (p / "session.json").exists():
        return RecordingSource(p, loop=loop)
    if p.is_dir():
        return ImageFolderSource(p, loop=loop)
    if p.suffix.lower() in VIDEO_EXT:
        return VideoFileSource(p, loop=loop)
    if p.suffix.lower() in IMAGE_EXT | ARRAY_EXT:
        return ImageFolderSource(p.parent, loop=loop)
    raise ValueError(f"Unsupported source: {p}")
