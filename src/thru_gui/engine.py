"""Qt-free live engine: capture thread, one-frame slot, processing thread.

Live path : capture -> LatestSlot (1 frame, overwritten) -> processing thread
            (retrieval -> reference -> online_unwrap -> background) -> callback.
Saved path: capture -> Recorder queue (every frame) -> I/O thread -> disk.
The two paths share only the frame index n assigned by the capture thread.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from time import perf_counter, sleep
import numpy as np

from thru import online_unwrap
from .background import remove_background, remove_background_gpu
from .retrieval import OffAxisRetrieval, RetrievalParams


@dataclass
class Frame:
    index: int
    t_capture: float          # perf_counter() when the frame entered the system
    timestamp: float          # source time stamp (s): camera clock or file time
    data: np.ndarray          # raw hologram (or wrapped phase if source is phase)


@dataclass
class ProcessingParams:
    backend: str = "cpu"
    precision: str = "float64"
    background_order: int = 2
    input_is_phase: bool = False      # True: frames are already wrapped phase
    wavelength_nm: float = 532.0
    pixel_size_um: float = 3.45
    magnification: float = 20.0
    retrieval: RetrievalParams = field(default_factory=RetrievalParams)


@dataclass
class FrameResult:
    index: int
    timestamp: float
    t_capture: float
    wrapped: np.ndarray
    phase: np.ndarray          # online phase, background removed
    times_ms: dict             # retrieval, unwrap, background, algorithm
    skipped_before: int        # frames overwritten in the slot since last take


class LatestSlot:
    """Holds one frame. A new frame overwrites an untaken one (counted)."""

    def __init__(self):
        self._cv = threading.Condition()
        self._frame: Frame | None = None
        self.overwritten = 0
        self._overwritten_since_take = 0

    def put(self, frame: Frame):
        with self._cv:
            if self._frame is not None:
                self.overwritten += 1
                self._overwritten_since_take += 1
            self._frame = frame
            self._cv.notify()

    def take(self, timeout: float = 0.2) -> tuple[Frame | None, int]:
        with self._cv:
            if self._frame is None:
                self._cv.wait(timeout)
            f, self._frame = self._frame, None
            n, self._overwritten_since_take = self._overwritten_since_take, 0
            return f, n


class Processor:
    """Stages 1-4 for one frame. Not thread-safe; owned by one thread."""

    def __init__(self, params: ProcessingParams):
        self.params = params
        self.retrieval = OffAxisRetrieval(params.retrieval)
        self._warm = False

    def warm_up(self, frame: Frame):
        """Run once untimed: CUDA context, kernels and FFT plans (GPU only)."""
        if self.params.backend == "cupy" and not self._warm:
            self._run(frame)
        self._warm = True

    def _run(self, frame: Frame):
        p = self.params
        gpu = p.backend == "cupy"
        t0 = perf_counter()
        if p.input_is_phase:
            wrapped = np.angle(np.exp(1j * np.asarray(frame.data, np.float64)))
        elif gpu:
            wrapped = self.retrieval.wrapped_phase_gpu(frame.data, p.precision)
        else:
            wrapped = self.retrieval.wrapped_phase(frame.data)
        t1 = perf_counter()
        res = online_unwrap(wrapped, backend=p.backend, precision=p.precision)
        t2 = perf_counter()
        bg = remove_background_gpu if gpu else remove_background
        phase, _ = bg(res.phase, p.background_order)
        t3 = perf_counter()
        times = {"retrieval": 1e3 * (t1 - t0), "unwrap": 1e3 * (t2 - t1),
                 "background": 1e3 * (t3 - t2), "algorithm": 1e3 * (t3 - t0)}
        return res, phase, times

    def process(self, frame: Frame, skipped: int = 0) -> FrameResult:
        if not self._warm:
            self.warm_up(frame)
        res, phase, times = self._run(frame)
        return FrameResult(frame.index, frame.timestamp, frame.t_capture,
                           res.wrapped, phase, times, skipped)


class LiveEngine:
    """Runs capture and processing threads; results go to `on_result`."""

    def __init__(self, source, params: ProcessingParams, on_result,
                 recorder=None, on_error=None, on_end=None, pace: bool = True):
        self.source, self.params = source, params
        self.on_result, self.on_error, self.on_end = on_result, on_error, on_end
        self.recorder = recorder
        self.pace = pace                  # play files at their original rate
        self.slot = LatestSlot()
        self.processor = Processor(params)
        self.captured = 0
        self.processed = 0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start(self):
        self._stop.clear()
        self._threads = [threading.Thread(target=self._capture, name="capture", daemon=True),
                         threading.Thread(target=self._process, name="processing", daemon=True)]
        for t in self._threads:
            t.start()

    def stop(self, join: bool = True):
        self._stop.set()
        if join:
            for t in self._threads:
                t.join(timeout=5)

    def _capture(self):
        period = 1.0 / self.source.fps if (self.pace and self.source.fps) else 0.0
        t_next = perf_counter()
        try:
            self.source.open()
            n = 0
            while not self._stop.is_set():
                item = self.source.read()
                if item is None:
                    break
                data, ts = item
                frame = Frame(n, perf_counter(), ts, data)
                if self.recorder is not None:
                    self.recorder.submit(frame)   # every frame, never skipped
                self.slot.put(frame)              # newest frame for display
                n += 1
                self.captured = n
                if period:
                    t_next += period
                    delay = t_next - perf_counter()
                    if delay > 0:
                        sleep(delay)
                    else:
                        t_next = perf_counter()
        except Exception as exc:  # report, do not kill the GUI
            if self.on_error:
                self.on_error(f"capture: {exc!r}")
        finally:
            self.source.close()
            self._stop.set()
            if self.on_end:
                self.on_end()

    def _process(self):
        while not (self._stop.is_set() and self.slot._frame is None):
            frame, skipped = self.slot.take()
            if frame is None:
                if self._stop.is_set():
                    break
                continue
            try:
                result = self.processor.process(frame, skipped)
            except Exception as exc:
                if self.on_error:
                    self.on_error(f"processing frame {frame.index}: {exc!r}")
                continue
            self.processed += 1
            self.on_result(result)
