"""Saved path: an I/O thread writes every raw frame with its index and time.

Session layout (read back by RecordingSource and the offline worker):
    <session>/session.json   acquisition and processing parameters
    <session>/index.csv      index, timestamp_s, file, bytes
    <session>/frames/frame_000000.npy  raw frame exactly as captured
The queue is bounded; if the disk cannot keep up, frames are counted as
dropped (never silently lost) so the data-rate condition can be checked.
"""
from __future__ import annotations

import csv
import json
import queue
import threading
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np


class Recorder:
    def __init__(self, root, meta: dict, max_queue: int = 512):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = Path(root) / f"session_{stamp}"
        (self.folder / "frames").mkdir(parents=True, exist_ok=False)
        self.meta = dict(meta, created=stamp)
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.saved = 0
        self.dropped = 0
        self.bytes = 0
        self._write_s = 0.0
        self._index = open(self.folder / "index.csv", "w", newline="")
        self._csv = csv.writer(self._index)
        self._csv.writerow(["index", "timestamp_s", "file", "bytes"])
        self._thread = threading.Thread(target=self._run, name="io", daemon=True)
        self._thread.start()

    def update_meta(self, **kw):
        self.meta.update(kw)
        (self.folder / "session.json").write_text(json.dumps(self.meta, indent=2))

    def submit(self, frame) -> bool:
        try:
            self._q.put_nowait(frame)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    @property
    def backlog(self) -> int:
        return self._q.qsize()

    @property
    def write_rate_mb_s(self) -> float:
        return self.bytes / 1e6 / self._write_s if self._write_s > 0 else 0.0

    def _run(self):
        while True:
            frame = self._q.get()
            if frame is None:
                break
            name = f"frames/frame_{frame.index:06d}.npy"
            t0 = perf_counter()
            np.save(self.folder / name, np.asarray(frame.data), allow_pickle=False)
            self._write_s += perf_counter() - t0
            nbytes = int(np.asarray(frame.data).nbytes)
            self._csv.writerow([frame.index, f"{frame.timestamp:.6f}", name, nbytes])
            self.saved += 1
            self.bytes += nbytes
            if self.saved % 50 == 0:
                self._index.flush()

    def close(self):
        self._q.put(None)
        self._thread.join(timeout=60)
        self._index.close()
        self.update_meta(saved=self.saved, dropped=self.dropped,
                         write_rate_mb_s=round(self.write_rate_mb_s, 1))
        return self.folder

    def frame_file(self, index: int) -> Path:
        return self.folder / f"frames/frame_{index:06d}.npy"
