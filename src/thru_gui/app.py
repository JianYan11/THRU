"""Real-time QPI front end (PySide6 + pyqtgraph).

Panels: (1) acquisition and mode, (2) processing parameters, (3) back end and
precision, (4) live view of psi and phi_P with latency readout, (5) offline
queue with route and indicators per frame.

Modes: Live (display only; camera, file or recorded session at its original
rate), Recording (display + save every frame), Offline (route and refine every frame of a session in the worker process).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from thru import __version__ as thru_version
from .engine import LiveEngine, ProcessingParams
from .offline import OfflineQueue
from .recording import Recorder
from .retrieval import WINDOWS, RetrievalParams
from .sources import RecordingSource, SpinnakerCamera, open_source, spinnaker_available

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
MODES = ("Live", "Recording", "Offline")


def cupy_available() -> bool:
    try:
        import cupy  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _cmap(name: str, fallback: str):
    try:
        return pg.colormap.get(name, source="matplotlib")
    except Exception:
        return pg.colormap.get(fallback)


class Bridge(QtCore.QObject):
    """Signals emitted from worker threads, delivered in the GUI thread."""
    result = QtCore.Signal(object)
    error = QtCore.Signal(str)
    ended = QtCore.Signal()
    offline_done = QtCore.Signal(int, object)


class PhaseView(QtWidgets.QWidget):
    """One image with a colour bar and a title."""

    def __init__(self, title: str, cmap, cyclic: bool = False):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground("w")
        lay.addWidget(self.glw)
        self.plot = self.glw.addPlot(title=title)
        self.plot.hideAxis("left"); self.plot.hideAxis("bottom")
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self.bar = pg.ColorBarItem(colorMap=cmap, interactive=False, width=14)
        self.bar.setImageItem(self.img, insert_in=self.plot)
        self.cyclic = cyclic
        self._levels = None
        self.set_title(title)

    def set_title(self, t: str):
        self.plot.setTitle(t, color="#222", size="11pt")

    def show(self, a: np.ndarray, levels=None):
        if levels is None:
            lo, hi = np.percentile(a[::4, ::4], [0.5, 99.5])
            # Smooth the levels so the colour bar does not flicker.
            if self._levels is not None:
                lo = 0.7 * self._levels[0] + 0.3 * lo
                hi = 0.7 * self._levels[1] + 0.3 * hi
            levels = (float(lo), float(hi) if hi > lo else float(lo) + 1e-3)
            self._levels = levels
        self.img.setImage(a, autoLevels=False)
        self.bar.setLevels(levels)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle(f"THRU real-time QPI  ·  thru {thru_version}")
        self.bridge = Bridge()
        self.bridge.result.connect(self.on_result)
        self.bridge.error.connect(self.on_error)
        self.bridge.ended.connect(self.on_source_end)
        self.bridge.offline_done.connect(self.on_offline_done)
        self.engine: LiveEngine | None = None
        self.recorder: Recorder | None = None
        self.offline = OfflineQueue(workers=1)
        self.session_meta: dict = {}
        self.session_folder: Path | None = None
        self.last = None
        self._t_last_display = None
        self._rate = 0.0
        self._timing_log = getattr(args, "timing_log", None)   # per-displayed-frame CSV
        self._timing_rows: list[tuple] = []
        self._jobs: dict[int, object] = {}
        self._build()
        self._timer = QtCore.QTimer(self, interval=250, timeout=self._refresh_status)
        self._timer.start()

    # ------------------------------------------------------------------ UI
    def _group(self, title: str) -> tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
        g = QtWidgets.QGroupBox(title)
        f = QtWidgets.QFormLayout(g)
        f.setLabelAlignment(QtCore.Qt.AlignRight)
        return g, f

    def _build(self):
        a = self.args
        # (1) Acquisition and mode ------------------------------------------
        g1, f1 = self._group("1  Acquisition and mode")
        self.source_kind = QtWidgets.QComboBox()
        self.source_kind.addItems(["File, folder or session", "FLIR camera (Spinnaker)"])
        if not spinnaker_available():
            item = self.source_kind.model().item(1)
            item.setEnabled(False)
            item.setToolTip("PySpin (FLIR Spinnaker SDK) is not installed")
        self.path_edit = QtWidgets.QLineEdit(a.source or "")
        browse = QtWidgets.QPushButton("File…"); browse.clicked.connect(self._browse_file)
        browse_d = QtWidgets.QPushButton("Folder…"); browse_d.clicked.connect(self._browse_dir)
        row = QtWidgets.QHBoxLayout(); row.addWidget(self.path_edit, 1); row.addWidget(browse); row.addWidget(browse_d)
        self.mode_group = QtWidgets.QButtonGroup(self)
        mode_row = QtWidgets.QHBoxLayout()
        for i, m in enumerate(MODES):
            b = QtWidgets.QRadioButton(m)
            self.mode_group.addButton(b, i)
            mode_row.addWidget(b)
        self.mode_group.button(MODES.index(a.mode)).setChecked(True)
        self.loop_box = QtWidgets.QCheckBox("Loop file")
        self.start_btn = QtWidgets.QPushButton("Start"); self.start_btn.clicked.connect(self.toggle)
        self.start_btn.setStyleSheet("font-weight:600; padding:4px 14px")
        self.snap_btn = QtWidgets.QPushButton("Snapshot"); self.snap_btn.clicked.connect(self.snapshot)
        self.ref_btn = QtWidgets.QPushButton("Set reference"); self.ref_btn.clicked.connect(self.set_reference)
        self.ref_btn.setToolTip("Use the current frame as a sample-free hologram (stage 2)")
        btns = QtWidgets.QHBoxLayout()
        for w in (self.start_btn, self.snap_btn, self.ref_btn):
            btns.addWidget(w)
        self.save_edit = QtWidgets.QLineEdit(str(Path(a.save_dir).resolve()))
        self.source_info = QtWidgets.QLabel("–"); self.source_info.setWordWrap(True)
        f1.addRow("Source", self.source_kind)
        f1.addRow("Path", row)
        f1.addRow("Mode", mode_row)
        f1.addRow("", self.loop_box)
        f1.addRow("", btns)
        f1.addRow("Save to", self.save_edit)
        f1.addRow("Info", self.source_info)

        # (2) Processing parameters ----------------------------------------
        g2, f2 = self._group("2  Processing parameters")
        def dspin(v, lo, hi, dec, suffix):
            s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec)
            s.setValue(v); s.setSuffix(suffix); return s
        self.wavelength = dspin(a.wavelength, 200, 2000, 1, " nm")
        self.pixel = dspin(3.45, 0.1, 50, 2, " µm")
        self.mag = dspin(20, 1, 200, 1, " ×")
        self.window = QtWidgets.QComboBox(); self.window.addItems(WINDOWS)
        self.mask_r = QtWidgets.QSpinBox(); self.mask_r.setRange(0, 2000)
        self.mask_r.setSpecialValueText("auto (|carrier|/3)"); self.mask_r.setSuffix(" px")
        self.invert = QtWidgets.QCheckBox("Use −1 order (invert sign)")
        self.bg_order = QtWidgets.QComboBox(); self.bg_order.addItems(["none", "0 (offset)", "1 (plane)", "2 (quadratic)", "3 (cubic)"])
        self.bg_order.setCurrentIndex(3)
        self.is_phase = QtWidgets.QCheckBox("Input is wrapped phase (skip retrieval)")
        self.opd = QtWidgets.QCheckBox("Show optical path difference (nm)")
        for lab, w in (("Wavelength", self.wavelength), ("Pixel size", self.pixel),
                       ("Magnification", self.mag), ("Window", self.window),
                       ("Mask radius", self.mask_r), ("", self.invert),
                       ("Background", self.bg_order), ("", self.is_phase), ("", self.opd)):
            f2.addRow(lab, w)

        # (3) Back end and precision ---------------------------------------
        g3, f3 = self._group("3  Back end and precision")
        self.backend = QtWidgets.QComboBox(); self.backend.addItems(["CPU (NumPy)", "GPU (CuPy)"])
        if not cupy_available():
            item = self.backend.model().item(1); item.setEnabled(False)
            item.setToolTip("CuPy with an NVIDIA GPU was not found")
        self.precision = QtWidgets.QComboBox(); self.precision.addItems(["float64", "float32"])
        self.backend.currentIndexChanged.connect(self._sync_precision)
        if a.backend == "cupy" and cupy_available():
            self.backend.setCurrentIndex(1)
        self._sync_precision()
        self.precision.setCurrentText(a.precision)
        self.force = QtWidgets.QCheckBox("Force refinement (every queued frame)")
        self.force.setChecked(a.force)
        self.auto_queue = QtWidgets.QSpinBox(); self.auto_queue.setRange(0, 1000)
        self.auto_queue.setSpecialValueText("off"); self.auto_queue.setPrefix("every ")
        self.auto_queue.setSuffix(" frames"); self.auto_queue.setValue(a.auto_queue)
        f3.addRow("TIE back end", self.backend)
        f3.addRow("Precision", self.precision)
        f3.addRow("Offline", self.force)
        f3.addRow("Auto-queue", self.auto_queue)
        f3.addRow("SNAPHU", QtWidgets.QLabel("CPU, separate worker process"))

        left = QtWidgets.QWidget(); ll = QtWidgets.QVBoxLayout(left)
        for g in (g1, g2, g3):
            ll.addWidget(g)
        ll.addStretch(1)
        left.setMinimumWidth(400)
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(left); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        # (4) Live view ------------------------------------------------------
        g4 = QtWidgets.QGroupBox("4  Live view"); l4 = QtWidgets.QVBoxLayout(g4)
        views = QtWidgets.QHBoxLayout()
        self.view_psi = PhaseView("Wrapped phase ψ (rad)", _cmap("twilight", "CET-C6"), cyclic=True)
        self.view_phi = PhaseView("Live φ<sub>P</sub>, background removed (rad)", _cmap("viridis", "viridis"))
        views.addWidget(self.view_psi); views.addWidget(self.view_phi)
        self.readout = QtWidgets.QLabel("Idle")
        self.readout.setStyleSheet("font-family: Menlo, monospace; font-size: 12px; padding: 4px;"
                                   "background:#f3f5f8; border-radius:4px")
        self.readout.setTextFormat(QtCore.Qt.RichText)
        l4.addLayout(views, 1); l4.addWidget(self.readout)

        # (5) Offline queue --------------------------------------------------
        g5 = QtWidgets.QGroupBox("5  Offline queue (routing → residual SNAPHU)")
        l5 = QtWidgets.QVBoxLayout(g5)
        self.table = QtWidgets.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Frame", "Status", "Route", "Indicators fired",
                                              "Refined", "SNAPHU (s)", "Changed px", "Total (s)"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.cellDoubleClicked.connect(self.show_refined)
        qb = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Queue current frame"); b1.clicked.connect(self.queue_current)
        b2 = QtWidgets.QPushButton("Queue all saved frames"); b2.clicked.connect(self.queue_all)
        b3 = QtWidgets.QPushButton("Export log…"); b3.clicked.connect(self.export_log)
        self.queue_info = QtWidgets.QLabel("")
        for w in (b1, b2, b3):
            qb.addWidget(w)
        qb.addStretch(1); qb.addWidget(self.queue_info)
        l5.addWidget(self.table, 1); l5.addLayout(qb)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.addWidget(g4); right.addWidget(g5)
        right.setStretchFactor(0, 3); right.setStretchFactor(1, 2)
        main = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        main.addWidget(scroll); main.addWidget(right)
        main.setStretchFactor(1, 1)
        main.setSizes([420, 1100])
        self.setCentralWidget(main)
        self.statusBar().showMessage("Ready")
        self.setStyleSheet("QGroupBox{font-weight:600; border:1px solid #c9d0da; border-radius:6px;"
                           "margin-top:10px; padding-top:6px}"
                           "QGroupBox::title{subcontrol-origin: margin; left:8px; padding:0 4px; color:#1f4e8c}")

    def _sync_precision(self):
        gpu = self.backend.currentIndex() == 1
        item = self.precision.model().item(1)
        item.setEnabled(gpu)
        if not gpu:
            self.precision.setCurrentIndex(0)

    def _browse_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Hologram video or frame")
        if p:
            self.path_edit.setText(p)

    def _browse_dir(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, "Image folder or recorded session")
        if p:
            self.path_edit.setText(p)

    # ------------------------------------------------------------ params
    @property
    def mode(self) -> str:
        return MODES[self.mode_group.checkedId()]

    def processing_params(self, is_phase: bool) -> ProcessingParams:
        r = RetrievalParams(window=self.window.currentText(),
                            mask_radius_px=self.mask_r.value() or None,
                            invert=self.invert.isChecked())
        order = self.bg_order.currentIndex() - 1
        return ProcessingParams(backend="cupy" if self.backend.currentIndex() == 1 else "cpu",
                                precision=self.precision.currentText(),
                                background_order=order, input_is_phase=is_phase,
                                wavelength_nm=self.wavelength.value(),
                                pixel_size_um=self.pixel.value(),
                                magnification=self.mag.value(), retrieval=r)

    def _meta(self, params: ProcessingParams, source) -> dict:
        return {"source": source.describe(), "source_fps": source.fps,
                "input_is_phase": params.input_is_phase,
                "wavelength_nm": params.wavelength_nm, "pixel_size_um": params.pixel_size_um,
                "magnification": params.magnification, "backend": params.backend,
                "precision": params.precision, "background_order": params.background_order,
                "retrieval": params.retrieval.to_dict(), "thru_version": thru_version}

    # ------------------------------------------------------------ control
    def toggle(self):
        if self.engine is not None and self.engine.running:
            self.stop()
        else:
            self.start()

    def _make_source(self):
        if self.source_kind.currentIndex() == 1:
            return SpinnakerCamera()
        path = self.path_edit.text().strip()
        if not path:
            raise ValueError("Choose a hologram video, image folder or recorded session")
        return open_source(path, loop=self.loop_box.isChecked() and self.mode != "Recording")

    def start(self):
        try:
            source = self._make_source()
        except Exception as exc:
            self.on_error(str(exc)); return
        is_phase = source.is_phase or self.is_phase.isChecked()
        self.is_phase.setChecked(is_phase)
        params = self.processing_params(is_phase)
        if isinstance(source, RecordingSource):
            # Reuse the stored retrieval so frames match the recording.
            params.retrieval = RetrievalParams.from_dict(source.meta["retrieval"])
            self.session_folder, self.session_meta = source.folder, dict(source.meta)
        self.source_info.setText(source.describe())
        self.table.setRowCount(0) if self.mode == "Offline" else None
        if self.mode == "Offline":
            self.start_offline(source, params); return
        self.recorder = None
        if self.mode == "Recording":
            self.recorder = Recorder(self.save_edit.text(), self._meta(params, source))
            self.session_folder = self.recorder.folder
            self.session_meta = self.recorder.meta
        self._rate, self._t_last_display = 0.0, None
        self._ended = False
        self._next_auto = 0
        self.engine = LiveEngine(source, params, self.bridge.result.emit,
                                 recorder=self.recorder, on_error=self.bridge.error.emit,
                                 on_end=self.bridge.ended.emit, pace=True)
        self.engine.start()
        self.start_btn.setText("Stop")
        self.statusBar().showMessage(f"{self.mode}: {source.describe()}")

    def stop(self):
        if self.engine is not None:
            self.engine.stop(join=False)

    def on_source_end(self):
        if getattr(self, "_ended", True):
            return
        self._ended = True
        eng = self.engine
        if eng is not None:
            eng.stop(join=True)
        if self._timing_log and self._timing_rows:
            Path(self._timing_log).parent.mkdir(parents=True, exist_ok=True)
            with open(self._timing_log, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["index", "retrieval_ms", "unwrap_ms", "background_ms", "algorithm_ms",
                            "display_latency_ms", "skipped_before"])
                w.writerows((row[0], *(round(v, 2) for v in row[1:6]), row[6])
                            for row in self._timing_rows)
        if self.recorder is not None:
            self.recorder.update_meta(retrieval=eng.processor.retrieval.params.to_dict())
            folder = self.recorder.close()
            self.session_meta = self.recorder.meta
            self.statusBar().showMessage(f"Saved {self.recorder.saved} frames to {folder}")
        self.start_btn.setText("Start")

    # ------------------------------------------------------------ live results
    def on_result(self, r):
        self.last = r
        show = r.phase
        unit = "rad"
        if self.opd.isChecked():
            show = r.phase * self.wavelength.value() / (2 * np.pi)
            unit = "nm"
        self.view_psi.show(r.wrapped.astype(np.float32), levels=(-np.pi, np.pi))
        self.view_psi.set_title(f"Wrapped phase ψ (rad) · frame {r.index}")
        self.view_phi.show(show)
        self.view_phi.set_title(f"Live φ<sub>P</sub>, background removed ({unit}) · frame {r.index}")
        now = perf_counter()
        disp_ms = 1e3 * (now - r.t_capture)
        if self._t_last_display is not None:
            inst = 1.0 / max(now - self._t_last_display, 1e-6)
            self._rate = inst if self._rate == 0 else 0.8 * self._rate + 0.2 * inst
        self._t_last_display = now
        t = r.times_ms
        self._latency = (t, disp_ms)
        if self._timing_log:
            self._timing_rows.append((r.index, t["retrieval"], t["unwrap"], t["background"],
                                      t["algorithm"], disp_ms, r.skipped_before))

    def _auto_queue_saved(self):
        """Queue every Nth *saved* frame (frames skipped for display are saved too)."""
        n = self.auto_queue.value()
        rec = self.recorder
        if not n or rec is None:
            return
        while self._next_auto < rec.saved:
            self.queue_frame(self._next_auto)
            self._next_auto += n

    def _refresh_status(self):
        self._auto_queue_saved()
        eng = self.engine
        if eng is None or not hasattr(self, "_latency"):
            return
        t, disp = self._latency
        cam = eng.source.fps or 0
        parts = [f"<b>algorithm</b> {t['algorithm']:.0f} ms "
                 f"(retrieval {t['retrieval']:.0f} · THRU {t['unwrap']:.0f} · background {t['background']:.0f})",
                 f"<b>display latency</b> {disp:.0f} ms",
                 f"<b>display</b> {self._rate:.1f} fps of {cam:.0f} fps source",
                 f"<b>captured</b> {eng.captured} · <b>shown</b> {eng.processed} · "
                 f"<b>skipped</b> {eng.slot.overwritten}"]
        if self.recorder is not None:
            rec = self.recorder
            parts.append(f"<b>saved</b> {rec.saved} · <b>dropped</b> {rec.dropped} · "
                         f"<b>disk</b> {rec.write_rate_mb_s:.0f} MB/s")
        self.readout.setText("<br>".join(parts))
        pending = sum(1 for f in self._jobs.values() if not f.done())
        self.queue_info.setText(f"{pending} pending · {len(self._jobs) - pending} done")

    def on_error(self, msg: str):
        self.statusBar().showMessage(msg)
        print("ERROR:", msg, file=sys.stderr, flush=True)

    # ------------------------------------------------------------ actions
    def snapshot(self):
        if self.last is None:
            return
        out = Path(self.save_edit.text()) / f"snapshot_{datetime.now():%Y%m%d_%H%M%S}_f{self.last.index}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, wrapped=self.last.wrapped, phase=self.last.phase)
        self.statusBar().showMessage(f"Snapshot: {out}")

    def set_reference(self):
        eng = self.engine
        if eng is None or eng.processor is None:
            self.on_error("Start a source first; the current frame becomes the reference")
            return
        frame, _ = eng.slot.take(timeout=1.0)
        if frame is None:
            self.on_error("No frame available for the reference"); return
        eng.processor.retrieval.set_reference(frame.data)
        if self.recorder is not None:
            ref = self.recorder.folder / "reference.npy"
            np.save(ref, frame.data)
            self.recorder.update_meta(reference_file=str(ref))
        self.statusBar().showMessage(f"Reference set from frame {frame.index}")

    # ------------------------------------------------------------ offline queue
    def _offline_meta(self) -> dict:
        meta = dict(self.session_meta)
        if self.engine is not None:
            meta["retrieval"] = self.engine.processor.retrieval.params.to_dict()
        meta["background_order"] = self.bg_order.currentIndex() - 1
        return meta

    def queue_frame(self, index: int, frame_file: Path | None = None):
        if frame_file is None:
            if self.recorder is None and self.session_folder is None:
                self.on_error("Offline refinement needs a recording (Recording mode) or a session")
                return
            folder = self.recorder.folder if self.recorder is not None else self.session_folder
            frame_file = folder / f"frames/frame_{index:06d}.npy"
        folder = frame_file.parent.parent
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._set_row(row, [str(index), "queued", "", "", "", "", "", ""])
        # Wait for the I/O thread to write the file before the worker reads it.
        QtCore.QTimer.singleShot(0, lambda: self._submit_when_saved(row, frame_file, folder, 0))

    def _submit_when_saved(self, row, frame_file, folder, tries):
        if not Path(frame_file).exists() and tries < 100:
            QtCore.QTimer.singleShot(50, lambda: self._submit_when_saved(row, frame_file, folder, tries + 1))
            return
        fut = self.offline.submit(frame_file, self._offline_meta(), self.force.isChecked(),
                                  folder / "refined")
        self._jobs[row] = fut
        self._set_row(row, [None, "running" if row == 0 or self._jobs.get(row - 1, None) is None
                            or self._jobs[row - 1].done() else "queued"])
        fut.add_done_callback(lambda f, row=row: self.bridge.offline_done.emit(
            row, f.exception() if f.exception() else f.result()))

    def queue_current(self):
        if self.last is not None:
            self.queue_frame(self.last.index)

    def queue_all(self):
        folder = self.recorder.folder if self.recorder is not None else self.session_folder
        if folder is None:
            self.on_error("No recorded session"); return
        for p in sorted((folder / "frames").glob("frame_*.npy")):
            self.queue_frame(int(p.stem.split("_")[1]), p)

    def start_offline(self, source, params: ProcessingParams):
        if not isinstance(source, RecordingSource):
            self.on_error("Offline mode reads a recorded session folder (record first)")
            return
        n = self.auto_queue.value() or 1
        for i in range(0, source.length, n):
            self.queue_frame(i, source.frame_path(i))
        self.statusBar().showMessage(f"Offline: queued {self.table.rowCount()} frames from {source.folder}")

    def on_offline_done(self, row: int, res):
        if isinstance(res, Exception):
            self._set_row(row, [None, "failed", "", str(res)[:60]]); return
        trig = res["triggers"].replace("projection_changed_over_pi_2_ratio", "η_corr") \
            .replace("residue_density", "η_res").replace("projected_jump_density", "η_jump") \
            .replace(";", ", ") or "–"
        self._set_row(row, [None, "done", res["route"], trig,
                            "yes (forced)" if res["forced"] and res["refinement_applied"] else
                            ("yes" if res["refinement_applied"] else "no"),
                            f"{res['snaphu_s']:.2f}", str(res["changed_pixels"]), f"{res['total_s']:.2f}"])
        self.table.item(row, 0).setData(QtCore.Qt.UserRole, res["output"])
        colour = QtGui.QColor("#fde9d9") if res["route"] == "difficult" else QtGui.QColor("#e6f4ea")
        for c in range(self.table.columnCount()):
            it = self.table.item(row, c)
            if it:
                it.setBackground(colour)
        nxt = row + 1
        if nxt in self._jobs and not self._jobs[nxt].done():
            self._set_row(nxt, [None, "running"])
        if self.mode == "Offline":
            self._show_npz(res["output"])

    def _set_row(self, row: int, values):
        for c, v in enumerate(values):
            if v is None:
                continue
            it = self.table.item(row, c)
            if it is None:
                it = QtWidgets.QTableWidgetItem(); it.setTextAlignment(QtCore.Qt.AlignCenter)
                self.table.setItem(row, c, it)
            it.setText(v)

    def _show_npz(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.view_psi.show(z["wrapped"].astype(np.float32), levels=(-np.pi, np.pi))
            self.view_phi.show(z["refined"])
        self.view_phi.set_title(f"Refined phase ({Path(path).stem})")

    def show_refined(self, row, _col):
        it = self.table.item(row, 0)
        path = it.data(QtCore.Qt.UserRole) if it else None
        if not path:
            return
        with np.load(path, allow_pickle=False) as z:
            online, refined = z["online"], z["refined"]
        k = np.rint((refined - online) / (2 * np.pi))
        dlg = QtWidgets.QDialog(self); dlg.setWindowTitle(f"Frame {it.text()}: live vs refined")
        lay = QtWidgets.QHBoxLayout(dlg)
        for title, a, cmap in (("Live φ_P", online, _cmap("viridis", "viridis")),
                               ("Refined", refined, _cmap("viridis", "viridis")),
                               ("Cycle change k", k.astype(np.float32), pg.colormap.get("CET-D1"))):
            v = PhaseView(title, cmap); v.show(a, levels=(-1, 1) if title.startswith("Cycle") else None)
            lay.addWidget(v)
        dlg.resize(1400, 480); dlg.show()

    def export_log(self):
        folder = self.recorder.folder if self.recorder else (self.session_folder or Path(self.save_edit.text()))
        out = Path(folder) / "offline_queue.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([self.table.horizontalHeaderItem(c).text() for c in range(self.table.columnCount())])
            for r in range(self.table.rowCount()):
                w.writerow([(self.table.item(r, c).text() if self.table.item(r, c) else "")
                            for c in range(self.table.columnCount())])
        self.statusBar().showMessage(f"Queue log: {out}")

    def closeEvent(self, e):
        if self.engine is not None:
            self.engine.stop(join=True)
        if self.recorder is not None and self.recorder._thread.is_alive():
            self.recorder.close()
        self.offline.shutdown()
        super().closeEvent(e)


def _demo_driver(win: MainWindow, args):
    """Scripted run for documentation: start, wait for offline results, grab."""
    t0 = perf_counter()

    def tick():
        done = sum(1 for f in win._jobs.values() if f.done())
        source_over = win.engine is None or not win.engine.running
        timeout = perf_counter() - t0 > args.max_seconds
        ready = done >= args.grab_after_offline and (source_over or args.grab_while_running)
        if ready or timeout:
            if source_over:
                win.on_source_end()       # idempotent; writes recording meta / timing log
            win._refresh_status()
            QtWidgets.QApplication.processEvents()
            if args.screenshot:
                Path(args.screenshot).parent.mkdir(parents=True, exist_ok=True)
                win.grab().save(args.screenshot)
                print("screenshot:", args.screenshot, "offline done:", done, flush=True)
            if args.quit:
                win.close(); QtWidgets.QApplication.quit()
            return
        QtCore.QTimer.singleShot(500, tick)

    win.start()
    QtCore.QTimer.singleShot(1000, tick)


def main(argv=None):
    p = argparse.ArgumentParser(description="THRU real-time QPI front end")
    p.add_argument("source", nargs="?", help="hologram video, image folder or recorded session")
    p.add_argument("--mode", choices=MODES, default="Live")
    p.add_argument("--save-dir", default="recordings")
    p.add_argument("--wavelength", type=float, default=532.0)
    p.add_argument("--auto-queue", type=int, default=0, help="queue every Nth saved frame")
    p.add_argument("--backend", choices=["cpu", "cupy"], default="cpu")
    p.add_argument("--precision", choices=["float64", "float32"], default="float64")
    p.add_argument("--force", action="store_true", help="force SNAPHU on queued frames")
    p.add_argument("--autostart", action="store_true")
    p.add_argument("--screenshot", help="grab the window to this PNG (with --autostart)")
    p.add_argument("--grab-after-offline", type=int, default=0)
    p.add_argument("--grab-while-running", action="store_true")
    p.add_argument("--max-seconds", type=float, default=120)
    p.add_argument("--quit", action="store_true")
    p.add_argument("--timing-log", help="write per-displayed-frame timing CSV here when the source ends")
    p.add_argument("--size", default="1560x980")
    args = p.parse_args(argv)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    win = MainWindow(args)
    w, h = (int(v) for v in args.size.split("x"))
    win.resize(w, h)
    win.show()
    if args.autostart:
        QtCore.QTimer.singleShot(300, lambda: _demo_driver(win, args))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
