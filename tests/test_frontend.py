"""Qt-free tests for the front-end engine (retrieval, slot, recorder, background)."""
import tempfile
import threading
import unittest
from time import perf_counter
import numpy as np

from thru_gui.background import remove_background
from thru_gui.engine import Frame, LatestSlot, ProcessingParams, Processor
from thru_gui.recording import Recorder
from thru_gui.retrieval import OffAxisRetrieval, RetrievalParams
from thru_gui.sources import RecordingSource


def hologram(phi, fx=40, fy=37):
    H, W = phi.shape
    y, x = np.mgrid[:H, :W]
    ref = np.exp(-1j * 2 * np.pi * (fx * x / W + fy * y / H))
    return (np.abs(np.exp(1j * phi) + ref) ** 2).astype(np.float32)


def dome(H=128, W=160, h=9.0):
    y, x = np.mgrid[:H, :W]
    r = np.hypot((x - W / 2) / 30, (y - H / 2) / 30)
    return h * np.clip(1 - r ** 2, 0, None) ** 1.5


class FrontendTests(unittest.TestCase):
    def test_retrieval_recovers_wrapped_phase(self):
        phi = dome()
        r = OffAxisRetrieval()
        psi = r.wrapped_phase(hologram(phi))
        err = np.angle(np.exp(1j * (psi - phi)))
        err -= np.angle(np.mean(np.exp(1j * err)))       # global offset is free
        inner = (slice(20, -20), slice(20, -20))
        self.assertLess(np.abs(err[inner]).max(), 0.3)
        self.assertEqual(r.params.shape, phi.shape)

    def test_default_retrieval_has_clean_edges(self):
        # Non-integer carrier: the hologram is not periodic across the frame.
        phi = dome(160, 192, 6.0)
        holo = hologram(phi, fx=40.4, fy=37.3)
        rng = np.random.default_rng(0)
        holo = holo + rng.normal(0, 0.05, holo.shape).astype(np.float32)
        ref = hologram(np.zeros_like(phi), fx=40.4, fy=37.3)   # removes the off-bin carrier tilt
        ref = ref + rng.normal(0, 0.05, ref.shape).astype(np.float32)

        def edge_err(params):
            r = OffAxisRetrieval(params)
            r.set_reference(ref)
            psi = r.wrapped_phase(holo)
            err = np.angle(np.exp(1j * (psi - phi)))
            err = np.angle(np.exp(1j * (err - np.angle(np.mean(np.exp(1j * err[20:-20, 20:-20]))))))
            edge = np.ones(phi.shape, bool); edge[4:-4, 4:-4] = False
            return np.abs(err[edge]).mean(), err

        padded, e_pad = edge_err(RetrievalParams())
        tukey, e_tuk = edge_err(RetrievalParams(window="tukey", pad_px=0))
        self.assertLess(padded, 0.15)
        self.assertGreater(tukey, 3 * padded)
        inner = (slice(30, -30), slice(30, -30))   # interior unchanged by the edge treatment
        self.assertLess(np.abs(np.angle(np.exp(1j * (e_pad[inner] - e_tuk[inner])))).max(), 0.1)

    def test_old_sessions_keep_unpadded_retrieval(self):
        p = RetrievalParams.from_dict({"window": "tukey", "peak": [1, 2], "radius": 3.0, "shape": [4, 5]})
        self.assertEqual((p.window, p.pad_px, p.peak, p.shape), ("tukey", 0, (1, 2), (4, 5)))
        self.assertEqual(RetrievalParams.from_dict(RetrievalParams().to_dict()).pad_px, 64)

    def test_processor_unwraps_and_removes_background(self):
        phi = dome()
        res = Processor(ProcessingParams()).process(Frame(0, perf_counter(), 0.0, hologram(phi)))
        inner = (slice(20, -20), slice(20, -20))
        d = res.phase[inner] - phi[inner]
        self.assertLess(np.abs(d - np.median(d)).max(), 0.6)   # no 2*pi errors
        self.assertIn("algorithm", res.times_ms)

    def test_latest_slot_overwrites_and_counts(self):
        s = LatestSlot()
        for i in range(5):
            s.put(Frame(i, 0.0, 0.0, None))
        f, skipped = s.take()
        self.assertEqual((f.index, skipped, s.overwritten), (4, 4, 4))
        f, _ = s.take(timeout=0.01)
        self.assertIsNone(f)

    def test_recorder_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            rec = Recorder(d, {"source_fps": 10.0, "input_is_phase": False,
                               "retrieval": {"window": "tukey"}})
            frames = [np.full((8, 9), i, np.uint8) for i in range(12)]
            for i, a in enumerate(frames):
                rec.submit(Frame(i, 0.0, i / 10, a))
            folder = rec.close()
            self.assertEqual((rec.saved, rec.dropped), (12, 0))
            src = RecordingSource(folder)
            self.assertEqual(src.length, 12)
            self.assertAlmostEqual(src.fps, 10.0, places=6)
            src.open()
            got = [src.read()[0] for _ in range(12)]
            self.assertIsNone(src.read())
            for a, b in zip(frames, got):
                np.testing.assert_array_equal(a, b)

    def test_background_removes_quadratic(self):
        H, W = 96, 128
        y, x = np.mgrid[:H, :W]
        bg = 3 * ((x / W - .5) ** 2) - 2 * (y / H - .5) + 1
        phi = dome(H, W, 5.0) + bg
        out, frac = remove_background(phi, 2, step=2)
        cells = dome(H, W, 5.0)
        self.assertLess(np.abs(out - cells)[cells == 0].max(), 0.1)   # 2% of the 5 rad cell
        self.assertGreater(frac, 0.5)


@unittest.skipUnless(__import__("importlib").util.find_spec("cupy"), "CuPy not installed")
class FrontendGpuTests(unittest.TestCase):
    def test_gpu_retrieval_and_background_match_cpu(self):
        from thru_gui.background import remove_background_gpu
        phi = dome()
        holo = hologram(phi)
        for params in (RetrievalParams(), RetrievalParams(window="tukey", pad_px=0)):
            r = OffAxisRetrieval(params)
            cpu = r.wrapped_phase(holo)
            gpu = r.wrapped_phase_gpu(holo, "float64")
            # CPU subtracts the mean in float32 before its float64 FFT: ~1e-5 rad.
            self.assertLess(np.abs(np.angle(np.exp(1j * (cpu - gpu)))).max(), 1e-4)
        a, _ = remove_background(phi, 2)
        b, _ = remove_background_gpu(phi, 2)
        np.testing.assert_allclose(a, b, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
