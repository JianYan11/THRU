import subprocess
import sys
import unittest
import numpy as np
from thru import online_unwrap, refine_offline, unwrap, thru
from thru.projection import project_to_measurement
from thru.tie import tie_unwrap


def smooth(shape=(31, 40)):
    y, x = np.mgrid[:shape[0], :shape[1]]
    return np.angle(np.exp(1j * (0.11 * x + 0.07 * y)))


class PipelineTests(unittest.TestCase):
    def test_validation(self):
        for bad in (np.zeros(4), np.zeros((1, 4)), np.full((4, 4), np.nan),
                    np.full((4, 4), 10), np.ones((4, 4), complex)):
            with self.assertRaises(ValueError): online_unwrap(bad)
        with self.assertRaises(ValueError): online_unwrap(smooth(), precision='float32')
        with self.assertRaises(ValueError): online_unwrap(smooth(), backend='typo')
        with self.assertRaises(ValueError): online_unwrap(smooth(), projection_backend='cupy')

    def test_cpu_projection_matches_reference_and_snapshot(self):
        w = smooth()
        p = online_unwrap(w)
        raw = tie_unwrap(w)
        aligned, projected, _, offset = project_to_measurement(raw, w, np.ones(w.shape, bool))
        np.testing.assert_array_equal(p.tie_raw, raw)
        np.testing.assert_array_equal(p.aligned, aligned)
        np.testing.assert_array_equal(p.phase, projected)
        self.assertEqual(p.offset_rad, offset)
        w[:] = 0
        self.assertNotEqual(float(p.wrapped.max()), 0)
        self.assertFalse(p.phase.flags.writeable)
        np.testing.assert_allclose(np.exp(1j*p.phase), np.exp(1j*p.wrapped), atol=1e-6)

    def test_online_import_is_optional(self):
        subprocess.run([sys.executable, '-c',
            'import sys,numpy as np; from thru import online_unwrap,refine_offline; '
            'p=online_unwrap(np.zeros((8,9))); refine_offline(p); '
            'assert "cupy" not in sys.modules and "snaphu" not in sys.modules'], check=True)

    def test_routes_and_full_pipeline_match_preserved_solver(self):
        try: import snaphu
        except ImportError: self.skipTest('SNAPHU optional dependency not installed')
        rng = np.random.default_rng(12)
        routes = []
        for w in (smooth(), rng.uniform(-np.pi, np.pi, (32, 40))):
            expected, meta, _ = thru(w)
            result = unwrap(w)
            np.testing.assert_array_equal(result.phase, expected)
            self.assertEqual(result.diagnostics['route'], meta['route'])
            routes.append(meta['route'])
        self.assertEqual(routes, ['simple', 'difficult'])

    def test_force_runs_on_simple_and_retains_measurement(self):
        try: import snaphu
        except ImportError: self.skipTest('SNAPHU optional dependency not installed')
        p = online_unwrap(smooth())
        r = refine_offline(p, force=True)
        self.assertEqual(r.diagnostics['route'], 'simple')
        self.assertTrue(r.diagnostics['refinement_applied'])
        self.assertIsNotNone(r.conncomp)
        np.testing.assert_allclose(np.exp(1j*r.phase), np.exp(1j*p.wrapped), atol=1e-5, rtol=0)  # SNAPHU residual accumulation and float32 output.


class GPUParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try: import cupy as cp
        except ImportError: raise unittest.SkipTest('CuPy optional dependency not installed')
        if cp.cuda.runtime.getDeviceCount() < 1: raise unittest.SkipTest('No CUDA device')
        cls.cp = cp

    def test_device_projection_and_cpu_reference(self):
        rng = np.random.default_rng(19)
        for w in (smooth(), np.full((17, 24), 2.1), rng.uniform(-np.pi, np.pi, (31, 40))):
            cpu = online_unwrap(w)
            for precision, atol in [('float64', 1e-6), ('float32', 2e-4)]:
                gpu = online_unwrap(w, backend='cupy', precision=precision)
                host = online_unwrap(w, backend='cupy', precision=precision, projection_backend='cpu')
                np.testing.assert_allclose(gpu.tie_raw, cpu.tie_raw, atol=atol, rtol=0)
                np.testing.assert_array_equal(gpu.phase, host.phase)
                np.testing.assert_allclose(gpu.aligned, host.aligned, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(gpu.phase, cpu.phase)
                self.assertGreater(gpu.elapsed_s, 0)

    def test_device_batch(self):
        from thru.tie_cupy import tie_unwrap_device
        w = smooth((17, 24))
        actual = self.cp.asnumpy(tie_unwrap_device(np.stack([w, w])))
        np.testing.assert_allclose(actual, np.stack([tie_unwrap(w)]*2), atol=1e-6, rtol=0)


if __name__ == '__main__': unittest.main()
