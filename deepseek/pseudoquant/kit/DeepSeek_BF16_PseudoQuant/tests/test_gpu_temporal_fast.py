import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepseek_numeric.temporal import _update
from pq_gpu_temporal import GpuTemporalStorage

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch required")
class DeviceTemporalTests(unittest.TestCase):
    def compare_prefixes(self, device, budget):
        rng = np.random.default_rng(3)
        a = rng.normal(size=(9, 7)).astype(np.float32)
        b = rng.normal(size=(9, 7)).astype(np.float32)
        # Coordinates finite in a later capture remain excluded once a NaN
        # or Inf was observed. A large difference checks FP64 subtraction.
        a[0, 0], b[0, 0] = np.float32(1e10), 1
        a[0, 1] = np.nan
        changes = [(a, b), (b.copy(), a.copy()), (a.copy(), (2*b).copy())]
        changes[1][0][1, 0] = np.inf
        changes[2][1][:, 1] = np.nan
        storage = GpuTemporalStorage(device, budget_bytes=budget, chunk_size=6)
        shape = a.T.shape
        native_r = np.zeros(shape, dtype=np.float64)
        native_d = np.zeros_like(native_r)
        nbytes = native_r.nbytes * 2
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            r, d = storage.allocate(stack, Path(tmp) / "sum", shape)
            self.assertIsInstance(d, torch.Tensor if nbytes <= budget else np.memmap)
            self.assertEqual(storage.resident_bytes, nbytes if nbytes <= budget else 0)
            for k, (ref, est) in enumerate(changes, 1):
                with self.subTest(device=device, budget=budget, k=k):
                    ref, est = ref.T, est.T
                    rr = torch.from_numpy(ref)
                    vv = torch.from_numpy(est).to(device)
                    result = storage.update(rr, vv, r, d)
                    expected = _update(ref, est, native_r.reshape(-1), native_d.reshape(-1), 6)
                    observed = d.cpu().numpy() if isinstance(d,torch.Tensor) else np.asarray(d)
                    np.testing.assert_array_equal(observed, native_d)
                    observed_r = r.cpu().numpy() if isinstance(r,torch.Tensor) else np.asarray(r)
                    np.testing.assert_array_equal(observed_r, native_r)
                    metrics = result.metrics(d.numel() if isinstance(d,torch.Tensor) else d.size, k)
                    oracle = expected.metrics(native_d.size,k)
                    self.assertEqual(metrics.keys(), oracle.keys())
                    for key, value in oracle.items():
                        if value is None:
                            self.assertIsNone(metrics[key])
                        else:
                            np.testing.assert_allclose(metrics[key], value, rtol=1e-12, atol=1e-12)
        self.assertEqual(storage.resident_bytes, 0)

    def test_cpu_resident_and_spilled(self):
        for budget in (0, 16 * 9 * 7):
            self.compare_prefixes("cpu", budget)

    def test_budget_release_and_invalid_cohort(self):
        storage = GpuTemporalStorage("cpu", budget_bytes=64, chunk_size=2)
        shape = (2, 2)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as outer:
            prefix = Path(tmp)
            with ExitStack() as inner:
                first = storage.allocate(inner, prefix / "first", shape)
                spill = storage.allocate(outer, prefix / "spilled", shape)
                self.assertEqual(storage.resident_bytes, 64)
                self.assertIsInstance(spill[0], np.memmap)
                for s in (first, spill):
                    r = torch.full(shape, float("nan"), dtype=torch.float32)
                    d = torch.ones(shape, dtype=torch.float32)
                    summary = storage.update(r,d,*s).metrics(4,1)
                    self.assertEqual(summary["temporal_valid_count"],0)
                    self.assertIsNone(summary["temporal_sum_rms"])
                del first
            self.assertEqual(storage.resident_bytes, 0)
            reallocated = storage.allocate(outer, prefix / "third", shape)
            self.assertIsInstance(reallocated[0], torch.Tensor)
            self.assertEqual(storage.resident_bytes, 64)
        self.assertEqual(storage.resident_bytes, 0)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA hardware required")
    def test_cuda_resident_and_spilled(self):
        for budget in (0, 16 * 9 * 7):
            self.compare_prefixes("cuda:0", budget)


if __name__ == "__main__":
    unittest.main()
