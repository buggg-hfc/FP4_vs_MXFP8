import tempfile
import unittest
from pathlib import Path

import numpy as np

from unified_metrics.temporal import DWAccumulator, merge_temporal


class AppliedDWTest(unittest.TestCase):
    def test_round_each_side_then_sum_coordinates_before_spatial_reduction(self):
        acc = DWAccumulator(chunk_elements=1)
        reference = np.array([[1., 2.], [4., 8.]], dtype=np.float32)
        q1 = np.array([[1.001, 4.], [2., 7.]], dtype=np.float32)
        first = acc.update(1, reference, q1)
        np.testing.assert_array_equal(acc.total, [[0., 2.], [-2., -1.]])
        self.assertEqual(first["sampled_steps"], [1])

        q2 = np.array([[2., 0.], [6., 8.001]], dtype=np.float32)
        actual = acc.update(30, reference.T, q2.T)
        expected = np.array([[1., 4.], [-4., -1.]])
        np.testing.assert_array_equal(acc.total, expected)
        self.assertEqual(actual["sampled_steps"], [1, 30])
        for key, value in dict(n=4, mean=0., min=-4., max=4., rms=expected.std(),
                               std=expected.std()).items():
            self.assertAlmostEqual(actual[key], value)

    def test_failures_do_not_partially_update_series_and_save_is_portable(self):
        zeros = np.zeros((4,), dtype=np.float32)
        ones = zeros + 1.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "latest.npz"
            acc = DWAccumulator(chunk_elements=2, scratch_dir=d)
            acc.update(1, zeros, ones)
            bad = ones.copy()
            bad[-1] = np.nan
            for step, r, v in [(1, zeros, ones), (2, zeros, ones[:1]),
                               (2, zeros[:1], ones[:1]), (2, zeros, bad)]:
                with self.assertRaises(ValueError):
                    acc.update(step, r, v)
            np.testing.assert_array_equal(acc.total, ones)
            self.assertEqual(acc.sampled_steps, (1,))
            acc.save(path)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["sum_delta"], ones)
            for folder in (None, d):
                restored = DWAccumulator.load(path, chunk_elements=1, scratch_dir=folder)
                row = restored.update(15, ones, zeros)
                self.assertEqual((row["rms"], row["sampled_steps"]), (0., [1, 15]))
            self.assertEqual([p.name for p in Path(d).iterdir()], ["latest.npz"])

    def test_pool_uses_coordinates_and_complete_prefix(self):
        a, b = DWAccumulator(), DWAccumulator()
        left = a.update(1, np.zeros(1), np.ones(1))
        right = b.update(1, np.zeros(3), np.full(3, 3.))
        joined = merge_temporal([left, right])
        pooled = np.array([1., 3., 3., 3.])
        self.assertEqual(joined["mean"], pooled.mean())
        self.assertAlmostEqual(joined["std"], pooled.std())
        self.assertAlmostEqual(joined["rms"], np.sqrt(np.mean(pooled**2)))
        b.update(2, np.zeros(3), np.ones(3))
        with self.assertRaises(ValueError):
            merge_temporal([a.update(3, np.zeros(1), np.ones(1)),
                            b.update(3, np.zeros(3), np.ones(3))])

    def test_empty_extent_and_fp64_subtraction(self):
        with tempfile.TemporaryDirectory() as d:
            acc = DWAccumulator(scratch_dir=d)
            row = acc.update(1, np.empty((0, 3)), np.empty((0, 3)))
            self.assertEqual(row["n"], 0)
            for key in ("mean", "min", "max", "rms", "std"):
                self.assertIsNone(row[key])
            path = Path(d) / "empty.npz"
            acc.save(path)
            self.assertEqual(DWAccumulator.load(path).total.shape, (0, 3))
        # Two finite BF16 values whose signed difference is too large for FP32.
        maximum = np.array([0x7F7F0000], dtype=np.uint32).view(np.float32)
        large = DWAccumulator().update(1, -maximum, maximum)
        self.assertEqual(large["mean"], float(maximum[0]) * 2)

    def test_numpy_torch_mixed_and_noncontiguous_when_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        base = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        ref = base.transpose(2, 0, 1)
        for dev in devs:
            val = torch.from_numpy(base + 1).to(dev).permute(2, 0, 1)
            acc = DWAccumulator(chunk_elements=3)
            self.assertEqual(acc.update(1, ref, val)["mean"], 1.)
            self.assertEqual(acc.update(8, val, val)["min"], 1.)


if __name__ == "__main__":
    unittest.main()
