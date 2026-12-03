import math
import random
import unittest

import torch

from diagnostic_stats import (BAND_EDGES, SIGN_CLASSES, coordinate_indices, finish_stats,
                              merge_stats, merge_vectors, paired_stats, paired_vector, raw_from_vector)


class OperatorStatistics(unittest.TestCase):
    def test_ulps_signs_zeros_and_fp32_subtraction(self):
        # Includes exact zero and subnormal references, all five mutually exclusive signs.
        tiny = torch.tensor(2.0**-133, dtype=torch.float32)
        ref = torch.tensor([0, 1, -1, 2, -2, tiny, 8], dtype=torch.float32)
        est = torch.tensor([1, 0.5, -1, 4, 0, -tiny, 8], dtype=torch.float32)
        raw, _ = paired_stats(ref, est)
        stats = finish_stats(raw)
        self.assertEqual(raw["ref_zero_est_nonzero_count"], 1)
        self.assertEqual([raw[k + "_count"] for k in SIGN_CLASSES], [1, 2, 1, 1, 1])
        self.assertEqual(sum(stats[k + "_count"] for k in SIGN_CLASSES), stats["ref_nonzero_count"])
        self.assertTrue(math.isfinite(stats["ulp_mean"]))
        self.assertAlmostEqual(raw["error_sum"], (est - ref).double().sum().item())
        self.assertAlmostEqual(stats["relative_mae"], (0.5 + 1 + 1 + 2) / 6)
        # FP64 subtraction would retain the 1; FP32 subtraction cannot.
        raw, _ = paired_stats(torch.tensor([-1.0]), torch.tensor([2.0**26]))
        self.assertEqual(raw["error_sum"], 2.0**26)

    def test_nonzero_matches_direct_mask_inside_original_bands(self):
        ref = torch.tensor([-0., 0., 0., 2**-133, -1., 0., 2., 2., 4., 7.])
        est = torch.tensor([3., -4., 0., 0., -3., 7., 1., 2., -4., 6.])
        values = paired_vector(ref, est, bands=True, with_nonzero=True)
        k = len(BAND_EDGES)
        torch.testing.assert_close(values[:k], paired_vector(ref, est, bands=True))
        ordered = torch.argsort(ref.abs(), stable=True)
        cuts = [len(ref) * p // 100 for p in BAND_EDGES]
        indices = [torch.arange(len(ref)), *(ordered[l:r] for l,r in zip(cuts,cuts[1:]))]
        for index, sample in enumerate(indices):
            kept = sample[ref[sample] != 0]
            expected = paired_vector(ref[kept], est[kept])[0]
            torch.testing.assert_close(values[k+index], expected)
        first = paired_vector(ref[:4], est[:4], with_nonzero=True)
        second = paired_vector(ref[4:], est[4:], with_nonzero=True)
        torch.testing.assert_close(merge_vectors(first, second)[k], values[k])

    def test_bands_and_rank_merging(self):
        r = torch.linspace(-7, 8, 96)
        y = r.sin() * .02 + r
        raw, bands = paired_stats(r, y, bands=True)
        cuts = [r.numel() * i // 100 for i in BAND_EDGES]
        self.assertEqual([a["n"] for a in bands], [j - i for i, j in zip(cuts, cuts[1:])])
        band_pool = {}
        for row in bands:
            band_pool = merge_stats(band_pool, row)
        uncapped = paired_vector(r, y)
        left = paired_vector(r[:23], y[:23])
        right = paired_vector(r[23:], y[23:])
        pooled = merge_vectors(left, right)
        torch.testing.assert_close(pooled, uncapped)
        torch.testing.assert_close(merge_vectors(torch.zeros_like(left), left), left)
        for key in raw:
            self.assertAlmostEqual(raw[key], band_pool[key])
        self.assertAlmostEqual(finish_stats(raw)["variance_retention"], (y.double().var()/r.double().var()).item())
        # Most variation is tiny relative to the mean. Centered moments avoid cancellation.
        r = torch.full((10001,), 1e7, dtype=torch.float32)
        r[0] += 1
        y = r.clone()
        y[0] += 1
        pooled = merge_vectors(paired_vector(r[:1], y[:1]), paired_vector(r[1:], y[1:]))
        self.assertAlmostEqual(finish_stats(raw_from_vector(pooled[0]))["variance_retention"], 4.)

    def test_empty_ties_nonfinite_and_coordinate_selection(self):
        z = torch.zeros(8)
        raw, bands = paired_stats(z, z, bands=True)
        self.assertIsNone(finish_stats(raw)["relative_mae"])
        self.assertIsNone(finish_stats(raw)["variance_retention"])
        self.assertEqual(sum(r["n"] for r in bands), 8)
        raw, bands = paired_stats(torch.tensor([]), torch.tensor([]), bands=True)
        self.assertEqual(raw["n"], 0)
        self.assertTrue(all(finish_stats(row)["signed_mean"] is None for row in bands))
        with self.assertRaises(FloatingPointError):
            paired_stats(torch.tensor([float("inf")]), torch.ones(1))
        with self.assertRaises(FloatingPointError):
            x = torch.tensor([torch.finfo(torch.float32).max])
            paired_stats(-x, x)
        # Identical reference magnitudes must preserve original coordinate order at the band boundary.
        r = torch.ones(10)
        y = torch.arange(10, dtype=torch.float32)
        _, bands = paired_stats(r, y, bands=True)
        self.assertEqual(bands[0]["error_sum"], -1.)
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        args = (88, "layer.12.up", "dW", (1_000_000, 100_000), 128)
        i = coordinate_indices(*args)
        self.assertTrue(torch.equal(i, coordinate_indices(*args)))
        self.assertTrue((i[1:] > i[:-1]).all())
        self.assertTrue((i >= 0).all() and (i < 100_000_000_000).all())
        self.assertEqual(py_state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertIsNone(coordinate_indices(0, "a", "FWD", (1, 1), 3))


if __name__ == "__main__":
    unittest.main()
