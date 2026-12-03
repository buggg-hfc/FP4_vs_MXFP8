"""Focused raw-distribution and last-axis-block regressions (CPU only)."""
import json
import unittest
import numpy as np
from deepseek_numeric.rawstats import iter_flat_chunks, raw_stats


class RawStatsTest(unittest.TestCase):
    def test_exact_census_nonfinite_and_subnormal(self):
        vals = np.array([0., -0., -.25, .5, 1., 2**-133, np.nan, np.inf, -np.inf], np.float32)
        vals[6] = np.array([0x7f800001], np.uint32).view(np.float32)[0]
        report = raw_stats(vals, chunk_size=3, sample_size=1)
        m, c = report["metrics"], report["charts"]
        self.assertEqual((m["zero_count"], m["nan_count"], m["posinf_count"], m["neginf_count"]), (2, 1, 1, 1))
        self.assertEqual(m["quantile_method"], "exact_bf16_census")
        x = vals[np.isfinite(vals)].astype(np.float64)
        self.assertAlmostEqual(m["abs_p99_9"], np.quantile(abs(x), .999))
        self.assertAlmostEqual(m["kurtosis"], np.mean((x - x.mean()) ** 4) / np.var(x) ** 2)
        self.assertAlmostEqual(sum(c["signed_hist"]["y"]), 1.)
        self.assertIn(-133, c["exponent_hist"]["x"])
        json.dumps(report, allow_nan=False)

    def test_chunked_noncontiguous_moments_and_sampling(self):
        vals = np.random.default_rng(123).normal(size=(67, 17)).T
        chunks = list(iter_flat_chunks(vals, 37))
        self.assertTrue(all(len(part) == 37 for part in chunks[:-1]))
        np.testing.assert_array_equal(np.concatenate(chunks), vals.flatten())
        kw = dict(chunk_size=37, sample_size=63, seed=183)
        m = raw_stats(vals, **kw)["metrics"]
        self.assertEqual(m, raw_stats(vals, **kw)["metrics"])
        self.assertEqual(m["quantile_n"], 63)
        self.assertAlmostEqual(m["std"], vals.std())
        self.assertAlmostEqual(m["abs_mean"], np.mean(np.abs(vals)))
        self.assertAlmostEqual(m["skewness"], np.mean((vals - vals.mean()) ** 3) / vals.std() ** 3)

    def test_last_axis_partial_blocks_and_channels(self):
        vals = np.ones((4, 35), dtype=np.float32)
        vals[0, 32:] = 0.
        vals[1, 0] = np.inf
        vals[2, 34] = 128.
        for chunk in (2, 31, 32, 55, 1000):
            m = raw_stats(vals, chunk_size=chunk, sample_size=2)["metrics"]
            self.assertEqual(m["block32_count"], 8)
            self.assertEqual(m["block32_nonfinite_count"], 1)
            self.assertEqual(m["block32_zero_count"], 1)
            self.assertEqual(m["block32_valid_count"], 6)
            self.assertAlmostEqual(m["block32_peak_energy_share_mean"],
                                   (3/32 + 2/3 + 128**2/(128**2 + 2)) / 6)
            self.assertEqual(m["top_channel_abs_p99_9"], 34)
            self.assertEqual(m["abs_gt_p99_9_count"], 1)
            self.assertAlmostEqual(m["abs_gt_p99_9_energy_share"], 128**2/(128**2 + 135))

    def test_missing_and_zero(self):
        for x in (np.zeros((4, 0)), np.array([np.nan, np.inf]), np.zeros(13)):
            r = raw_stats(x, chunk_size=4, sample_size=5)
            self.assertIsNone(r["metrics"]["kurtosis"])
            self.assertIsNone(r["metrics"]["abs_max_over_p99_9"])
            self.assertEqual(r["charts"]["std_hist"]["x"], [])
            json.dumps(r, allow_nan=False)
