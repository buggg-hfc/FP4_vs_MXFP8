from pathlib import Path
import tempfile
import unittest

import numpy as np

from deepseek_numeric.temporal import temporal_stats


class TemporalTests(unittest.TestCase):
    def test_coordinate_sums_and_missing_captures(self):
        with tempfile.TemporaryDirectory() as folder:
            latest = Path(folder) / "result.npy"
            g = np.array([[1., 0.], [0., 2.]])
            e1 = np.array([[1., -1.], [2., -2.]])
            e2 = np.array([[3., -3.], [-2., 2.]])
            rows = temporal_stats([(1, g, g + e1), (30, g, g + e2)],
                                  expected_steps=[1, 15, 30], work_dir=folder,
                                  chunk_size=2, save_latest=latest)
            self.assertEqual(rows[0]["sampled_steps"], [1])
            self.assertEqual(rows[-1]["sampled_steps"], [1, 30])
            self.assertEqual(rows[-1]["missing_steps"], [15])
            np.testing.assert_array_equal(np.load(latest), e1 + e2)
            stats = rows[-1]["metrics"]
            self.assertEqual(stats["temporal_sum_min"], -4.)
            self.assertEqual(stats["temporal_sum_max"], 4.)
            self.assertEqual(stats["temporal_sum_mean"], 0.)
            self.assertAlmostEqual(stats["temporal_sum_rms"], np.sqrt(8))
            self.assertAlmostEqual(stats["temporal_sum_std"], np.sqrt(8))
            self.assertAlmostEqual(stats["temporal_mean_rms"], np.sqrt(2))
            target = np.sum((2*g + e1 + e2) * (2*g)) / np.sum((2*g)**2)
            self.assertAlmostEqual(stats["temporal_signal_alpha"], target)

    def test_nonfinite_never_reenters_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            latest = Path(folder) / "result.npy"
            x = np.array([1., 1., 1., 1., 1.])[::2]
            arr = np.array([np.nan, 4., 3., -2., -np.inf])[::2]
            rows = temporal_stats([(1, x, arr), (2, x, x * 2)], work_dir=folder,
                                  chunk_size=1, save_latest=latest)
            np.testing.assert_equal(np.load(latest), [np.nan, 3., np.nan])
            self.assertEqual(rows[-1]["metrics"]["temporal_excluded_count"], 2)
            self.assertEqual(rows[-1]["metrics"]["temporal_sum_mean"], 3.)

    def test_invalid_identity_or_step_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            latest = Path(folder) / "result.npy"
            np.save(latest, np.array([42.]))
            a = np.array([1., 2.])
            for rows in ([(2, a, a), (1, a, a)], [(1, a, a), (1, a, a)],
                         [(1, a, a), (2, a[:1], a)], [(1, a, a), (2, a[:1], a[:1])]):
                with self.assertRaises(ValueError):
                    temporal_stats(rows, work_dir=folder, save_latest=latest)
                np.testing.assert_array_equal(np.load(latest), [42.])
            self.assertEqual(temporal_stats([], work_dir=folder, save_latest=latest), [])
            self.assertEqual(list(Path(folder).iterdir()), [latest])


if __name__ == "__main__":
    unittest.main()
