from pathlib import Path
import tempfile
import unittest

import numpy as np

from deepseek_numeric.temporal import temporal_stats, temporal_coordinate_key


class TemporalTests(unittest.TestCase):
    def test_coordinate_sums_and_missing_captures(self):
        with tempfile.TemporaryDirectory() as folder:
            latest = Path(folder) / "result.npy"
            mean = Path(folder) / "mean.npy"
            g = np.array([[1., 0.], [0., 2.]])
            e1 = np.array([[1., -1.], [2., -2.]])
            e2 = np.array([[3., -3.], [-2., 2.]])
            rows = temporal_stats([(1, g, g + e1), (30, g, g + e2)],
                                  expected_steps=[1, 15, 30], work_dir=folder,
                                  chunk_size=2, save_latest=latest, save_mean=mean)
            self.assertEqual(rows[0]["sampled_steps"], [1])
            self.assertEqual(rows[-1]["sampled_steps"], [1, 30])
            self.assertEqual(rows[-1]["missing_steps"], [15])
            np.testing.assert_array_equal(np.load(latest), e1 + e2)
            np.testing.assert_array_equal(np.load(mean), (e1 + e2)/2)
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

    def test_unexpected_capture_is_retained_and_named(self):
        with tempfile.TemporaryDirectory() as folder:
            x=np.ones((2,3))
            rows=temporal_stats([(1,x,2*x),(7,x,4*x)],work_dir=folder,
                                expected_steps=[1,15],save_latest=Path(folder)/'sum.npy')
            self.assertEqual(rows[-1]['unexpected_steps'],[7])
            self.assertEqual(rows[-1]['missing_steps'],[15])
            self.assertEqual(rows[-1]['metrics']['temporal_samples'],2)
            np.testing.assert_array_equal(np.load(Path(folder)/'sum.npy'),4*x)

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

    def test_dynamic_positions_and_schema2_invocations(self):
        base=dict(schema_version=2,role='A',shape=[2,3],component='attn.wq_a',call_id=18,
                  phase='forward',consumer_role='forward',consumer_op='linear')
        def key(record,other=None,policy='verified'):
            return temporal_coordinate_key(record,record if other is None else other,policy)[0]
        self.assertIsNone(key(base))
        one={**base,'identity_evidence':{'token_ids_sha256':'abc'}}
        two={**base,'identity_evidence':{'token_ids_sha256':'def'}}
        self.assertNotEqual(key(one),key(two))
        self.assertEqual(key(one,policy='slots'),key(two,policy='slots'))
        self.assertIsNone(key(one,two,'slots'))
        self.assertEqual(key(one),key({**one,'call_id':36}))
        self.assertNotEqual(key(one),key({**one,'consumer_op':'other'}))
        routed={**one,'expert':7}
        self.assertIsNone(key(routed))
        self.assertIsNone(key({**routed,'identity_evidence':{'sample_ids':'s','route_ids':'7'}}))
        routed['identity_evidence']={**one['identity_evidence'],'permutation_sha256':'route0'}
        self.assertIsNotNone(key(routed))
        new_route={**routed,'identity_evidence':{**one['identity_evidence'],'permutation_sha256':'route1'}}
        self.assertNotEqual(key(routed),key(new_route))
        self.assertEqual(key({**one,'role':'W'}),key({**two,'role':'W'}))
        self.assertIsNone(key({**base,'role':'dW','parameter_layout':{'offsets':[5,0]}},
                              {**base,'role':'dW','parameter_layout':{'offsets':[0,0]}}))


if __name__ == "__main__":
    unittest.main()
