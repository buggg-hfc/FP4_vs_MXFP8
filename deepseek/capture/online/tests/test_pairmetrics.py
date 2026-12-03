import json
import unittest

import numpy as np

from deepseek_numeric.pairmetrics import pair_stats


def analyze(r, v, *, chunk=3, sample=100, logits=False):
    return pair_stats(np.asarray(r), np.asarray(v), chunk_size=chunk, sample_size=sample, logits=logits)


class PairDiagnosticsTests(unittest.TestCase):
    def test_sft_signs_ulp_and_projection(self):
        r = np.array([0., 1, -2, 3, -4, 5, np.nan, 0, np.inf], dtype='f4')
        v = np.array([2**-133, .5, -2, 6, 0, -5, 3, 0, np.inf], dtype='f4')
        out = analyze(r, v)
        m = out['metrics']
        self.assertEqual(m['paired_count'], 9)
        self.assertEqual(m['paired_finite_count'], 7)
        self.assertEqual(m['ref_zero_est_nonzero_count'], 1)
        for key in ('same_direction_shrink','same_direction_equal','same_direction_expand','zeroed','sign_flip'):
            self.assertEqual(m[key+'_count'], 1)
            self.assertEqual(m[key+'_rate'], .2)
        self.assertAlmostEqual(m['ulp_mean'], (1 + 64 + 192 + 128 + 320)/7)
        self.assertEqual(sum(out['charts']['error_ulp_hist']['y']), 7)
        self.assertEqual(sum(out['charts']['error_rel_hist']['y']), 5)
        rf, vf = r[np.isfinite(r)].astype(float), v[np.isfinite(r)].astype(float)
        alpha = vf.dot(rf)/rf.dot(rf)
        self.assertAlmostEqual(m['alpha'], alpha)
        self.assertAlmostEqual(m['orthogonal_relative_l2'], np.linalg.norm(vf-alpha*rf)/np.linalg.norm(rf))
        self.assertAlmostEqual(m['hist_kl'], self._kl_reference(rf, vf))
        json.dumps(out, allow_nan=False)

    @staticmethod
    def _kl_reference(ref, val):
        edges = 2. ** np.arange(-24., 4.001, .25)
        def probs(a):
            counts = np.full(229, .5)
            for x in a:
                k = np.count_nonzero(edges < abs(x))
                index = 114 if x == 0 else 115 + k if x > 0 else 113 - k
                counts[index] += 1
            return counts/counts.sum()
        p,q = probs(ref),probs(val)
        return (p*np.log(p/q)).sum()

    def test_sft_fp32_delta_extremes_and_subnormal_ulp(self):
        a = np.float32(2**-133)
        fmax = np.finfo('f4').max
        out = analyze([0., a, fmax, 1.], [0.04, 0.04, -fmax, a])
        m = out['metrics']
        self.assertEqual(m['paired_finite_count'], 3)
        self.assertEqual(m['pair_excluded_count'], 1)
        self.assertGreater(m['ulp_max'], float(fmax))
        self.assertTrue(np.isfinite(m['ulp_max']))
        self.assertEqual(m['signed_min'], -1.)
        self.assertEqual(sum(out['charts']['rank_band_count']['y']), 3)
        self.assertEqual(sum(out['charts']['rank_band_error_sum']['y']), m['error_sum'])

    def test_empty_invalid_constant_and_zero_norm(self):
        for r,v in (([],[]), ([np.nan],[0]), ([0,0],[1,1]), ([2]*5,[2]*5)):
            out = analyze(r,v)
            json.dumps(out, allow_nan=False)
            m = out['metrics']
            self.assertIsNone(m['var_retention'])
            if not np.any(np.asarray(r) != 0): self.assertIsNone(m['alpha'])
            if len(r) == 5:
                self.assertEqual(m['orthogonal_relative_l2'], 0)
                self.assertEqual(m['hist_kl'], 0)

    def test_seed_chunk_and_strides(self):
        r = np.arange(120).reshape((12,10)).T
        v = r[::-1] * 2
        a = analyze(r, v, chunk=7, sample=20)
        b = analyze(r, v, chunk=19, sample=20)
        self.assertEqual(a['charts'], b['charts'])
        for k,x in a['metrics'].items():
            if x is None: self.assertIsNone(b['metrics'][k])
            else: self.assertAlmostEqual(x, b['metrics'][k], places=10)
        self.assertEqual(a['metrics']['quantile_sample_n'], 20)
        self.assertEqual(a['charts']['rank_band_count']['y'], [2,4,4,4,6])
        with self.assertRaises(ValueError):
            analyze([1,2], [[1,2]])

    def test_logits_row_chunks_and_invalid_rows(self):
        r = np.array([[.5,5,1,2,9,3], [5,4,2,2,8,0], [np.nan,0,1,2,0,0]])
        v = np.array([[2,0,3,5,1,6], [1,1,1,3,0,0], [0]*6])
        def logp(x):
            z = x-x.max(axis=1,keepdims=True)
            return z-np.log(np.exp(z).sum(axis=1,keepdims=True))
        lp,lq = logp(r[:2]),logp(v[:2])
        expected = (np.exp(lp) * (lp-lq)).sum(axis=1).mean()
        for size in [1,2,4,6,7,13,99]:
            m = analyze(r,v,chunk=size,logits=True)['metrics']
            self.assertAlmostEqual(m['next_token_kl'], expected)
            self.assertEqual(m['next_token_excluded_rows'], 1)
            self.assertEqual(m['next_token_valid_rows'], 2)


if __name__ == '__main__':
    unittest.main()
