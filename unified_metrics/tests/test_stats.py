"""CPU numerical regression cases for post-writeback statistics and local dW ranks."""
import json
import math
import unittest

import numpy as np

from unified_metrics.stats import (BAND_LABELS, METRIC_KEYS, empty_state, finalize,
                                   merge_states, round_bf16, summarize_pair)


def direct(r, q):
    r, q = round_bf16(r).astype("float64"), round_bf16(q).astype("float64")
    ok = np.isfinite(r) & np.isfinite(q)
    r, q = r[ok], q[ok]
    if not len(r):
        return {k: None for k in METRIC_KEYS}
    d = abs(q - r)
    nz = r != 0
    flags = ((np.sign(r) != np.sign(q)) & (q != 0), q == 0,
             (np.sign(r) == np.sign(q)) & (abs(q) > abs(r)),
             (np.sign(r) == np.sign(q)) & (abs(q) < abs(r)), q == r)
    exponents = np.frexp(abs(r))[1] - 8
    exponents = np.where(nz, np.maximum(-133, exponents), -133)
    ulp = np.ldexp(d, -exponents)
    r2 = np.dot(r, r)
    alpha = np.dot(r, q) / r2 if r2 else None
    answers = [float(np.exp(np.log(ulp[ulp > 0]).mean())) if (ulp > 0).any() else None,
               np.mean(d[nz] / abs(r[nz])) if nz.any() else None, np.mean(d),
               q.var() / r.var() if r.var() else None, alpha,
               np.linalg.norm(q - alpha*r) / np.linalg.norm(r) if r2 else None,
               *(f[nz].mean() if nz.any() else None for f in flags)]
    return dict(zip(METRIC_KEYS, answers))


class AppliedStats(unittest.TestCase):
    def assert_metrics(self, expected, actual):
        for name in METRIC_KEYS:
            with self.subTest(metric=name):
                if expected[name] is None:
                    self.assertIsNone(actual[name])
                else:
                    self.assertTrue(math.isclose(expected[name], actual[name],
                                                 rel_tol=2e-12, abs_tol=1e-14),
                                    f"{expected[name]} vs {actual[name]}")

    def test_cast_ties_and_exceptions(self):
        # Half-way cases with odd and even low BF16 bits, sign, and tiny NaN payload.
        raw = np.array([0x3f808000, 0x3f818000, 0xbf818000, 0x00008000,
                        0x00018000, 0x80000000, 0x7f800000, 0x7f800001], np.uint32)
        result = round_bf16(raw.view(np.float32))
        np.testing.assert_array_equal(result.view(np.uint32)[:-1],
                                      [0x3f800000, 0x3f820000, 0xbf820000, 0, 0x00020000,
                                       0x80000000, 0x7f800000])
        self.assertTrue(np.isnan(result[-1]))

    def test_equal_rate_zero_eps_and_all_five_classes(self):
        r = np.array([1., 2., 3., -2., 2., 0., np.nan])
        q = np.array([1.0001, 1., 4., 2., 0., 1., 0.])
        result = finalize(summarize_pair(r, q, chunk_elements=2)["all"])
        self.assert_metrics(direct(r, q), result)
        self.assertEqual(result["paired_finite_count"], 6)
        self.assertEqual(result["ref_nonzero_count"], 5)
        self.assertEqual(result["nonfinite_count"], 1)
        for key in METRIC_KEYS[-5:]:
            self.assertEqual(result[key], .2)
        self.assertEqual(result["ulp_zero_count"], 1)
        self.assertEqual(result["ulp_positive_count"], 5)
        self.assertGreater(result["ulp_geomean"], 0)
        self.assertIsNone(finalize(summarize_pair([1.], [1.00001])["all"])["ulp_geomean"])

    def test_ulp_spacing_at_zero_subnormal_and_power_of_two(self):
        tiny = 2.0**-133
        r = np.array([0., tiny, 1., 2.], np.float32)
        q = np.array([tiny, tiny * 3, 1 + 2**-5, 2 + 2**-3], np.float32)
        result = finalize(summarize_pair(r, q, chunk_elements=1)["all"])
        self.assert_metrics(direct(r, q), result)
        self.assertAlmostEqual(result["ulp_geomean"], (1*2*4*8)**.25)

    def test_tied_local_bands_use_reference_only_and_stable_logical_order(self):
        # Values distinct in FP32 may collapse to one BF16 reference rank.
        raw = np.array([1, 1.0001, 1.0002, 1.0003, -1, -1.0001, -1.0002,
                        -1.0003, 1.0004, 1.0005, np.nan, np.inf]).reshape(2, 6).T
        q = np.arange(12, dtype=np.float32).reshape(2, 6).T + 1
        q[0, 0] = np.nan
        states = summarize_pair(raw, q, dw_bands=True, chunk_elements=2)
        order = np.flatnonzero(np.isfinite(raw.flatten()))
        self.assert_metrics(direct(raw, q), finalize(states["all"]))
        for key, ids in zip(BAND_LABELS, np.split(order, [1, 3, 7])):
            state = states[key]
            self.assertEqual(state["total_count"], len(ids))
            self.assert_metrics(direct(raw.flatten()[ids], q.flatten()[ids]), finalize(state))
        self.assertEqual(states[BAND_LABELS[0]]["paired_finite_count"], 0)

    def test_stable_rank_matches_full_sort(self):
        rng = np.random.default_rng(43)
        r = rng.integers(-5, 7, 617).astype(np.float32)
        q = rng.normal(size=r.size).astype(np.float32)
        q[::29] = np.inf
        r[::31] = np.nan
        states = summarize_pair(r, q, dw_bands=True, chunk_elements=79)
        order = np.flatnonzero(np.isfinite(r))
        order = order[np.argsort(abs(r[order]), kind="stable")]
        for key, ids in zip(BAND_LABELS, np.split(order, [len(order)*p//100 for p in (10,30,70)])):
            self.assert_metrics(direct(r[ids], q[ids]), finalize(states[key]))
        self.assert_metrics(direct(r, q), finalize(states["all"]))

    def test_merge_preserves_pooled_variance_and_projection(self):
        r = np.array([0., 0., 1., 1., 512., 512., 512., 520.])
        q = np.array([2., -2., 0., -1., 520., 520., 512., 520.])
        acc = empty_state()
        for ir, iq in zip(np.split(r, 4), np.split(q, 4)):
            state = summarize_pair(ir, iq)["all"]
            acc = merge_states(json.loads(json.dumps(acc, allow_nan=False)), state)
        self.assert_metrics(direct(r, q), finalize(acc))
        self.assertIsNone(finalize(summarize_pair([0],[3])["all"])["alpha"])
        r_extreme, q_extreme = [2.**-126, 1.], [2.**100, 1.]
        self.assert_metrics(direct(r_extreme, q_extreme),
                            finalize(summarize_pair(r_extreme,q_extreme,chunk_elements=1)["all"]))
        small = summarize_pair([0],[0], dw_bands=True)
        for key in BAND_LABELS[:-1]:
            self.assertTrue(all(finalize(small[key])[m] is None for m in METRIC_KEYS))
        self.assert_metrics(direct([], []), finalize(empty_state()))

    def test_optional_torch_device_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not available")
        r = torch.tensor([[1, 1.001, 0], [3., 0.5, -3.]]).T
        q = torch.tensor([[1., 1.01, 2.], [0.5, 0.25, 3.]]).T
        base = summarize_pair(r.numpy(), q.numpy(), dw_bands=True, chunk_elements=2)
        for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            result = summarize_pair(r.to(dev), q.to(dev), dw_bands=True, chunk_elements=2)
            for k in result:
                self.assert_metrics(finalize(base[k]), finalize(result[k]))
