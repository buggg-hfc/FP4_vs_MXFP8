"""Exact BF16 ULP scaling and occupied histogram bins for FP32 replay outputs."""
from pathlib import Path
import sys
import unittest

import numpy as np
try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepseek_numeric import pairmetrics as pm
from pq_gpu_pair import _bf16_ulp_error, _octave_codes, sft_pair_stats


@unittest.skipUnless(torch is not None, "requires PyTorch")
class ULPParity(unittest.TestCase):
    def check_boundaries(self, device):
        # All finite FP32 binades, including the subnormal range, either sign,
        # and the two neighbours of each exact power.
        powers = np.ldexp(np.ones(277, np.float32), np.arange(-149, 128))
        below = np.nextafter(powers, np.float32(0.))
        above = np.nextafter(powers, np.float32(np.inf))
        r = np.concatenate(([0., -0.], powers, -powers, above, -below,
                            [np.finfo(np.float32).max])).astype(np.float64)
        a = np.resize(np.concatenate(([0.], above[::-1], below, powers)), len(r)).astype(np.float64)
        ref, delta = (torch.from_numpy(v).to(device) for v in (r, a))

        exact = pm._ulp_error(r, a)
        actual = _bf16_ulp_error(ref, delta)
        np.testing.assert_array_equal(actual.cpu().numpy().view(np.uint64), exact.view(np.uint64))
        for signed in (False, True):
            values = np.where(np.arange(len(r)) % 2 == 0, -exact, exact) if signed else exact
            expected = np.where(values == 0, 0, np.frexp(values)[1] + 1074)
            if signed:
                expected += (values < 0) * pm._EXP_BINS
            codes = _octave_codes(torch.from_numpy(values).to(device), signed)
            np.testing.assert_array_equal(codes.cpu().numpy(), expected)

        # At reference 1, 16 FP32 increments equal 2**-12 BF16 ULP;
        # 15 increments must move to the next lower octave. Check the distinct
        # lower edges from the real failure as well as every bin count.
        for n, occupied, counts in [
            ([16, 17], [2.**-12], [2]),
            ([8, 15, 16, 17], [2.**-13, 2.**-12], [2, 2]),
        ]:
            repeats = 160
            inc = np.tile(n, repeats)
            ref = np.ones(len(inc), dtype=np.float32)
            val = (1. + inc * 2.**-23).astype(np.float32)
            r, v = (torch.from_numpy(x).to(device) for x in (ref, val))
            rec = sft_pair_stats(r, v, device=device, chunk_size=125, sample_size=257)
            chart = rec['charts']['error_ulp_hist']
            self.assertEqual(chart['x'], occupied)
            self.assertEqual(chart['y'], [k*repeats for k in counts])

    def test_cpu(self):
        self.check_boundaries('cpu')

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_boundaries('cuda')


if __name__ == '__main__':
    unittest.main()
