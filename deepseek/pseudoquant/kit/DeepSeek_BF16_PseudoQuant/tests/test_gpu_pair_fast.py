"""Regression for bounded GPU pair diagnostics using the original CPU definitions."""
from pathlib import Path
import sys
import unittest

import numpy as np
try:
    import torch
except ImportError:
    torch = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pq_gpu_pair import sft_pair_stats as device_stats
from pq_sft import sft_pair_stats as cpu_stats


def assert_record(case, ref, actual):
    if isinstance(ref, dict):
        case.assertEqual(ref.keys(), actual.keys())
        for key, value in ref.items():
            with case.subTest(key=key):
                assert_record(case, value, actual[key])
    elif isinstance(ref, list):
        case.assertEqual(len(ref), len(actual))
        for a,b in zip(ref, actual):
            assert_record(case, a, b)
    elif isinstance(ref, (float,np.floating)):
        np.testing.assert_allclose(actual, ref, rtol=2.e-10, atol=1.e-12)
    else:
        case.assertEqual(actual,ref)


@unittest.skipUnless(torch is not None,'requires torch')
class DevicePair(unittest.TestCase):
    def exercises(self, device):
        rng = np.random.default_rng(187)
        r = rng.normal(size=(37,23)).astype('float32')
        v = r + rng.normal(size=r.shape).astype('float32')*.125
        r[:4] = 0.
        v[1] = 0.
        v[5] = -r[5]
        v[6] = r[6]
        v[7] = np.inf
        r[8,1::2] = np.nan
        x = torch.from_numpy(r).to(torch.bfloat16)
        y = torch.from_numpy(v)
        extreme = np.array([np.finfo('f4').max,np.inf,1e70,1e-40,0.,-0.,1.,-2.],dtype='float64')
        for ref,candidate,chunk,sample in (
            (x,y,113,51), (x,y,127,571), (x,y,127,9999), (x.T,y.T,37,36), (x[:0],y[:0],13,2),
            (x,torch.full(x.shape,float('nan')),79,8), (x[2:3],y[2:3],13,0),
            (x[5:7],y[5:7],17,4096), (extreme,-extreme,3,6)
        ):
            opts = dict(chunk_size=chunk, sample_size=sample, seed=31)
            expected = cpu_stats(ref,candidate,**opts)
            got = device_stats(ref,candidate,device=device,**opts)
            with self.subTest(device=device,shape=list(ref.shape),chunk=chunk,sample=sample):
                assert_record(self,expected,got)
        # The production device-resident path must also accept two on-device tensors.
        opts = dict(chunk_size=97, sample_size=32)
        host = cpu_stats(x.T,y.T,**opts)
        other = device_stats(x.to(device).T,y.to(device).T,device=device,**opts)
        assert_record(self,host,other)

    def test_pair_device_algorithm(self):
        self.exercises('cpu')

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'requires a CUDA GPU')
    def test_cuda_pair(self):
        self.exercises('cuda:0')


if __name__ == '__main__':
    unittest.main()
