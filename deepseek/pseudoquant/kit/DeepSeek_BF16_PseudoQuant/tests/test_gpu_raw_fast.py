"""CPU oracle checks for the device reductions, with optional real CUDA execution."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepseek_numeric.rawstats import raw_stats as cpu_stats
from pq_gpu_raw import raw_stats

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, 'requires PyTorch')
class RawDeviceStatistics(unittest.TestCase):
    def compare(self, tensor, device, chunk_size, sample_size):
        cpu = tensor.cpu() if isinstance(tensor, torch.Tensor) else tensor
        opts = dict(chunk_size=chunk_size, sample_size=sample_size, seed=1234)
        expected = cpu_stats(cpu, **opts)
        got = raw_stats(tensor, device=device, **opts)
        self.assertEqual(expected.keys(), got.keys())
        for name, value in expected['metrics'].items():
            target = got['metrics'][name]
            if isinstance(value, float):
                np.testing.assert_allclose(target, value, rtol=5e-11, atol=0, err_msg=name)
            else:
                self.assertEqual(value, target, name)
        self.assertEqual(expected['charts'].keys(), got['charts'].keys())
        for name, item in expected['charts'].items():
            self.assertEqual(item.keys(), got['charts'][name].keys(), name)
            for field, value in item.items():
                actual = got['charts'][name][field]
                if isinstance(value, list):
                    # CDF/percentile and histogram population and labels stay identical.
                    np.testing.assert_array_equal(actual, value, err_msg=f'{name}.{field}')
                else:
                    self.assertEqual(actual, value, f'{name}.{field}')

    def exercise(self, device):
        rng = np.random.default_rng(72941)
        samples = torch.from_numpy(rng.normal(size=(19,73)).astype('float32'))
        samples[1,4:8] = torch.tensor([float('nan'), float('inf'), -float('inf'), -0.])
        samples[2,:32] = 0.
        samples[10,28] = 1.e10
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            arr = samples.to(dtype).T
            with self.subTest(dtype=dtype):
                self.compare(arr, device, 67, 73)
            # Exercise a single very wide physical row, not only transposed inputs.
            self.compare(samples.to(dtype), device, 43, 73)
        if str(device).startswith('cuda'):
            self.compare(samples.to(device).T, device, 67, 73)
        for arr in (torch.ones(()) * .875, torch.empty((2,0)), samples[:,:1],
                    torch.tensor([[0., -0., float('inf'), -float('inf'), float('nan')]])):
            self.compare(arr, device, 31, 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'delta.npy')
            arr = np.lib.format.open_memmap(path, mode='w+', dtype='float64', shape=(11,35))
            arr[:] = rng.normal(size=arr.shape)
            arr[4,23] = np.nan
            self.compare(arr, device, 93, 29)

    def test_peak_share_half_bin_addition_order(self):
        from pq_gpu_raw import _block_energy
        rng = np.random.default_rng(86247)
        for width in range(1,33):
            data = rng.choice(np.array([0.,1.,4.,8.,16.])*2.**-29, size=(600,width))
            for row in data:
                row[rng.choice(width,min(2,width),replace=False)] = 1.
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            predicted = _block_energy(torch.from_numpy(data).to(device).square()).cpu().numpy()
            np.testing.assert_array_equal(predicted, np.square(data).sum(axis=1))

    def test_device_algorithm_on_cpu(self):
        self.exercise('cpu')

    @unittest.skipUnless(torch and torch.cuda.is_available(), 'requires CUDA')
    def test_device_algorithm_on_cuda(self):
        self.exercise('cuda:0')


if __name__ == '__main__':
    unittest.main()
