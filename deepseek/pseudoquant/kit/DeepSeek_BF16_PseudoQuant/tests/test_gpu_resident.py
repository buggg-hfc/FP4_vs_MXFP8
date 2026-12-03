"""Resident CUDA arithmetic and the capacity/OOM handoff to tiled replay."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, 'requires PyTorch')
class ResidentReplay(unittest.TestCase):
    @staticmethod
    def operands():
        rnd = torch.Generator().manual_seed(211)
        # Strided real inputs, terminal partial quantization blocks, and one global dY peak.
        lhs = torch.randn(77, 9, generator=rnd).bfloat16().T
        lhs[:3].mul_(.015625)
        lhs[-1,-1] = 41
        rhs = torch.randn(11, 77, generator=rnd).bfloat16().T
        return lhs, rhs

    def check_protocol(self, device):
        from pq_cuda_engine import CudaBackend
        import pq_formats as cpu
        from verify_gpu import compare_arrays, compare_parts, gemm_bound
        lhs, rhs = self.operands()
        for profile in cpu.PROFILES:
            cpu.set_profile(profile, 'fp32')
            for scheme in cpu.SCHEMES:
                for stripe_bytes in (512, 2**20):
                    with self.subTest(profile=profile, scheme=scheme, stripe_bytes=stripe_bytes, device=device):
                        backend = CudaBackend(profile, device=device, tile_bytes=stripe_bytes)
                        actual_ref = backend.try_resident_reference(lhs, rhs, cache_bytes=4*lhs.shape[0]*rhs.shape[1])
                        self.assertIsNotNone(actual_ref)
                        self.assertEqual(actual_ref.device.type, torch.device(device).type)
                        sig = (lhs.float(), None), (rhs.float(), None)
                        compare_arrays(cpu.reference_gemm(lhs,rhs), actual_ref, label='reference',
                                       abs_bound=gemm_bound(*sig), rel_l2_limit=2e-5)
                        bundle = backend.try_resident_step(lhs, rhs, scheme, lhs_is_dy=True)
                        self.assertIsNotNone(bundle)
                        a, b, left, right, raw = bundle
                        self.assertEqual(raw.device.type, torch.device(device).type)
                        compare_parts(lhs.float(), a, label='left source')
                        compare_parts(rhs.float(), b, label='right source')
                        cpu_parts = (cpu.parts(lhs,scheme,1,is_dy=True),cpu.parts(rhs,scheme,0))
                        for known, used in zip(cpu_parts, (left,right), strict=True):
                            for x, y in zip(known,used,strict=True):
                                if x is None:
                                    self.assertIsNone(y)
                                else:
                                    compare_parts(x,y,label='stripe main/residual')
                        compare_arrays(cpu.matmul_parts(*cpu_parts),raw,label='quantized output',
                                       abs_bound=gemm_bound(*cpu_parts),rel_l2_limit=2e-5)
                        applied = backend.applied_output(raw.T)
                        compare_parts(cpu.applied_output(raw.T.cpu()), applied, label='boundary')

    def setUp(self):
        import pq_formats
        self.addCleanup(pq_formats.set_profile, *pq_formats._CURRENT)

    def test_resident_cpu(self):
        self.check_protocol('cpu')

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'requires CUDA')
    def test_resident_cuda(self):
        self.check_protocol('cuda:0')

    def test_admission_and_oom_leave_valid_tiled_path(self):
        from pq_cuda_engine import CudaBackend
        import pq_formats as cpu
        lhs, rhs = self.operands()
        scheme = cpu.SCHEMES[-1]
        b = CudaBackend('sft-v2', device='cpu', tile_bytes=1024)
        with patch.object(b, '_upload', side_effect=AssertionError('budget admitted unexpectedly')):
            self.assertIsNone(b.try_resident_reference(lhs,rhs,cache_bytes=0))
            with patch.object(b, '_can_reside', return_value=False):
                self.assertIsNone(b.try_resident_step(lhs,rhs,scheme))
        with patch.object(b, '_multiply', side_effect=RuntimeError('out of memory')), \
                patch.object(b, '_is_oom', return_value=True):
            self.assertIsNone(b.try_resident_step(lhs,rhs,scheme,lhs_is_dy=True))
            self.assertIsNone(b.try_resident_reference(lhs,rhs,cache_bytes=2**20))
        with patch.object(b, '_multiply', side_effect=RuntimeError('invalid kernel')):
            with self.assertRaisesRegex(RuntimeError,'invalid kernel'):
                b.try_resident_step(lhs,rhs,scheme)
        # Fallback still computes all elements after an interrupted resident attempt.
        val = b.quantized_gemm(lhs,rhs,scheme,lhs_is_dy=True)
        ref = cpu.matmul_parts(cpu.parts(lhs,scheme,1,is_dy=True),cpu.parts(rhs,scheme,0))
        torch.testing.assert_close(ref, val, rtol=2e-5,atol=2e-5)

    def test_capacity_preserves_workspace_for_statistics(self):
        from pq_cuda_engine import CudaBackend
        b = CudaBackend(device='cuda:0')
        gib = 1024**3
        with patch.object(torch.cuda,'mem_get_info',return_value=(6*gib,16*gib)), \
                patch.object(torch.cuda,'memory_allocated',return_value=3*gib), \
                patch.object(torch.cuda,'memory_reserved',return_value=5*gib):
            self.assertTrue(b._can_reside(4*gib))
            self.assertFalse(b._can_reside(4*gib+1))

    def test_bf16_capture_words(self):
        from pq_cuda_engine import CudaBackend
        integers = torch.arange(65536,dtype=torch.int32).reshape(256,256).T
        words = integers.to(torch.int16)
        for device in (['cpu','cuda:0'] if torch.cuda.is_available() else ['cpu']):
            b = CudaBackend(device=device)
            expanded = b._upload(words.view(torch.bfloat16))
            self.assertEqual(expanded.dtype,torch.float32)
            self.assertTrue(expanded.is_contiguous())
            self.assertTrue(torch.equal(expanded.cpu().view(torch.int32), integers << 16))


if __name__ == '__main__':
    unittest.main()
