"""Bitwise regressions for scalar division in GS16 NVINT4 / NVFP4 replay."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError:
    torch = None


NVINT = 'nvint4_dy_ts_ue5m3_3mm'
NVFP = 'nvfp4_dy_ts_ue5m3_3mm'
QMAX = {NVINT: 7, NVFP: 6}
UE5M3 = np.array(
    [m * 2.**-17 for m in range(8)] +
    [(1 + m/8) * 2.**(e-15) for e in range(1,32) for m in range(8)
     if (e,m) != (31,7)], dtype='float32')
E2M1 = np.array([0,.5,1,1.5,2,3,4,6],dtype='float32')


def bf16(x):
    f32 = np.asarray(x,dtype='float32')
    bits = f32.view('uint32')
    bits = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return bits.view('float32')


def quotient(x, d, reciprocal=False):
    d = np.float32(d)
    if reciprocal:
        return np.multiply(x, np.float32(1)/d, dtype='float32')
    return np.divide(x, d, dtype='float32')


def tensor_scale(x, scheme, reciprocal=False):
    maximum = np.abs(bf16(x)).max()
    s = quotient(maximum, QMAX[scheme]*114688, reciprocal)
    return np.float32(1) if maximum == 0 else max(s,np.float32(2.**-149))


def nearest(values, table):
    # Find neighboring representable values and break exact ties to the even code.
    # FP64 distance avoids midpoint-rounding artifacts in this independent oracle.
    i = table.searchsorted(values).clip(max=len(table)-1)
    j = np.maximum(i-1,0)
    hi, lo, val = table[i].astype('float64'), table[j].astype('float64'), values.astype('float64')
    take_lo = (val-lo < hi-val) | ((val-lo == hi-val) & ((j & 1) == 0))
    return table[np.where(take_lo,j,i)]


def reconstruct(x, scheme, axis, scale=None, group_reciprocal=False):
    # SFT normalizes by one dY tensor scale first, then independently fits
    # a UE5M3 scale to every group of sixteen along the contraction axis.
    rows = np.moveaxis(x,axis,-1)
    width = rows.shape[-1]
    padded = np.pad(rows,((0,0),(0,(-width)%16)))
    g = padded.reshape(rows.shape[0],-1,16)
    if scale is not None:
        g = g / scale
    magnitude = np.abs(g).max(axis=-1,keepdims=True)
    gs = nearest(quotient(magnitude, QMAX[scheme], group_reciprocal),UE5M3)
    z = g / np.where(gs == 0,np.float32(1),gs)
    code = (np.rint(z).clip(-7,7) if scheme == NVINT else
            np.copysign(nearest(np.abs(z), E2M1),z))
    out = code * gs
    if scale is not None:
        out = out * scale
    return np.moveaxis(out.reshape(padded.shape)[:,:width],-1,axis)


def sft_reference(x, scheme, axis, is_dy, *, group_reciprocal=False, global_reciprocal=False):
    x = bf16(x)
    ts = tensor_scale(x,scheme,global_reciprocal) if is_dy else None
    main = reconstruct(x,scheme,axis,ts,group_reciprocal)
    residual = bf16(x - bf16(main))
    return main, reconstruct(residual,scheme,axis,ts,group_reciprocal)


def forward_probe():
    # Same seed, shape and BF16 rounding as verify_gpu._fixture(1)'s FWD A.
    return bf16(np.random.default_rng(73219).normal(size=(15,69)))


def gradient_probe(peak):
    # One peak in the last stripe. A different group is just below the
    # NVFP4 scale midpoint after division by the single global dY scale.
    rng = np.random.default_rng(10423)
    x = bf16(rng.uniform(-peak*.2,peak*.2,size=(7,35)))
    if peak == 1.421875:
        x[0,:16] = np.float32(.96484375)
        x[1,:16] = np.float32(-.96484375)
    x[-1,-1] = peak
    return x


def u32(x):
    if hasattr(x,'detach'):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x,dtype='float32').view('uint32')


class ScalarDivisionWitnesses(unittest.TestCase):
    def test_all_30_reported_fwd_main_values(self):
        x = forward_probe()
        exact = sft_reference(x,NVINT,1,False)[0]
        wrong = sft_reference(x,NVINT,1,False,group_reciprocal=True)[0]
        expected = ([(11,j) for j in range(16,32) if j != 26] +
                    [(14,j) for j in range(32,48) if j != 38])
        coords = [tuple(coordinate) for coordinate in np.argwhere(u32(exact)!=u32(wrong))]
        self.assertEqual(coords,expected)
        self.assertEqual((int(u32(exact)[11,16]),int(u32(wrong)[11,16])),
                         (0x3e600000,0x3e700000))

    def test_both_dy_tensor_scale_witnesses(self):
        x = gradient_probe(.52734375)
        for scheme, expected_bits in ((NVINT,(0x35305398,0x35305397)),
                                      (NVFP,(0x354db6db,0x354db6dc))):
            with self.subTest(scheme=scheme):
                self.assertEqual(tuple(int(u32(tensor_scale(x,scheme,wrong))) for wrong in (False,True)),
                                 expected_bits)
                main = sft_reference(x,scheme,1,True)[0]
                wrong = sft_reference(x,scheme,1,True,global_reciprocal=True)[0]
                self.assertTrue(np.any(u32(main)!=u32(wrong)))

    def test_nvfp_scaled_group_crosses_midpoint(self):
        x = gradient_probe(1.421875)
        scale = tensor_scale(x,NVFP)
        z = np.float32(.96484375) / scale
        self.assertEqual(nearest(quotient(z,6),UE5M3),np.float32(73728))
        self.assertEqual(nearest(quotient(z,6,True),UE5M3),np.float32(81920))
        main = sft_reference(x,NVFP,1,True)[0]
        wrong = sft_reference(x,NVFP,1,True,group_reciprocal=True)[0]
        self.assertTrue(np.all(u32(main)[:2,:16]!=u32(wrong)[:2,:16]))


@unittest.skipUnless(torch is not None,'PyTorch required for the production quantizers')
class ProductionScalarDivision(unittest.TestCase):
    def check_backend(self, device):
        from pq_cuda_engine import CudaBackend
        import pq_cuda_formats
        import pq_formats
        for profile in ('sft-v2','h20-r2'):
            pq_formats.set_profile(profile,'fp32')
            full = CudaBackend(profile=profile,device=device,tile_mib=64)
            narrow = CudaBackend(profile=profile,device=device,tile_bytes=640)
            for scheme in (NVINT,NVFP):
                for x,is_dy in ((forward_probe(),False),(gradient_probe(.52734375),True),
                                (gradient_probe(1.421875),True)):
                    for data,axis in ((x,1),(x.T,0)):
                        with self.subTest(device=device,profile=profile,scheme=scheme,axis=axis,
                                          peak=float(abs(x).max()),is_dy=is_dy):
                            operand = torch.from_numpy(data)
                            cpu = pq_formats.parts(operand,scheme,axis,is_dy=is_dy)
                            if profile == 'sft-v2':
                                for native,expected in zip(cpu,sft_reference(data,scheme,axis,is_dy)):
                                    np.testing.assert_array_equal(u32(native),u32(expected))
                            if is_dy:
                                for y in (operand, operand.abs().amax()):
                                    actual_scale = pq_cuda_formats.nv_scale(y.to(device),scheme,profile)
                                    self.assertEqual(int(u32(actual_scale)),int(u32(tensor_scale(data,scheme))))
                            if profile == 'sft-v2' and scheme == NVINT and not is_dy and axis == 1:
                                self.assertEqual(int(u32(cpu[0])[11,16]),0x3e600000)
                            for backend in (full,narrow):
                                got = backend.parts(operand,scheme,axis,is_dy=is_dy)
                                for actual,expected in zip(got,cpu):
                                    np.testing.assert_array_equal(u32(actual),u32(expected))

    def test_production_cpu_and_tiling(self):
        self.addCleanup(self.restore_profile)
        self.check_backend('cpu')

    @staticmethod
    def restore_profile():
        import pq_formats
        pq_formats.set_profile('sft-v2','fp32')

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA PyTorch and a GPU required')
    def test_production_cuda_and_tiling(self):
        self.addCleanup(self.restore_profile)
        for gpu in range(torch.cuda.device_count()):
            self.check_backend(f'cuda:{gpu}')


if __name__ == '__main__':
    unittest.main()
