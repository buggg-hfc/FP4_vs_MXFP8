"""GPU admission checks and a CPU-only exercise of the production tiling path."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify_gpu as vg
try:
    import torch
except ImportError:
    torch = None


class NumericalCriteria(unittest.TestCase):
    def test_signed_zero_and_finite(self):
        x = np.array([-0., 0., -3.], dtype='float32')
        self.assertEqual(vg.compare_parts(x,x.copy(),label='signed')['negative_zero'],1)
        with self.assertRaisesRegex(AssertionError,'different FP32 bit patterns'):
            vg.compare_parts(x,np.array([0.,0.,-3.],dtype='float32'),label='sign lost')
        with self.assertRaisesRegex(AssertionError,'nonfinite'):
            vg.compare_arrays([0],[np.nan],label='bad',abs_bound=0)

    def test_cell_and_norm_gates_are_independent(self):
        x = np.array([0.,1000.])
        with self.assertRaisesRegex(AssertionError,'excess_elements'):
            vg.compare_arrays(x,[1.e-3,1000.],abs_bound=[1e-7,30.],label='local',rel_l2_limit=2e-5)
        with self.assertRaisesRegex(AssertionError,'relative_l2_limit'):
            vg.compare_arrays(x,[0.,1001.],abs_bound=[.1,2.],label='whole',rel_l2_limit=2e-5)
        ok = vg.compare_arrays([0,0],[3e-8,0],abs_bound=[4e-8,1.],label='cancel',signal_l2=10.)
        self.assertIsNone(ok['relative_l2'])
        self.assertAlmostEqual(ok['relative_to_signal_l2'],3e-9)
        near_zero = vg.compare_arrays([0],[3e-8],abs_bound=4e-8,label='zero GEMM',rel_l2_limit=2e-5)
        self.assertFalse(near_zero['relative_l2_checked'])

    def test_three_product_budget_and_temporal_coordinates(self):
        a=np.array([[-2.,3.]])
        b=np.array([[-8.],[5.]])
        c=a*.4
        d=b*.6
        k=2
        u=2**-24
        scale=(abs(a)@abs(b) + abs(a)@abs(d) + abs(c)@abs(b))
        np.testing.assert_allclose(vg.gemm_bound((a,c),(b,d)),2*(k+2)*u/(1-(k+2)*u)*scale)
        self.assertEqual(vg.temporal_values([-3,3]), dict(min=-3.,max=3.,mean=0.,rms=3.,std=3.))


class GateCLI(unittest.TestCase):
    def test_all_devices_and_partial_failures(self):
        def check(device, **options):
            if device==1:
                raise vg.DeviceMismatch('intentional failure',dict(status='failed',device=device,
                                        error='intentional failure',total_checks=3))
            return dict(status='passed',device=device,name='device',total_checks=7,strict_operand_checks=4)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'result.json'
            torch_stub=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda:3))
            with patch.dict(sys.modules,torch=torch_stub),patch.object(vg,'verify_device',side_effect=check), \
                 contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                code = vg.main(['--out',str(out)])
                result = json.loads(out.read_text())
                self.assertEqual((code,result['status']),(1,'failed'))
                self.assertEqual([r['device'] for r in result['devices']],[0,1,2])
                self.assertEqual(result['devices'][1]['total_checks'],3)
                self.assertEqual(vg.main(['--gpus','2,0','--out',str(out)]),0)
                self.assertEqual(json.loads(out.read_text())['status'],'passed')
                self.assertNotEqual(vg.main(['--gpus','0,0','--out',str(out)]),0)

    def test_no_devices_and_unsupported_carrier(self):
        stub=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda:0))
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,torch=stub), \
                contextlib.redirect_stderr(io.StringIO()):
            dest=Path(tmp)/'result.json'
            for args in ([],['--carrier','bf16-round-fp32']):
                self.assertNotEqual(vg.main([*args,'--out',str(dest)]),0)
                self.assertEqual(json.loads(dest.read_text())['status'],'failed')


@unittest.skipUnless(torch is not None,'CPU PyTorch required')
class ProductionBackend(unittest.TestCase):
    def test_software_tile_path_on_cpu(self):
        from pq_cuda_engine import CudaBackend
        for profile in ('sft-v2','h20-r2'):
            full=CudaBackend(profile=profile,device='cpu',tile_mib=64)
            tiled=CudaBackend(profile=profile,device='cpu',tile_bytes=4096)
            checks=vg._protocol(full,tiled,'cpu',profile)
            matrix=vg._case_matrix(checks)
            self.assertEqual(len(matrix),12)
            self.assertEqual(len([c for c in checks if c['label'].endswith('FP64 coordinate prefix')]),12)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA PyTorch and a GPU required')
    def test_every_visible_cuda_device(self):
        for index in range(torch.cuda.device_count()):
            with self.subTest(device=index):
                result=vg.verify_device(index)
                self.assertEqual(result['status'],'passed')
                self.assertEqual(len(result['scheme_directions']),12)
