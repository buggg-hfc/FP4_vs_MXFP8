"""Real-gate crop alignment, prefix arithmetic, and normal schema2 entry point."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

TOOL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL))
import pq_real_validation as gate
import verify_gpu
from pq_engine import View
from pq_formats import SCHEMES


def _slots(t, i, o, layout='same'):
    a = np.zeros((t,i),dtype='float32')
    w = np.zeros((i,o),dtype='float32')
    dy = np.zeros((t,o),dtype='float32')
    def v(x, role):
        return [View(x,dict(role=role, phase='backward', call_id=1, key=role, path=role,
                            parameter_layout=layout,identity_evidence={}),False)]
    return {('Y','left'):v(a,'A'), ('Y','right'):v(w,'W'), ('dX','left'):v(dy,'dY'),
            ('dX','right'):v(w.T,'W'), ('dW','left'):v(a.T,'A'), ('dW','right'):v(dy,'dY')}


class RealProbe(unittest.TestCase):
    def test_aligned_fixed_feature_and_common_token_slices(self):
        by={1:_slots(217,273,281), 2:_slots(136,273,281)}
        origin=dict(layer=0,rank=1,component='ffn.experts.down_proj',expert=9,microbatch=0)
        ops, full = gate._choose_shapes(by,[1,2],origin)
        self.assertEqual(full,{1:(217,273,281),2:(136,273,281)})
        self.assertEqual(ops[1]['dW'].left.data.shape,(281,217))
        self.assertEqual(ops[1]['dW'].right.data.shape,(217,273))
        sizes = gate._crop_lengths(full)
        self.assertEqual(sizes,(67,69,71))
        for st in gate._sample_starts(full,sizes):
            self.assertTrue(all(v%64==0 for v in st))
            for shape in full.values():
                self.assertTrue(all(x+n<=cap for x,n,cap in zip(st,sizes,shape)))
        for change, msg in [({1:by[1]},'缺少'),({1:by[1],2:_slots(136,273,281,'different')},'未对齐'),
                            ({1:by[1],2:_slots(0,273,281)},'空张量')]:
            with self.assertRaisesRegex(gate._Unsuitable,msg):
                gate._choose_shapes(change,[1,2],origin)

    def test_missing_preferred_dense_falls_back_to_aligned_expert(self):
        flat={s:dict(W='w',A='a',dY='g') for s in [1,2]}
        groups=[(0,0,'attn.wq_a'), (0,0,'ffn.experts.down_proj')]
        staged={groups[0]:{1:flat[1]}, groups[1]:flat}
        good={1:_slots(5,7,9),2:_slots(4,7,9)}
        unusable={1:good[1]}
        rejected=[]
        with patch('pq_engine._input_views',return_value={(8,0):unusable,(9,0):good}), \
             patch.object(gate,'_example',return_value=({},[],(),{})):
            (location,*_),=gate._real_candidates(staged,[1,2],rejected)
        self.assertEqual(location['expert'],9)
        self.assertEqual(location['component'],groups[1][2])
        self.assertEqual(len(rejected),2)
        self.assertIn(2,rejected[0]['missing'])

    def test_prefix_retains_coordinates_and_both_signs(self):
        steps=[1,15,30]
        d=np.array([[4.,-2.],[-9.,7.]])
        inputs={s:{o:(None,None) for o in gate._OUTPUTS} for s in steps}
        def replay(left,right,output,tag,gpu,verify):
            step=next(s for s in steps if 'step_'+str(s)+'/' in tag)
            e=d*{1:1.,15:-1.,30:2.}[step]
            by_scheme={k:{'nonzero_signed_errors':4} for k in SCHEMES}
            deltas={k:(e.copy(),e.copy(),np.zeros_like(e)) for k in SCHEMES}
            return {'by_scheme':by_scheme},deltas,1.
        with patch.object(gate,'_one_gemm',side_effect=replay):
            result=gate._evaluate(inputs,[],(None,None),{},steps,None,verify_gpu)
        self.assertEqual(len(result['temporal_dW']),12)
        for row in result['temporal_dW']:
            mult={1:1.,15:0.,30:2.}[row['step']]
            self.assertEqual(row['cpu'],verify_gpu.temporal_values(mult*d))
            self.assertEqual(row['gpu'],row['cpu'])
            self.assertEqual(row['tensor']['elements'],4)

    def test_applied_rne_oracle_rounds_ties_to_even_preserves_negative_zero(self):
        x=np.array([-0.,2.**-134,3.*2.**-134,1+2.**-8,1+3*2.**-8,-1-3*2.**-8],dtype=np.float32)
        y=np.array([-0.,0.,2.**-132,1.,1+2.**-6,-1.-2.**-6],dtype=np.float32)
        np.testing.assert_array_equal(gate._round_f32_to_bf16(x).view('uint32'),y.view('uint32'))


class HardwareCaptureGate(unittest.TestCase):
    def test_bounded_three_step_capture_and_four_schemes(self):
        try:
            import torch
        except ImportError:
            self.skipTest('requires CUDA PyTorch')
        if not torch.cuda.is_available():
            self.skipTest('requires CUDA hardware')
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from test_pseudoquant import make_capture, DENSE, EXPERT, STEPS
        from run_pseudoquant import locate, stage_selected
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            root=Path(tmp)/'capture'
            make_capture(root)
            work=Path(tmp)/'work'
            work.mkdir()
            source, _ = locate(root)
            staged=stage_selected(source,work,[(0,0,DENSE),(0,0,EXPERT)],STEPS)
            report=gate.verify_staged(staged,STEPS,'sft-v2',0,8)
            self.assertEqual(report['status'],'passed')
            self.assertEqual(report['scope']['component'],DENSE)
            self.assertEqual(len(report['temporal_dW']),len(SCHEMES)*len(STEPS))
            self.assertTrue(report['skinny_dW']['kept_full_k'])
            self.assertEqual(set(report['gemms'][0]['by_scheme']),set(SCHEMES))


if __name__=='__main__':
    unittest.main()
