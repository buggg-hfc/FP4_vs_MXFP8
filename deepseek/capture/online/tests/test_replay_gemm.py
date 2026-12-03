import contextlib
from collections import defaultdict
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import replay_gemm as gemm


def record(run,role,usage,arr,expert=None,evidence=None):
    return {'run':run,'component':('attn.wq_a' if expert is None else 'ffn.experts.down_proj'),
            'role':role,'consumer_role':usage,'phase':('forward' if usage=='forward' else 'backward'),
            'call_id':10 if usage=='forward' else 11,'shape':list(arr.shape),'expert':expert,
            'identity_evidence':evidence or {}}


def arrays():
    x=np.array([[2,1,3],[5,7,11],[1,2,3],[0,0,4]],np.float32)
    w=np.array([[2,3],[4,5],[6,7]],np.float32)
    dy=np.array([[1,2],[7,9],[3,1],[4,2]],np.float32)
    return x,w,dy


class GemmTests(unittest.TestCase):
    def test_exact_axes_and_full_reduction(self):
        x,w,g=arrays()
        for run,expert in [('bf16',None),('mxfp8',None),('bf16',3),('mxfp8',3)]:
            with self.subTest(run=run,expert=expert):
                slots=defaultdict(list)
                def add(role,use,a):
                    return gemm.collect_operand(slots,a,record(run,role,use,a,expert),2,1)
                add('W','forward',w); add('A','forward',x)
                if run=='bf16' and expert is None:
                    add('dY','dgrad_and_wgrad',g)
                    expected={'Y':x@w,'dX':g@w.T,'dW':x.T@g}
                else:
                    add('W','dgrad',w.T+1);add('dY','dgrad',g+2)
                    add('A','wgrad',x.T+3 if expert is not None else x+3)
                    add('dY','wgrad',g+4 if expert is not None else g.T+4)
                    expected={'Y':x@w,'dX':(g+2)@(w.T+1),'dW':(x+3).T@(g+4)}
                for direction,truth in expected.items():
                    got,info=gemm.reconstruct(slots,direction)
                    np.testing.assert_array_equal(got,truth[:2,:1])
                    self.assertEqual(info['full_shape'],list(truth.shape))
                self.assertEqual(gemm.reconstruct(slots,'dW')[1]['reduction_size'],4)

    def test_duplicate_and_cohort_rejection(self):
        x,w,g=arrays()
        slots=defaultdict(list)
        gemm.collect_operand(slots,w,record('bf16','W','forward',w),1,2)
        r=record('bf16','A','forward',x)
        gemm.collect_operand(slots,x,r,1,2)
        _,details=gemm.reconstruct(slots,'Y')
        plain=SimpleNamespace(component='attn.wq_a',expert=None)
        strict=SimpleNamespace(require_ids=True,aligned_rows=False)
        override=SimpleNamespace(require_ids=True,aligned_rows=True)
        self.assertFalse(gemm.comparable(details,details,plain,strict)[0])
        self.assertTrue(gemm.comparable(details,details,plain,override)[0])
        left={**details,'identity_evidence':{'token_ids':'aaa'}}
        right={**details,'identity_evidence':{'token_ids':'bbb'}}
        self.assertFalse(gemm.comparable(left,right,plain,override)[0])
        right['identity_evidence']={'token_ids':'aaa'}
        self.assertTrue(gemm.comparable(left,right,plain,strict)[0])
        other_call={**right,'left':{**right['left'],'call_id':212},'right':{**right['right'],'call_id':212}}
        self.assertTrue(gemm.comparable(left,other_call,plain,strict)[0])
        expert=SimpleNamespace(component='ffn.experts.down_proj',expert=0)
        self.assertFalse(gemm.comparable(left,right,expert,strict)[0])
        left['identity_evidence']['permutation_sha256']='same'
        right['identity_evidence']['permutation_sha256']='same'
        self.assertTrue(gemm.comparable(left,right,expert,strict)[0])
        gemm.collect_operand(slots,x,r,1,2)
        with self.assertRaisesRegex(ValueError,'multiple candidate'):
            gemm.reconstruct(slots,'Y')

    def test_empty_routed_group_weight_gradient(self):
        # Zero local tokens are observable from captured empty slices in both wgrad operands.
        slots=defaultdict(list)
        weight=np.zeros((3,2),np.float32)
        grad_a=np.empty((3,0),np.float32)
        grad_y=np.empty((0,2),np.float32)
        for role,usage,value in [('W','forward',weight),('A','wgrad',grad_a),('dY','wgrad',grad_y)]:
            gemm.collect_operand(slots,value,record('mxfp8',role,usage,value,expert=2),64,64)
        tile,detail=gemm.reconstruct(slots,'dW')
        np.testing.assert_array_equal(tile,np.zeros((3,2),np.float32))
        self.assertEqual(detail['reduction_size'],0)

    def test_reader_and_multistep_trajectory_temporal(self):
        # Real Schema 2 payloads with BF16 halfwords and E4M3 + E8M0 scales.
        # Stub the torch container loader only, all metadata and numeric decoding runs.
        from test_schema2_decode import operand, stored

        def capture(run,step,filename):
            times={1:(3,4),2:(3,4),3:(2,3),4:(2,3)}
            tokens=times[step][int(run=='mxfp8')]
            k,n=(2,3) if step<4 else (3,4)
            role=gemm.ROLES[filename]
            uses={'W':[('forward',(k,n)),('dgrad',(n,k))],
                  'A':[('forward',(tokens,k)),('wgrad',(tokens,k))],
                  'dY':[('dgrad',(tokens,n)),('wgrad',(n,tokens))]}[role]
            if run=='bf16':
                uses=uses[:1] if role!='dY' else [('dgrad_and_wgrad',(tokens,n))]
            ident={'precision':run,'module':'attn.wq_a','step':step,'rank':0,'microbatch':0,'layer':0}
            metadata={**ident,'schema_version':2,'producer_events':[],'token_ids':[0]*tokens,
                      'parameter_layout':{'weight':{'global_shape':[n,k],'placements':[],'mesh':'None'}}}
            records=[]
            for i,(usage,shape) in enumerate(uses):
                if run=='bf16':
                    rec={'payload':stored(np.full(shape,0x3f80,np.uint16),'bfloat16'),
                         'scale':None,'provenance':None,'group_list':None}
                else:
                    code=0x40 if step>=3 and role=='dY' else 0x38
                    q=np.full(shape,code,np.uint8)
                    scale=np.full((shape[0],1,2),127,np.uint8)
                    rec,ev=operand(q,scale,-1)
                    rec['provenance']['producer_id']=i
                    ev['producer_events'][0]['id']=i
                    metadata['producer_events']+=ev['producer_events']
                rec.update(call_id=0 if usage=='forward' else 1,consumer_role=usage,
                           phase='forward' if usage=='forward' else 'backward')
                records.append(rec)
            return {'identity':ident,'schema_version':2,'records':records,'metadata':metadata,'routing':[]}

        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'data'
            out=Path(folder)/'replay'
            payloads={}
            for run in gemm.RUNS:
                for step in (1,2,3,4):
                    if run=='mxfp8' and step==2:
                        continue
                    for filename in gemm.ROLES:
                        rel=f'{run}/module_dump/step_{step:04}/rank_0/layer_00/attn.wq_a/{filename}'
                        path=root/rel
                        path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_bytes(b'fixture')
                        payloads[rel]=capture(run,step,filename)
            args=SimpleNamespace(root=root,out=out,work_dir=out/'work',rows=2,cols=2,steps=[1,2,3,4],
                rank=0,layer=0,microbatch=0,component='attn.wq_a',expert=None,aligned_rows=False,
                chunk_size=5,sample_size=20,temporal=True,save_temporal_mean=True,dw_comparison='training-trajectories')
            with patch('deepseek_numeric.reader._load',side_effect=lambda path,src:payloads[path]),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gemm.run_replay(args),0)
                report=json.loads((out/'replay.json').read_text())
                self.assertEqual(report['temporal']['matched_steps'],[1,3],report)
                self.assertEqual(set(report['temporal']['skipped']),{'2','4'})
                self.assertEqual(report['temporal']['prefixes'][-1]['metrics']['temporal_sum_mean'],5.0)
                np.testing.assert_array_equal(np.load(out/'dW_signed_sum.npy'),np.full((2,2),5.))
                np.testing.assert_array_equal(np.load(out/'dW_signed_mean.npy'),np.full((2,2),2.5))
                audit=report['step_results']['1']['pairing']
                self.assertEqual(audit['dW']['token_reduction_counts'],{'bf16':3,'mxfp8':4})
                self.assertIn('token_ids',audit['dW']['conflicting_row_evidence'])
                self.assertEqual([audit[x]['status'] for x in ('Y','dX')],['skipped','skipped'])
                args.dw_comparison='matched-rows'
                gemm.run_replay(args)
                strict_report=json.loads((out/'replay.json').read_text())
                self.assertEqual(strict_report['temporal']['matched_steps'],[])
                self.assertFalse((out/'dW_signed_sum.npy').exists())

    def test_scope_loader_and_reports(self):
        x,w,g=arrays()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'dataset'
            out=Path(td)/'result'
            for run in ('bf16','mxfp8'):
                d=root/run/'module_dump/step_0001/rank_0/layer_00/attn.wq_a'
                d.mkdir(parents=True)
                for name in gemm.ROLES:
                    (d/name).write_bytes(b'fixture')

            def leaves(path,src,issues):
                r=path.split('/')[0]
                name=path.rsplit('/',1)[-1]
                role=gemm.ROLES[name]
                fixtures=({'W':[('forward',w)],'A':[('forward',x)],'dY':[('dgrad_and_wgrad',g)]}
                          if r=='bf16' else {'W':[('forward',w),('dgrad',w.T)],'A':[('forward',x),('wgrad',x)],
                                             'dY':[('dgrad',g),('wgrad',g.T)]})
                for use,a in fixtures[role]:
                    yield {**record(r,role,use,a,evidence={'token_ids':'1'}),'schema_version':2,
                           'step':1,'rank':0,'layer':0,'microbatch':0,'path':path,'key':use},a

            args=SimpleNamespace(root=root,out=out,work_dir=out/'work',rows=1,cols=2,step=1,rank=0,
                layer=0,microbatch=0,component='attn.wq_a',expert=None,aligned_rows=False,chunk_size=20,sample_size=20)
            with patch.object(gemm,'iter_tensors',side_effect=leaves),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gemm.run_replay(args),0)
            report=json.loads((out/'replay.json').read_text())
            self.assertEqual({v['status'] for v in report['pairing'].values()},{'paired'})
            self.assertEqual(len(report['records']),9)
            self.assertEqual(report['directional_results']['dW']['bf16']['reduction_size'],4)
            self.assertEqual(report['directional_results']['dW']['bf16']['reported_shape'],[1,2])
            self.assertTrue((out/'index.html').is_file())


if __name__=='__main__':
    unittest.main()
