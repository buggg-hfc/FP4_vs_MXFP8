import unittest
from unittest.mock import patch

import numpy as np

from deepseek_numeric.reader import iter_tensors


def blob(a, dtype=None):
    a=np.ascontiguousarray(a)
    return {'shape':list(a.shape), 'stride':[s//a.itemsize for s in a.strides],
            'dtype':dtype or 'torch.'+a.dtype.name, 'element_size':a.itemsize,
            'raw':a.view(np.uint8).copy()}


def bfvalues(a):
    u=np.ascontiguousarray(a,dtype=np.float32).view(np.uint32)
    return blob((u>>16).astype(np.uint16),'torch.bfloat16')


def arr(t):
    return t.detach().float().numpy() if hasattr(t,'detach') else t


def record(values, usage, ends=None):
    return {'call_id':12, 'consumer_role':usage,
            'phase':'forward' if usage=='forward' else 'backward',
            'payload':bfvalues(values),'scale':None,'provenance':None,
            'consumer':{'arguments':{'group_list_type':0}},
            'group_list':None if ends is None else blob(np.array(ends,np.int64))}


def obj(module, records, ids=None):
    identity={'precision':'bf16','module':module,'step':1,'rank':2,'microbatch':0,'layer':0}
    return {'schema_version':2,'records':records,'identity':identity,
            'metadata':dict(identity,schema_version=2,producer_events=[],expert_global_ids=ids or []),
            'routing':[]}


def read(data, filename, path_component=None):
    issues=[]
    run=data['identity']['precision']
    path=f'{run}.tar.zst/{run}/module_dump/step_0001/rank_2/layer_00/{path_component or data["identity"]["module"]}/{filename}'
    with patch('deepseek_numeric.reader._load', return_value=data):
        rows=list(iter_tensors(path,None,issues=issues))
    return rows,issues


class Schema2ReaderTests(unittest.TestCase):
    def test_dense_upstream_gradient_is_saved_once(self):
        data=obj('attn.wq_a',[record(np.arange(6).reshape(3,2),'dgrad_and_wgrad')])
        data['metadata']['auxiliary_floats']=np.array([999.],dtype=np.float32)
        rows,issues=read(data,'activation_grad.pt')
        self.assertEqual(issues,[])
        self.assertEqual(len(rows),1)
        m,x=rows[0]
        self.assertEqual((m['role'],m['phase'],m['consumer_role'],m['pair_consumer_role']),
                         ('dY','backward','dgrad_and_wgrad','dgrad'))
        np.testing.assert_equal(arr(x),np.arange(6).reshape(3,2))

    def test_weight_experts_are_global_and_disjoint(self):
        values=np.arange(12).reshape(2,2,3)
        data=obj('ffn.experts.down_proj',[record(values,'forward',[3,7])],[12,9])
        rows,issues=read(data,'weights.pt')
        self.assertEqual(issues,[])
        self.assertEqual([m['expert'] for m,t in rows],[12,9])
        self.assertEqual([m['key'] for m,t in rows],['records[0]/expert=12','records[0]/expert=9'])
        self.assertEqual(sum(arr(a).size for _,a in rows),12)
        np.testing.assert_equal(arr(rows[1][1]),values[1])
        self.assertFalse(rows[0][0]['identity_evidence'])

    def test_transposed_expert_rows_empty_expert_and_capacity(self):
        a=np.arange(12).reshape(2,6)
        data=obj('ffn.experts.gate_up_proj',[record(a,'wgrad',[2,2,4])],[3,1,9])
        rows,issues=read(data,'activation.pt')
        self.assertEqual(issues,[])
        self.assertEqual([r[0]['shape'] for r in rows],[[2,2],[2,0],[2,2]])
        self.assertEqual(sum(arr(t).size for _,t in rows),8)
        np.testing.assert_equal(arr(rows[2][1]),a[:,2:4])

    def test_mx_expert_code_buffers_stay_per_expert(self):
        q=np.zeros((2,3,4),np.uint8)
        q[1]=0x38
        scale=np.full((2,3,1,2),127,np.uint8)
        scale[:,:,:,1]=255  # storage-only padding codes
        rec={'call_id':0,'phase':'forward','consumer_role':'forward',
             'payload':blob(q,'torch.float8_e4m3fn'),'scale':blob(scale),
             'group_list':None,'scale_encoding':'E8M0',
             'provenance':{'producer_id':9,'payload_transform':'reshape_or_identity',
                           'scale_transform':'reshape_or_identity'}}
        data=obj('ffn.experts.down_proj',[rec],[2,5])
        data['identity']['precision']=data['metadata']['precision']='mxfp8'
        data['metadata']['producer_events']=[{'id':9,'op':'npu_dynamic_mx_quant','axis':-1,'block_size':32,
            'group_ends':None,'payload':{'dtype':'torch.float8_e4m3fn','shape':list(q.shape)},
            'scale':{'dtype':'torch.uint8','shape':list(scale.shape)}}]
        rows,issues=read(data,'weights.pt')
        self.assertEqual(issues,[])
        self.assertEqual(len(rows),2)
        self.assertEqual([r['_format_stats']['metrics']['mx_code_count'] for r,_ in rows],[12,12])
        self.assertEqual([r['_format_stats']['metrics']['mx_code_zero_count'] for r,_ in rows],[12,0])
        np.testing.assert_equal(arr(rows[1][1]),np.ones((3,4)))
        
    def test_routing_evidence_changes_on_actual_row_order_only(self):
        data=obj('ffn.experts.down_proj',[record(np.ones((3,4)),'dgrad',[1,3])],[2,7])
        data['routing']=[
            {'event':'capture_top_k','tensors':[blob(np.ones((2,2),np.float32))]},
            {'event':'permutation_a','indices':blob(np.array([[2,7],[7,7]],np.int64)),
             'row_map':blob(np.arange(4,dtype=np.int32))},
            {'event':'permutation_b','indices':blob(np.array([2,7,7],np.int32)),
             'row_map':blob(np.arange(3,dtype=np.int32))}]
        def evidence():
            rows,issues=read(data,'activation_grad.pt');self.assertEqual(issues,[])
            return rows[0][0]['identity_evidence']['permutation_sha256']
        initial=evidence()
        data['routing'][0]['tensors'][0]=blob(np.zeros((2,2),np.float32))
        self.assertEqual(evidence(),initial)
        data['routing'][2]['row_map']=blob(np.array([0,2,1],np.int32))
        self.assertNotEqual(evidence(),initial)

    def test_individual_group_counts_and_native_mx_fallback(self):
        r=record(np.arange(8).reshape(4,2),'forward',[3,1])
        r['consumer']['arguments']['group_list_type']=1
        data=obj('ffn.experts.down_proj',[r],[6,3])
        rows,issues=read(data,'activation.pt')
        self.assertEqual(issues,[])
        self.assertEqual([m['shape'] for m,_ in rows],[[3,2],[1,2]])
        r['payload']=blob(np.arange(8,dtype=np.uint8).reshape(4,2))
        rows,issues=read(data,'activation.pt')
        self.assertEqual(rows,[])
        self.assertIn('Unscaled uint8',issues[0]['reason'])

    def test_guards(self):
        r=record(np.ones((3,2)),'forward',[1,3]); data=obj('ffn.experts.down_proj',[r],[2,8])
        with self.assertRaisesRegex(ValueError,'identity disagree'):
            read(data,'activation.pt','attn.wq_b')
        r['group_list']=blob(np.array([3,2],np.int64))
        rows,issues=read(data,'activation.pt')
        self.assertFalse(rows)
        self.assertIn('cumulative',issues[0]['reason'])
        data['identity']['rank']=0
        with self.assertRaisesRegex(ValueError,'rank'):
            read(data,'activation.pt')


if __name__=='__main__':
    unittest.main()
