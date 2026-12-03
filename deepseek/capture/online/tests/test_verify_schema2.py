"""Bit-equivalence acceptance rules and an optional actual-PyTorch reference check."""
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import verify_schema2 as verify


class ReferenceChecks(unittest.TestCase):
    def test_reference_source_and_real_path_filters(self):
        self.assertEqual(hashlib.sha256(verify.REFERENCE.read_bytes()).hexdigest(),verify.READER_SHA)
        p='mxfp8.tar.zst/mxfp8/module_dump/step_0001/rank_6/layer_00/ffn.experts.down_proj/activation.pt'
        self.assertEqual(verify.target_path(p,1,0,None),('mxfp8',6,('ffn.experts.down_proj','activation.pt')))
        self.assertIsNone(verify.target_path(p,1,0,2))

    def test_signed_zero_nonfinite_and_mismatches(self):
        ref=np.array([1.,np.nan,-0.,-np.inf,3.,2.],np.float32)
        eq=verify.compare_arrays(ref,ref.copy())
        self.assertEqual(eq['status'],'pass')
        self.assertEqual(eq['numel'],6)
        self.assertEqual(eq['finite_pairs'],4)
        out=np.array([1.,np.nan,0.,np.inf,-2.,2.],np.float32)
        changed=verify.compare_arrays(ref,out)
        self.assertEqual(changed['status'],'fail')
        self.assertEqual(changed['mismatch_count'],3)
        self.assertEqual(changed['max_finite_abs_difference'],5.)
        self.assertEqual(verify.compare_arrays(ref,out.reshape(2,3))['status'],'fail')

    @unittest.skipUnless(importlib.util.find_spec('torch'),'requires CPU PyTorch')
    def test_pinned_reference_real_torch_synthetic_grouped(self):
        import torch
        def pack(t,dtype):
            return {'dtype':dtype,'raw':t.contiguous().view(torch.uint8),'shape':list(t.shape),
                    'stride':list(t.stride()),'element_size':t.element_size()}
        rows,channels=72,3
        q=torch.full((rows,channels),0x38,dtype=torch.uint8)
        s=torch.full((4,channels,2),255,dtype=torch.uint8)
        # Two non-empty experts: group starts 0 and 33. In group 1, use code 130.
        s[0,:,0]=127
        s[0,:,1]=128
        s[1,:,0]=130
        groups=pack(torch.tensor([33,40],dtype=torch.int64),'torch.int64')
        d='torch.float8_e4m3fn'
        event={'id':3,'op':'npu_grouped_dynamic_mx_quant','payload':{'dtype':d,'shape':[rows,channels]},
               'scale':{'shape':list(s.shape)},'axis':0,'block_size':32,'group_ends':None}
        record={'phase':'backward','consumer_role':'wgrad','call_id':0,'payload':pack(q.T,d),
                'scale':pack(s.permute(1,0,2),'torch.uint8'),'scale_encoding':'E8M0','group_list':groups,
                'provenance':{'producer_id':3,'payload_transform':[1,0],'scale_transform':[1,0,2]}}
        metadata={'producer_events':[event]}
        result=verify.check_record(record,metadata,verify.load_official_decode(),10000)
        self.assertEqual(result['status'],'pass',result)
        self.assertEqual(result['mismatch_count'],0)
        self.assertEqual(result['shape'],[channels,40])


if __name__=='__main__':
    unittest.main()
