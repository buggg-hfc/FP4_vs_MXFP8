"""Synthetic byte-for-byte known cases for the verified schema2 specification."""
import unittest

import numpy as np

from deepseek_numeric.schema2_decode import decode_record, restore_raw


def stored(a, kind=None):
    a=np.ascontiguousarray(a)
    return {"raw":a.view(np.uint8).copy(), "dtype":"torch."+(kind or a.dtype.name),
            "shape":list(a.shape),"stride":[v//a.itemsize for v in a.strides],
            "element_size":a.itemsize,"byte_order":"little_endian"}


def desc(a,kind):
    return {"dtype":"torch."+kind,"shape":list(a.shape)}


def operand(q,s,axis,*,qa=None,sa=None,ends=None,grouped=False,kind="float8_e4m3fn"):
    q_t=q if qa is None else q.transpose(qa)
    s_t=s if sa is None else s.transpose(sa)
    rec={"payload":stored(q_t,kind), "scale":stored(s_t),"scale_encoding":"E8M0",
         "provenance":{"producer_id":7,
                       "payload_transform":"reshape_or_identity" if qa is None else list(qa),
                       "scale_transform":"reshape_or_identity" if sa is None else list(sa)},
         "group_list":stored(np.asarray(ends,dtype=np.int64)) if ends is not None else None}
    event={"id":7, "op":"npu_grouped_dynamic_mx_quant" if grouped else "npu_dynamic_mx_quant",
           "axis":axis,"block_size":32,"group_ends":None,
           "payload":desc(q,kind),"scale":desc(s,"uint8")}
    return rec,{"producer_events":[event]}


def npvalues(x):
    return x.float().numpy() if hasattr(x,"detach") else x


class Schema2DecodeTests(unittest.TestCase):
    def test_raw_bf16_halfwords_and_signed_zero(self):
        bits=np.array([[0x0001,0x8000],[0x3f80,0x7f7f],[0x4000,0xff80]],np.uint16)
        obj=stored(bits,"bfloat16")
        obj['stride']=[1,3]
        rec={"payload":obj,"scale":None,"group_list":stored(np.array([1,1],dtype=np.int64)),
             "consumer":{"arguments":{"group_list_type":1}}}
        out,info=decode_record(rec,{},row_axis=0)
        expected=(bits[:2].astype(np.uint32)<<16)
        np.testing.assert_array_equal(npvalues(out).view(np.uint32),expected)
        self.assertEqual(info['active_rows'],2)
        self.assertEqual(info['capacity_elements_excluded'],2)
        self.assertEqual(info['group_ends'],[1,2])
        self.assertEqual(restore_raw(rec['group_list']).tolist(),[1,1])
        self.assertEqual(decode_record({"skipped":True},{})[0],None)

    def test_rank3_axes_and_scale_counts(self):
        q=np.full((2,4,67),0x38,dtype=np.uint8)  # E4M3FN 1
        q[1,2,22]=0x00
        s=np.full((2,4,2,2),255,dtype=np.uint8)
        s[:,:,0,0]=127;s[:,:,0,1]=128;s[:,:,1,0]=129
        r,m=operand(q,s,-1,qa=(0,2,1),sa=(0,2,1,3))
        x,i=decode_record(r,m,chunk=25,expert_slices=[(0,0,1),(0,1,2)])
        expected=np.ones(q.shape,np.float32)
        expected[:,:,32:64]=2;expected[:,:,64:]=4;expected[1,2,22]=0
        np.testing.assert_array_equal(npvalues(x),expected.transpose(0,2,1))
        self.assertEqual(i['consumer_quant_axis'],1)
        metric=i['_format_stats']['metrics']
        self.assertEqual(metric['mx_code_count'],2*4*67)
        self.assertEqual(metric['mx_scale_logical_groups'],24)
        self.assertEqual(metric['mx_scale_padding_slots'],8)
        self.assertEqual([a['metrics']['mx_code_zero_count'] for a in i['_slice_format_stats']],[0,1])
        s[0,0,0,0]=255
        r,m=operand(q,s,-1)
        with self.assertRaisesRegex(ValueError,'reserved E8M0'):decode_record(r,m)

    def test_group_offsets_empty_expert_and_trailing_capacity(self):
        # Actual consumer axes are [feature,token]. Group ends in producer token order.
        q=np.full((152,2),0x38,np.uint8)
        ends=[33,33,130,133]
        q[133:]=0x7f  # ignored invalid padding
        s=np.full((8,2,2),255,np.uint8)
        expected=np.empty((133,2),np.float32)
        start=0
        for idx,end in enumerate(ends):
            for row in range(start,end):
                block=(row-start)//32
                p=start//64+idx+block//2
                exp=idx+block
                s[p,:,block%2]=exp+127
                expected[row]=2.**exp
            start=end
        r,m=operand(q,s,1,qa=(1,0),sa=(1,0,2),ends=ends,grouped=True)
        slices=[(1,0,33),(1,33,33),(1,33,130),(1,130,133)]
        x,i=decode_record(r,m,expert_slices=slices,chunk=17)
        np.testing.assert_array_equal(npvalues(x),expected.T)
        self.assertEqual(i['consumer_row_axis'],1)
        self.assertEqual(i['group_ends'],ends)
        self.assertEqual(i['capacity_elements_excluded'],(152-133)*2)
        g=i['_format_stats']['metrics']
        self.assertEqual(g['mx_code_count'],2*133)
        self.assertEqual(g['mx_code_nan_count'],0)
        self.assertEqual(g['mx_scale_logical_groups'],(2+0+4+1)*2)
        self.assertEqual(g['mx_scale_padding_slots'],s.size-g['mx_scale_logical_groups'])
        self.assertEqual([a['metrics']['mx_code_count'] for a in i['_slice_format_stats']],
                         [66,0,194,6])
        self.assertEqual([a['metrics']['mx_scale_logical_groups'] for a in i['_slice_format_stats']],
                         [4,0,8,2])
        # Producer event can supply cumulative ends even without record.group_list.
        m['producer_events'][0]['group_ends']=ends
        r['group_list']=None
        y,info=decode_record(r,m)
        np.testing.assert_array_equal(npvalues(y),expected.T)

    def test_cross_boundary_slots_and_tiny_values(self):
        q=np.full((1,36),1,np.uint8)
        s=np.array([[[0,1]]],np.uint8)
        r,m=operand(q,s,1)
        x,info=decode_record(r,m,expert_slices=[(1,0,1),(1,1,36)])
        # E4M3 min 2**-9 times 2**-127 or 2**-126 -> below BF16 half-minsubnormal
        np.testing.assert_array_equal(npvalues(x),np.zeros((1,36),np.float32))
        full=info['_format_stats']['metrics']
        self.assertEqual(full['mx_scale_logical_groups'],2)
        self.assertEqual([a['metrics']['mx_scale_logical_groups'] for a in info['_slice_format_stats']],[1,2])
        self.assertEqual(full['mx_code_zero_count'],0)

    def test_regular_row_trim_and_group_list_type(self):
        q=np.full((8,3),56,np.uint8)
        s=np.full((8,1,2),255,np.uint8)
        s[:3,0,0]=127
        r,m=operand(q,s,1,ends=[1,2])
        r['consumer']={'arguments':{'group_list_type':1}}
        out,info=decode_record(r,m,row_axis=0)
        np.testing.assert_array_equal(npvalues(out),np.ones((3,3),np.float32))
        self.assertEqual(info['_format_stats']['metrics']['mx_scale_logical_groups'],3)
        self.assertEqual(info['_format_stats']['metrics']['mx_scale_padding_slots'],13)
        r['consumer']['arguments']['group_list_type']=2
        with self.assertRaisesRegex(ValueError,"group_list_type"):decode_record(r,m,row_axis=0)

    def test_plain_reshape_and_grouped_ambiguous_fallback(self):
        q=np.full((4,5),0x3c,np.uint8)  # E5M2 1
        s=np.full((4,1,2),127,np.uint8)
        r,m=operand(q,s,-1,kind="float8_e5m2");r['payload']['shape']=[2,10]
        out,i=decode_record(r,m)
        np.testing.assert_array_equal(npvalues(out),np.ones((2,10),np.float32))
        self.assertIsNone(i['consumer_quant_axis'])
        q=np.full((8,2),56,np.uint8);s=np.full((4,2,2),127,np.uint8)
        r,m=operand(q,s,0,ends=[2,3],grouped=True)
        r['consumer']={'arguments':{'group_list_type':1}}
        with self.assertRaisesRegex(ValueError,"non-cumulative"):decode_record(r,m)
        m['producer_events'][0]['group_ends']=[2,5]
        out,i=decode_record(r,m)
        self.assertEqual(npvalues(out).shape,(5,2))

if __name__=='__main__':
    unittest.main()
