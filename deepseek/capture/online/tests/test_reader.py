import io
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from deepseek_numeric.reader import infer_meta,iter_tensors
from deepseek_numeric.decoder import decode_mx


def stream(value, multiple=False):
    buf=io.BytesIO()
    if multiple:
        np.savez(buf,**value)
    else:
        np.save(buf,value)
    buf.seek(0)
    return buf


def values(result):
    return result.float().numpy() if hasattr(result,"detach") else result


class ReaderTests(unittest.TestCase):
    def test_path_and_role(self):
        base="DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30/mxfp8/a_step0001_rank2.zip/step_1/rank_2/layer_05"
        m=infer_meta(base+"/weights.pt","ffn.experts.3.w1.weight")
        self.assertEqual([m[k] for k in ("run","step","rank","layer","role","component","expert")],
                         ["mxfp8",1,2,5,"W","ffn.experts.w1",3])
        m=infer_meta(base+"/params.pt","attn.wq_a.weight")
        self.assertEqual((m["role"],m["component"]),("W","attn.wq_a"))
        m=infer_meta(base+"/activation_grad.pt",metadata={"microbatch":0})
        self.assertEqual((m["role"],m["component"],m["microbatch"]),("dA","layer",0))

    def test_stored_values_and_skips(self):
        x=np.array([.1234567,-1.,0.],dtype=np.float32)
        issues=[]
        meta={"quantization":{"format":"mxfp8","block_size":32}}
        r=list(iter_tensors("mxfp8/step1/rank0/layer03/activation.npz",
              stream({"signal":x,"scale":x,"raw_bytes":np.arange(3,dtype=np.uint8)},True),metadata=meta,issues=issues))
        self.assertEqual(len(r),1)
        self.assertEqual(r[0][0]["representation"],"stored_float32")
        np.testing.assert_array_equal(r[0][1],x)
        self.assertEqual({v["key"] for v in issues},{"scale","raw_bytes"})

    def test_identity_and_mismatch(self):
        x=np.array([1.,2.],dtype=np.float32)
        path="bf16/rank0/layer_03/activation.npy"
        results=list(iter_tensors(path,stream(x),metadata={"input_ids":[1,22],"sample_id":"a"}))
        other=list(iter_tensors(path,stream(x),metadata={"token_ids":np.array([1,22],dtype=np.int32),"sample_id":"a"}))
        self.assertEqual(results[0][0]["identity_evidence"],other[0][0]["identity_evidence"])
        issues=[]
        r=list(iter_tensors(path,stream(x),metadata={"layer_id":4},issues=issues))
        self.assertFalse(r)
        self.assertIn("disagrees",issues[0]["reason"])

    def test_owning_rule_and_malformed_pack(self):
        a={"codes":np.full((1,33),0x38,np.uint8),"scale":np.array([[127,128]],np.uint8),"unrelated":np.array([4.])}
        cfg={"axis":-1,"element_format":"e4m3fn","block_size":32,"scale_encoding":"e8m0"}
        rule={"path":"*/packed.npz","key":"","set":{"role":"A","pair_id":"x"},"decode":cfg}
        r=list(iter_tensors("mxfp8/packed.npz",stream(a,True),overrides=[rule],issues=[]))
        self.assertEqual(r[0][0]["pair_id"],"x")
        self.assertEqual(r[0][0]["dtype"],"bfloat16")
        np.testing.assert_equal(values(r[0][1]),np.array([[1]*32+[2]]))
        self.assertEqual(r[1][0]["key"],"unrelated")
        issues=[]
        r=list(iter_tensors("mxfp8/packed.npz",stream(a,True),issues=issues))
        self.assertEqual([m["key"] for m,v in r],["unrelated"])
        self.assertIn("decode skipped",issues[0]["reason"])

    def test_cann_axis0(self):
        x=np.full((70,2),0x38,np.uint8)
        s=np.array([[[127,128],[129,130]],[[131,132],[133,134]]],np.uint8)
        a,m=decode_mx(x,s,dict(axis=0,scale_layout="cann-paired",element_format="e4m3fn",scale_encoding="e8m0",block_size=32),chunk=11)
        arr=values(a)
        np.testing.assert_equal(arr[[0,33,67]],[[1,4],[2,8],[16,64]])
        fm=m["_format_stats"]
        self.assertEqual(fm["metrics"]["mx_scale_logical_groups"],6)
        self.assertEqual(fm["metrics"]["mx_scale_padding_slots"],2)
        scale_counts=fm["charts"]["mx_scale_code_hist"]["counts"]
        np.testing.assert_equal(np.flatnonzero(scale_counts),[127,128,129,130,131,133])
        self.assertEqual(fm["charts"]["mx_element_code_hist"]["counts"][0x38],140)
        self.assertAlmostEqual(sum(fm["charts"]["mx_scale_code_hist"]["y"]),1.)

    def test_fp8_codes(self):
        x=np.array([0,128,1,0x38,0xb8,0x7e,0xfe,0x7f],dtype=np.uint8)
        a,m=decode_mx(x,np.array([127],np.uint8),dict(axis=0,element_format="e4m3fn",block_size=32,scale_encoding="e8m0"))
        a=values(a)
        np.testing.assert_equal(a,[0.,-0.,2**-9,1,-1,448,-448,np.nan])
        self.assertTrue(np.signbit(a[1]))
        counts=m["_format_stats"]["metrics"]
        self.assertEqual((counts["mx_code_zero_count"],counts["mx_code_maxfinite_count"],counts["mx_code_nan_count"]),(2,2,1))
        a,m=decode_mx(x,np.array([255],np.uint8),dict(axis=0,element_format="e4m3fn",block_size=32,scale_encoding="e8m0"))
        self.assertTrue(np.all(np.isnan(values(a))))
        self.assertEqual(m["_format_stats"]["metrics"]["mx_scale_code255_count"],1)
        self.assertEqual(m["_format_stats"]["charts"]["mx_scale_exponent_hist"]["count"],0)

    def test_e5m2_endpoint_and_numeric_scale_padding(self):
        x=np.array([0x7b,0xfb,0x7c,0xfc,0xfd,0x80,0x00],dtype=np.uint8)
        s=np.array([[.25,-1000.]],dtype=np.float32)
        a,m=decode_mx(x,s,dict(axis=0,element_format="e5m2",block_size=32,scale_encoding="numeric",
                                scale_layout="cann-paired"),chunk=3)
        f=m["_format_stats"]
        self.assertEqual(f["metrics"]["mx_code_maxfinite_count"],2)
        self.assertEqual(f["metrics"]["mx_code_inf_count"],2)
        self.assertEqual(f["metrics"]["mx_code_nan_count"],1)
        self.assertEqual(f["metrics"]["mx_scale_padding_slots"],1)
        self.assertEqual(f["charts"]["mx_scale_exponent_hist"]["x"],[-2])
        self.assertNotIn("mx_scale_code_hist",f["charts"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch optional for NumPy-only test environment")
    def test_real_pt_and_self_described_pack(self):
        import torch
        obj={"weights":{"attn.wq_a.weight":torch.tensor([1.25,-2.],dtype=torch.bfloat16)},
             "op":{"q":torch.full((1,33),0x38,dtype=torch.uint8),
                   "scale":torch.tensor([[127,128]],dtype=torch.uint8),
                   "encoding":{"element_format":"e4m3fn","axis":-1,"scale_encoding":"e8m0","block_size":32}}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"sample.pt"
            torch.save(obj,p)
            with p.open("rb") as f:
                r=list(iter_tensors("mxfp8/step_1/rank_0/layer_0/sample.pt",f))
            self.assertEqual([m["representation"] for m,_ in r],["stored_bfloat16","decoded_mxfp8_bf16"])
            self.assertEqual((r[0][0]["component"],r[0][0]["role"]),("attn.wq_a","W"))
            self.assertEqual(r[1][1].dtype,torch.bfloat16)
            self.assertEqual(r[1][1][0,-1].item(),2.)
            reference=torch.ones((1,33),dtype=torch.bfloat16)
            ref_file=Path(tmp)/"ref.pt"
            torch.save(reference,ref_file)
            ref=list(iter_tensors("bf16/step_1/rank_0/layer_0/activation.pt",ref_file))[0][1]
            from deepseek_numeric.pairmetrics import pair_stats
            metrics=pair_stats(ref,r[1][1],chunk_size=9,sample_size=128)["metrics"]
            self.assertAlmostEqual(metrics["abs_mean"],1/33)
            self.assertAlmostEqual(metrics["rel_l2"],1/np.sqrt(33))
            self.assertEqual(metrics["ulp_max"],128.)

    def test_mmap_loose(self):
        with tempfile.TemporaryDirectory() as tmp:
            pt=Path(tmp)/"x.npy"
            np.save(pt,np.array([11.]))
            with pt.open("rb") as f:
                rec=list(iter_tensors("bf16/layer_1/A.npy",f))
            self.assertIsInstance(rec[0][1],np.memmap)
            np.testing.assert_equal(rec[0][1],[11.])


if __name__=="__main__":
    unittest.main()
