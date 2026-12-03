"""Numerical regression and normal-entry integration tests for the CPU replay.

Run from the toolkit directory with python -m unittest discover -s tests -v.
"""
import ctypes
import ctypes.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np

TOOL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL))
DENSE, EXPERT = 'attn.wq_a', 'ffn.experts.down_proj'
STEPS = (1, 15, 30)
SCHEMES = ('mxfp8_train', 'hif4_thr_3mm', 'nvint4_dy_ts_ue5m3_3mm', 'nvfp4_dy_ts_ue5m3_3mm')
try:
    import torch
except ImportError:
    torch = None


def compressed(data):
    try:
        import zstandard
        return zstandard.ZstdCompressor().compress(data)
    except ImportError:
        lib = ctypes.CDLL(ctypes.util.find_library('zstd') or 'libzstd.so.1')
        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t
        lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                     ctypes.c_size_t, ctypes.c_int]
        lib.ZSTD_compress.restype = ctypes.c_size_t
        result = ctypes.create_string_buffer(lib.ZSTD_compressBound(len(data)))
        n = lib.ZSTD_compress(result, len(result), data, len(data), 1)
        if lib.ZSTD_isError(n):
            raise ValueError('fixture compression failed')
        return result.raw[:n]


def fixture_arrays(expert, step):
    """Dense and grouped views have different token counts; consecutive steps cancel."""
    rng = np.random.default_rng(304 + (0 if expert is None else expert))
    tokens = {None: 9, 8: 5, 42: 4}[expert]
    # Unequal, irregular dimensions exercise partial blocks and catch wrong transposes.
    dims = [(tokens, 19), (19, 13), (tokens, 13)]
    arrays = [torch.from_numpy(rng.normal(size=d).astype('float32')).to(torch.bfloat16)
              for d in dims]
    arrays[-1] = arrays[-1] * {1: 1, 15: -1, 30: 2}[step]
    return tuple(arrays)


def capture_record(data, usage, groups=None):
    data = data.contiguous()
    return dict(call_id=1, phase='forward' if usage=='forward' else 'backward',
                consumer_role=usage, payload=dict(dtype='torch.bfloat16', shape=list(data.shape),
                stride=list(data.stride()), element_size=2, raw=data.view(torch.uint8).clone()),
                scale=None, provenance=None, consumer={'arguments':{'group_list_type':0}},
                group_list=(None if groups is None else dict(dtype='torch.int64',shape=list(groups.shape),
                stride=list(groups.stride()),element_size=8,raw=groups.contiguous().view(torch.uint8).clone())))


def make_capture(root):
    from deepseek_numeric.capture_index import READER_SHA256
    root.mkdir()
    release = dict(collection={r:dict(reader_sha256=READER_SHA256) for r in ('bf16','mxfp8')},
                   contract=dict(precision=['bf16','mxfp8'], collected_steps=list(STEPS), ranks=1,
                                 layers=[0], microbatch=0, modules=[DENSE,EXPERT], core_pt_files=36))
    (root/'FINAL_REPORT.json').write_text(json.dumps(release))
    # A BF16-only job must be able to run even if MXFP8 is unavailable.
    (root/'mxfp8.tar.zst.part0000').write_text(
        'version https://git-lfs.github.com/spec/v1\noid sha256:'+'0'*64+'\nsize 24576000\n')
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as archive:
        for step in STEPS:
            for component in (DENSE,EXPERT):
                ids = [8,42] if step!=15 else [42,8]
                if component == DENSE:
                    x, w, dy = fixture_arrays(None,step)
                    contents = ([capture_record(w,'forward')], [capture_record(x,'forward')],
                                [capture_record(dy,'dgrad_and_wgrad')])
                else:
                    batches = [fixture_arrays(e,step) for e in ids]
                    x,w,dy = map(list,zip(*batches))
                    grouped_x, grouped_w, grouped_dy = torch.cat(x),torch.stack(w),torch.cat(dy)
                    ends = torch.tensor(np.cumsum([len(a) for a in x]),dtype=torch.int64)
                    contents = ([capture_record(grouped_w,'forward'),capture_record(grouped_w.transpose(1,2),'dgrad')],
                                [capture_record(grouped_x,'forward',ends), capture_record(grouped_x.T,'wgrad',ends)],
                                [capture_record(grouped_dy,'dgrad',ends),capture_record(grouped_dy,'wgrad',ends)])
                for name, records in zip(('weights.pt','activation.pt','activation_grad.pt'),contents):
                    ident = dict(precision='bf16',module=component,step=step,rank=0,layer=0,microbatch=0)
                    meta = dict(**ident,schema_version=2,expert_global_ids=ids if component==EXPERT else [])
                    # Token identity differs across steps; parameter-coordinate dW remains comparable.
                    meta['sample_id'] = 'sample-'+str(step)
                    data = dict(identity=ident,schema_version=2,metadata=meta,records=records,routing=[])
                    obj = io.BytesIO()
                    torch.save(data, obj)
                    member = tarfile.TarInfo(f'bf16/module_dump/step_{step:04d}/rank_0/layer_00/{component}/{name}')
                    member.size = obj.tell()
                    obj.seek(0)
                    archive.addfile(member,obj)
    compressed_archive = compressed(buf.getvalue())
    mid = len(compressed_archive)//2
    for i, part in enumerate((compressed_archive[:mid],compressed_archive[mid:])):
        (root/f'bf16.tar.zst.part{i:04d}').write_bytes(part)


class TemporalSemantics(unittest.TestCase):
    def test_cancel_within_tensor_then_across_steps(self):
        from deepseek_numeric.temporal import temporal_stats
        ref = np.ones((2,3),dtype=np.float32)
        error = np.array([[2,-3,4],[-2,3,-4]],dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            rows = temporal_stats(((s,ref,ref+v) for s,v in zip(STEPS,(error,-error,2*error))),
                                  work_dir=tmp,chunk_size=2,expected_steps=STEPS)
            self.assertFalse(list(Path(tmp).iterdir()))
        for row, mult in zip(rows, (1,0,2)):
            stats = row['metrics']
            expected = (mult*error).astype('float64')
            for field, value in [('mean',expected.mean()),('std',expected.std()),
                                 ('min',expected.min()),('max',expected.max()),
                                 ('rms',np.sqrt(np.mean(expected**2)))]:
                self.assertAlmostEqual(stats['temporal_sum_'+field],value)


@unittest.skipUnless(torch is not None,'requires CPU PyTorch (real .pt deserialization and vendor quantizers)')
class RealTorchReplay(unittest.TestCase):
    def test_four_recipes_and_product_order(self):
        import pq_formats as fmt
        from pq_vendor.sft.quant_linear import gemm as sft
        from pq_vendor.h20.gemm import quantized_gemm as h20
        torch.manual_seed(88)
        a=torch.randn(11,71,dtype=torch.bfloat16).float()
        b=torch.randn(71,17,dtype=torch.bfloat16).float()
        self.assertEqual(set(fmt.SCHEMES),set(SCHEMES))
        for profile in ('sft-v2','h20-r2'):
            fmt.set_profile(profile, 'fp32')
            for name in SCHEMES:
                for direction in ('fwd','dgrad','wgrad'):
                    with self.subTest(profile=profile,scheme=name,direction=direction):
                        l0,l1=fmt.parts(a,name,1,is_dy=direction!='fwd')
                        r0,r1=fmt.parts(b,name,0)
                        manual = l0 @ r0
                        if name!='mxfp8_train':
                            manual.add_(l0@r1)
                            manual.add_(l1@r0)
                        original = (sft(a,b,name,lhs_is_dy=direction!='fwd',backend='fp32_sim')
                                    if profile=='sft-v2' else h20(a,b,name,direction=direction))
                        torch.testing.assert_close(fmt.gemm(a,b,name,direction=direction),original,rtol=0,atol=0)
                        torch.testing.assert_close(manual,original,rtol=0,atol=0)
                        if name!='mxfp8_train':
                            self.assertTrue(torch.any((l1@r1)!=0).item())
        fmt.set_profile('sft-v2','fp32')

    def test_bf16_rounded_sft_carrier(self):
        import pq_formats as fmt
        from pq_vendor.sft.quant_formats import bf16_residual, compute_nv_tensor_scale, quantize
        torch.manual_seed(93)
        a = torch.randn(9, 53, dtype=torch.bfloat16).float()
        b = torch.randn(53, 23, dtype=torch.bfloat16).float()
        fmt.set_profile('sft-v2','bf16-round-fp32')
        self.addCleanup(fmt.set_profile, 'sft-v2', 'fp32')
        for scheme in SCHEMES:
            for is_dy in (False, True):
                with self.subTest(scheme=scheme, is_dy=is_dy):
                    scale = compute_nv_tensor_scale(a, scheme) if is_dy and scheme in SCHEMES[2:] else False
                    a0 = quantize(a, scheme, axis=1, tensor_scale=scale).to(torch.bfloat16)
                    b0 = quantize(b, scheme, axis=0).to(torch.bfloat16)
                    expected = a0.float() @ b0.float()
                    if scheme != 'mxfp8_train':
                        a1 = quantize(bf16_residual(a, a0), scheme, axis=1, tensor_scale=scale).to(torch.bfloat16)
                        b1 = quantize(bf16_residual(b, b0), scheme, axis=0).to(torch.bfloat16)
                        expected.add_(a0.float() @ b1.float())
                        expected.add_(a1.float() @ b0.float())
                    actual = fmt.gemm(a, b, scheme, direction='wgrad' if is_dy else 'fwd')
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_archive_to_report_and_temporal_oracle(self):
        from pq_vendor.sft.quant_linear import gemm as oracle
        with tempfile.TemporaryDirectory() as folder:
            tmp=Path(folder)
            capture=tmp/'capture'
            out=tmp/'report-out'
            make_capture(capture)
            cmd = [sys.executable,str(TOOL/'run_pseudoquant.py'),'--root',str(capture),'--out',str(out),
                   '--workers','1','--blas-threads','1','--layers','0','--ranks','0',
                   '--steps','1,15,30','--components',DENSE+','+EXPERT,'--carrier','fp32']
            env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            def run():
                result = subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                self.assertEqual(result.returncode,0,result.stdout[-5000:])
            run()
            self.assertEqual(json.loads((out/'summary.json').read_text())['status'],'success')
            report=out/'report'
            self.assertTrue((report/'index.html').is_file())
            rows=[json.loads(line) for line in (report/'records.jsonl').read_text().splitlines()]
            self.assertTrue(any(r.get('chart_js') and (report/r['chart_js']).is_file() for r in rows))
            for comp,expert in [(DENSE,None),(EXPERT,8),(EXPERT,42)]:
                for scheme in SCHEMES:
                    acc=None
                    for step in STEPS:
                        x,w,dy=fixture_arrays(expert,step)
                        grad=dy.T.float().contiguous()
                        got=oracle(grad,x.float(),scheme,lhs_is_dy=True,backend='fp32_sim').T
                        ref=(grad@x.float()).T
                        delta=(got.double()-ref.double()).numpy()
                        acc=delta.copy() if acc is None else acc+delta
                        selected=[r for r in rows if r.get('run')==scheme and r.get('role')=='dW'
                                  and r.get('expert')==expert and r.get('component')==comp
                                  and r.get('step')==step and r.get('boundary')=='raw_gemm']
                        pair,=[r for r in selected if r.get('kind')=='pair']
                        prefix,=[r for r in selected if r.get('kind')=='temporal']
                        self.assertEqual(pair['shape'],[19,13])
                        np.testing.assert_allclose(pair['metrics']['signed_mean'],delta.mean(),rtol=2e-5,atol=1e-7)
                        fields=['mean','min','max','std','rms']
                        expected=[acc.mean(),acc.min(),acc.max(),acc.std(),np.sqrt(np.mean(acc*acc))]
                        np.testing.assert_allclose([prefix['metrics']['temporal_sum_'+k] for k in fields],
                                                   expected,rtol=3e-5,atol=1e-7)
                        self.assertEqual(prefix['metrics']['temporal_samples'],STEPS.index(step)+1)
                    self.assertGreater(acc.std(),0.)
            snapshot=[r['id'] for r in rows]
            run()
            again=[json.loads(s)['id'] for s in (report/'records.jsonl').read_text().splitlines()]
            self.assertEqual(sorted(again),sorted(snapshot))
            self.assertFalse(any(f.suffix in ('.pt','.npy','.npz') for f in out.rglob('*')))


if __name__=='__main__':
    unittest.main()
