import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOOL))
from pq_reuse import NVFIX_CODE, reuse_completed
from run_pseudoquant import checkpoint, is_commit
from deepseek_numeric.pipeline import digest


class SwitchTest(unittest.TestCase):
    def test_atomic_scope_reuse_resume_and_bad_chart(self):
        source_cfg = dict(code=NVFIX_CODE,options=dict(device='cuda',positions='verified',steps=[1,15,30]),
                          bf16_signature='input',cuda_execution=dict(devices=[dict(name='Tesla V100',capability=[7,0])]))
        cfg = {**source_cfg,'code':'updated','options':{**source_cfg['options'],'stats_device':'cuda'}}
        a = digest('deepseek-common-input-v1',source_cfg)
        b = digest('deepseek-common-input-v1',cfg)
        with tempfile.TemporaryDirectory() as tmp:
            src,dst = [Path(tmp)/j for j in ('src','dst')]
            src.mkdir()
            (src/'configuration.json').write_text(json.dumps(source_cfg))
            scopes = [(0,i,'attn.wq_a') for i in range(3)]
            for i,scope in enumerate(scopes):
                uid = str(i)*32
                link=f'charts/{uid[:2]}/{uid}.js'
                chart = src/'report'/link
                chart.parent.mkdir(parents=True)
                chart.write_text('abc')
                pkg=dict(scope=list(scope),signature=a,status='success' if i!=2 else 'partial',rows=[{'id':uid,'chart_js':link}],chart_bytes={link:3 if i!=1 else 9})
                file=checkpoint(src,scope)
                file.parent.mkdir(parents=True)
                with gzip.open(file,'wt') as fp: json.dump(pkg,fp)
            self.assertEqual(reuse_completed(src,dst,cfg,b,scopes),1)
            self.assertEqual(reuse_completed(src,dst,cfg,b,scopes),0)
            self.assertTrue(is_commit(dst,scopes[0],b))
            self.assertTrue(is_commit(src,scopes[0],a))
            src_chart = next((src/'report'/'charts'/'00').iterdir())
            self.assertTrue(src_chart.samefile(dst/src_chart.relative_to(src)))
            with gzip.open(checkpoint(dst,scopes[0]),'rt') as fp:
                data=json.load(fp)
                self.assertEqual(data['rows'][0]['statistics_device'],'cpu')
                self.assertEqual(data['reused_from']['signature'],a)
            for change in ({'bf16_signature':'other'},{'options':{**cfg['options'],'steps':[1]}}):
                with self.assertRaises(ValueError):
                    reuse_completed(src,dst,{**cfg,**change},b,scopes)


class IntegratedStats(unittest.TestCase):
    def test_actual_scope_uses_fast_statistics_and_preserves_rows(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required")
        import pq_engine
        from pq_cuda_engine import CudaBackend
        from run_pseudoquant import locate, stage_selected
        from test_pseudoquant import make_capture, DENSE, STEPS
        scope=(0,0,DENSE)
        with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
            base=Path(tmp)
            src=base/'input'
            make_capture(src)
            work=base/'stage'
            work.mkdir()
            files=stage_selected(locate(src)[0],work,[scope],STEPS)[scope]
            opts=dict(device='cpu',profile='sft-v2',chunk_size=301,sample_size=35,seed=42,
                      directions=['dW'],steps=list(STEPS),operand_stats=True,gpu_tile_mib=1)
            def replay(options):
                records={}
                def emit(meta,stats):
                    key=json.dumps(meta,sort_keys=True)
                    self.assertNotIn(key,records)
                    records[key]=stats
                errs=pq_engine.analyze_scope(files,scope,['nvint4_dy_ts_ue5m3_3mm'],base/'work',emit,options)
                self.assertFalse(any(i.get('severity')=='error' for i in errs))
                return records
            cpu=replay(opts)
            with patch('pq_cuda_engine.CudaBackend',side_effect=lambda *a,**k:CudaBackend(*a,**{**k,'device':'cpu'})):
                fast=replay({**opts,'device':'cuda','stats_device':'cuda'})
            self.assertEqual(cpu.keys(),fast.keys())
            for k,v in cpu.items():
                other=fast[k]
                for kind in ('metrics','charts'):
                    self.assertEqual(v[kind].keys(),other[kind].keys())
                for field in ('numel','finite_count','paired_finite_count','zero_count','temporal_samples'):
                    self.assertEqual(v['metrics'].get(field),other['metrics'].get(field))
                for field in ('temporal_sum_rms','temporal_sum_mean','temporal_sum_min','temporal_sum_max','temporal_sum_std'):
                    if field in v['metrics']:
                        self.assertAlmostEqual(v['metrics'][field],other['metrics'][field],places=10)
