"""Retry exactly the original failing capture, even across batches or imported scopes."""
import argparse
from concurrent.futures import Future
from contextlib import ExitStack, nullcontext, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_pseudoquant as runner


class TargetGate(unittest.TestCase):
    first = (0,5,'attn.wq_a')
    target = (5,5,'attn.wq_a')

    def exercise(self, complete=(), validate_only=False, reject=False):
        events=[]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            out=Path(tmp)/'out'
            out.mkdir()
            opts=SimpleNamespace(root=Path(tmp)/'input',out=out,reuse_from=None,hardware={'devices':[{'id':0}]},
                device='cuda',stats_device='cuda',gpu_tile_mib=128,gpu_temporal_mib=512,workers=1,
                blas_threads=1,layers_per_batch=1,validate_only=validate_only,profile='sft-v2',
                carrier='fp32',temporal_positions='verified',skip_operand_stats=False,capture_check_scope=self.target)
            resource=SimpleNamespace(work_dir=tmp,available_tmpfs_bytes=30*runner.GIB,available_ram_bytes=40*runner.GIB)
            def stage(source,work,scopes,steps,report):
                events.append(('stage',list(scopes)))
                return {s:{} for s in scopes}
            def check(args,staged,steps,sig):
                events.append(('probe',list(staged)))
                if reject:
                    raise ValueError('intentional failure')
            def dispatch(tasks,pools):
                events.append(('dispatch',[t[1] for t in tasks]))
                for t in tasks:
                    yield t[1],('success',1),'cuda:0'
            for obj in (patch('deepseek_numeric.archives.source_signature',return_value='source'),
                    patch.object(runner,'is_commit',side_effect=lambda _,s,__: s in complete),
                    patch.object(runner,'validate_gpus'),patch.object(runner,'stage_selected',side_effect=stage),
                    patch.object(runner,'validate_capture',side_effect=check),
                    patch.object(runner,'gpu_pool',side_effect=lambda *args:nullcontext(None)),
                    patch.object(runner,'plan_ram_work',return_value=resource),
                    patch.object(runner,'gpu_products',side_effect=dispatch),
                    patch('pq_report.publish',return_value=dict(total_records=0,record_kinds={},issue_counts={})),
                    redirect_stdout(io.StringIO())):
                stack.enter_context(obj)
            choices=([5],[0,5],['attn.wq_a'],[1,15,30],runner.SCHEMES,['dW'])
            if reject:
                with self.assertRaisesRegex(ValueError,'intentional failure'):
                    runner.run(opts,Path(tmp),{},resource,choices)
                self.assertEqual(json.loads((out/'summary.json').read_text())['status'],'failed')
            else:
                self.assertEqual(runner.run(opts,Path(tmp),{},resource,choices),0)
            if not validate_only:
                self.assertNotIn('capture_check_scope',json.loads((out/'configuration.json').read_text())['options'])
        return events

    def test_target_is_imported_or_in_later_batch(self):
        first,target=self.first,self.target
        prefix=[('stage',[first,target]),('probe',[target]),('dispatch',[first])]
        self.assertEqual(self.exercise(complete=[target]),prefix)
        self.assertEqual(self.exercise(),prefix+[('stage',[target]),('dispatch',[target])])
        self.assertEqual(self.exercise(reject=True),prefix[:2])

    def test_target_in_first_batch_or_all_done_or_validation_only(self):
        first,target=self.first,self.target
        check=[('stage',[target]),('probe',[target])]
        self.assertEqual(self.exercise(complete=[first]),check+[('dispatch',[target])])
        self.assertEqual(self.exercise(complete=[first,target]),check)
        self.assertEqual(self.exercise(validate_only=True),check)

    def test_scope_validation(self):
        self.assertEqual(runner.parse_capture_scope('5, 5,attn.wq_a'),self.target)
        for arg in ('', '0,attn.wq_a','xx,5,attn.wq_a','5,-1,attn.wq_a','5,5,'):
            with self.subTest(arg=arg),self.assertRaises(argparse.ArgumentTypeError):
                runner.parse_capture_scope(arg)
        contract=dict(ranks=8,layers=[0,5],modules=['attn.wq_a'],collected_steps=[1])
        with patch.object(runner,'locate',return_value=(Path('/tmp'),contract)),redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                runner.main(['--plan','--device','cuda','--layers','0','--capture-check-scope','5,5,attn.wq_a'])
            self.assertIn('选定的层',err.getvalue())

    def test_binding_rejects_wrong_returned_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(out=Path(tmp),hardware={'devices':[{'id':0}]},stats_device='cuda',
                profile='sft-v2',carrier='fp32',gpu_tile_mib=128,blas_threads=1,capture_check_scope=self.target)
            result=Future()
            result.set_result(dict(status='passed',scope=dict(layer=0,rank=5,component='attn.wq_a')))
            with patch.object(runner,'gpu_pool',return_value=nullcontext(SimpleNamespace(submit=lambda *args:result))):
                with self.assertRaisesRegex(ValueError,'实际数值验收位置'):
                    runner.validate_capture(args,{self.target:{}},[1],'signature')
            report=json.loads((args.out/'gpu_capture_validation.json').read_text())
            self.assertEqual(report['status'],'failed')
            self.assertEqual(report['launcher']['requested_scope'],dict(layer=5,rank=5,component='attn.wq_a'))


if __name__ == '__main__':
    unittest.main()
