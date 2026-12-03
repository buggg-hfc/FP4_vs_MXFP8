"""Validation, staging progress and device selection at the normal runner entry."""
import contextlib
from concurrent.futures import Future
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOL))
import run_pseudoquant as runner


class RunnerProgress(unittest.TestCase):
    def test_split_zstd_cursor_reports_skipped_and_selected_members(self):
        sys.path.insert(0,str(TOOL/'tests'))
        from test_pseudoquant import compressed
        stream = io.BytesIO()
        wanted = ['weights.pt','activation.pt','activation_grad.pt']
        with tarfile.open(fileobj=stream,mode='w') as tar:
            for item in ['ignored.pt', *wanted]:
                name = 'bf16/module_dump/step_0001/rank_0/layer_00/attn.wq_a/'+item
                buf = io.BytesIO(item.encode())
                entry = tarfile.TarInfo(name)
                entry.size = len(buf.getvalue())
                tar.addfile(entry,buf)
        source = compressed(stream.getvalue())
        with tempfile.TemporaryDirectory(dir='/dev/shm') as d:
            root=Path(d)
            first=root/'bf16.tar.zst.part0000'
            first.write_bytes(source[:len(source)//2])
            first.with_name('bf16.tar.zst.part0001').write_bytes(source[len(source)//2:])
            work=root/'stage'
            reports=[]
            with contextlib.redirect_stdout(io.StringIO()):
                staged=runner.stage_selected(first,work,[(0,0,'attn.wq_a')],[1],report=lambda **s: reports.append(s))
            final = reports[-1]
            self.assertEqual((final['staged_members'],final['expected_members']),(3,3))
            self.assertEqual(final['compressed_size'],len(source))
            self.assertGreater(final['compressed_position'],0)
            self.assertLessEqual(final['compressed_position'],len(source))
            self.assertEqual(final['staged_bytes'],sum(map(len,wanted)))
            self.assertEqual({p.read_text() for p in staged[0,0,'attn.wq_a'][1].values()},set(wanted))

    def test_worker_snapshot_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'sample'):
                with runner.ScopeProgress(d,(0,2,'attn.wq_a'),'cuda:3') as progress:
                    progress('raw',step=30,role='dW')
                    self.assertEqual(progress.snapshot('running')['context']['step'],30)
                    raise RuntimeError('sample')
            record=json.loads((Path(d)/'progress'/'cuda-3.json').read_text())
            self.assertEqual((record['status'],record['phase']),('failed','raw'))
            self.assertIn('raw',record['phase_seconds'])
            self.assertNotEqual(record['scope'],'')


class Options(unittest.TestCase):
    def test_import_precedes_staging_and_only_new_work_requires_capture(self):
        scopes=[(0,0,'a'),(0,0,'b')]
        for import_count in (1,2):
            with self.subTest(count=import_count), tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
                out=Path(d)/'fast'
                out.mkdir()
                args=types.SimpleNamespace(root=Path(d)/'input',out=out,reuse_from=Path(d)/'old',
                      hardware={'devices':[{'id':0}]},device='cuda',stats_device='cuda',gpu_tile_mib=128,
                      gpu_temporal_mib=512,workers=1,blas_threads=2,layers_per_batch=1,validate_only=False,
                      profile='sft-v2',carrier='fp32',temporal_positions='verified',skip_operand_stats=False)
                resource=types.SimpleNamespace(work_dir=d,available_tmpfs_bytes=30*runner.GIB,
                                                available_ram_bytes=40*runner.GIB)
                events=[]
                committed=set()
                def reuse(src,dst,config,signature,selected):
                    self.assertTrue((dst/'configuration.json').is_file())
                    self.assertEqual(src,args.reuse_from)
                    self.assertEqual(selected,scopes)
                    committed.update(scopes[:import_count])
                    events.append('import')
                    return import_count
                def stage(source,work,selected,steps,report):
                    self.assertEqual(selected,scopes[import_count:])
                    events.append('stage')
                    return {s:{} for s in selected}
                def compute(tasks,pools):
                    self.assertEqual([t[1] for t in tasks],scopes[import_count:])
                    events.append('compute')
                    for task in tasks:
                        yield task[1],('success',1),'cuda:0'
                def publish(_,checkpoints,summary):
                    events.append('report')
                    self.assertEqual(len(checkpoints),len(scopes))
                    self.assertEqual(summary['success_scopes'],len(scopes))
                    self.assertEqual(summary['imported_scopes_this_launch'],import_count)
                    return dict(total_records=2,issue_counts={},record_kinds={})
                for mocker in [
                    patch('deepseek_numeric.archives.source_signature',return_value='source'),
                    patch.object(runner,'is_commit',side_effect=lambda _,s,__ : s in committed),
                    patch.object(runner,'validate_gpus',side_effect=lambda *x:events.append('fixed')),
                    patch('pq_reuse.reuse_completed',side_effect=reuse),
                    patch.object(runner,'stage_selected',side_effect=stage),
                    patch.object(runner,'validate_capture',side_effect=lambda *x:events.append('capture')),
                    patch.object(runner,'gpu_pool',side_effect=lambda *x:contextlib.nullcontext(None)),
                    patch.object(runner,'plan_ram_work',return_value=resource),
                    patch.object(runner,'gpu_products',side_effect=compute),
                    patch('pq_report.publish',side_effect=publish),contextlib.redirect_stdout(io.StringIO())]:
                    stack.enter_context(mocker)
                choices=([0],[0],['a','b'],[1],[runner.SCHEMES[0]],['fwd'])
                self.assertEqual(runner.run(args,Path(d)/'bf16.tar.zst',{},resource,choices),0)
                work=['stage','capture','compute'] if import_count<len(scopes) else []
                self.assertEqual(events,['fixed','import',*work,'report'])

    def test_fast_vs_reference_and_gate_forwarding(self):
        class Inventory:
            def __init__(self,**kwargs):
                pass
            def __enter__(self):
                return self
            def __exit__(self,*args):
                pass
            def submit(self,*args):
                job=Future()
                job.set_result({'devices':[{'id':0,'name':'V100','total_memory_bytes':16*runner.GIB}]})
                return job

        contract=dict(ranks=1,layers=[0],modules=['m'],collected_steps=[1])
        res=types.SimpleNamespace(cpu_count=8,available_ram_bytes=40*runner.GIB,
                                  available_tmpfs_bytes=30*runner.GIB)
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            root=Path(d)
            for mocker in [patch.object(runner,'BASE',root),patch.object(runner,'locate',return_value=(root/'s',contract)),
                           patch.object(runner,'ProcessPoolExecutor',Inventory),
                           patch.object(runner,'plan_ram_work',return_value=res),patch.object(runner,'apply_thread_limits'),
                           contextlib.redirect_stdout(io.StringIO()),patch.dict('os.environ',{})]:
                stack.enter_context(mocker)
            launch=stack.enter_context(patch.object(runner,'run',return_value=0))
            for args, expected, suffix in [
                (['--device','cuda'],'cuda','_gpu_fast'), (['--device','cuda','--stats-device','cpu'],'cpu','_gpu'),
                ([], 'cpu', '')]:
                self.assertEqual(runner.main(['--root',str(root/'inputs'),*args]),0)
                opts=launch.call_args.args[0]
                self.assertEqual(opts.out,root/('deepseek_bf16_pseudoquant'+suffix))
                self.assertEqual(opts.stats_device,expected)
                if opts.device!='cuda':
                    continue
                def check(cmd,check=False):
                    self.assertEqual(cmd[cmd.index('--stats-device')+1],expected)
                    Path(cmd[cmd.index('--out')+1]).write_text('{"status":"passed"}')
                    return types.SimpleNamespace(returncode=0)
                with patch.object(runner.subprocess,'run',side_effect=check):
                    runner.validate_gpus(opts,TOOL,'cfg')
                val=json.loads((opts.out/'gpu_validation.json').read_text())
                self.assertEqual(val['launcher']['stats_device'],expected)


if __name__=='__main__':
    unittest.main()
