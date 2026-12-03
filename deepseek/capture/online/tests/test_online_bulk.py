"""End-to-end streamed replay, checkpoint recovery and spawned workers."""
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import bulk_dw
from deepseek_numeric import reader
from test_batch_replay import ATT, MOE, VALUES, fixture, launch, model_expert, read_coverage


@unittest.skipUnless(Path('/dev/shm').is_dir(), 'Linux tmpfs required')
class OnlineBulkTests(unittest.TestCase):
    def test_statistics_only_resume_and_repair(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir='/dev/shm') as ram:
            root, out = Path(tmp)/'capture', Path(tmp)/'out'
            objects = fixture(root)
            self.assertEqual(launch(root, out, ram, objects, '--stats-only'), 0)
            coverage = read_coverage(out)
            self.assertEqual(len(coverage), 3)
            records = [json.loads(s) for s in (out/'report'/'records.jsonl').read_text().splitlines()]
            self.assertEqual({r['role'] for r in records if r['kind']=='raw'}, {'Y', 'dX', 'dW'})
            self.assertTrue(any(r['kind']=='pair' and r['role']=='dW' for r in records))
            for cell in coverage:
                self.assertEqual(cell['status'], 'complete', cell)
                self.assertFalse(cell['signed_sum_file'])
                checkpoint = out/cell['checkpoint']
                with gzip.open(checkpoint, 'rt') as file:
                    data = json.load(file)
                self.assertEqual(data['temporal']['matched_steps'], [1,15])
                self.assertIsNone(data['temporal']['sum_file'])
                if cell['component']==ATT:
                    expected = 6*(VALUES.T @ VALUES)
                else:
                    self.assertEqual(cell['component'], MOE)
                    matrices = [model_expert(int(cell['expert']), step) for step in [1,15]]
                    expected = sum(3*(a.T @ g) for a,g,_ in matrices)
                last, = [r for r in data['records'] if r.get('temporal_profile')=='sum']
                for stat, value in (('mean',expected.mean()), ('rms',np.square(expected).mean()**0.5),
                                    ('min',expected.min()), ('max',expected.max()), ('std',expected.std())):
                    self.assertAlmostEqual(last['metrics']['temporal_sum_'+stat], value, places=4)
                self.assertNotIn('charts', last)
                self.assertTrue((out/'report'/last['chart_js']).is_file())
                self.assertEqual({p.name for p in checkpoint.parent.iterdir()}, {'completion.json','replay.json.gz'})
            self.assertFalse(list(out.rglob('*.npy')))
            self.assertFalse(list(Path(ram).iterdir()))
            args = ['--root',str(root),'--out',str(out),'--work-dir',ram,'--stats-only']
            with patch.object(reader, '_load', side_effect=AssertionError('resume must reuse statistics')):
                self.assertEqual(bulk_dw.main(args), 0)
            chart = out/'report'/next(r['chart_js'] for r in records if r.get('chart_js'))
            original = chart.read_bytes()
            chart.write_bytes(b'broken')
            self.assertEqual(launch(root, out, ram, objects, '--stats-only'), 0)
            self.assertEqual(chart.read_bytes(), original)

    def test_partial_capture_preserves_usable_statistics(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir='/dev/shm') as ram:
            root,out = Path(tmp)/'capture', Path(tmp)/'out'
            objects = fixture(root,missing=True)
            self.assertEqual(launch(root,out,ram,objects,'--stats-only','--components',ATT), 3)
            cell, = read_coverage(out)
            self.assertEqual(cell['status'],'partial')
            self.assertFalse(cell['signed_sum_file'])
            self.assertTrue((out/cell['checkpoint']).is_file())
            rows=[json.loads(s) for s in (out/'report'/'records.jsonl').read_text().splitlines()]
            self.assertTrue(any(r['kind']=='raw' and r['role']=='Y' for r in rows))
            self.assertTrue(all(r['coverage_status']=='partial' for r in rows))

    def test_spawned_workers_return_separate_scope_coverage(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir='/dev/shm') as ram:
            args = SimpleNamespace(out=Path(tmp),work_dir=Path(ram),workers=2,stats_only=True,microbatch=0)
            scopes = [(0,0,ATT),(0,1,ATT)]
            completed = dict(bulk_dw.completed_scopes(args,Path(ram),scopes,[1],'example',set()))
            self.assertEqual(set(completed),set(scopes))
            for scope, rows in completed.items():
                row, = rows
                self.assertEqual(row['rank'], scope[1])
                self.assertEqual(row['status'], 'error')
                self.assertIn('no matching core files', row['reason'])


if __name__=='__main__':
    unittest.main()
