"""The fitter must read each saved final error tensor once and keep its sign."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from deepseek_numeric.sim_temporal import iter_temporal_sources
from deepseek_numeric.temporal import temporal_stats


class SignedTensorSources(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.report = self.root / 'report'
        self.report.mkdir()
        self.args = SimpleNamespace(chunk_size=2, sample_size=10, seed=42, out=self.root / 'sim')
        self.array_file = 'temporal_tensors/one/signed_sum.npy'
        b = np.zeros((2, 2))
        prefixes = temporal_stats([(1, b, np.array([[-1., 0.], [3., np.nan]])),
                                   (30, b, np.array([[-3., 0.], [5., 9.]]))],
                                  work_dir=self.root, save_latest=self.root / self.array_file,
                                  expected_steps=[1, 15, 30], chunk_size=2)
        self.rows = [dict(**r, role='W', id=f"test-{r['step']}", layer=0, run='paired', kind='temporal',
                          latest_file=self.array_file, temporal_series='series-1', latest_step=30)
                     for r in prefixes]
        # A filtered-out series with an unavailable NPY must not be opened.
        self.rows.append({**self.rows[-1], 'id':'other', 'temporal_series':'series-2', 'latest_file':'missing.npy', 'layer':7})
        self.write_records()

    def write_records(self):
        (self.report / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in reversed(self.rows)))

    def test_final_before_filter_and_signed_mean_from_sum(self):
        selected = lambda r: r['layer'] == 0
        self.assertEqual(list(iter_temporal_sources(self.report, self.args, lambda r: selected(r) and r['step']==1)), [])
        (row, charts), = iter_temporal_sources(self.report, self.args, selected)
        self.assertEqual(row['id'], 'test-30')
        self.assertEqual(row['sampled_steps'], [1, 30])
        self.assertEqual(row['temporal_samples'], 2)
        self.assertEqual((row['metrics']['min'], row['metrics']['max']), (-4., 8.))
        self.assertEqual((row['metrics']['nan_count'], row['metrics']['zero_count']), (1, 1))
        self.assertIn('signed_hist', charts)
        self.args.temporal_value = 'mean'
        (mean, _), = iter_temporal_sources(self.root, self.args, selected)
        self.assertEqual((mean['metrics']['min'], mean['metrics']['max']), (-2., 4.))
        self.assertEqual(list(self.args.out.iterdir()), [])

    def test_replay_file_and_saved_mean(self):
        # Replay publishes relative paths beside replay.json and has no JSONL.
        directory = self.root/'dw'
        directory.mkdir()
        np.save(directory/'dW_signed_mean.npy', np.array([[-2., 0.], [4., np.nan]]))
        replay = {'temporal':{'matched_steps':[1, 30], 'sum_file':'dW_signed_sum.npy', 'mean_file':'dW_signed_mean.npy'},
                  'records':[{k:v for k,v in r.items() if k not in ('latest_step','latest_file','temporal_series')}
                             for r in self.rows[:2]]}
        (directory/'replay.json').write_text(json.dumps(replay))
        self.args.temporal_value = 'mean'
        (row, _), = iter_temporal_sources(directory, self.args)
        self.assertEqual(row['temporal_source_file'], 'dW_signed_mean.npy')
        self.assertEqual(row['metrics']['mean'], 2/3)
        self.assertEqual(row['temporal_samples'], 2)
        self.assertFalse(self.args.out.exists())

    def test_shape_mismatch_fails_before_fitting(self):
        self.rows[1]['shape'] = [4]
        self.write_records()
        (row, issue), = iter_temporal_sources(self.report, self.args, lambda r: r['layer']==0)
        self.assertEqual(row['id'], 'test-30')
        self.assertIsInstance(issue, ValueError)
        self.assertIn('dtype or shape', str(issue))

    def test_simulator_multiple_methods_and_partial_reporting(self):
        import simulate
        args = simulate.cli().parse_args(['--report', str(self.report), '--out', str(self.args.out),
                    '--kind','temporal', '--temporal-value','mean', '--roles','W', '--steps','30',
                    '--method','empirical,normal','--count','512','--chunk-size','64'])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            status = simulate.run(args)
        self.assertEqual(status, 2)  # second selected series has no NPY
        manifest = json.loads((args.out / 'manifest.json').read_text())
        self.assertEqual(manifest['matched_sources'], 2)
        self.assertEqual([r['source_id'] for r in manifest['issues']], ['other'])
        self.assertEqual({r['requested_method'] for r in manifest['outputs']}, {'empirical', 'normal'})
        for result in manifest['outputs']:
            self.assertEqual(result['source']['id'], 'test-30')
            self.assertEqual(result['source']['temporal_samples'], 2)
            self.assertEqual(result['source']['sampled_steps'], [1,30])
            self.assertEqual(result['source']['temporal_source_file'], self.array_file)
            self.assertEqual(np.load(args.out / result['path']).shape, (512,))


if __name__ == '__main__':
    unittest.main()
