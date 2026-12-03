"""Compare histogram-only signed accumulation with a saved reference tensor."""
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import replay_gemm as gemm
import simulate
from deepseek_numeric.rawstats import raw_stats
from deepseek_numeric.sim_temporal import iter_temporal_sources
from test_replay_gemm import arrays, record


def operands(args, steps, issues):
    x, weight, grad = arrays()
    for run in gemm.RUNS:
        for step in sorted(steps):
            slots = defaultdict(list)
            dy = grad if run == 'bf16' else grad + np.array([step, -step], np.float32)
            records = [('W', 'forward', weight), ('A', 'forward', x)]
            if run == 'bf16':
                records += [('dY', 'dgrad_and_wgrad', dy)]
            else:
                records += [('A', 'wgrad', x), ('W', 'dgrad', weight.T),
                            ('dY', 'dgrad', dy), ('dY', 'wgrad', dy.T)]
            for role, usage, data in records:
                metadata = record(run, role, usage, data, evidence={'token_ids':'same'})
                gemm.collect_operand(slots, data, metadata, None, None)
            yield run, step, slots


class OnlineReplayTests(unittest.TestCase):
    def test_summary_matches_materialized_tensor_and_feeds_simulator(self):
        with tempfile.TemporaryDirectory() as td:
            top = Path(td)
            args = SimpleNamespace(out=top/'legacy', work_dir=top/'scratch', steps=[1, 15, 30],
                                   rank=0, layer=1, microbatch=0, component='attn.wq_a',
                                   expert=None, aligned_rows=False, chunk_size=4, sample_size=64,
                                   temporal=True, dw_comparison='training-trajectories')
            with patch.object(gemm, 'read_inputs', side_effect=operands), redirect_stdout(io.StringIO()):
                self.assertEqual(gemm.run_replay(args), 0)
                saved = np.load(args.out/'dW_signed_sum.npy')
                x, _, _ = arrays()
                expected = np.outer(x.sum(axis=0), [46., -46.])
                np.testing.assert_array_equal(saved, expected)
                legacy = json.loads((args.out/'replay.json').read_text())
                args.out = top/'online'
                args.stats_only = args.bulk_compact = True
                self.assertEqual(gemm.run_replay(args), 0)
            self.assertEqual([f.name for f in args.out.iterdir()], ['replay.json'])
            self.assertFalse(list(args.work_dir.iterdir()))
            report = json.loads((args.out/'replay.json').read_text())
            self.assertTrue(report['stats_only'])
            temporal = report['temporal']
            self.assertEqual(temporal['matched_steps'], args.steps)
            self.assertIsNone(temporal['sum_file'])
            self.assertIsNone(temporal['mean_file'])
            self.assertEqual(temporal['full_shape'], list(saved.shape))
            self.assertEqual(temporal['prefixes'], legacy['temporal']['prefixes'])
            self.assertEqual(report['step_results'], legacy['step_results'])
            finals = [r for r in report['records'] if r.get('temporal_profile') == 'sum']
            self.assertEqual(len(finals), 1)
            last, = finals
            self.assertEqual(last['step'], 30)
            target = raw_stats(saved, chunk_size=4, sample_size=64)
            for key, value in target['metrics'].items():
                self.assertEqual(last['metrics'][key], value, key)
            self.assertEqual(last['charts'], target['charts'])
            for row in report['records']:
                self.assertIn('charts', row)
            cli = simulate.cli().parse_args(['--report', str(args.out), '--out', str(top/'sim'),
                                            '--kind', 'temporal', '--roles', 'dW', '--count', '60'])
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(simulate.run(cli), 0)
            manifest = json.loads((cli.out/'manifest.json').read_text())
            self.assertEqual(manifest['outputs'][0]['source_metrics']['numel'], expected.size)
            self.assertIsNone(manifest['outputs'][0]['source']['temporal_source_file'])
            # Public aggregates externalize charts and use report-relative paths.
            folder = top/'aggregate'/'report'
            folder.mkdir(parents=True)
            chart = folder/'hist.js'
            chart.write_text('window.DSN_CHARTS[' + json.dumps(last['id']) + ']=' +
                             json.dumps(last['charts']) + ';')
            public = {k:v for k,v in last.items() if k != 'charts'}
            public.update(temporal_series='test-dw', latest_step=30, chart_js=chart.name)
            (folder/'records.jsonl').write_text(json.dumps(public) + '\n')
            (row, charts), = iter_temporal_sources(folder.parent, cli)
            self.assertEqual(charts, target['charts'])
            self.assertEqual(row['temporal_source_file'], chart.name)


if __name__ == '__main__':
    unittest.main()
