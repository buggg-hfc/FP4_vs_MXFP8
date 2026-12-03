"""Use byte-split zstd fixtures to exercise the public inventory and analysis CLI."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as dirname:
            folder = Path(dirname)
            data, out = folder/'capture', folder/'results'
            def run(*arguments):
                return subprocess.run([sys.executable,*map(str,arguments)],cwd=ROOT,
                                      capture_output=True,check=True,text=True)
            run('examples/make_demo.py',data)
            run('analyze.py','inventory','--root',data,'--out',out)
            common = ('analyze.py','analyze','--root',data,'--out',out)
            run(*common,'--roles','A','--steps','1','--ranks','0','--layers','0')
            result = out/'report'
            partial = json.loads((result/'summary.json').read_text())
            self.assertGreater(partial['kinds']['raw'],0)
            self.assertNotIn('observed',partial['kinds'])
            # Tiny staging limit exercises the deferred-pair recovery path.
            run(*common,'--cache-gib','0.000010','--temporal','--keep-latest','--expected-steps','1,15')
            final = json.loads((result/'summary.json').read_text())
            self.assertEqual(final['kinds'],dict(raw=61,pair=29,temporal=29,observed=4))
            self.assertEqual(final['pairing'],dict(paired=29,skipped=2))
            records = [json.loads(line) for line in (result/'records.jsonl').read_text().splitlines()]
            packed = next(r for r in records if r.get('representation')=='decoded_mxfp8_bf16')
            self.assertGreater(packed['metrics']['mx_code_count'],0)
            self.assertNotIn('_format_stats',packed)
            pair = next(r for r in records if r.get('estimate_id')==packed['id'])
            self.assertEqual(pair['metrics']['abs_max'],0)
            self.assertTrue(all((result/r['chart_js']).is_file() for r in records if 'chart_js' in r))
            self.assertTrue((result/'index.html').is_file())
            self.assertTrue(all((out/r['latest_file']).is_file() for r in records if r['kind']=='temporal'))
            temporal = [r for r in records if r['kind']=='temporal']
            # Demo inputs change every step. Strict comparison keeps those
            # sequences apart, while dW remains in fixed parameter coordinates.
            self.assertTrue(any(r['role']=='dW' and r['sampled_steps']==[1,15] for r in temporal))
            self.assertTrue(all(len(r['sampled_steps'])==1 for r in temporal if r['role']!='dW'))
            with (result/'coverage.csv').open(encoding='utf-8-sig') as f:
                self.assertEqual(sum(int(s['tensors']) for s in csv.DictReader(f)),61)
            # Force temporal cache misses and use the sparse captured steps.
            run(*common,'--temporal','--temporal-positions','slots','--temporal-cache-gib','0.0000001',
                '--save-temporal-mean','--roles','A,dW','--ranks','0','--layers','0',
                '--components','attn.wq_a','--expected-steps','1,15,30')
            rows=[json.loads(line) for line in (result/'records.jsonl').read_text().splitlines()]
            final=[r for r in rows if r['kind']=='temporal' and r['step']==15]
            self.assertEqual({r['role'] for r in final},{'A','dW'})
            for r in final:
                self.assertEqual(r['sampled_steps'],[1,15])
                self.assertEqual(r['missing_steps'],[30])
                val=np.load(out/r['latest_file'])
                self.assertEqual(list(val.shape),r['shape'])
                np.testing.assert_array_equal(val/2, np.load(out/r['mean_file']))
                self.assertAlmostEqual(float(val.mean()),r['metrics']['temporal_sum_mean'])
