"""Check compact layer checkpoints and merged simulation profiles against known errors."""
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

pkg=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(pkg),str(pkg/'tests')]
from combine_capture_reports import combine
from deepseek_numeric import reader
from deepseek_numeric.pipeline import inventory, process
from deepseek_numeric.sim_temporal import iter_temporal_sources
from deepseek_numeric.simulation import load_charts, profile
from test_batch_replay import ATT, VALUES, fixture


class OnlineOperandTests(unittest.TestCase):
    def test_compact_layer_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,out,work=(Path(tmp)/n for n in ('capture','out','work'))
            work.mkdir()
            layer=out/'layers/layer_00'
            layer.mkdir(parents=True)
            data=fixture(root)
            idx=inventory(root,layer,work,use_contract=True)
            args=SimpleNamespace(layers='0',path_glob='*',raw_only=False,aligned_rows=False,
                require_ids=False,temporal=True,temporal_positions='verified',expected=[1,15],
                retain_temporal_sums=False,lean_report=True,cache_gib=.1,temporal_cache_gib=.1,
                progress_every=1000,chunk_size=64,sample_size=100,seed=42)
            with patch.object(reader,'_load',side_effect=lambda path,src:data[src.read()]):
                self.assertEqual(process(args,idx,root,layer,work,[]),0)
            partition=layer/'report'
            self.assertEqual({p.name for p in partition.iterdir()},
                {'records.jsonl','charts','summary.json','pairing.csv.gz','issues.csv.gz'})
            self.assertFalse((layer/'.state').exists())
            self.assertFalse((layer/'temporal_tensors').exists())
            self.assertEqual(list(work.iterdir()),[])

            merged=out/'report'
            merged.mkdir()
            self.assertEqual(combine(root,out/'layers',out,merged),'success')
            self.assertTrue((merged/'index.html').is_file())
            self.assertTrue((merged/'coverage.csv').is_file())
            self.assertTrue((merged/'metrics.csv').is_file())
            for name in ('pairing','issues'):
                with (merged/(name+'.csv')).open(encoding='utf-8-sig',newline='') as dst, \
                        gzip.open(partition/(name+'.csv.gz'),'rt',encoding='utf-8-sig',newline='') as src:
                    self.assertEqual(list(csv.DictReader(src)),list(csv.DictReader(dst)))
            rows=[json.loads(s) for s in (merged/'records.jsonl').read_text().splitlines()]
            raw=next(r for r in rows if r['kind']=='raw')
            self.assertIn('signed_hist',load_charts(merged,raw))
            series=[r for r in rows if r['kind']=='temporal' and r['role']=='W' and r['component']==ATT]
            self.assertEqual([r['step'] for r in series],[1,15])
            self.assertNotIn('temporal_profile',series[0])
            end=series[-1]
            self.assertEqual(end['temporal_profile'],'sum')
            self.assertIsNone(end['latest_file'])
            self.assertTrue(os.path.samefile(merged/end['chart_js'],partition/end['chart_js']))
            self.assertEqual(end['chart_keys'],['signed_hist'])
            self.assertIn('signed_hist',load_charts(merged,end))
            expected=2*VALUES[:2]
            for k,stat in [('mean',np.mean),('max',np.max),('min',np.min),('std',np.std)]:
                self.assertAlmostEqual(end['metrics'][k],float(stat(expected)),places=6)
                self.assertAlmostEqual(end['metrics']['temporal_sum_'+k],float(stat(expected)),places=6)
            inputs=list(iter_temporal_sources(merged,SimpleNamespace(temporal_value='sum'),
                        matches=lambda row:row['id']==end['id']))
            self.assertEqual(len(inputs),1)
            sim_source=profile(*inputs[0])
            self.assertEqual(sum(sim_source.categories),expected.size)
            self.assertEqual(sim_source.categories[1],int(np.count_nonzero(expected==0)))


if __name__=='__main__':
    unittest.main()
