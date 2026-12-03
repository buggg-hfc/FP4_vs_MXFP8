from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import unittest
import json

import numpy as np
tool=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(tool))
from deepseek_numeric.pipeline import csv_table, write_text, js


class Combined(unittest.TestCase):
    def test_merge_and_failure(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/'out'
            capture=root/'capture'
            doc={'contract':{'layers':[0,1],'core_pt_files':4},
                 'accuracy':{'steps':2,'per_step_relative_error_pct':[1.,2.],
                             'mean_absolute_relative_loss_error_pct':1.5,'threshold_pct':.5}}
            write_text(capture/'FINAL_REPORT.json',js(doc))
            write_text(capture/'accuracy_result.json',js(doc['accuracy']))
            for i in (0,1):
                report=out/f'layers/layer_{i:02}/report'
                chart=f'charts/a{i}.js'
                write_text(report/chart,f'window.DSN_CHARTS["a{i}"]={{}};')
                ay=report.parent/'latest.npy'
                np.save(ay,np.ones(4))
                rec=[dict(id=f'a{i}',kind='raw',run='bf16',role='W',layer=i,step=1,
                          shape=[4],chart_js=chart,metrics={'n':4})]
                rec.append({**rec[0],'kind':'temporal','id':f't{i}','latest_file':'latest.npy' if i==0 else None,'metrics':{}})
                del rec[-1]['chart_js']
                write_text(report/'records.jsonl',''.join(js(r)+'\n' for r in rec))
                write_text(report/'summary.json',js(dict(filters={'layer':[str(i)]},status='success',
                          members=2,candidate_members=2,kinds={'raw':1,'temporal':1})))
                csv_table(report/'pairing.csv',[{'layer':i,'status':'skipped'}],('layer','status'))
                csv_table(report/'issues.csv',[],('reason',))
            args=[sys.executable,str(tool/'combine_capture_reports.py'),'--out',str(out),'--layers-dir',str(out/'layers'),'--capture-root',str(capture)]
            def call(code=0):
                result=subprocess.run(args,capture_output=True,text=True)
                self.assertEqual(result.returncode,code,result.stdout+result.stderr)
            call()
            r=out/'report'
            self.assertEqual(json.loads((r/'summary.json').read_text())['kinds'],dict(raw=2,temporal=2,observed=3))
            self.assertTrue(os.path.samefile(r/'charts/a1.js',out/'layers/layer_01/report/charts/a1.js'))
            rec=[json.loads(s) for s in (r/'records.jsonl').read_text().splitlines()]
            self.assertEqual(rec[1]['latest_file'],'layers/layer_00/latest.npy')
            self.assertIsNone(rec[3]['latest_file'])
            self.assertTrue((r/'index.html').is_file())
            call()
            q=out/'layers/layer_01/report'
            s=json.loads((q/'summary.json').read_text())
            write_text(q/'summary.json',js({**s,'status':'partial','members':1}))
            call(3)
            self.assertEqual(json.loads((r/'summary.json').read_text())['layer_status']['1'],'partial')
            (q/'records.jsonl').write_text((q/'records.jsonl').read_text().replace('"id":"a1"','"id":"a0"'))
            call(1)
            self.assertEqual(json.loads((r/'summary.json').read_text())['status'],'failed')


if __name__ == '__main__':
    unittest.main()
