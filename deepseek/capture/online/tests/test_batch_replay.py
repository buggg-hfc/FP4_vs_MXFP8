"""Offline end-to-end acceptance of the optional public full-population dW driver."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

pkg = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pkg), str(pkg / 'tests')]
import bulk_dw
from deepseek_numeric import reader
from deepseek_numeric.capture_index import READER_SHA256
from test_schema2_reader import record
from test_schema2_pipeline import fixture as dense, compress, VALUES, FILES

ATT = 'attn.wq_a'
MOE = 'ffn.experts.down_proj'


def model_expert(eid, step):
    off = 1 if eid == 42 else 3
    x = np.array([[off, 0], [2, 1], [0, step]], dtype=np.float32)
    dy = np.array([[0, 1, 2], [off, 3, -1], [1, 2, 0]], dtype=np.float32)
    w = np.ones((2,3), np.float32) * off
    return x, dy, w


def expert(r, i, file):
    # Source slots are deliberately reordered across precision runs.
    ids = [42,9] if r == 'bf16' else [9,42]
    a, g, w = zip(*(model_expert(eid, i) for eid in ids))
    factor = 2 if r == 'mxfp8' else 1
    a, g = np.concatenate(a, axis=0) * factor, np.concatenate(g, axis=0) * factor
    w = np.stack(w)
    ends = [3,6]
    records = {
        'weights.pt': [record(w,'forward',ends),record(w.transpose(0,2,1),'dgrad',ends)],
        'activation.pt': [record(a,'forward',ends),record(a.T,'wgrad',ends)],
        'activation_grad.pt': [record(g,'dgrad',ends),record(g,'wgrad',ends)]}[file]
    ident = dict(precision=r, module=MOE, step=i, rank=0, layer=0, microbatch=0)
    return dict(identity=ident, schema_version=2, routing=[], records=records,
                metadata=dict(**ident, producer_events=[], schema_version=2, expert_global_ids=ids))


def fixture(root, missing=False):
    root.mkdir()
    contract = dict(precision=['bf16','mxfp8'], collected_steps=[1,15], ranks=1, layers=[0],
                    modules=[ATT, MOE], microbatch=0, core_pt_files=24)
    report = {'contract':contract, 'collection': {r: {'reader_sha256': READER_SHA256} for r in ('bf16','mxfp8')}}
    (root/'FINAL_REPORT.json').write_text(json.dumps(report))
    objects = {}
    for r in ('bf16','mxfp8'):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf,mode='w') as tar:
            for s in (1,15):
                for m in (MOE,ATT):
                    for f in FILES:
                        if missing and (r,s,m,f)==('bf16',15,ATT,'weights.pt'):
                            continue
                        o = expert(r,s,f) if m==MOE else dense(r,f)
                        o['identity']['step'] = o['metadata']['step'] = s
                        key = f'{r}/module_dump/step_{s:04}/rank_0/layer_00/{m}/{f}'
                        tok = hashlib.sha256(key.encode()).hexdigest().encode()
                        objects[tok] = o
                        ti = tarfile.TarInfo(key); ti.size=len(tok);tar.addfile(ti,io.BytesIO(tok))
        data=compress(buf.getvalue())
        for n,b in enumerate([data[:len(data)//2],data[len(data)//2:]]):
            (root / f'{r}.tar.zst.part{n:04d}').write_bytes(b)
    return objects


def read_coverage(out):
    with (out/'coverage.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def launch(root, out, work, objects, *other):
    def read(path, f):
        return objects[f.read()]
    args = ['--root',str(root),'--out',str(out),'--work-dir',str(work),'--full',*other]
    with contextlib.ExitStack() as stack:
        if hasattr(bulk_dw,'_load'):
            stack.enter_context(patch.object(bulk_dw,'_load',side_effect=read))
        stack.enter_context(patch.object(reader,'_load',side_effect=read))
        return bulk_dw.main(args)


class BulkAcceptance(unittest.TestCase):
    def test_all_scopes_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,out,work=(Path(tmp)/x for x in ('cap','out','work'))
            objs=fixture(root)
            self.assertEqual(launch(root,out,work,objs),0)
            cov = read_coverage(out)
            self.assertEqual(len(cov),3,cov)
            self.assertEqual({(r['component'],r['expert']) for r in cov if r['component']==MOE},
                             {(MOE,'9'),(MOE,'42')})
            for r in cov:
                self.assertEqual(r['status'],'complete',r)
                self.assertEqual(json.loads(r['matched_steps']),[1,15],r)
                path = out / r['signed_sum_file']
                tensor = np.load(path)
                self.assertEqual(tensor.dtype,np.float64)
                if r['component'] == ATT:
                    truth=6*(VALUES.T @ VALUES)
                else:
                    def expected(step):
                        a,g,_=model_expert(int(r['expert']),step)
                        return 3*(a.T @ g)
                    truth=expected(1)+expected(15)
                np.testing.assert_array_equal(tensor,truth)
            selected = out / cov[0]['signed_sum_file']
            orig = selected.read_bytes()
            # A torn output must not count as a completed group on rerun.
            selected.write_bytes(orig[:min(100,len(orig)//2)])
            self.assertEqual(launch(root,out,work,objs),0)
            self.assertEqual(selected.read_bytes(),orig)
            self.assertEqual(json.loads((out/'summary.json').read_text())['status'],'complete')

    def test_full_driver_merges_and_validates(self):
        import run_full_analysis as all_run
        with tempfile.TemporaryDirectory() as tmp:
            root,work=(Path(tmp)/x for x in ('cap','work'))
            objects=fixture(root)
            def reader_call(path, src):
                return objects[src.read()]
            for keep in (False,True):
                with self.subTest(keep=keep):
                    out=Path(tmp)/f'result_{int(keep)}'
                    argv=['--root',str(root),'--out',str(out),'--work-dir',str(work)]
                    if keep: argv.append('--keep-operand-sums')
                    with patch.object(reader,'_load',side_effect=reader_call):
                        self.assertEqual(all_run.main(argv),0)
                    top=json.loads((out/'summary.json').read_text())
                    self.assertEqual(top['status'],'success')
                    rows=[json.loads(s) for s in (out/'operands/report/records.jsonl').read_text().splitlines()]
                    self.assertEqual({r['run'] for r in rows if r['kind']=='raw'},{'bf16','mxfp8'})
                    self.assertEqual({r['expert'] for r in rows if r.get('component')==MOE and r['kind']=='raw'},{9,42})
                    temporal=[r for r in rows if r['kind']=='temporal']
                    self.assertTrue(any(r['role']=='W' for r in temporal))
                    self.assertTrue(all(bool(r.get('latest_file'))==keep for r in temporal),temporal)
                    if keep:
                        self.assertTrue(all((out/'operands'/r['latest_file']).is_file() for r in temporal))
                    cov=read_coverage(out/'dw_all')
                    self.assertEqual(len(cov),3,cov)
                    self.assertEqual({r['status'] for r in cov},{'complete'})
                    # No Torch dispatch or raw data decoding should be necessary to resume a completed slice.
                    with patch.object(reader,'_load',side_effect=AssertionError('should reuse completed tensors')):
                        self.assertEqual(all_run.main(argv),0)

    def test_missing_step_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,out,work=(Path(tmp)/x for x in ('cap','out','work'))
            objs=fixture(root,missing=True)
            self.assertNotEqual(launch(root,out,work,objs,'--components', ATT),0)
            cov = read_coverage(out)
            self.assertEqual(len(cov),1)
            self.assertNotEqual(cov[0]['status'],'complete')
            self.assertEqual(json.loads((out/'summary.json').read_text())['status'],'partial')


if __name__ == '__main__':
    unittest.main()
