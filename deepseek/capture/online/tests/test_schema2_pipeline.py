"""Compressed Schema 2 release fixture, through the public analysis entry point."""
import csv
import io
import json
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import analyze
import replay_gemm
from deepseek_numeric.capture_index import READER_SHA256

try:
    import torch
except ImportError:
    torch = None


# Exactly representable values in BF16. The FP8 bytes below encode twice these
# values; the constant E8M0 code 127 contributes no additional scale.
VALUES = np.array([[0., 1.], [-1., .5], [-2., 4.]], dtype='<f4')
CODES = {
    'torch.float8_e4m3fn': np.array([[0, 0x40], [0xc0, 0x38], [0xc8, 0x50]], np.uint8),
    'torch.float8_e5m2': np.array([[0, 0x40], [0xc0, 0x3c], [0xc4, 0x48]], np.uint8),
}
FILES = {'weights.pt': ('forward', 'dgrad'), 'activation.pt': ('forward', 'wgrad'),
         'activation_grad.pt': ('dgrad', 'wgrad')}


def blob(values, dtype):
    array = np.ascontiguousarray(values)
    raw = array.view(np.uint8).copy()
    return dict(shape=list(array.shape), stride=[s // array.itemsize for s in array.strides],
                dtype=dtype, element_size=array.itemsize,
                raw=torch.from_numpy(raw) if torch is not None else raw)


def fixture(run, filename, conflicting_sample=False):
    ident = dict(precision=run, step=1, rank=0, layer=0, microbatch=0, module='attn.wq_a')
    events, records = [], []
    roles = FILES[filename] if run == 'mxfp8' else (
        'dgrad_and_wgrad' if filename == 'activation_grad.pt' else 'forward',)
    for index, consumer in enumerate(roles):
        phase = 'forward' if consumer == 'forward' else 'backward'
        record = dict(phase=phase, consumer_role=consumer,
                      call_id=int(phase == 'backward') + (8 if run == 'bf16' else 1), group_list=None)
        if run == 'bf16':
            values = VALUES[:2] if filename == 'weights.pt' else VALUES
            bits = (values.view('<u4') >> 16).astype('<u2')
            record.update(payload=blob(bits, 'torch.bfloat16'), scale=None, provenance=None)
        else:
            dtype = 'torch.float8_e5m2' if filename == 'activation_grad.pt' else 'torch.float8_e4m3fn'
            codes = CODES[dtype][:2] if filename == 'weights.pt' else CODES[dtype]
            scale = np.array([[[127, 255]]] * codes.shape[0], np.uint8)
            # In the uploaded attention schema, backward W and wgrad dY are
            # transposed. The backward activation retains the forward layout.
            transpose = index == 1 and filename != 'activation.pt'
            transform = [1, 0] if transpose else 'reshape_or_identity'
            events.append(dict(id=index, op='npu_dynamic_mx_quant', axis=-1, block_size=32,
                               group_ends=None, payload={'dtype': dtype, 'shape': list(codes.shape)},
                               scale={'dtype': 'torch.uint8', 'shape': list(scale.shape)}))
            record.update(payload=blob(codes.T if transpose else codes, dtype),
                          scale=blob(scale, 'torch.uint8'), scale_encoding='E8M0',
                          provenance=dict(producer_id=index, payload_transform=transform,
                                          scale_transform='reshape_or_identity'))
        records.append(record)
    sample = 's8' if conflicting_sample and run == 'mxfp8' else 's1'
    metadata = {**ident, 'sample_id': sample, 'producer_events': events,
                'schema_version': 2, 'expert_global_ids': []}
    return dict(schema_version=2, identity=ident, metadata=metadata, records=records, routing=[])


def compress(data):
    try:
        import zstandard
    except ImportError:
        return subprocess.run(['zstd', '-q', '-c'], input=data, check=True,
                              stdout=subprocess.PIPE).stdout
    return zstandard.ZstdCompressor().compress(data)


def make_capture(root, *, conflicting_sample=False, missing=None):
    root.mkdir()
    report = {'collection': {r: {'reader_sha256': READER_SHA256} for r in ('bf16', 'mxfp8')},
              'contract': {'precision': ['bf16', 'mxfp8'], 'collected_steps': [1], 'ranks': 1,
                           'layers': [0], 'modules': ['attn.wq_a'], 'core_pt_files': 6}}
    (root / 'FINAL_REPORT.json').write_text(json.dumps(report), encoding='utf-8')
    objects = {}
    for run in ('bf16', 'mxfp8'):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w') as archive:
            for filename in FILES:
                if (run, filename) == missing:
                    continue
                path = f'{run}/module_dump/step_0001/rank_0/layer_00/attn.wq_a/{filename}'
                obj = fixture(run, filename, conflicting_sample and filename == 'activation.pt')
                if torch is not None:
                    serialized = io.BytesIO()
                    torch.save(obj, serialized)
                    data = serialized.getvalue()
                else:
                    # Patch just deserialization when Torch is absent. The stream
                    # still has to supply the bytes of the right actual member.
                    data = path.encode()
                    objects[data] = obj
                member = tarfile.TarInfo(path)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        compressed = compress(buf.getvalue())
        cut = len(compressed) // 2
        for i, part in enumerate((compressed[:cut], compressed[cut:])):
            (root / f'{run}.tar.zst.part{i:04d}').write_bytes(part)
    def load(path, stream):
        data = stream.read()
        if not path.endswith('/' + data.decode()):
            raise ValueError('fixture bytes came from a different member')
        return objects[data]
    return nullcontext() if torch is not None else patch('deepseek_numeric.reader._load', side_effect=load)


class Schema2PipelineTests(unittest.TestCase):
    @staticmethod
    def analyze(root, out, *args):
        argv = ['analyze.py', 'analyze', '--root', str(root), '--out', str(out), *args]
        with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
            return analyze.main()

    def test_release_contract_roles_distributions_and_error_sources(self):
        with TemporaryDirectory() as d:
            root, out = Path(d) / 'capture', Path(d) / 'results'
            with make_capture(root):
                self.assertEqual(self.analyze(root, out, '--require-ids'), 0)
                report = out / 'report'
                summary = json.loads((report / 'summary.json').read_text())
                self.assertEqual((summary['index_mode'], summary['members'], summary['issues']), ('contract', 6, 0))
                self.assertEqual(summary['pairing'], {'paired': 3, 'skipped': 3})
                records = [json.loads(line) for line in (report / 'records.jsonl').read_text().splitlines()]
                raw = {r['id']: r for r in records if r['kind'] == 'raw'}
                pairs = [r for r in records if r['kind'] == 'pair']
                self.assertEqual((len(raw), len(pairs)), (9, 3))
                self.assertEqual({r['role'] for r in pairs}, {'W', 'A', 'dY'})
                for r in raw.values():
                    values = VALUES[:2] if r['role'] == 'W' else VALUES
                    if r['run'] == 'mxfp8':
                        values = values * 2
                    self.assertEqual(r['metrics']['numel'], values.size)
                    self.assertAlmostEqual(r['metrics']['std'], float(np.std(values, dtype=np.float64)))
                    self.assertEqual(r['metrics']['abs_max'], float(np.max(np.abs(values))))
                    if r['run'] == 'mxfp8':
                        self.assertEqual(r['metrics']['mx_code_count'], values.size)
                    self.assertTrue((report / r['chart_js']).is_file())
                for pair in pairs:
                    ref, est = raw[pair['ref_id']], raw[pair['estimate_id']]
                    self.assertEqual((pair['path'], pair['estimate_path']), (ref['path'], est['path']))
                    self.assertEqual((ref['run'], est['run']), ('bf16', 'mxfp8'))
                    self.assertEqual(pair['estimate_consumer_role'], 'dgrad' if ref['role'] == 'dY' else 'forward')
                    self.assertEqual(pair['ref_consumer_role'], 'dgrad_and_wgrad' if ref['role'] == 'dY' else 'forward')
                    ids = (9, 2) if ref['role'] == 'dY' else (8, 1)
                    self.assertEqual((pair['ref_call_id'], pair['estimate_call_id']), ids)
                    values = VALUES[:2] if ref['role'] == 'W' else VALUES
                    self.assertEqual(pair['metrics']['rel_l2'], 1.)
                    self.assertEqual(pair['metrics']['abs_max'], np.max(np.abs(values)))
                    self.assertAlmostEqual(pair['metrics']['abs_mean'], float(np.abs(values).mean(dtype=np.float64)))
                    self.assertAlmostEqual(pair['metrics']['signed_mean'], float(values.mean(dtype=np.float64)))
                with (report / 'pairing.csv').open(encoding='utf-8-sig') as f:
                    skipped = [r for r in csv.DictReader(f) if r['status'] == 'skipped']
                self.assertEqual({(r['role'], json.loads(r['estimate_consumer_roles'])[0]) for r in skipped},
                                 {('W','dgrad'), ('A','wgrad'), ('dY','wgrad')})
                self.assertTrue(all(json.loads(r['bf16_ids']) == [] for r in skipped))
                # A full TAR-header inventory and a filtered second pass reuse the
                # same output directory without reintroducing unselected rows.
                self.assertEqual(self.analyze(root, out, '--scan-inventory', '--roles', 'dY',
                                              '--phases', 'backward'), 0)
                filtered = json.loads((report / 'summary.json').read_text())
                self.assertEqual(filtered['index_mode'], 'inventory')
                self.assertEqual(filtered['members'], 2)
                self.assertEqual(filtered['kinds'], {'raw': 3, 'pair': 1})

    def test_replayed_products_from_both_compressed_runs(self):
        with TemporaryDirectory() as d:
            root, out = Path(d) / 'capture', Path(d) / 'replay'
            args = ['replay_gemm.py', '--root', str(root), '--out', str(out), '--step', '1',
                    '--rank', '0', '--layer', '0', '--component', 'attn.wq_a', '--full',
                    '--dw-comparison', 'training-trajectories']
            with make_capture(root), patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                self.assertEqual(replay_gemm.main(), 0)
            replay = json.loads((out / 'replay.json').read_text())
            w, x, dy = VALUES[:2], VALUES, VALUES
            expected = {'Y': x @ w, 'dX': dy @ w.T, 'dW': x.T @ dy}
            rows = replay['records']
            raw = [r for r in rows if r['kind'] == 'raw']
            self.assertEqual(len(raw), 6)
            self.assertFalse(replay['issues'])
            for r in raw:
                truth = expected[r['role']] * (4 if r['run'] == 'mxfp8' else 1)
                self.assertEqual(r['shape'], list(truth.shape))
                self.assertAlmostEqual(r['metrics']['abs_max'], np.max(np.abs(truth)))
                self.assertAlmostEqual(r['metrics']['mean'], np.mean(truth, dtype=np.float64))
            pair = next(r for r in rows if r['kind'] == 'pair' and r['role'] == 'dW')
            self.assertAlmostEqual(pair['metrics']['rel_l2'], 3.)
            self.assertEqual(replay['pairing']['dW']['token_reduction_counts'], {'bf16': 3, 'mxfp8': 3})

    def test_missing_member_and_explicit_sample_conflict(self):
        with TemporaryDirectory() as d:
            root, out = Path(d) / 'capture', Path(d) / 'results'
            with make_capture(root, conflicting_sample=True, missing=('bf16', 'weights.pt')):
                with self.assertRaisesRegex(ValueError, '5/6'):
                    self.analyze(root, out)
                self.assertEqual(self.analyze(root, out, '--roles', 'A', '--aligned-rows'), 0)
                with (out / 'report' / 'pairing.csv').open(encoding='utf-8-sig') as f:
                    pairs = list(csv.DictReader(f))
                forward = next(r for r in pairs if r['phase'] == 'forward')
                self.assertEqual(forward['status'], 'skipped')
                self.assertIn('冲突', forward['reason'])


if __name__ == '__main__':
    unittest.main()
