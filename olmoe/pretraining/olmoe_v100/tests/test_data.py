import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import prepare_data as data


class DataTests(unittest.TestCase):
    def args(self, dest, **kwargs):
        defaults = dict(output=dest, tokenizer=data.MODEL_ID, input=None, synthetic=True, seed=42,
                        train_tokens=513, valid_tokens=129, valid_modulus=5)
        return argparse.Namespace(**dict(defaults, **kwargs))

    def test_idempotence_corruption_and_repeatability(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = data.prepare(self.args(root / 'first'))
            self.assertEqual(first, data.prepare(self.args(root / 'first')))
            second = data.prepare(self.args(root / 'second'))
            for side in data.SPLITS:
                self.assertEqual(first[f'{side}_sha256'], second[f'{side}_sha256'])
                self.assertEqual(len(np.fromfile(root / 'first' / f'{side}.bin', dtype='<u2')),
                                 first[f'{side}_predictions'] + 1)
            with self.assertRaisesRegex(ValueError, 'Different data recipe'):
                data.prepare(self.args(root / 'first', train_tokens=514))
            (root / 'first' / 'train.bin').write_bytes(b'\0\0')
            with self.assertRaisesRegex(ValueError, 'integrity'):
                data.prepare(self.args(root / 'first'))

    def test_per_document_split_and_eos_and_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / 'data.jsonl.gz'
            docs = [str(i) for i in range(12, 80)]
            with gzip.open(raw, 'wt', encoding='utf-8') as f:
                for doc in docs:
                    for _ in range(2):
                        f.write(json.dumps({'text': doc}) + '\n')
            def encoder(_):
                return lambda s: [int(s)] * 2, 1, 128, {}
            with patch.object(data, 'load_encoder', encoder):
                m = data.prepare(self.args(root / 'output', synthetic=False, input=[raw],
                                           train_tokens=40, valid_tokens=15))
            sets = []
            for side in data.SPLITS:
                ids = np.fromfile(root / 'output' / f'{side}.bin', dtype='<u2').tolist()
                self.assertTrue(all(t == 1 for t in ids[2::3]))
                sets.append(set(ids) - {1})
                for i in sets[-1]:
                    h = hashlib.sha256(f'42\0{i}'.encode()).digest()
                    self.assertEqual(int.from_bytes(h[:8], 'big') % 5 == 0, side == 'valid')
            self.assertTrue(sets[0].isdisjoint(sets[1]))
            self.assertGreater(m['duplicate_documents_skipped'], 0)
            with patch.object(data, 'load_encoder', encoder), self.assertRaisesRegex(ValueError, 'exhausted'):
                data.prepare(self.args(root / 'short', synthetic=False, input=[raw], train_tokens=999))
            self.assertFalse((root / 'short').exists())

    def test_streamed_zstandard_frames(self):
        try:
            import zstandard
        except ImportError:
            self.skipTest('zstandard unavailable')
        compressor = zstandard.ZstdCompressor()
        parts = [compressor.compress(json.dumps({'text': f'doc {i}'}).encode() + b'\n') for i in range(4)]
        result = list(data.records(io.BytesIO(b''.join(parts)), 'remote.json.zst'))
        self.assertEqual(result, [f'doc {i}' for i in range(4)])


if __name__ == '__main__':
    unittest.main()
