import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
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

    def test_pinned_dclm_catalog_selects_canonical_files_lazily(self):
        group1, group2 = 'global-shard_01_of_10', 'global-shard_02_of_10'
        local = f'{group1}/local-shard_0_of_10'
        files = ['shard_00000031_processed_old.jsonl.zst', 'shard_00000001_processed.jsonl.zst',
                 'shard_00000000_processed.jsonl.zst']
        trees = {None: [group2, 'README.md', group1], group1: [local],
                 local: [f'{local}/{name}' for name in files]}
        calls = []
        def tree(repo_id, path_in_repo, repo_type, revision):
            self.assertEqual((repo_id, repo_type, revision), (data.DCLM, 'dataset', data.DCLM_REV))
            calls.append(path_in_repo)
            return [SimpleNamespace(path=p) for p in trees[path_in_repo]]
        names = data.dclm_shards(SimpleNamespace(list_repo_tree=tree), data.DCLM_REV)
        self.assertEqual(next(names), f'{local}/{files[2]}')
        self.assertEqual(next(names), f'{local}/{files[1]}')
        self.assertEqual(calls, [None, group1, local])

    def test_dclm_manifest_and_atomic_retry_without_network(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'packed'
            args = self.args(out, synthetic=False, source='dclm-baseline', tokenizer=data.MODEL_ID)
            def documents(recipe, visited):
                source = recipe['source']
                self.assertEqual((source['repo'], source['revision']), (data.DCLM, data.DCLM_REV))
                visited.append('pinned-shard')
                yield from (str(i) for i in range(300))
            with patch.object(data, 'source_documents', documents), patch.object(
                    data, 'load_encoder', return_value=(lambda text: [int(text)] * 5, data.EOS, data.VOCAB, {})):
                manifest = data.prepare(args)
            self.assertEqual(manifest['eos_token_id'], 50279)
            self.assertEqual(manifest['source_files_read'], ['pinned-shard'])
            self.assertEqual(set(p.name for p in out.iterdir()), {'train.bin', 'valid.bin', 'manifest.json'})
            self.assertEqual(manifest, data.prepare(args))


    def test_mixture_weights_shard_selection_and_fail_closed(self):
        quotas = data.mix_quotas(100_663_297)
        self.assertEqual(sum(quotas.values()), 100_663_297)
        self.assertEqual(set(quotas), {'dclm', 'pes2o', 'starcoder', 'arxiv', 'algebraic-stack', 'wiki', 'open-web-math'})
        for k, n in quotas.items():
            self.assertLess(abs(n - 100_663_297 * data.MIX_MILLIONS[k] / sum(data.MIX_MILLIONS.values())), 1)
        self.assertTrue(data.mix_shard_name('arxiv', 'arxiv-0000.json.gz'))
        self.assertFalse(data.mix_shard_name('arxiv', 'arxiv-train-0000.json.gz'))
        self.assertTrue(data.mix_shard_name('open-web-math', 'open-web-math-train-0000.json.gz'))
        self.assertFalse(data.mix_shard_name('open-web-math', '041.jsonl.gz'))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'out'
            args = self.args(out, synthetic=False, source='olmoe-mix-0924', input=['untagged.jsonl'])
            with self.assertRaisesRegex(ValueError, 'mix-dir'):
                data.prepare(args)
            args.input, args.mix_dir = None, temp
            with self.assertRaisesRegex(ValueError, 'Missing official'):
                data.prepare(args)
            self.assertFalse(out.exists())

    def test_local_seven_component_mix_hashes_shuffle_and_repeatability(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            docs = {}
            for c, component in enumerate(data.MIX_MILLIONS):
                folder = base / 'mirror' / 'data' / component
                folder.mkdir(parents=True)
                prefix = component + ('-train' if component in ('algebraic-stack', 'open-web-math') else '')
                with gzip.open(folder / f'{prefix}-0000.json.gz', 'wt') as f:
                    for i in range(400):
                        token = 10 + 500 * c + i
                        docs[token] = component
                        f.write(json.dumps({'id': str(i), 'text': f'{token}'}) + '\n')
                    if component == 'algebraic-stack':
                        f.write(json.dumps({'id': 'proofpile-arXiv_065-3', 'text': 'forbidden'}) + '\n')
            def encoder(text):
                return [int(text)] * 60
            args = self.args(base / 'out', synthetic=False, source='olmoe-mix-0924', mix_dir=base / 'mirror',
                             train_tokens=8192, valid_tokens=6000, valid_modulus=2)
            with patch.object(data, 'load_encoder', return_value=(encoder, data.EOS, data.VOCAB, {})):
                m = data.prepare(args)
                args.output = base / 'duplicate'
                other = data.prepare(args)
                self.assertEqual(m, other)
            self.assertEqual(m['recipe']['source']['revision'], data.MIX_REV)
            split_ids = []
            for side in data.SPLITS:
                tokens = np.fromfile(base / 'out' / f'{side}.bin', dtype='<u2')
                self.assertEqual(tokens[-1], data.EOS)
                content_ids = set(tokens.tolist()) - {data.EOS}
                split_ids.append(content_ids)
                self.assertEqual({docs[n] for n in content_ids}, set(data.MIX_MILLIONS))
                self.assertEqual(m[f'{side}_sha256'], hashlib.sha256(tokens.tobytes()).hexdigest())
                manifest = m['components']
                self.assertEqual(sum(rec[side]['prediction_targets'] for rec in manifest.values()), len(tokens) - 1)
                self.assertEqual({c: rec[side]['packed_ids'] for c, rec in manifest.items()},
                                 data.mix_quotas(len(tokens)))
                # Reconstruct component digests from the shuffled documents.
                expected = {c: hashlib.sha256() for c in manifest}
                start = 0
                for i, item in enumerate(tokens):
                    if item == data.EOS:
                        self.assertLess(start, i)  # each fixture quota is big enough for content
                        expected[docs[int(tokens[start])]].update(tokens[start:i + 1].tobytes())
                        start = i + 1
                for c in expected:
                    self.assertEqual(expected[c].hexdigest(), manifest[c][side]['sha256'])
            self.assertTrue(split_ids[0].isdisjoint(split_ids[1]))


if __name__ == '__main__':
    unittest.main()
