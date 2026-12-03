"""Build immutable packed uint16 token streams for the OLMoE V100 experiment."""
import argparse
import contextlib
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

import numpy as np


MODEL_ID = 'allenai/OLMoE-1B-7B-0924'
MODEL_REV = '6d84c48581ece794365f2b8e9cfb043c68ade9c5'
CORPUS = 'allenai/OLMoE-mix-0924'
CORPUS_REV = '1e44595eaffc7491dfab23947ea4d5a62b33aff3'
EOS = 50279
VOCAB = 50304
SPLITS = ('train', 'valid')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records(raw, name):
    """Read only the `text` field; upstream component schemas can differ."""
    with contextlib.ExitStack() as stack:
        if name.endswith('.zst') or name.endswith('.zstd'):
            import zstandard
            raw = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True))
        elif name.endswith('.gz'):
            raw = stack.enter_context(gzip.GzipFile(fileobj=raw))
        lines = stack.enter_context(io.TextIOWrapper(raw, encoding='utf-8'))
        for lineno, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f'{name}:{lineno}: invalid JSON') from exc
            if not isinstance(row, dict) or not isinstance(row.get('text'), str):
                raise ValueError(f'{name}:{lineno}: expected a string in the text field')
            yield row['text']


def source_documents(recipe, visited):
    mode = recipe['source']['kind']
    if mode == 'synthetic':
        for i in itertools.count():
            yield f'engineering smoke document {i}'
    elif mode == 'local':
        for item in recipe['source']['files']:
            path = Path(item['path'])
            visited.append(str(path))
            with path.open('rb') as raw:
                yield from records(raw, path.name)
    else:
        # Each official DCLM shard is several GB compressed. A streamed GET stops
        # at the token budget; hf_hub_download would cache the entire shard first.
        for index in itertools.count():
            name = f'data/dclm/dclm-{index:04d}.json.zst'
            endpoint = recipe['source']['endpoint']
            url = f'{endpoint}/datasets/{CORPUS}/resolve/{CORPUS_REV}/{name}'
            print(f'Streaming {name}', flush=True)
            visited.append(url)
            request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'olmoe-v100-pilot/1'})
            with urlopen(request, timeout=120) as raw:
                yield from records(raw, name)


def tokenizer_recipe(tokenizer, synthetic):
    if synthetic:
        return {'kind': 'synthetic', 'algorithm': 'shake256-32bytes-mod116-plus2-v1', 'eos': 1}
    if tokenizer == MODEL_ID:
        return {'kind': 'hf', 'repo': MODEL_ID, 'revision': MODEL_REV}
    directory = Path(tokenizer).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f'--tokenizer must be {MODEL_ID} or a local tokenizer directory')
    # Identify only tokenizer files, never the multi-GB pretrained weights.
    names = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json',
             'vocab.json', 'merges.txt', 'config.json')
    files = {name: file_hash(directory / name) for name in names if (directory / name).is_file()}
    return {'kind': 'local', 'path': str(directory), 'files_sha256': files}


def load_encoder(recipe):
    if recipe['kind'] == 'synthetic':
        def encode_synthetic(text):
            return [2 + n % 116 for n in hashlib.shake_256(text.encode()).digest(32)]
        return encode_synthetic, 1, VOCAB, {'algorithm': recipe['algorithm']}
    from transformers import AutoTokenizer
    if recipe['kind'] == 'local':
        tok = AutoTokenizer.from_pretrained(recipe['path'], use_fast=True, local_files_only=True, trust_remote_code=False)
    else:
        tok = AutoTokenizer.from_pretrained(recipe['repo'], use_fast=True, revision=recipe['revision'], trust_remote_code=False)
    if not tok.is_fast or tok.eos_token_id != EOS or len(tok) > VOCAB:
        raise ValueError('Expected the fast OLMoE-0924 tokenizer (EOS 50279, IDs within a 50304-way head).')
    tokenizer_sha = hashlib.sha256(tok.backend_tokenizer.to_str().encode('utf-8')).hexdigest()
    def encode(text):
        return tok.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    return encode, EOS, VOCAB, {'backend_tokenizer_sha256': tokenizer_sha, 'tokenizer_size': len(tok)}


def pack_documents(directory, documents, encode, eos, vocab_size, recipe):
    # The final extra ID supplies the shifted label for the last training block.
    remaining = {split: recipe[f'{split}_predictions'] + 1 for split in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)
    truncated = dict.fromkeys(SPLITS, False)
    hashes = {split: hashlib.sha256() for split in SPLITS}
    seen = set()
    consumed = duplicates = highest_id = 0
    salt = str(recipe['split_seed']).encode() + b'\0'
    with contextlib.ExitStack() as stack:
        files = {s: stack.enter_context((directory / f'{s}.bin').open('xb')) for s in SPLITS}
        for document in documents:
            text = document.strip()
            if not text:
                continue
            consumed += 1
            digest = hashlib.sha256(salt + text.encode('utf-8')).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            split = 'valid' if int.from_bytes(digest[:8], 'big') % recipe['valid_modulus'] == 0 else 'train'
            if not remaining[split]:
                continue
            ids = encode(text)
            if not ids:
                continue
            ids = ids + [eos]
            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError(f'Token outside model vocabulary in source document {consumed}')
            if len(ids) > remaining[split]:
                ids = ids[:remaining[split]]
                truncated[split] = True
            highest_id = max(highest_id, max(ids))
            raw = np.asarray(ids, dtype='<u2').tobytes()
            files[split].write(raw)
            hashes[split].update(raw)
            remaining[split] -= len(ids)
            counts[split] += 1
            if consumed % 5000 == 0:
                print(f'Documents read {consumed:,}; remaining raw token IDs {remaining}', flush=True)
            if not any(remaining.values()):
                break
        if any(remaining.values()):
            raise ValueError(f'Input exhausted before both split budgets were met. Raw IDs still needed: {remaining}')
        for file in files.values():
            file.flush()
            os.fsync(file.fileno())
    result = {'format_version': 1, 'dtype': '<u2', 'max_token_id': highest_id,
              'eos_token_id': eos, 'synthetic': recipe['source']['kind'] == 'synthetic',
              'input_documents_read': consumed, 'duplicate_documents_skipped': duplicates,
              'recipe': recipe, 'files': {}}
    for split in SPLITS:
        num_predictions = recipe[f'{split}_predictions']
        checksum = hashes[split].hexdigest()
        result.update({f'{split}_tokens': num_predictions + 1, f'{split}_predictions': num_predictions,
                       f'{split}_sha256': checksum})
        result['files'][f'{split}.bin'] = {'tokens': num_predictions + 1, 'sha256': checksum,
                                           'documents_used': counts[split], 'last_document_truncated': truncated[split]}
    return result


def check_existing(directory, recipe):
    path = directory / 'manifest.json'
    if not path.is_file():
        raise ValueError(f'{directory} exists without a complete data manifest; choose a new output directory.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['recipe'] != recipe:
        raise ValueError(f'Different data recipe already exists at {directory}; choose a new output directory.')
    for split in SPLITS:
        path = directory / f'{split}.bin'
        if path.stat().st_size != 2 * manifest[f'{split}_tokens'] or file_hash(path) != manifest[f'{split}_sha256']:
            raise ValueError(f'Data integrity check failed: {path}')
    print(f'Already prepared and verified: {directory}', flush=True)
    return manifest


def prepare(args):
    if min(args.train_tokens, args.valid_tokens) < 1 or args.valid_modulus < 2:
        raise ValueError('Positive train/validation budgets and --valid-modulus >= 2 are required.')
    if args.synthetic:
        source = {'kind': 'synthetic'}
    elif args.input:
        files = []
        for name in args.input:
            path = Path(name).expanduser().resolve(strict=True)
            info = path.stat()
            files.append({'path': str(path), 'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns})
        source = {'kind': 'local', 'files': files}
    else:
        source = {'kind': 'hf', 'repo': CORPUS, 'revision': CORPUS_REV,
                  'endpoint': os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/'),
                  'subset': 'DCLM component only',
                  'order': 'numeric shard order, then source line order'}
    recipe = {'source': source, 'tokenizer': tokenizer_recipe(args.tokenizer, args.synthetic),
              'split_seed': args.seed, 'valid_modulus': args.valid_modulus, 'train_predictions': args.train_tokens,
              'valid_predictions': args.valid_tokens, 'packing_version': 1}
    destination = Path(args.output).expanduser().resolve()
    if destination.exists():
        return check_existing(destination, recipe)
    offline = os.environ.get('HF_HUB_OFFLINE', '').strip().upper() in ('1', 'YES', 'ON', 'TRUE')
    if source['kind'] == 'hf' and offline:
        raise ValueError('HF_HUB_OFFLINE is enabled. Use --input with local JSONL shards or run data preparation online.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + '.building-', dir=destination.parent))
    try:
        encode, eos, vocab_size, metadata = load_encoder(recipe['tokenizer'])
        visited = []
        with contextlib.closing(source_documents(recipe, visited)) as documents:
            manifest = pack_documents(staging, documents, encode, eos, vocab_size, recipe)
        manifest.update(tokenizer_metadata=metadata, source_files_read=visited)
        with (staging / 'manifest.json').open('x', encoding='utf-8') as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        try:
            staging.rename(destination)
        except OSError:
            if destination.exists():
                return check_existing(destination, recipe)
            raise
        print(f'Prepared {destination}: {args.train_tokens:,} training and {args.valid_tokens:,} validation prediction targets.', flush=True)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='New directory for train.bin, valid.bin, manifest.json')
    parser.add_argument('--train-tokens', type=int, default=8_388_608, help='Training prediction targets (plus one stored ID)')
    parser.add_argument('--valid-tokens', type=int, default=131_072, help='Validation prediction targets (plus one stored ID)')
    parser.add_argument('--tokenizer', default=MODEL_ID, help='Pinned official tokenizer or local copy')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--input', nargs='+', help='Offline JSONL text files, including .gz/.zst, in the desired order')
    inputs.add_argument('--synthetic', action='store_true', help='Generate deterministic small IDs for engineering tests')
    parser.add_argument('--seed', type=int, default=42, help='Content-hash split seed')
    parser.add_argument('--valid-modulus', type=int, default=50, help='One hash bucket in this many goes to validation')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
