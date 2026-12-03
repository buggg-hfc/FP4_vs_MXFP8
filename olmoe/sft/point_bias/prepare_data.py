"""Build immutable packed uint16 token streams for OLMoE experiments."""
import argparse
import contextlib
import gzip
import hashlib
import io
import itertools
import math
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from urllib.request import Request, urlopen

import numpy as np


MODEL_ID = 'allenai/OLMoE-1B-7B-0924'
MODEL_REV = '6d84c48581ece794365f2b8e9cfb043c68ade9c5'
CORPUS = 'allenai/OLMoE-mix-0924'
CORPUS_REV = '1e44595eaffc7491dfab23947ea4d5a62b33aff3'
MIX_REV = '2a28489529f3415d648518a8a0136bb0bfc5934b'
# Token counts from the official OLMoE Mix dataset card, in millions of tokens.
MIX_MILLIONS = {'dclm': 3_860_000, 'starcoder': 101_000, 'pes2o': 57_200,
                'arxiv': 21_100, 'open-web-math': 12_700, 'algebraic-stack': 12_600, 'wiki': 3_690}
MIX_SUBSET = 'official-seven-component-mix'
DCLM = 'mlfoundations/dclm-baseline-1.0'
DCLM_REV = 'a3b142c183aebe5af344955ae20836eb34dcf69b'
MIX_TOKENIZER = 'allenai/gpt-neox-olmo-dolma-v1_5'
MIX_TOKENIZER_REV = '8571ec72989ee67572049df907dec46cebe92335'
EOS = 50279
VOCAB = 50304
SPLITS = ('train', 'valid')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def records(raw, name, *, include_metadata=False):
    """Upstream component schemas differ. All must expose a text field."""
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
            yield row if include_metadata else row['text']


def dclm_shards(api, revision):
    """Enumerate pinned, canonical shards lazily, in a reproducible order."""
    def entries(folder, pattern):
        rows = api.list_repo_tree(repo_id=DCLM, path_in_repo=folder, repo_type='dataset', revision=revision)
        return sorted(row.path for row in rows if re.fullmatch(pattern, row.path.rsplit('/', 1)[-1]))

    for group in entries(None, r'global-shard_\d+_of_\d+'):
        for local in entries(group, r'local-shard_\d+_of_\d+'):
            yield from entries(local, r'shard_\d+_processed\.jsonl\.zst')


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
        source = recipe['source']
        endpoint = source['endpoint']
        if source['repo'] == DCLM:
            from huggingface_hub import HfApi
            names = dclm_shards(HfApi(endpoint=endpoint), source['revision'])
        else:
            names = (f'data/dclm/dclm-{i:04d}.json.zst' for i in itertools.count())
        # Stream only as many documents as the selected budget needs.
        for name in names:
            url = f"{endpoint}/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
            print(f'Streaming {name}', flush=True)
            visited.append(url)
            request = Request(url, headers={'Accept-Encoding': 'identity', 'User-Agent': 'olmoe-v100-pilot/1'})
            with urlopen(request, timeout=120) as raw:
                yield from records(raw, name)


def tokenizer_recipe(tokenizer, synthetic):
    if synthetic:
        return {'kind': 'synthetic', 'algorithm': 'shake256-32bytes-mod116-plus2-v1', 'eos': 1}
    if tokenizer == MIX_TOKENIZER:
        return {'kind': 'hf', 'repo': MIX_TOKENIZER, 'revision': MIX_TOKENIZER_REV}
    if tokenizer == MODEL_ID:
        return {'kind': 'hf', 'repo': MODEL_ID, 'revision': MODEL_REV}
    directory = Path(tokenizer).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError('Provide a pinned OLMoE tokenizer ID or a local tokenizer directory')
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
    consumed = duplicates = highest_id = 0
    salt = str(recipe['split_seed']).encode() + b'\0'
    with contextlib.ExitStack() as stack:
        # The exact deduplication index can exceed host RAM on large DCLM slices.
        # It is disposable: the packed splits and their manifest are published atomically.
        scratch_db = directory / '.seen.sqlite'
        stack.callback(scratch_db.unlink, missing_ok=True)
        db = stack.enter_context(contextlib.closing(sqlite3.connect(scratch_db)))
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('PRAGMA synchronous=OFF')
        db.execute('PRAGMA cache_size=-32768')
        db.execute('CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID')
        files = {s: stack.enter_context((directory / f'{s}.bin').open('xb')) for s in SPLITS}
        for document in documents:
            text = document.strip()
            if not text:
                continue
            consumed += 1
            digest = hashlib.sha256(salt + text.encode('utf-8')).digest()
            if not db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (digest,)).rowcount:
                duplicates += 1
                continue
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


def mix_quotas(tokens):
    """Hamilton's largest remainder on the seven rounded, published token masses."""
    scale = sum(MIX_MILLIONS.values())
    quotients = {name: divmod(tokens * w, scale) for name, w in MIX_MILLIONS.items()}
    quotas = {name: q for name, (q, _) in quotients.items()}
    for name in sorted(quotas, key=lambda k: (-quotients[k][1], k))[:tokens - sum(quotas.values())]:
        quotas[name] += 1
    return quotas


def mix_shard_name(component, path):
    name = Path(path).name
    if component == 'arxiv':
        # The historical repo also has arxiv-train-* exports with different provenance.
        return bool(re.fullmatch(r'arxiv-\d{4}\.json\.gz', name))
    if component == 'open-web-math':
        return bool(re.fullmatch(r'open-web-math-train-\d{4}\.json\.gz', name))
    if component == 'algebraic-stack':
        return bool(re.fullmatch(r'algebraic-stack-train-\d{4}\.json\.gz', name))
    return name.endswith(('.json.gz', '.jsonl.gz', '.json.zst', '.jsonl.zst'))


def mix_documents(source, component, seed, visited):
    folder = f'data/{component}'
    local = source['kind'] == 'local-mix'
    if local:
        entries = [(item['path'], item['size_bytes']) for item in source['files']
                   if str(Path(item['path']).parent) == folder]
    else:
        from huggingface_hub import HfApi
        api = HfApi(endpoint=source['endpoint'])
        entries = [(f.path, f.size) for f in api.list_repo_tree(
            repo_id=source['repo'], path_in_repo=folder, repo_type='dataset', revision=source['revision'])
                   if mix_shard_name(component, f.path)]
    # Size-weighted sampling without replacement avoids selecting a tiny StarCoder
    # language disproportionately often. Hashes replace process-dependent Python RNG.
    def priority(entry):
        name, size = entry
        h = int.from_bytes(hashlib.sha256(f'{seed}\0{name}'.encode()).digest()[:8], 'big')
        return -math.log((h + 1) / (2**64 + 1)) / max(size, 1), name
    deferred = []
    for first_pass, candidates in ((True, sorted(entries, key=priority)), (False, deferred)):
        for name, size in candidates:
            if local:
                location = str(Path(source['directory']) / name)
                raw = open(location, 'rb')
            else:
                location = f"{source['endpoint']}/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
                raw = urlopen(Request(location, headers={'Accept-Encoding': 'identity'}), timeout=120)
            print(f'Streaming {name}', flush=True)
            visited.append(location)
            with raw, contextlib.closing(records(raw, name, include_metadata=True)) as rows:
                for i, row in enumerate(rows):
                    if component == 'algebraic-stack' and str(row.get('id', '')).lower().startswith('proofpile-arxiv'):
                        # Some publisher shards start with large runs of mislabeled papers.
                        # Try other shards first; revisit this entire shard if more code is needed.
                        if first_pass and i == 0:
                            deferred.append((name, size))
                            break
                        continue
                    yield row['text']


def pack_mix(directory, encode, eos, vocab_size, recipe):
    """Select exact token quotas, then assemble a seeded, document-shuffled token stream."""
    quotas = {s: mix_quotas(recipe[f'{s}_predictions'] + 1) for s in SPLITS}
    weights = recipe['source']['token_masses_millions']
    parts = {c: {'published_tokens_millions': w, 'files_read': [], 'documents_read': 0,
                 **{s: {'packed_ids': 0, 'documents_used': 0, 'truncated_documents': 0} for s in SPLITS}}
             for c, w in weights.items()}
    highest = duplicates = 0
    salt = str(recipe['split_seed']).encode() + b'\0'
    manifest = {'format_version': 1, 'dtype': '<u2', 'eos_token_id': eos, 'synthetic': False,
                'recipe': recipe, 'files': {}, 'components': parts}
    # Store selected documents only. SQLite keeps their shuffle keys and extents on
    # disk, so shuffling does not put the entire corpus or even its IDs into memory.
    with tempfile.TemporaryDirectory(dir=directory) as tmp, contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(sqlite3.connect(Path(tmp) / 'index.sqlite')))
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('PRAGMA synchronous=OFF')
        db.execute('PRAGMA cache_size=-32768')
        db.execute('CREATE TABLE docs (key BLOB PRIMARY KEY, side TEXT, component TEXT, start INTEGER, '
                   'size INTEGER) WITHOUT ROWID')
        tokens = stack.enter_context((Path(tmp) / 'selected.bin').open('w+b'))
        for component, part in parts.items():
            remaining = {s: quotas[s][component] for s in SPLITS}
            with contextlib.closing(mix_documents(recipe['source'], component, recipe['split_seed'],
                                                  part['files_read'])) as docs:
                while any(remaining.values()):
                    text = next(docs, None)
                    if text is None:
                        raise ValueError(f'{component} exhausted; additional packed IDs required: {remaining}')
                    part['documents_read'] += 1
                    canonical = text.strip()
                    if not canonical:
                        continue
                    digest = hashlib.sha256(salt + canonical.encode()).digest()
                    side = 'valid' if int.from_bytes(digest[:8], 'big') % recipe['valid_modulus'] == 0 else 'train'
                    if not remaining[side]:
                        continue
                    order_key = digest[8:] + digest[:8]
                    if db.execute('SELECT 1 FROM docs WHERE key=?', (order_key,)).fetchone():
                        duplicates += 1
                        continue
                    # Preserve raw document whitespace, including code indentation.
                    ids = encode(text)
                    if not ids:
                        continue
                    ids.append(eos)
                    if len(ids) > remaining[side]:
                        # Keep EOS at a truncated document boundary after the global shuffle.
                        ids = ids[:remaining[side] - 1] + [eos]
                        part[side]['truncated_documents'] += 1
                    if min(ids) < 0 or max(ids) >= vocab_size:
                        raise ValueError(f'Invalid OLMoE token ID in {component}')
                    highest = max(highest, max(ids))
                    size = len(ids)
                    db.execute('INSERT INTO docs VALUES (?, ?, ?, ?, ?)',
                               (order_key, side, component, tokens.tell(), size))
                    tokens.write(np.asarray(ids, dtype='<u2').tobytes())
                    remaining[side] -= size
                    part[side]['packed_ids'] += size
                    part[side]['documents_used'] += 1
            print(f"Packed {component}: train={part['train']['packed_ids']:,}, "
                  f"valid={part['valid']['packed_ids']:,} IDs", flush=True)
        tokens.flush()
        for s in SPLITS:
            combined = hashlib.sha256()
            per_component = {c: hashlib.sha256() for c in parts}
            first = None
            with (directory / f'{s}.bin').open('xb') as out:
                rows = db.execute('SELECT component, start, size FROM docs WHERE side=? ORDER BY key', (s,))
                for component, start, size in rows:
                    if first is None:
                        first = component
                    tokens.seek(start)
                    payload = tokens.read(2 * size)
                    if len(payload) != 2 * size:
                        raise IOError('Incomplete prepared token spool')
                    out.write(payload)
                    combined.update(payload)
                    per_component[component].update(payload)
                out.flush()
                os.fsync(out.fileno())
            predictions = recipe[f'{s}_predictions']
            checksum = combined.hexdigest()
            manifest.update({f'{s}_tokens': predictions + 1, f'{s}_predictions': predictions,
                             f'{s}_sha256': checksum})
            manifest['files'][f'{s}.bin'] = {'tokens': predictions + 1, 'sha256': checksum,
                    'documents_used': sum(p[s]['documents_used'] for p in parts.values())}
            for component, part in parts.items():
                part[s]['prediction_targets'] = part[s]['packed_ids'] - int(component == first)
                part[s]['sha256'] = per_component[component].hexdigest()
    manifest.update(max_token_id=highest, input_documents_read=sum(p['documents_read'] for p in parts.values()),
                    duplicate_documents_skipped=duplicates,
                    source_files_read=[f for p in parts.values() for f in p['files_read']])
    return manifest


def mix_source(args):
    source = {'kind': 'hf', 'repo': CORPUS, 'revision': MIX_REV, 'subset': MIX_SUBSET,
              'token_masses_millions': MIX_MILLIONS.copy(),
              'weight_source': f'https://huggingface.co/datasets/{CORPUS}/blob/{MIX_REV}/README.md',
              'quota': 'largest remainder per split, including one initial context ID',
              'order': 'seeded shard permutation weighted by compressed bytes; document hash shuffle',
              'split': 'salted content hash; global dedup; one appended EOS per selected document',
              'arxiv_selection': 'historical arxiv-NNNN.json.gz RedPajama files only',
              'algebraic_selection': 'exclude explicit proofpile-arXiv document IDs, defer shards starting with these IDs',
              'open_web_math_selection': 'open-web-math-train shards, excluding duplicate numeric raw exports'}
    mix_dir = getattr(args, 'mix_dir', None)
    if mix_dir:
        root = Path(mix_dir).expanduser().resolve(strict=True)
        files = []
        for component in MIX_MILLIONS:
            names = sorted(p for p in (root / 'data' / component).glob('*')
                           if p.is_file() and mix_shard_name(component, p.name))
            if not names:
                raise ValueError(f'Missing official {component} shards under {root}/data/{component}')
            for p in names:
                st = p.stat()
                files.append({'path': p.relative_to(root).as_posix(), 'size_bytes': st.st_size, 'mtime_ns': st.st_mtime_ns})
        source.update(kind='local-mix', directory=str(root), files=files)
    else:
        source['endpoint'] = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    return source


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
    catalog = getattr(args, 'source', 'olmoe-dclm')
    if getattr(args, 'mix_dir', None) and (catalog != 'olmoe-mix-0924' or args.synthetic or args.input):
        raise ValueError('--mix-dir requires --source olmoe-mix-0924 and an official dataset snapshot')
    if catalog == 'olmoe-mix-0924' and args.input:
        raise ValueError('Use --mix-dir for the seven-component mixture with named component directories')
    if args.synthetic:
        source = {'kind': 'synthetic'}
    elif args.input:
        files = []
        for name in args.input:
            path = Path(name).expanduser().resolve(strict=True)
            info = path.stat()
            files.append({'path': str(path), 'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns})
        source = {'kind': 'local', 'files': files}
        if catalog == 'dclm-baseline':
            source['declared_corpus'] = DCLM
    elif catalog == 'olmoe-mix-0924':
        source = mix_source(args)
    elif catalog == 'dclm-baseline':
        source = {'kind': 'hf', 'repo': DCLM, 'revision': DCLM_REV,
                  'endpoint': os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/'),
                  'order': 'global, local, then canonical shard filename sorted; source line order'}
    else:
        source = {'kind': 'hf', 'repo': CORPUS, 'revision': CORPUS_REV,
                  'endpoint': os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/'),
                  'subset': 'DCLM component only',
                  'order': 'numeric shard order, then source line order'}
    tokenizer = args.tokenizer or (MIX_TOKENIZER if catalog == 'olmoe-mix-0924' else MODEL_ID)
    recipe = {'source': source, 'tokenizer': tokenizer_recipe(tokenizer, args.synthetic),
              'split_seed': args.seed, 'valid_modulus': args.valid_modulus, 'train_predictions': args.train_tokens,
              'valid_predictions': args.valid_tokens, 'packing_version': 1}
    destination = Path(args.output).expanduser().resolve()
    if destination.exists():
        return check_existing(destination, recipe)
    offline = os.environ.get('HF_HUB_OFFLINE', '').strip().upper() in ('1', 'YES', 'ON', 'TRUE')
    if source['kind'] == 'hf' and offline:
        raise ValueError('HF_HUB_OFFLINE is enabled. Supply a local --mix-dir or --input for your selected source, or run data preparation online.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=destination.name + '.building-', dir=destination.parent))
    try:
        encode, eos, vocab_size, metadata = load_encoder(recipe['tokenizer'])
        if source.get('subset') == MIX_SUBSET:
            manifest = pack_mix(staging, encode, eos, vocab_size, recipe)
        else:
            visited = []
            with contextlib.closing(source_documents(recipe, visited)) as documents:
                manifest = pack_documents(staging, documents, encode, eos, vocab_size, recipe)
            manifest['source_files_read'] = visited
        manifest['tokenizer_metadata'] = metadata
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
    parser.add_argument('--tokenizer', help='Default: pinned official pretraining tokenizer for the full mix, model tokenizer otherwise; or a local copy')
    parser.add_argument('--source', choices=('olmoe-dclm', 'dclm-baseline', 'olmoe-mix-0924'), default='olmoe-dclm',
                        help='OLMoE DCLM component, original DCLM-Baseline, or the official seven-component OLMoE mix')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--mix-dir', help='Offline official seven-component snapshot with data/<component> subdirectories')
    inputs.add_argument('--input', nargs='+', help='Offline JSONL text files, including .gz/.zst, in the desired order')
    inputs.add_argument('--synthetic', action='store_true', help='Generate deterministic small IDs for engineering tests')
    parser.add_argument('--seed', type=int, default=42, help='Content-hash split seed')
    parser.add_argument('--valid-modulus', type=int, default=50, help='One hash bucket in this many goes to validation')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
