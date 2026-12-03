"""Analyze the A and dA members of the DSV41 smoke dump on CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
import time
import zipfile
from pathlib import Path

from dump_archives import iter_members, materialize


META_FIELDS = ['id', 'step', 'rank', 'layer', 'role', 'key', 'shape', 'dtype', 'source_dtype', 'conversion', 'scale_key', 'scale_dtype', 'scale_shape', 'quant_axis', 'element_format', 'scale_format', 'scale_layout', 'channel_axis', 'archive', 'member']


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='Directory containing smoke_step....zip and sidecar JSON files')
    p.add_argument('--out', type=Path, default=Path('dsv_outlier_results'))
    p.add_argument('--steps', help='Actual step numbers, e.g. 0 or 1,2. By default discover the steps from archive and receipt names.')
    for flag, default in [('ranks', '0-7'), ('layers', '0-9')]:
        p.add_argument('--' + flag, default=default, help='Comma-separated indices/ranges, e.g. 0,2-5')
    p.add_argument('--roles', default='A,dA', help='A,dA (default), A or dA')
    p.add_argument('--channel-axis', type=int, default=-1, help='Channel axis used for row/channel and 32-element grouping diagnostics')
    p.add_argument('--schema', type=Path, help='JSON file with explicit payload/scale mappings when source encoding is ambiguous')
    p.add_argument('--key', help='Only analyze matching internal tensor keys (regular expression); root tensor key is empty')
    p.add_argument('--top-k', type=int, default=20, help='Maximum number of rows, channels and peaks retained per tensor')
    p.add_argument('--chunk-elements', type=int, default=524288)
    p.add_argument('--inventory', action='store_true', help='List ZIP metadata without loading any .pt files')
    return p


def index_list(text):
    out = set()
    for part in text.split(','):
        m = re.fullmatch(r'\s*(\d+)(?:-(\d+))?\s*', part)
        if not m or (m[2] and int(m[1]) > int(m[2])):
            raise ValueError(f'Invalid index range: {part!r}')
        out.update(range(int(m[1]), int(m[2] or m[1]) + 1))
    return sorted(out)


def archive_steps(root):
    result = set()
    for path in root.glob('smoke_step*_rank*'):
        match = re.fullmatch(r'smoke_step(\d+)_rank\d+\.(?:zip|json)', path.name, re.I)
        if match:
            result.add(int(match[1]))
    if root.name.lower() == 'dsv41_flash_a5_mxfp8_step1_step2':
        result.update((1, 2))
    return sorted(result) or [1, 2]


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    tmp.replace(path)


def csv_table(path, rows, first=()):
    columns = list(dict.fromkeys([*first, *(key for row in rows for key in row)]))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, tuple, list)) else v for k, v in row.items()})


def inventory(root, steps, ranks, layers, roles):
    have = {}
    issues = []
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f'Dump directory not found: {root}')
    for step, rank in itertools.product(steps, ranks):
        archive = root / f'smoke_step{step:04d}_rank{rank}.zip'
        if not archive.is_file():
            issues.append(dict(archive=archive.name, reason='Missing ZIP'))
            continue
        try:
            for member in iter_members(archive):
                if member.layer in layers and member.role in roles:
                    ident = (step, rank, member.layer, member.role)
                    if ident in have:
                        raise ValueError(f'Duplicate member identity: {ident}')
                    have[ident] = member
        except (ValueError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
            # Resolve this archive as a unit if its directory/sidecar is invalid.
            have = {k: v for k, v in have.items() if k[:2] != (step, rank)}
            issues.append(dict(archive=archive.name, reason=str(exc)))
            continue
        for layer, role in itertools.product(layers, roles):
            if (step, rank, layer, role) not in have:
                issues.append(dict(archive=archive.name, member=f'layer_{layer:02d} {role}', reason='Missing target member'))
    return [have[key] for key in sorted(have)], issues


def analyze_file(path, member, args, key_filter):
    from mx_decode import make_signal_source
    from outlier_stats import analyze
    from signal_paths import plan_sources
    from tensor_io import open_checkpoint

    entries, leaves, issues = [], [], []
    ident = f's{member.step:04d}_r{member.rank}_l{member.layer:02d}_{member.role}'
    with open_checkpoint(path) as (sources, embedded):
        meta = {'layer_meta':member.meta, 'checkpoint_meta':embedded}
        plans, skipped, problems = plan_sources(sources, meta, member.role, args.rules)
        selected = {payload.key:(payload,scale,opts) for payload,scale,opts in plans}
        for i, src in enumerate(sources):
            info = dict(id=f'{ident}_{i}', step=member.step, rank=member.rank, layer=member.layer,
                        role=member.role, name=member.name + (f'/{src.key}' if src.key else ''), key=src.key,
                        shape=list(src.shape), source_dtype=src.dtype, archive=member.archive.name, member=member.member)
            if key_filter and not key_filter.search(src.key):
                leaves.append({**info, 'status':'skipped','reason':'Excluded by --key'})
                continue
            if src.key in problems:
                reason = problems[src.key]
                issues.append(dict(archive=info['archive'], member=member.member,key=src.key,reason=reason))
                leaves.append({**info, 'status':'error','reason':reason})
                continue
            if src.key not in selected:
                leaves.append({**info, 'status':'skipped', 'reason':skipped.get(src.key,'Auxiliary leaf')})
                continue
            payload, scale, opts = selected[src.key]
            try:
                signal = make_signal_source(payload, scale, **opts)
                info.update(dtype=signal.dtype, conversion=('MXFP8_to_BF16' if scale is not None else
                            'stored_BF16' if src.dtype == 'bfloat16' else 'stored_real'),
                            scale_key=scale.key if scale else None, scale_dtype=scale.dtype if scale else None,
                            scale_shape=list(scale.shape) if scale else None, quant_axis=signal.quant_axis,
                            element_format=signal.element_format, scale_format=signal.scale_format, scale_layout=signal.scale_layout)
                entry = analyze(signal, channel_axis=args.channel_axis, chunk_elements=args.chunk_elements, top_k=args.top_k)
                del signal
            except (ValueError, TypeError, RuntimeError, OverflowError, OSError) as exc:
                leaves.append({**info, 'status':'error', 'reason':str(exc)})
                issues.append(dict(archive=info['archive'], member=member.member, key=src.key, reason=str(exc)))
                continue
            info['channel_axis'] = entry['summary']['channel_axis']
            entry['meta'] = info
            entries.append(entry)
            leaves.append({**info, 'status':'analyzed', 'reason':''})
        for k,reason in problems.items():
            if k not in {src.key for src in sources} and (not key_filter or key_filter.search(k)):
                issues.append(dict(archive=member.archive.name,member=member.member,key=k,reason=reason))
    if not entries and not issues:
        issues.append(dict(archive=member.archive.name, member=member.member, reason='No eligible floating tensor matched. Review tensor_inventory.csv and the internal keys.'))
    return dict(results=entries, leaves=leaves, issues=issues)


def cache_signature(member, args, version):
    fields = [version, member.archive.name, member.member, member.size, member.crc32, member.sha256,
              args.channel_axis, args.top_k, args.chunk_elements, args.key, args.rules, member.meta]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()[:24]


def collect(members, args, issues, key_filter):
    import torch
    torch.set_num_threads(1)
    cache = args.out / 'cache'
    cache.mkdir(exist_ok=True)
    stage = args.out / 'temp'
    stage.mkdir(exist_ok=True)
    codehash = hashlib.sha256()
    for filename in ('analyze.py','tensor_io.py','dump_archives.py','outlier_stats.py','empirical_profile.py','mx_decode.py','signal_paths.py'):
        codehash.update(Path(__file__).with_name(filename).read_bytes())
    records, leaves = [], []
    successful = 0
    for ix, member in enumerate(members, 1):
        cache_file = cache / (cache_signature(member, args, codehash.hexdigest()) + '.json')
        item = None
        if cache_file.is_file():
            try:
                with cache_file.open(encoding='utf-8') as f:
                    cached = json.load(f)
                if all(isinstance(cached[k], list) for k in ('results','leaves','issues')) and cached['results'] and not cached['issues']:
                    item = cached
            except (OSError, KeyError, TypeError, ValueError):
                pass
        action = 'cached' if item is not None else 'scan'
        print(f'[{ix:3d}/{len(members)}] {action:6s}  {member.member}', flush=True)
        if item is None:
            try:
                with materialize(member, stage) as path:
                    item = analyze_file(path, member, args, key_filter)
                if item['results'] and not item['issues']:
                    write_json(cache_file, item)
            except Exception as exc:
                issues.append(dict(archive=member.archive.name, member=member.member, reason=f'{type(exc).__name__}: {exc}'))
                print(f'  ERROR: {exc}', file=sys.stderr, flush=True)
                continue
        records.extend(item['results'])
        leaves.extend(item['leaves'])
        issues.extend(item['issues'])
        if item['results'] and not item['issues']:
            successful += 1
        for problem in item['issues']:
            print('  ERROR:', problem['reason'], file=sys.stderr, flush=True)
    return records, leaves, successful


def write_histogram_csv(path, records):
    identifiers = ['id', 'step', 'rank', 'layer', 'role', 'key']
    fields = identifiers + ['view', 'bin_type', 'lower', 'upper', 'count', 'fraction_of_finite']
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            n = record['summary']['n_finite']
            if not n:
                continue
            meta = {k:record['meta'][k] for k in identifiers}
            for view, hist in record['histograms'].items():
                edges, counts = hist['edges'], hist['counts']
                bins = [('underflow', None, edges[0], hist['underflow'])]
                bins.extend(('bin', left, right, count) for left, right, count in zip(edges, edges[1:], counts))
                bins.append(('overflow', edges[-1], None, hist['overflow']))
                for kind, left, right, count in bins:
                    writer.writerow({**meta, 'view':view, 'bin_type':kind, 'lower':left,
                                     'upper':right, 'count':count, 'fraction_of_finite':count / n})


def export(out, records, leaves, issues, run):
    from outlier_report import write_report, paired_steps
    from dataset_findings import write_findings
    from pooled_distribution import group_rows
    write_json(out / 'run.json', run)
    profile_records = [{k:r[k] for k in ('meta','summary','profile')} for r in records]
    write_json(out / 'distribution_profiles.json', {'format':'dsv-profiles-v1', 'records':profile_records})
    group_summaries = list(group_rows(profile_records))
    csv_table(out / 'group_summary.csv', group_summaries, ['grouping','role','step','rank','layer'])
    csv_table(out / 'tensor_summary.csv', [{**r['meta'], **r['summary']} for r in records], META_FIELDS)
    csv_table(out / 'tensor_inventory.csv', leaves, (*META_FIELDS, 'status', 'reason'))
    write_histogram_csv(out / 'histogram_bins.csv', records)
    for name, section, fields in [('top_channels', 'channels', ['channel','hits','share']), ('top_rows','rows',['row','hits','share']), ('top_positions','positions',['batch','position','hits','share']), ('top_values','peaks',['row','channel','index','value']), ('tail_curve','ccdf',['threshold','rate','energy']), ('signed_hist','signed_hist',['side','lo','hi','count','rate'])]:
        rows = []
        for r in records:
            key = {k:r['meta'][k] for k in ('id','step','rank','layer','role','key')}
            rows.extend({**key, **v} for v in r[section])
        csv_table(out / (name + '.csv'), rows, ['id','step','rank','layer','role','key',*fields])
    csv_table(out / 'step_channels.csv', paired_steps(records), ['step_1','step_2','rank','layer','role','key'])
    csv_table(out / 'issues.csv', issues, ['archive','member','key','reason'])
    write_report(out / 'report.html', records, issues)
    write_findings(out, records, run, group_summaries)
    with zipfile.ZipFile(out / 'review.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ('findings.md','by_layer.csv','tensor_summary.csv','step_channels.csv','top_channels.csv','top_rows.csv','top_positions.csv',
                     'top_values.csv','tail_curve.csv','signed_hist.csv','histogram_bins.csv','issues.csv','tensor_inventory.csv','run.json','member_inventory.json',
                     'group_summary.csv','distribution_profiles.json'):
            z.write(out / name, name)


def main():
    p = args_parser()
    a = p.parse_args()
    try:
        steps = index_list(a.steps) if a.steps is not None else archive_steps(a.root)
        ranks, layers = index_list(a.ranks), index_list(a.layers)
        roles = list(dict.fromkeys(s.strip() for s in a.roles.split(',')))
        if set(roles) - {'A','dA'} or a.top_k <= 0 or a.chunk_elements <= 0:
            raise ValueError('Expected roles A,dA, positive --top-k and --chunk-elements.')
        a.rules = None
        if a.schema:
            with a.schema.open(encoding='utf-8-sig') as f:
                config = json.load(f)
            a.rules = config.get('rules') if isinstance(config,dict) else config
            if not isinstance(a.rules,list) or not all(isinstance(rule,dict) for rule in a.rules):
                raise ValueError('Schema requires a list of rules.')
        key_filter = re.compile(a.key) if a.key else None
        members, issues = inventory(a.root,steps,ranks,layers,roles)
    except (ValueError, OSError, re.error) as exc:
        p.error(str(exc))
    a.out.mkdir(parents=True, exist_ok=True)
    expected = len(steps)*len(ranks)*len(layers)*len(roles)
    write_json(a.out / 'member_inventory.json', {'expected_members':expected, 'members':[m.as_dict() for m in members], 'issues':issues})
    print(f'Target members: {len(members)}/{expected} | archived .pt bytes (uncompressed): {sum(m.size for m in members):,}', flush=True)
    if a.inventory:
        for issue in issues:
            print(issue, file=sys.stderr)
        print(a.out.resolve() / 'member_inventory.json')
        return int(bool(issues))
    start = time.monotonic()
    try:
        records, leaves, successful = collect(members, a, issues, key_filter)
    except ImportError as exc:
        p.exit(2, f'Python dependency missing: {exc}\nInstall NumPy and CPU PyTorch, see README.md.\n')
    run = dict(expected_members=expected, found_members=len(members), successful_members=successful,
               analyzed_tensors=len(records), skipped_leaves=sum(v['status']=='skipped' for v in leaves), errors=len(issues),
               steps=steps,ranks=ranks,layers=layers,roles=roles,channel_axis_arg=a.channel_axis,top_k=a.top_k,key_filter=a.key,
               stats_domain='stored values; packed MXFP8 decoded to BF16', conversion_counts={route:sum(r['meta']['conversion']==route for r in records) for route in ('MXFP8_to_BF16','stored_BF16','stored_real')}, seconds=round(time.monotonic()-start,1))
    export(a.out, records, leaves, issues, run)
    print(f'Completed members {successful}/{expected}; analyzed tensors {len(records)}; issues {len(issues)}.')
    print('Report:', a.out.resolve() / 'report.html')
    print('Results to share:', a.out.resolve() / 'review.zip')
    return int(bool(issues) or successful != expected)


if __name__ == '__main__':
    raise SystemExit(main())
