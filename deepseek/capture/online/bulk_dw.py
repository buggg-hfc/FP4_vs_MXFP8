#!/usr/bin/env python3
"""Batch full local dW trajectory replay for the DeepSeek Schema 2 capture / v2 toolkit."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import fcntl
import fnmatch
import gzip
import hashlib
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import zlib
from types import SimpleNamespace

import numpy as np
import replay_gemm as replay
from deepseek_numeric import reader
from deepseek_numeric.archives import source_signature, stream_groups
from deepseek_numeric.capture_index import path_identity, release_report
from deepseek_numeric.dashboard import render_dashboard
from deepseek_numeric.pipeline import csv_table, digest, js, json_lines, write_text
from deepseek_numeric.schema2_reader import _expert_ids

VERSION = 1
FORMATS = ('bf16', 'mxfp8')


def manifest(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        return value if isinstance(value,dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def subfolder(scope):
    layer, rank, component = scope
    return Path(f'layer_{layer:02d}') / f'rank_{rank}' / component


def cell_name(expert):
    return 'dense' if expert is None else f'expert_{expert}'


def available(requested, known, label):
    if requested is None:
        return sorted(known)
    extra = set(requested) - set(known)
    if extra:
        raise ValueError(f'{label} outside published contract: {sorted(extra)}')
    return sorted(requested)


def package_hash():
    folder = Path(__file__).resolve().parent
    files = [Path(__file__), folder/'replay_gemm.py', *sorted((folder/'deepseek_numeric').rglob('*.py'))]
    checksum = hashlib.sha256()
    for filename in files:
        checksum.update(filename.name.encode())
        checksum.update(filename.read_bytes())
    return checksum.hexdigest()


def full_sum(path, temporal, steps, step_results):
    if temporal.get('matched_steps') != steps or temporal.get('sum_file') != 'dW_signed_sum.npy':
        return False
    if [p.get('step') for p in temporal.get('prefixes', [])] != steps:
        return False
    arr = np.load(path/'dW_signed_sum.npy', mmap_mode='r', allow_pickle=False)
    try:
        return (isinstance(arr,np.memmap) and arr.ndim == 2 and arr.dtype == np.float64 and
                (path/'dW_signed_sum.npy').stat().st_size == arr.offset + arr.nbytes and
                all((info.get('full_output_shape') == info.get('reported_shape') == list(arr.shape)
                     and info.get('status') == 'computed')
                    for step in steps for run in FORMATS
                    for info in [step_results[str(step)]['directional_results']['dW'][run]]))
    finally:
        del arr


def output_stamp(folder):
    items = []
    for name in ('dW_signed_sum.npy','replay.json','metrics.csv','index.html'):
        st = (folder/name).stat()
        items.append([name,st.st_size,st.st_mtime_ns])
    return items


def compact_report(folder):
    with gzip.open(folder/'replay.json.gz','rt',encoding='utf8') as src:
        return json.load(src)


def store_compact(folder, out, replay_file):
    """Publish chart payloads once, shared by the final report and this checkpoint."""
    report = json.loads(replay_file.read_text(encoding='utf8'))
    charts_dir = out/'report'/'charts'
    charts_dir.mkdir(parents=True,exist_ok=True)
    for record in report['records']:
        charts = record.pop('charts', {})
        record['chart_keys'] = list(charts)
        if charts:
            filename = record['id']+'.js'
            write_text(charts_dir/filename, 'window.DSN_CHARTS['+js(record['id'])+']='+js(charts)+';')
            record['chart_js'] = 'charts/'+filename
    checkpoint = folder/'replay.json.gz'
    temp = checkpoint.with_suffix('.gz.partial')
    with gzip.open(temp,'wt',encoding='utf8',compresslevel=4) as f:
        json.dump(report,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    temp.replace(checkpoint)
    return report


def compact_stamp(folder, out, data):
    paths = [folder/'replay.json.gz']
    paths += [out/'report'/r['chart_js'] for r in data['records'] if r.get('chart_js')]
    stamped = []
    for path in paths:
        st = path.stat()
        stamped.append([path.relative_to(out).as_posix(),st.st_size,st.st_mtime_ns])
    return stamped


def full_temporal_metrics(report, steps):
    temporal = report.get('temporal') or {}
    prefixes = temporal.get('prefixes', [])
    if (not report.get('stats_only') or temporal.get('matched_steps') != steps or
            temporal.get('sum_file') or temporal.get('mean_file') or
            [p.get('step') for p in prefixes] != steps):
        return False
    final_profile = [r for r in report['records'] if r.get('temporal_profile')=='sum']
    if (len(final_profile)!=1 or final_profile[0].get('step')!=steps[-1] or
            not final_profile[0].get('chart_js') or final_profile[0].get('role')!='dW'):
        return False
    for step, prefix in zip(steps, prefixes):
        shape = prefix.get('shape')
        metrics = prefix.get('metrics', {})
        if (not isinstance(shape,list) or len(shape)!=2 or shape!=temporal.get('full_shape') or
                metrics.get('temporal_numel') != math.prod(shape) or
                not all('temporal_sum_'+m in metrics for m in ('mean','min','max','rms','std'))):
            return False
        for run in FORMATS:
            output = report['step_results'][str(step)]['directional_results']['dW'][run]
            if output.get('status')!='computed' or output.get('full_output_shape')!=shape or output.get('reported_shape')!=shape:
                return False
    return True


def inspect_cell(folder, scope, expert, steps, signature, *, cached, stats_out=None):
    layer, rank, component = scope
    baseline = dict(layer=layer, rank=rank, component=component, expert=expert,
                    status='partial', matched_steps=[], signed_sum_file=None, reason='')
    try:
        if cached:
            receipt = manifest(folder/'completion.json')
            if receipt.get('signature') != signature:
                return None
        report = compact_report(folder) if stats_out is not None else manifest(folder/'replay.json')
        if cached:
            stamp = compact_stamp(folder,stats_out,report) if stats_out is not None else output_stamp(folder)
            if receipt.get('stamp') != stamp:
                return None
        if not report:
            raise ValueError('missing replay.json')
        identity = dict(rank=rank, layer=layer, component=component, expert=expert)
        if any(report['identity'].get(k) != v for k, v in identity.items()) or report.get('requested_steps') != steps:
            raise ValueError('replay identity or steps disagree')
        temporal = report.get('temporal') or {}
        matched = temporal.get('matched_steps',[])
        if stats_out is not None:
            complete = full_temporal_metrics(report,steps)
        else:
            complete = ((folder/'metrics.csv').is_file() and (folder/'index.html').is_file() and
                        full_sum(folder, temporal, steps, report['step_results']))
        complete = complete and report.get('dw_comparison') == 'training-trajectories'
        reason = '' if complete else js(temporal.get('skipped') or report.get('issues') or
                                        ['incomplete dW coverage or full-size tensor'])
        rel = subfolder(scope) / cell_name(expert)
        if stats_out is not None:
            baseline['checkpoint'] = (rel/'replay.json.gz').as_posix()
        return dict(baseline, status='complete' if complete else 'partial', matched_steps=matched,
                    signed_sum_file=(rel / 'dW_signed_sum.npy').as_posix() if matched and temporal.get('sum_file') else None,
                    reason=reason)
    except (ValueError, OSError, KeyError, TypeError, EOFError, zlib.error) as exc:
        return dict(baseline, status='error', reason=str(exc))


def stage_inputs(args, stage, scopes, steps):
    cells = set(scopes)
    seen = set()
    def location(name):
        meta = path_identity(name)
        if meta is None or meta['step'] not in steps:
            return None
        scope = meta['layer'], meta['rank'], meta['component']
        return (scope, meta['run'], meta['step'], Path(name).name) if scope in cells else None

    def wanted(name):
        return location(name) is not None

    copies = 0
    for group in stream_groups(args.root, work_dir=stage, path_filter=wanted):
        with closing(iter(group)) as members:
            for member in members:
                key = location(member.name)
                if key is None:
                    continue
                if key in seen:
                    raise ValueError(f'duplicate member {key}')
                seen.add(key)
                scope, run, step, filename = key
                layer, rank, component = scope
                target = (stage/subfolder(scope)/run/'module_dump'/f'step_{step:04d}'/f'rank_{rank}'/
                          f'layer_{layer:02d}'/component/filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                if args.stats_only:
                    from deepseek_numeric.ram_work import check_write_space
                    check_write_space(stage,member.size)
                with member.open() as source:
                    physical = reader._physical_path(source)
                    linked = False
                    if physical:
                        try:
                            os.link(physical, target)
                            linked = True
                        except OSError:
                            pass
                    if not linked:
                        if args.stats_only:
                            check_write_space(stage,member.size)
                        with target.open('xb') as dest:
                            shutil.copyfileobj(source, dest, length=4*1024*1024)
                if target.stat().st_size != member.size:
                    raise ValueError(f'truncated member {member.name}')
                copies += 1
                if copies % 50 == 0:
                    print(f'  staged {copies} members', flush=True)
    return seen


def identify_experts(root, scope, steps):
    component = scope[2]
    if component in replay.DENSE:
        return [None]
    result = set()
    for file in root.rglob('weights.pt'):
        meta = path_identity(file.as_posix())
        if not meta or meta['step'] not in steps:
            continue
        with file.open('rb') as f:
            obj = reader._load(file.as_posix(), f)
            result.update(_expert_ids(obj['metadata'], component))
            del obj
    if not result:
        raise ValueError('no global expert IDs from the captured expert weights')
    return sorted(result)


def publication(out, rows, steps, requested_scopes, final=False):
    counts = {s:sum(r['status']==s for r in rows) for s in ('complete','partial','error')}
    status = ('complete' if rows and counts['complete']==len(rows) else 'partial') if final else 'running'
    result = dict(status=status, counts=counts, requested_steps=steps, requested_scopes=requested_scopes,
                  complete_cells=counts['complete'], total_cells=len(rows))
    csv_table(out/'coverage.csv', rows,
              ('layer','rank','component','expert','status','matched_steps','signed_sum_file','reason'))
    write_text(out/'summary.json', js(result))
    return result


def publish_curves(out, rows, *, stats_only=False):
    records = []
    for cell in rows:
        if stats_only:
            if cell.get('checkpoint'):
                folder = (out/cell['checkpoint']).parent
                for rec in compact_report(folder)['records']:
                    item = {**rec,'coverage_status':cell['status'],'path':cell['checkpoint']}
                    if rec.get('kind')=='temporal':
                        item.update(temporal_series=str(folder.relative_to(out)),latest_file=None,
                                    latest_step=max(cell['matched_steps']))
                    records.append(item)
            continue
        if not cell['signed_sum_file']:
            continue
        rel = Path(cell['signed_sum_file'])
        replay_file = out/rel.parent/'replay.json'
        data = manifest(replay_file)
        for record in data.get('records', []):
            if record.get('kind')=='temporal' and record.get('role')=='dW':
                records.append({**record, 'temporal_series':str(rel.parent),
                                'latest_file':rel.as_posix(), 'latest_step':max(cell['matched_steps']),
                                'path':(rel.parent/'replay.json').as_posix(), 'coverage_status':cell['status']})
    report = out/'report'
    report.mkdir(exist_ok=True)
    json_lines(report/'records.jsonl', records)
    csv_table(report/'metrics.csv', [{**{k:v for k,v in r.items() if k!='metrics'}, **r['metrics']}
                                    for r in records], ('layer','rank','component','expert','step','coverage_status'))
    render_dashboard(report, records)


def cached_group(out, scope, steps, signature, stats_only=False):
    folder = out/subfolder(scope)
    group = manifest(folder/'scope.json')
    if group.get('signature') != signature or not group.get('experts'):
        return None
    results = [inspect_cell(folder/cell_name(e), scope, e, steps, signature, cached=True,
                            stats_out=out if stats_only else None)
               for e in group['experts']]
    return results if all(r is not None and r['status']=='complete' for r in results) else None


def process_scope(args, stage, scope, steps, signature, seen):
    group = args.out/subfolder(scope)
    group.mkdir(parents=True, exist_ok=True)
    stage_root = stage/subfolder(scope)
    expected = {(scope, run, step, name) for run in FORMATS for step in steps for name in replay.ROLES}
    missing = sorted((run,step,name) for _,run,step,name in expected - seen)
    try:
        experts = identify_experts(stage_root, scope, steps)
    except (ValueError, RuntimeError, KeyError, EOFError, TypeError, pickle.UnpicklingError) as exc:
        return [dict(layer=scope[0],rank=scope[1],component=scope[2],expert=None,status='error',
                     matched_steps=[],signed_sum_file=None,reason=f'expert discovery: {exc}; missing={missing}')]
    if not missing:
        write_text(group/'scope.json', js(dict(signature=signature, experts=experts)))
    rows = []
    for expert in experts:
        folder = group/cell_name(expert)
        stats_out = args.out if args.stats_only else None
        row = inspect_cell(folder, scope, expert, steps, signature, cached=True, stats_out=stats_out)
        if not missing and row and row['status']=='complete':
            rows.append(row)
            continue
        print(f'  dW layer={scope[0]} rank={scope[1]} component={scope[2]} expert={expert}', flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'completion.json').unlink(missing_ok=True)
        opts = SimpleNamespace(root=stage_root, out=folder, work_dir=args.work_dir,
                               steps=steps, rank=scope[1], layer=scope[0], component=scope[2],
                               expert=expert, microbatch=args.microbatch, rows=None, cols=None,
                               chunk_size=262144, sample_size=131072, aligned_rows=False,
                               dw_comparison='training-trajectories', temporal=True,
                               stats_only=args.stats_only,bulk_compact=args.stats_only)
        try:
            if not stage_root.is_dir():
                raise ValueError('no matching core files')
            if args.stats_only:
                with tempfile.TemporaryDirectory(prefix='replay_stats_',dir=args.work_dir) as temp:
                    opts.out=Path(temp)
                    replay.run_replay(opts)
                    data = store_compact(folder,args.out,opts.out/'replay.json')
            else:
                replay.run_replay(opts)
            row = inspect_cell(folder, scope, expert, steps, signature, cached=False,stats_out=stats_out)
            if missing:
                row.update(status='partial', reason=f'missing={missing}; {row["reason"]}')
            if row['status']=='complete':
                stamp = compact_stamp(folder,stats_out,data) if args.stats_only else output_stamp(folder)
                write_text(folder/'completion.json', js(dict(signature=signature, stamp=stamp)))
        except (KeyError, ValueError, TypeError, RuntimeError, EOFError, ArithmeticError, pickle.UnpicklingError) as exc:
            row = dict(layer=scope[0],rank=scope[1],component=scope[2],expert=expert,status='error',
                       matched_steps=[],signed_sum_file=None,reason=str(exc))
        rows.append(row)
    return rows


def completed_scopes(args, stage, pending, steps, signature, seen):
    if args.workers==1 or len(pending)<2:
        for scope in pending:
            yield scope,process_scope(args,stage,scope,steps,signature,seen)
        return
    with ProcessPoolExecutor(max_workers=min(args.workers,len(pending)),
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = {pool.submit(process_scope,args,stage,scope,steps,signature,
                             {s for s in seen if s[0]==scope}): scope for scope in pending}
        for future in as_completed(tasks):
            yield tasks[future], future.result()


def run(args, contract, on_stage=None, *, skip_stage=None, on_stage_batch=None):
    steps = available(args.steps, contract['collected_steps'], 'steps')
    layers = available(args.layers, contract['layers'], 'layers')
    ranks = available(args.ranks, range(contract['ranks']), 'ranks')
    components = contract['modules']
    if args.components:
        patterns = args.components.split(',')
        if any(not any(fnmatch.fnmatchcase(c,p) for c in components) for p in patterns):
            raise ValueError('unmatched component pattern')
        components = [c for c in components if any(fnmatch.fnmatchcase(c,p) for p in patterns)]
    if set(components)-(replay.DENSE|replay.EXPERT) or set(contract['precision'])!=set(FORMATS):
        raise ValueError('unsupported component or precision in the selected capture')
    if args.microbatch != contract.get('microbatch',0):
        raise ValueError('requested microbatch differs from published contract')
    signature = digest(VERSION, package_hash(), source_signature(args.root), steps, args.microbatch,args.stats_only)
    scopes = list(itertools.product(layers,ranks,components))
    rows = []
    publication(args.out, rows, steps, len(scopes))
    for start in range(0,len(layers),args.layers_per_batch):
        batch = layers[start:start+args.layers_per_batch]
        raw_layers = {layer for layer in batch if (on_stage is not None or on_stage_batch is not None)
                      and (skip_stage is None or not skip_stage(layer))}
        pending = []
        selected = []
        for scope in scopes:
            if scope[0] not in batch:
                continue
            prior = cached_group(args.out,scope,steps,signature,args.stats_only)
            if prior is None:
                pending.append(scope)
            else:
                rows.extend(prior)
            if prior is None or scope[0] in raw_layers:
                selected.append(scope)
        if not selected:
            print(f'layers {batch}: all selected scopes already complete', flush=True)
            continue
        with tempfile.TemporaryDirectory(prefix='bulk_dw_', dir=args.work_dir) as temp:
            stage = Path(temp)
            print(f'layers {batch}: staging {len(selected)} scopes', flush=True)
            seen = stage_inputs(args,stage,selected,steps)
            stage_batch = [(layer,stage/f'layer_{layer:02d}') for layer in sorted(raw_layers)]
            for _,layer_root in stage_batch:
                layer_root.mkdir(exist_ok=True)
            if on_stage_batch is not None and stage_batch:
                on_stage_batch(stage_batch)
            elif on_stage is not None:
                for layer,layer_root in stage_batch:
                    on_stage(layer,layer_root)
            for scope, result in completed_scopes(args,stage,pending,steps,signature,seen):
                rows.extend(result)
                publication(args.out,rows,steps,len(scopes))
                print(f'finished {len(rows)} cells so far',flush=True)
                shutil.rmtree(stage/subfolder(scope),ignore_errors=True)
    rows.sort(key=lambda r:(r['layer'],r['rank'],r['component'],r['expert'] if r['expert'] is not None else -1))
    publish_curves(args.out,rows,stats_only=args.stats_only)
    summary = publication(args.out,rows,steps,len(scopes),final=True)
    print(f"{summary['status']}: {summary['complete_cells']}/{summary['total_cells']} complete. {args.out/'coverage.csv'}",flush=True)
    return 0 if summary['status']=='complete' else 3


def main(argv=None, *, on_stage=None, skip_stage=None, on_stage_batch=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--work-dir',type=Path,help='Temporary storage for each layer batch; defaults to OUT/work.')
    for flag in ('steps','layers','ranks'):
        cli.add_argument('--'+flag,type=replay.steps_arg,help='Comma-separated integer IDs; default all in FINAL_REPORT.json')
    cli.add_argument('--full',action='store_true',help='Use full local matrices (the bulk default).')
    cli.add_argument('--components',help='Comma-separated module names or glob patterns')
    cli.add_argument('--layers-per-batch',type=int,default=1,help='Stage this many layers in a single pass per archive')
    cli.add_argument('--stats-only',action='store_true',help='保留统计、图表和覆盖情况，张量计算及暂存放在 tmpfs')
    cli.add_argument('--workers',type=int,default=1,help='各 rank/组件并行的独立回放进程数量')
    cli.add_argument('--microbatch',type=int,default=0)
    args = cli.parse_args(argv)
    args.root, args.out = args.root.expanduser().resolve(), args.out.expanduser().resolve()
    if args.stats_only:
        from deepseek_numeric.ram_work import plan_ram_work
        args.work_dir=plan_ram_work(args.work_dir or '/dev/shm', args.layers_per_batch,args.workers).work_dir
    else:
        args.work_dir = (args.work_dir or args.out/'work').expanduser().resolve()
    if min(args.layers_per_batch,args.workers) <= 0 or not args.root.is_dir():
        cli.error('expected positive --layers-per-batch / --workers and existing --root')
    if any(p==args.root or args.root in p.parents for p in (args.work_dir,args.out)):
        cli.error('--out and --work-dir must be outside the capture root')
    report = release_report(args.root)
    if report is None:
        cli.error('expected the released Schema 2 FINAL_REPORT.json in --root')
    args.out.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.out/'.bulk_dw.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.error('another bulk_dw process is writing this --out')
        return run(args,report['contract'],on_stage,skip_stage=skip_stage,on_stage_batch=on_stage_batch)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError, KeyError) as exc:
        sys.exit(f'批量回放未完成：{exc}')
