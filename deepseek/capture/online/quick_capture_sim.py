#!/usr/bin/env python3
"""Take real samples from a small Schema 2 capture slice and fit each scalar distribution."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from collections.abc import Mapping
from contextlib import closing

import numpy as np

BASE = Path('/data/deepseek')
CAPTURE = BASE/'DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30'
COMPONENTS = ('attn.wq_a','attn.wq_b','ffn.experts.gate_up_proj','ffn.experts.down_proj')
FILES = {'weights.pt':'W', 'activation.pt':'A', 'activation_grad.pt':'dY'}
RUNS = ('bf16','mxfp8')


def sample_values(tensor, dtype, limit, seed):
    """Sample in logical row-major coordinates, with at most limit value gathers."""
    bf = str(dtype).removeprefix('torch.') == 'bfloat16'
    if hasattr(tensor, 'detach'):
        t = tensor.detach().cpu()
        if str(t.dtype) == 'torch.bfloat16':
            import torch
            array = t.view(torch.int16).numpy().view(np.uint16)
        else:
            array = t.numpy()
    else:
        array = np.asarray(tensor)
    if limit <= 0:
        raise ValueError('sample count must be positive')
    n = array.size
    if n <= limit:
        sample = np.array(array, order='C', copy=True).reshape(-1)
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        indices = np.sort(rng.choice(n, size=limit, replace=False, shuffle=False))
        sample = array[np.unravel_index(indices, array.shape)]
    if bf and sample.dtype != np.uint16:
        words = np.asarray(sample, dtype=np.float32).view(np.uint32)
        if np.any((words & 0xffff) != 0):
            raise ValueError('BF16 carrier contains non-BF16 values')
        sample = (words >> 16).astype(np.uint16)
    return sample, ('bf16_words' if bf else sample.dtype.name)


def encoded(x):
    return json.dumps(x, ensure_ascii=False, separators=(',',':'), allow_nan=False)


def write_json(path, obj):
    path.write_text(encoded(obj)+'\n', encoding='utf-8')


def targets(args, contract):
    ranks = dict(bf16=args.bf16_rank, mxfp8=args.mxfp8_rank)
    if (args.step not in contract['collected_steps'] or args.layer not in contract['layers']
            or any(r not in range(contract['ranks']) for r in ranks.values())
            or set(COMPONENTS)-set(contract['modules']) or set(RUNS)-set(contract['precision'])):
        raise ValueError('Requested formats, step, ranks, layer or components absent from release contract')
    result = {}
    for run, rank in ranks.items():
        for component in COMPONENTS:
            for filename, role in FILES.items():
                name = (f'{run}/module_dump/step_{args.step:04d}/rank_{rank}/'
                        f'layer_{args.layer:02d}/{component}/{filename}')
                result[name] = dict(run=run,rank=rank,step=args.step,layer=args.layer,
                                    component=component,role=role,found=False,source_numel=0,
                                    sample_numel=0,sampled_records=0,empty_experts=[],issues=[])
    return result


def canonical_records(obj, path, role, issue):
    from deepseek_numeric.reader import infer_meta
    from deepseek_numeric.schema2_reader import iter_schema2
    records = obj.get('records')
    if not isinstance(records, (list, tuple)):
        raise ValueError('Invalid records list')
    usage = {'dgrad','dgrad_and_wgrad'} if role=='dY' else {'forward'}
    selected = [(i,r) for i,r in enumerate(records) if isinstance(r,Mapping) and r.get('consumer_role') in usage]
    if not selected:
        raise ValueError(f'No canonical {role} view')
    obj = {**obj, 'records':[r for _,r in selected]}
    def remap(key):
        return re.sub(r'^records\[(\d+)\]',lambda m:f'records[{selected[int(m[1])][0]}]',key)
    for meta,t in iter_schema2(path,obj,path_meta=infer_meta(path),sample_evidence={},
                                issue=lambda k,msg:issue(remap(k)+': '+str(msg))):
        meta['key'] = remap(meta['key'])
        meta['record_index'] = selected[meta['record_index']][0]
        yield meta,t


def save_record(t, meta, path, slot, args, out):
    from deepseek_numeric.rawstats import raw_stats
    from deepseek_numeric.simulation import METRICS
    shape = list(t.shape)
    n = math.prod(shape)
    slot['source_numel'] += n
    if not n:
        slot['empty_experts'].append(meta.get('expert'))
        return None
    key = hashlib.sha256(encoded([path,meta['key'],args.seed,args.sample_count]).encode()).hexdigest()[:24]
    rng_seed = int(key[:16], 16)
    sample, encoding = sample_values(t, meta['dtype'], args.sample_count, rng_seed)
    suffix = 'bf16' if encoding=='bf16_words' else encoding
    expert = 'dense' if meta.get('expert') is None else 'expert'+str(meta['expert'])
    name = f'{slot["run"]}_{slot["component"]}_{slot["role"]}_{expert}_{key[:10]}.{suffix}.npy'
    sample_file = Path('samples')/name
    np.save(out/sample_file, sample, allow_pickle=False)
    stats = raw_stats(sample,chunk_size=262144,sample_size=len(sample),seed=args.seed,bf16_words=encoding=='bf16_words')
    # A random scalar sample has no preserved adjacent-block or channel geometry.
    metrics = {k:stats['metrics'][k] for k in set(METRICS)|{'min','max','kurtosis','rms'} if k in stats['metrics']}
    chart_js = f'charts/{key}.js'
    charts = {'signed_hist':stats['charts']['signed_hist']}
    (out/'report'/chart_js).write_text(f'window.DSN_CHARTS[{encoded(key)}]={encoded(charts)};',encoding='utf-8')
    slot['sampled_records'] += 1
    slot['sample_numel'] += len(sample)
    fields = ('run','step','layer','rank','component','microbatch','role','phase','consumer_role','expert',
              'key','call_id','record_index','dtype','representation','element_format','scale_layout')
    return dict({k:meta.get(k) for k in fields},id=key,kind='raw',path=path,name=name,
                shape=[len(sample)],source_shape=shape,source_numel=n,sample_numel=len(sample),
                sampling='uniform_without_replacement_source_flat_order',sampling_seed=rng_seed,
                sample_file=sample_file.as_posix(),sample_encoding=encoding,
                chart_js=chart_js,chart_keys=list(charts),metrics=metrics)


def collect(args, contract, out):
    from deepseek_numeric import reader
    from deepseek_numeric.archives import stream_groups
    from deepseek_numeric.capture_index import selected_groups
    slots = targets(args, contract)
    ranks = {r: getattr(args,r+'_rank') for r in RUNS}
    for dirname in ('report/charts','samples','simulation'):
        (out/dirname).mkdir(parents=True,exist_ok=True)
    nread = 0
    with tempfile.TemporaryDirectory(dir=out,prefix='staged-') as tmp, (out/'report'/'records.jsonl').open('w',encoding='utf-8') as dest:
        groups = stream_groups(args.root,work_dir=tmp)
        available = {g.name for g in groups}
        by_path = {(f'{s["run"]}.tar.zst/{p}' if f'{s["run"]}.tar.zst' in available else p):s
                   for p,s in slots.items()}
        groups = stream_groups(args.root,work_dir=tmp,path_filter=by_path.__contains__)
        for group in selected_groups(groups,by_path):
            with closing(iter(group)) as members:
                for member in members:
                    s = by_path[member.name]
                    nread += 1
                    s['found'] = True
                    print(f'[{nread}/24] {member.name}', flush=True)
                    try:
                        with member.open() as source:
                            obj = reader._load(member.name,source)
                            micro = obj['identity']['microbatch']
                            if micro != contract.get('microbatch',0):
                                raise ValueError(f'unexpected microbatch {micro}')
                            for meta,t in canonical_records(obj,member.name,s['role'],s['issues'].append):
                                if (meta['run'],meta['rank']) != (s['run'],ranks[s['run']]):
                                    raise ValueError('Embedded record identity differs from its selected branch')
                                row = save_record(t,meta,member.name,s,args,out)
                                if row is not None:
                                    dest.write(encoded(row)+'\n')
                                del t
                            del obj
                    except (ValueError, KeyError, EOFError, IndexError, TypeError, RuntimeError) as error:
                        s['issues'].append(str(error))
    for s in slots.values():
        s['status'] = ('missing' if not s['found'] else 'partial' if s['issues'] else
                       'empty' if not s['sampled_records'] else 'sampled')
    coverage = list(slots.values())
    with (out/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,list(coverage[0]))
        w.writeheader()
        for r in coverage:
            w.writerow({k:encoded(v) if isinstance(v,list) else v for k,v in r.items()})
    return coverage


def run(args, contract, dest):
    import simulate
    coverage = collect(args,contract,dest)
    command = ['--report',str(dest/'report'),'--out',str(dest/'simulation'),
               '--method',args.method,'--count',str(args.count),'--dtype',args.dtype,'--seed',str(args.seed)]
    sim_code = simulate.run(simulate.cli().parse_args(command))
    fitted = json.loads((dest/'simulation'/'manifest.json').read_text())
    complete = all(s['status']=='sampled' for s in coverage) and sim_code == 0
    summary = dict(status='complete' if complete else 'partial',
                   sampling_scope='uniform scalar values per saved canonical view and nonempty global expert',
                   sampled_strata=sum(s['status']=='sampled' for s in coverage),expected_strata=len(coverage),
                   source_records=sum(s['sampled_records'] for s in coverage),generated_tensors=len(fitted['outputs']),
                   step=args.step,layer=args.layer,ranks={'bf16':args.bf16_rank,'mxfp8':args.mxfp8_rank},
                   sample_count_per_source=args.sample_count,synthetic_count_per_source=args.count,seed=args.seed,
                   method=args.method,source=str(args.root),empty_expert_slices=sum(len(s['empty_experts']) for s in coverage))
    write_json(dest/'manifest.json',summary)
    return 0 if complete else 3


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=CAPTURE)
    cli.add_argument('--out',type=Path,default=BASE/'deepseek_quick_sim')
    cli.add_argument('--toolkit',type=Path,help='Folder containing simulate.py and deepseek_numeric; defaults to this script folder')
    cli.add_argument('--step',type=int,default=1)
    cli.add_argument('--layer',type=int,default=0)
    cli.add_argument('--bf16-rank',type=int,default=2)
    cli.add_argument('--mxfp8-rank',type=int,default=6)
    cli.add_argument('--sample-count',type=int,default=65536)
    cli.add_argument('--count',type=int,default=65536)
    cli.add_argument('--seed',type=int,default=42)
    cli.add_argument('--method',default='auto',help='Comma-separated auto,empirical,normal,laplace,student_t')
    cli.add_argument('--dtype',choices=('float32','bfloat16','bf16'),default='float32')
    args = cli.parse_args(argv)
    folder = (args.toolkit or Path(__file__).resolve().parent).expanduser().resolve()
    if not (folder/'simulate.py').is_file() or not (folder/'deepseek_numeric/schema2_reader.py').is_file():
        cli.error('请将本脚本放入 DeepSeek_Full_Analysis 目录，或使用 --toolkit 指定该目录')
    sys.path.insert(0,str(folder))
    from deepseek_numeric.capture_index import release_report
    from deepseek_numeric.simulation import METHODS
    if min(args.sample_count,args.count)<1 or args.seed<0:
        cli.error('sample-count/count must be positive and seed nonnegative')
    if not args.method or any(x.strip() not in METHODS for x in args.method.split(',')):
        cli.error('unknown --method')
    args.root = args.root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if args.root == out or args.root in out.parents or out in args.root.parents:
        cli.error('采集目录和结果目录请使用独立路径')
    release = release_report(args.root)
    if not release:
        cli.error('Expected the published Schema 2 capture with verified reader in FINAL_REPORT.json')
    targets(args, release['contract'])
    out.mkdir(parents=True,exist_ok=True)
    aliases = ('report','samples','simulation','manifest.json','coverage.csv')
    with (out/'.quick.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            cli.error('此输出目录已有运行中的采样任务')
        # Publish only fully written snapshots, with a single atomic symlink swap.
        for name in aliases:
            path = out/name
            if os.path.lexists(path) and (not path.is_symlink() or os.readlink(path) != 'current/'+name):
                cli.error(f'输出目录已含其他结果 {path}，请指定单独 --out')
        if os.path.lexists(out/'current') and not (out/'current').is_symlink():
            cli.error('输出目录 current 已被使用，请指定新的 --out')
        history = out/'runs'
        history.mkdir(exist_ok=True)
        dest = Path(tempfile.mkdtemp(prefix='sample-',dir=history))
        print(f'本次结果目录 {dest}',flush=True)
        rc = run(args,release['contract'],dest)
        for name in aliases:
            if not os.path.lexists(out/name):
                (out/name).symlink_to('current/'+name)
        tmp = out/('.publish-'+dest.name)
        tmp.symlink_to(dest.relative_to(out))
        tmp.replace(out/'current')
        print(f'{out}/manifest.json  {out}/coverage.csv  {out}/simulation/fit_report.html',flush=True)
        return rc


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, ImportError, KeyError) as exc:
        sys.exit(f'快速采样未完成：{exc}')
