#!/usr/bin/env python3
"""Recompute conditional error statistics from captured dY operands using the original quantizers."""
import argparse
from collections import defaultdict
from concurrent.futures import wait, FIRST_COMPLETED
from contextlib import ExitStack, closing
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic


SCHEMA = 'deepseek-dy-full-bands-v1'
IDENTITY = ('id', 'layer', 'rank', 'component', 'step', 'expert', 'microbatch',
            'kind', 'role', 'boundary', 'direction', 'run', 'quant_part',
            'reference_run', 'source_key', 'path', 'source_call_id', 'source_record_index',
            'source_consumer_role', 'shape', 'quant_axis', 'side')
_GPU_CHECKS = set()


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf8') as src:
        return json.load(src)


def checkpoint(folder, scope):
    return Path(folder)/'checkpoints'/f'layer_{scope[0]:02d}'/f'rank_{scope[1]}'/(scope[2]+'.json.gz')


def binding(config):
    return hashlib.sha256(json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class DySupplement:
    """Read one committed supplement, validating its configuration and source row identities."""
    def __init__(self, folder, scope, original_signature):
        self.rows = {}
        self.exists = False
        self.binding = None
        if folder is None:
            return
        folder = Path(folder)
        path = checkpoint(folder, scope)
        if not path.is_file():
            return
        self.exists = True
        cfg = json.loads((folder/'configuration.json').read_text(encoding='utf8'))
        self.binding = binding(cfg)
        data = read_gz(path)
        if (not original_signature or cfg.get('original_signature') != original_signature
                or cfg.get('schema') != SCHEMA or data.get('schema') != SCHEMA
                or data.get('signature') != original_signature or data.get('binding') != self.binding
                or data.get('status') != 'success' or data.get('scope') != list(scope)):
            raise ValueError(f'dY 补算检查点与原始运行或配置不匹配 {path}')
        for row in data['rows']:
            if (row['id'] in self.rows or row['role'] != 'dY' or row['boundary'] != 'operand'
                    or row['bands'].get('schema') != 'pq.bands.v1'):
                raise ValueError(f'dY 补算记录 ID 重复或内容不匹配 {path}')
            self.rows[row['id']] = row

    def take(self, row):
        if not self.exists:
            return None
        other = self.rows.pop(row['id'], None)
        if other is None or any(other[k] != row[k] for k in IDENTITY):
            raise ValueError(f'dY 补算身份与原配对不匹配 {row["id"]}')
        return other['bands']

    def finish(self):
        if self.rows:
            raise ValueError(f'dY 补算含有未匹配的记录：{next(iter(self.rows))}')


def selected_rows(original, scope, sig):
    data = read_gz(checkpoint(original, scope))
    if data['status'] != 'success' or data['signature'] != sig or tuple(data['scope']) != scope:
        raise ValueError(f'原检查点未成功或来源不符 {scope}')
    rows = []
    ids = set()
    for row in data['rows']:
        if not (row.get('kind') == 'pair' and row.get('role') == 'dY' and row.get('boundary') == 'operand'):
            continue
        if (row['reference_run'] != 'bf16' or row['quant_part'] not in ('main','effective')
                or row['direction'] not in ('dgrad','wgrad') or row['quant_axis'] != 1 or row['side'] != 'left'
                or tuple(row[k] for k in ('layer','rank','component')) != scope or row['id'] in ids):
            raise ValueError(f'dY 原数据行身份或轴不符 {scope} {row["id"]}')
        ids.add(row['id'])
        rows.append(row)
    return rows


def original_path(scope, step):
    layer, rank, component = scope
    return (f'bf16.tar.zst/bf16/module_dump/step_{step:04d}/rank_{rank}/'
            f'layer_{layer:02d}/{component}/activation_grad.pt')


def stage_dy(source, work, scopes, steps, progress):
    from deepseek_numeric.archives import stream_groups
    from deepseek_numeric.capture_index import selected_groups
    from deepseek_numeric.ram_work import check_write_space
    needed = {original_path(s,n):(s,n) for s in scopes for n in steps[s]}
    staged = {s:{} for s in scopes}
    now = monotonic()
    def scan(name, pos, total):
        nonlocal now
        if monotonic()-now >= 20:
            progress('解压 dY',archive=name, compressed_position=pos, compressed_size=total)
            print(f'dY 分卷进度 {pos/2**30:.2f}/{total/2**30:.2f} GiB',flush=True)
            now = monotonic()
    if needed:
        groups = stream_groups(source,work_dir=work,path_filter=needed.__contains__,on_progress=scan)
        for group in selected_groups(groups,needed):
            with closing(iter(group)) as members:
                for member in members:
                    scope, step = needed[member.name]
                    if step in staged[scope]:
                        raise ValueError(f'分卷内 dY 文件重复 {member.name}')
                    check_write_space(work,member.size)
                    path = work/member.name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with member.open() as src:
                        os.link(src.name,path)
                    staged[scope][step] = path
        for scope in scopes:
            if set(staged[scope]) != set(steps[scope]):
                raise ValueError(f'dY 分卷缺少 {scope} 采集步 {set(steps[scope])-set(staged[scope])}')
    return staged


def real_check(view, scheme, backend, gpu, opts):
    """Each worker compares a real operand crop, quantizer components and complete band reductions."""
    import torch
    import pq_formats as fmt
    from pq_full_bands import full_band_stats
    from run_full_bands import same_bands
    if scheme in _GPU_CHECKS:
        return
    crop = view[:min(view.shape[0],79), :min(view.shape[1],99)].contiguous()
    with torch.inference_mode():
        actual = backend.parts(crop,scheme,1,is_dy=True)
        expect = fmt.parts(crop,scheme,1,is_dy=True)
        for a,b in zip(actual,expect):
            if a is None or b is None:
                if a is not None or b is not None:
                    raise ValueError(f'{gpu} {scheme} dY 主/残差结构不符')
                continue
            if not torch.equal(a.contiguous().view(torch.int32),b.contiguous().view(torch.int32)):
                raise ValueError(f'{gpu} {scheme} dY 主/残差的 CPU 和 GPU 重建值不一致')
        values = [expect[0]] if expect[1] is None else [expect[0],expect[0]+expect[1]]
        for val in values:
            kw = dict(chunk_size=257, sample_size=1024, seed=opts['seed'])
            same_bands(full_band_stats(crop,val,device='cpu',**kw),
                       full_band_stats(crop,val,device=gpu,**kw))
    _GPU_CHECKS.add(scheme)
    print(f'{gpu} dY 实际裁剪 CPU/GPU 核验通过 {scheme}',flush=True)


def scope_records(staged, scope, rows, opts, device):
    from deepseek_numeric.reader import iter_tensors
    from replay_gemm import applications
    import pq_formats as fmt
    from pq_full_bands import full_band_stats
    from run_full_bands import check_legacy_row
    fmt.set_profile(opts['profile'],opts['carrier'])
    backend = fmt
    if device != 'cpu':
        from pq_cuda_engine import CudaBackend
        backend = CudaBackend(opts['profile'],opts.get('gpu_tile_mib',128),device=device,carrier=opts['carrier'])
    pending = defaultdict(dict)
    for row in rows:
        key = (row['step'],row['source_key'],row['source_record_index'],row['source_call_id'],row['expert'],
               row['microbatch'],row['source_consumer_role'],row['direction'])
        target = pending[key].setdefault(row['run'],{})
        part = row['quant_part']
        if part in target:
            raise ValueError(f'同一 dY 位置/方案/分量重复 {row["id"]}')
        target[part] = row
    kw = {k:opts[k] for k in ('chunk_size','sample_size','seed')}
    for step, file in sorted(staged.items()):
        path = original_path(scope,step)
        issues = []
        with file.open('rb') as src:
            for meta,tensor in iter_tensors(path,src,issues=issues):
                if (meta['run'] != 'bf16' or meta['role'] != 'dY' or meta['dtype'] != 'bfloat16'
                        or meta['schema_version'] != 2 or meta['step'] != step or tensor.ndim != 2
                        or tuple(meta[k] for k in ('layer','rank','component')) != scope):
                    raise ValueError(f'dY 输入身份、dtype 或形状不匹配 {path}')
                for role, side, transpose, fallback in applications(meta):
                    direction = {'dX':'dgrad','dW':'wgrad'}[role]
                    # V4 _build(dW) swaps the inputs, then transposes each one.
                    view = tensor.T if bool(transpose) != (role == 'dW') else tensor
                    key = (step,meta['key'],meta['record_index'],meta['call_id'],meta['expert'],
                           meta['microbatch'],meta['consumer_role'],direction)
                    wanted = pending.pop(key,{})
                    for scheme,parts in wanted.items():
                        if not view.numel():
                            raise ValueError(f'旧配对记录引用空 dY 输入 {key}')
                        if device != 'cpu':
                            real_check(view,scheme,backend,device,opts)
                        main, residual = backend.parts(view,scheme,1,is_dy=True)
                        for part,old in parts.items():
                            if list(view.shape) != old['shape'] or path != old['path']:
                                raise ValueError(f'回放 dY 输入形状或路径不一致 {old["id"]}')
                            if part == 'effective' and residual is None:
                                raise ValueError(f'原记录声明 effective，但量化未返回残差 {old["id"]}')
                            value = main if part == 'main' else main+residual
                            bands = full_band_stats(view,value,device=device,**kw)
                            check_legacy_row(old,bands,view.numel())
                            yield {**{k:old[k] for k in IDENTITY},'bands':bands}
                            del value,bands
                        del main,residual
        bad = [issue for issue in issues if not issue.get('reason','').startswith('Capture marked skipped:')]
        if bad:
            raise ValueError(f'dY 数据解析失败 {path} {bad[:2]}')
    if pending:
        raise ValueError(f'dY 源文件中未匹配到旧配对记录 {next(iter(pending))}')


def worker(scope, staged, original, out, sig, stamp, opts):
    import torch
    import run_pseudoquant as runner
    device = 'cpu' if runner.WORKER_GPU is None else f'cuda:{runner.WORKER_GPU}'
    rows = selected_rows(original,scope,sig)
    dest = checkpoint(out,scope)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix('.gz.partial')
    header = dict(schema=SCHEMA,signature=sig,binding=stamp,scope=list(scope),status='success')
    encode = json.JSONEncoder(ensure_ascii=False,allow_nan=False,separators=(',',':')).encode
    seen=set()
    try:
        with torch.inference_mode(), gzip.open(tmp,'wt',encoding='utf8',compresslevel=3) as dst:
            dst.write(encode(header)[:-1]+',"rows":[')
            for rec in scope_records(staged,scope,rows,opts,device):
                if rec['id'] in seen:
                    raise ValueError(f'dY 结果重复 {rec["id"]}')
                dst.write((',' if seen else '')+encode(rec))
                seen.add(rec['id'])
            dst.write(']}')
        if seen != {r['id'] for r in rows}:
            raise ValueError(f'dY 配对记录未全部覆盖 {scope}')
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)
    return len(seen),device


def run_jobs(pools,group,staged,*args):
    jobs = {}
    todo = iter(group)
    def submit(pool):
        s=next(todo,None)
        if s is not None:
            jobs[pool.submit(worker,s,staged[s],*args)]=pool,s
    try:
        for pool in pools:
            submit(pool)
        while jobs:
            done,_=wait(jobs,return_when=FIRST_COMPLETED)
            for job in done:
                pool,scope=jobs.pop(job)
                yield scope,job.result()
                submit(pool)
    finally:
        for job in jobs:
            job.cancel()
        if jobs:
            wait(jobs)


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--kit',type=Path,default=Path(__file__).resolve().parent/'kit')
    p.add_argument('--source',type=Path,help='默认使用原 configuration.json 指定的数据集')
    p.add_argument('--device',choices=('cpu','cuda'),help='默认与原运行一致')
    p.add_argument('--gpus',help='逗号分隔的 CUDA 逻辑编号')
    p.add_argument('--work-dir',type=Path,default=Path('/dev/shm'))
    for k in ('layers','ranks','components'):
        p.add_argument('--'+k)
    for k in ('workers','blas-threads','layers-per-batch'):
        p.add_argument('--'+k,type=int)
    args=p.parse_args()
    kit=args.kit.resolve()
    tool=kit/'DeepSeek_BF16_PseudoQuant'
    if not (kit/'pq_full_bands.py').is_file() or not (tool/'run_pseudoquant.py').is_file():
        p.error(f'缺少完整分段工具目录 {kit}')
    sys.path[:0]=[str(kit),str(tool)]
    import pq_formats as fmt
    import run_pseudoquant as runner
    import run_full_bands as fb
    from deepseek_numeric.archives import source_signature
    from deepseek_numeric.pipeline import digest
    from deepseek_numeric.ram_work import plan_ram_work,apply_thread_limits
    original=args.run.resolve()
    config=json.loads((original/'configuration.json').read_text(encoding='utf8'))
    sig=digest('deepseek-common-input-v1',config)
    opts=config['options']
    if not opts.get('operand_stats',True):
        raise ValueError('原回放关闭了 operand_stats，缺少可配对的 dY 操作数记录')
    device=args.device or opts['device']
    if opts['carrier'] != 'fp32':
        raise ValueError('本工具需要原回放 carrier=fp32')
    fmt.set_profile(opts['profile'],opts['carrier'])
    if fb.replay_code_hash(tool) != config['code'] or fmt.numeric_manifest() != config['numerical_recipe']:
        raise ValueError('工具包和原数值回放的源码/配方指纹不同')
    source,contract=runner.locate(args.source or Path(config['source']))
    if source_signature(source)!=config['bf16_signature'] or contract != config['contract']:
        raise ValueError('输入 BF16 分卷或采集契约与原回放不一致')
    layers=runner.choose(args.layers,config['layers'],'layer')
    ranks=runner.choose(args.ranks,config['ranks'],'rank')
    comps=runner.choose(args.components,config['components'],'component')
    scopes=list(itertools.product(layers,ranks,comps))
    out=original/'dy_full_bands'
    out.mkdir(exist_ok=True)
    hashfile=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    cfg=dict(schema=SCHEMA,original_signature=sig,device=device,replay=config['code'],
             supplement=hashfile(Path(__file__)),kernel=hashfile(kit/'pq_full_bands.py'),
             checks=hashfile(kit/'run_full_bands.py'))
    stamp=binding(cfg)
    with (out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'另一个 dY 补算正在写入 {out}') from None
        cfgpath=out/'configuration.json'
        if cfgpath.exists() and json.loads(cfgpath.read_text(encoding='utf8')) != cfg:
            raise ValueError(f'dY 补算目录已有不同来源或版本 {out}')
        runner.write_json(cfgpath,cfg)
        pending=[]
        steps={}
        complete=0
        def progress(phase,status='running',**extra):
            runner.write_json(out/'summary.json',dict(phase=phase,status=status,completed_scopes=complete,
                              selected_scopes=len(scopes),**extra))
        try:
            progress('核对已有记录')
            for scope in scopes:
                rows=selected_rows(original,scope,sig)
                side=DySupplement(out,scope,sig)
                if side.exists:
                    for row in rows:
                        side.take(row)
                    side.finish()
                    complete+=1
                else:
                    pending.append(scope)
                    steps[scope]={r['step'] for r in rows}
            print(f'dY 已完成 {complete}/{len(scopes)}，待补算 {len(pending)}。',flush=True)
            if pending:
                ids=None
                if device=='cuda':
                    ids=[d['id'] for d in runner.gpu_inventory(fb.gpu_ids(args.gpus) if args.gpus else None)['devices']]
                    if args.workers and args.workers>len(ids):
                        raise ValueError('--workers 超过选择的 GPU 数')
                    ids=ids[:min(len(pending),args.workers or len(ids))]
                elif args.gpus:
                    raise ValueError('--gpus 需要 CUDA')
                res=plan_ram_work(args.work_dir,args.layers_per_batch,len(ids) if ids else args.workers,args.blas_threads)
                slots=ids if ids else [None]*min(len(pending),res.workers)
                apply_thread_limits(res.blas_threads)
                with ExitStack() as stack:
                    pools=[stack.enter_context(runner.gpu_pool(res.blas_threads,i)) for i in slots]
                    for i in range(0,len(layers),res.layers_per_batch):
                        batch=layers[i:i+res.layers_per_batch]
                        group=[s for s in pending if s[0] in batch]
                        if not group:
                            continue
                        with tempfile.TemporaryDirectory(dir=res.work_dir,prefix='dy-bands-') as tmp:
                            progress('解压 dY',layers=batch)
                            staged=stage_dy(source,Path(tmp),group,steps,progress)
                            progress('dY 分段统计',layers=batch)
                            jobs=run_jobs(pools,group,staged,original,out,sig,stamp,opts)
                            with closing(jobs):
                                for scope,(n,used_device) in jobs:
                                    complete+=1
                                    print(f'dY {complete}/{len(scopes)} {used_device} {scope}，{n} 条配对',flush=True)
                                    progress('dY 分段统计',layers=batch)
            progress('dY 分段完成',status='success')
        except (Exception,KeyboardInterrupt) as e:
            progress('dY 分段中止',status='failed',reason=str(e))
            raise


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,KeyError,AssertionError) as exc:
        sys.exit(f'dY 补算未完成：{exc}')
