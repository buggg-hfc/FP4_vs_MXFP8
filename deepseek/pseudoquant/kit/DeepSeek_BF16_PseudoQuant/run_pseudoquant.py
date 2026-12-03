#!/usr/bin/env python3
"""Local four-scheme numerical replay of the DeepSeek Schema 2 BF16 capture."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import ExitStack, closing
import fcntl
import gzip
import hashlib
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time

from deepseek_numeric.ram_work import apply_thread_limits, check_write_space, plan_ram_work

BASE = Path('/data/lz/jia_austin_data')
DEFAULT_SOURCE = BASE/'DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30'
SCHEMES = ('mxfp8_train','hif4_thr_3mm','nvint4_dy_ts_ue5m3_3mm','nvfp4_dy_ts_ue5m3_3mm')
GIB = 2**30
WORKER_GPU = None


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.partial')
    with tmp.open('w',encoding='utf8') as dst:
        json.dump(obj,dst,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    tmp.replace(path)


def choose(text, allowed, name):
    if text is None:
        return list(allowed)
    cast = type(allowed[0])
    selected = [cast(t.strip()) for t in text.split(',')]
    if not selected or len(selected)!=len(set(selected)) or set(selected)-set(allowed):
        raise ValueError(f'{name} 需要选择以下不重复的值：{list(allowed)}')
    return [k for k in allowed if k in selected]


def parse_capture_scope(value):
    fields = [v.strip() for v in value.split(',')]
    if (len(fields) != 3 or not all(v.isascii() and v.isdigit() for v in fields[:2])
            or not fields[2]):
        raise argparse.ArgumentTypeError('请使用 层号,rank编号,组件名，例如 5,5,attn.wq_a')
    return int(fields[0]), int(fields[1]), fields[2]


def locate(root):
    from deepseek_numeric.capture_index import READER_SHA256
    doc = json.loads((root/'FINAL_REPORT.json').read_text(encoding='utf-8-sig'))
    if doc.get('collection',{}).get('bf16',{}).get('reader_sha256') != READER_SHA256:
        raise ValueError('未识别 BF16 采集端读取器签名')
    def candidates(method):
        return [p for pattern in ('bf16.tar.zst','bf16.tar.zst.part[0-9]*')
                for p in method(pattern) if p.is_file()]
    parts=candidates(root.glob) or candidates(root.rglob)
    if not parts or len({p.parent for p in parts})!=1 or (len(parts)>1 and any(p.name=='bf16.tar.zst' for p in parts)):
        raise ValueError(f'请在 {root} 提供一套 BF16 分卷或单个 bf16.tar.zst')
    return min(parts), doc['contract']


def scope_name(scope):
    layer,rank,component=scope
    return f'layer_{layer:02d}/rank_{rank}/{component}'


def checkpoint(out,scope):
    return out/'checkpoints'/(scope_name(scope)+'.json.gz')


def is_commit(out,scope,signature):
    path=checkpoint(out,scope)
    if not path.exists():
        return False
    try:
        with gzip.open(path,'rt',encoding='utf8') as f:
            obj=json.load(f)
        if obj['signature']!=signature or obj['scope']!=list(scope) or obj['status']!='success' or not obj['rows']:
            return False
        for row in obj['rows']:
            if row.get('chart_js'):
                rel = row['chart_js']
                chart=out/'report'/rel
                if not chart.is_file() or chart.stat().st_size!=obj['chart_bytes'][rel]:
                    return False
        return True
    except (OSError,EOFError,KeyError,TypeError,ValueError):
        return False


def stage_selected(source, scratch, scopes, steps, report=None):
    from deepseek_numeric.archives import stream_groups
    from deepseek_numeric.capture_index import CORE_FILES, selected_groups
    paths={}
    staged={scope:{s:{} for s in steps} for scope in scopes}
    for scope in scopes:
        layer,rank,component=scope
        for step in steps:
            folder = f'bf16/module_dump/step_{step:04d}/rank_{rank}/layer_{layer:02d}/{component}'
            for filename,role in CORE_FILES.items():
                rel=folder+'/'+filename
                paths['bf16.tar.zst/'+rel]=(scope,step,role,rel)
    seen=set()
    start=time.monotonic()
    last=start
    staged_bytes=0
    archive, cursor, total='bf16.tar.zst', 0, 0

    def tick(force=False):
        nonlocal last
        now=time.monotonic()
        if not force and now-last<20:
            return
        last=now
        elapsed=now-start
        data=dict(archive=archive, compressed_position=cursor, compressed_size=total,
                  staged_members=len(seen), expected_members=len(paths), staged_bytes=staged_bytes,
                  stage_elapsed_s=round(elapsed,1))
        if report is not None:
            report(**data)
        print(f'输入扫描 {cursor/GIB:.2f}/{total/GIB:.2f} GiB，'
              f'已暂存 {len(seen)}/{len(paths)} 个源文件 ({staged_bytes/GIB:.2f} GiB)，'
              f'本批已用 {elapsed:.0f}s。', flush=True)

    def scan(name, pos, size):
        nonlocal archive, cursor, total
        archive, cursor, total=name,pos,size
        tick()

    groups=stream_groups(source,work_dir=scratch,path_filter=paths.__contains__,on_progress=scan)
    for group in selected_groups(groups,paths):
        with closing(iter(group)) as items:
            for m in items:
                scope,step,role,rel=paths[m.name]
                if m.name in seen:
                    raise ValueError(f'BF16 分卷成员重复：{m.name}')
                check_write_space(scratch,m.size)
                target=scratch/rel
                target.parent.mkdir(parents=True,exist_ok=True)
                with m.open() as src:
                    os.link(src.name,target)
                staged[scope][step][role]=target
                seen.add(m.name)
                staged_bytes+=m.size
                tick(force=len(seen)==1)
    tick(force=True)
    return staged


class ScopeProgress:
    """Record coarse worker wall time without synchronizing CUDA on each operation."""
    def __init__(self, out, scope, device):
        self.pid=os.getpid()
        self.scope=scope_name(scope)
        self.device=device
        self.started=time.time()
        self.start=self.since=time.monotonic()
        self.phase='load'
        self.fields={}
        self.totals={}
        self.records=0
        self.stop=threading.Event()
        self.lock=threading.Lock()
        directory=Path(out)/'progress'
        directory.mkdir(exist_ok=True,parents=True)
        slot=device.replace(':','-') if device!='cpu' else f'cpu-{self.pid}'
        self.path=directory/(slot+'.json')
        self.thread=threading.Thread(target=self.heartbeat,daemon=True)

    def __call__(self, phase, **fields):
        with self.lock:
            now=time.monotonic()
            self.totals[self.phase]=self.totals.get(self.phase,0.)+now-self.since
            self.since=now
            self.phase=phase
            self.fields=fields

    def snapshot(self, status):
        with self.lock:
            now=time.monotonic()
            totals=self.totals.copy()
            totals[self.phase]=totals.get(self.phase,0.)+now-self.since
            return dict(status=status,scope=self.scope,device=self.device,pid=self.pid,
                        phase=self.phase,context=self.fields,started_unix=self.started,
                        updated_unix=time.time(),elapsed_s=round(now-self.start,3),
                        phase_elapsed_s=round(now-self.since,3),records=self.records,
                        phase_seconds={k:round(v,3) for k,v in totals.items()})

    def heartbeat(self):
        while not self.stop.wait(15):
            write_json(self.path,self.snapshot('running'))

    def __enter__(self):
        write_json(self.path,self.snapshot('running'))
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        write_json(self.path,self.snapshot('failed' if exc_type else 'finished'))


def process_scope(files,scope,schemes,work,out,opts,signature):
    device='cpu' if WORKER_GPU is None else f'cuda:{WORKER_GPU}'
    with ScopeProgress(out,scope,device) as tracker:
        return _process_scope(files,scope,schemes,work,out,opts,signature,tracker)


def _process_scope(files,scope,schemes,work,out,opts,signature,tracker):
    from deepseek_numeric.pipeline import digest, js, write_text
    from pq_engine import analyze_scope
    from pq_formats import set_profile
    scope=tuple(scope)
    work,out=Path(work),Path(out)
    missing=[(s,r) for s,rs in files.items() for r in ('W','A','dY') if r not in rs]
    issues=[dict(severity='error',step=s,role=r,reason='BF16 源成员缺失') for s,r in missing]
    rows=[]
    chart_bytes={}
    ids=set()
    def emit(meta,stats):
        # The producer supplies stable tensor identity (including scheme/part/stage).
        key=digest('pq-view-1',signature,scope,meta)
        if key in ids:
            raise ValueError(f'重复输出记录：{meta}')
        ids.add(key)
        charts=stats.get('charts') or {}
        row={**meta,'id':key,'metrics':stats['metrics'],'chart_keys':list(charts),
             'statistics_device':opts['stats_device']}
        if charts:
            rel=f'charts/{key[:2]}/{key}.js'
            dest=out/'report'/rel
            write_text(dest,'window.DSN_CHARTS['+js(key)+']='+js(charts)+';')
            chart_bytes[rel]=dest.stat().st_size
            row['chart_js']=rel
        rows.append(row)
        tracker.records=len(rows)
    if any(files.values()):
        set_profile(opts['profile'],opts['carrier'])
        with tempfile.TemporaryDirectory(prefix='pq-cell-',dir=work) as folder:
            issues.extend(analyze_scope(files,scope,schemes,Path(folder),emit,{**opts,'progress':tracker}) or [])
    has_errors = any(i.get('severity','error') in ('error','fatal') for i in issues)
    state='partial' if has_errors or not rows else 'success'
    for issue in issues:
        issue.update(layer=scope[0],rank=scope[1],component=scope[2])
    tracker('write_checkpoint')
    result=dict(signature=signature,scope=list(scope),status=state,rows=rows,issues=issues,chart_bytes=chart_bytes,
                execution_device=tracker.device,statistics_device=opts['stats_device'],
                timing_before_checkpoint=tracker.snapshot(state)['phase_seconds'])
    dest=checkpoint(out,scope)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.gz.partial')
    with gzip.open(tmp,'wt',encoding='utf8',compresslevel=2) as f:
        json.dump(result,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    tmp.replace(dest)
    print(f'{tracker.device} {tracker.scope} 耗时 (s) {tracker.snapshot(state)["phase_seconds"]}',flush=True)
    return state,len(rows)


def gpu_inventory(selection):
    """Inspect visible logical devices in a short-lived spawned process."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('CUDA 计算需要安装支持 CUDA 的 PyTorch。') from exc
    count = torch.cuda.device_count()
    if not count:
        raise ValueError('PyTorch 未发现可见 CUDA 设备，请核对驱动、PyTorch 构建和 CUDA_VISIBLE_DEVICES。')
    selected = list(range(count)) if selection is None else selection
    if any(i >= count for i in selected):
        raise ValueError(f'--gpus 包含不可见编号，当前逻辑编号为 0 至 {count-1}')
    devices = []
    for i in selected:
        gpu = torch.cuda.get_device_properties(i)
        devices.append(dict(id=i, name=gpu.name, capability=[gpu.major,gpu.minor],
                            total_memory_bytes=gpu.total_memory))
    return dict(devices=devices,torch=str(torch.__version__),cuda_build=torch.version.cuda,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'))


def worker_init(threads, gpu=None):
    import torch
    global WORKER_GPU
    WORKER_GPU = gpu
    if gpu is not None:
        torch.cuda.set_device(gpu)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    if gpu is not None:
        torch.backends.cuda.matmul.allow_tf32 = False


def gpu_pool(threads, gpu):
    return ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'),
                               initializer=worker_init,initargs=(threads,gpu))


def gpu_products(batch, pools):
    """Keep a single scope in flight per device and refill whichever device finishes."""
    todo = iter(batch)
    inflight = {}
    def supply(gpu, pool):
        args = next(todo,None)
        if args is not None:
            inflight[pool.submit(process_scope,*args)] = (gpu,pool,args[1])
    try:
        for gpu,pool in pools:
            supply(gpu,pool)
        while inflight:
            finished,_ = wait(inflight,return_when=FIRST_COMPLETED)
            for future in finished:
                gpu,pool,scope = inflight.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    raise RuntimeError(f'cuda:{gpu} 处理 {scope_name(scope)} 时失败：{exc}') from exc
                yield scope,result,f'cuda:{gpu}'
                supply(gpu,pool)
    finally:
        # Finish any already-running siblings before their staged inputs are removed.
        for future in inflight:
            future.cancel()
        wait(inflight)


def products(batch, workers, threads):
    if workers==1:
        for args in batch:
            yield args[1],process_scope(*args),'cpu'
        return
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=worker_init,initargs=(threads,)) as pool:
        jobs={pool.submit(process_scope,*args):args[1] for args in batch}
        for job in as_completed(jobs):
            yield jobs[job],job.result(),'cpu'


def validate_gpus(args, folder, signature):
    """Always require a fresh CLI result, bound to the numerical configuration."""
    report_path = args.out/'gpu_validation.json'
    ids = [g['id'] for g in args.hardware['devices']]
    binding = dict(configuration_signature=signature,profile=args.profile,carrier=args.carrier,
                   gpu_ids=ids,hardware=args.hardware,stats_device=args.stats_device)
    write_json(report_path,dict(status='running',launcher=binding))
    with tempfile.TemporaryDirectory(prefix='gpu-check-',dir=args.out) as temp:
        fresh = Path(temp)/'result.json'
        cmd = [sys.executable,str(folder/'verify_gpu.py'),'--gpus',','.join(map(str,ids)),
               '--profile',args.profile,'--carrier',args.carrier,'--stats-device',args.stats_device,
               '--out',str(fresh)]
        result = {}
        try:
            check = subprocess.run(cmd,check=False)
            result = json.loads(fresh.read_text(encoding='utf8')) if fresh.is_file() else {}
            if check.returncode or result.get('status') != 'passed':
                raise ValueError(f'GPU 数值验证未通过（退出状态 {check.returncode}）：{result.get("reason",result.get("error","详情见报告"))}')
        except (Exception,KeyboardInterrupt) as exc:
            write_json(report_path,{**(result if isinstance(result,dict) else {}),
                                    'status':'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                                    'reason':str(exc),'launcher':binding})
            raise
    write_json(report_path,{**result,'launcher':binding})


def verify_capture_worker(staged, steps, profile, gpu, gpu_tile_mib, carrier, stats_device):
    from pq_real_validation import verify_staged
    return verify_staged(staged,steps,profile,gpu,gpu_tile_mib,carrier,stats_device=stats_device)


def validate_capture(args, staged, steps, signature):
    gpu = args.hardware['devices'][0]['id']
    binding = dict(configuration_signature=signature,gpu_id=gpu,profile=args.profile,carrier=args.carrier,
                   gpu_tile_mib=args.gpu_tile_mib,steps=steps,stats_device=args.stats_device)
    target = getattr(args, 'capture_check_scope', None)
    if target is not None:
        binding['requested_scope'] = dict(zip(('layer','rank','component'),target))
    path = args.out/'gpu_capture_validation.json'
    write_json(path,dict(status='running',launcher=binding))
    try:
        with gpu_pool(args.blas_threads,gpu) as pool:
            result = pool.submit(verify_capture_worker,staged,steps,args.profile,gpu,args.gpu_tile_mib,
                                 args.carrier,args.stats_device).result()
        if result.get('status') != 'passed':
            raise ValueError(f'采集数据 GPU/CPU 数值验证未通过：{result}')
        if target is not None and any(result['scope'].get(k) != v for k,v in binding['requested_scope'].items()):
            raise ValueError(f"实际数值验收位置 {result['scope']} 与请求位置 {target} 不同")
    except (Exception,KeyboardInterrupt) as exc:
        write_json(path,dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                             reason=str(exc),launcher=binding))
        raise
    write_json(path,{**result,'launcher':binding})


def run(args,source,contract,resource,choices):
    from deepseek_numeric.archives import source_signature
    from deepseek_numeric.pipeline import digest
    from pq_formats import numeric_manifest, set_profile
    ranks,layers,mods,steps,schemes,dirs=choices
    scopes=list(itertools.product(layers,ranks,mods))
    target=getattr(args,'capture_check_scope',None)
    opts=dict(profile=args.profile,carrier=args.carrier,steps=steps,positions=args.temporal_positions,
              directions=dirs,operand_stats=not args.skip_operand_stats,
              chunk_size=262144,sample_size=131072,seed=42,device=args.device,
              stats_device=args.stats_device)
    cuda = args.device == 'cuda'
    if cuda:
        opts['gpu_tile_mib'] = args.gpu_tile_mib
    if args.stats_device=='cuda':
        opts['gpu_temporal_mib'] = args.gpu_temporal_mib
    folder=Path(__file__).resolve().parent
    code=hashlib.sha256()
    files = sorted(p for p in folder.rglob('*.py') if not (set(p.relative_to(folder).parts)&{'tests','__pycache__'}))
    for p in files:
        code.update(p.relative_to(folder).as_posix().encode())
        code.update(p.read_bytes())
    set_profile(args.profile,args.carrier)
    config=dict(source=str(args.root),bf16_signature=source_signature(source),contract=contract,
                numerical_recipe=numeric_manifest(),
                code=code.hexdigest(),options=opts,schemes=schemes,ranks=ranks,layers=layers,components=mods)
    if cuda:
        config['cuda_execution'] = {**args.hardware,'matmul_precision':'highest','allow_tf32':False,
                                    'gemm_accumulator':'FP32','temporal_accumulator':'FP64'}
    signature=digest('deepseek-common-input-v1',config)
    config_path=args.out/'configuration.json'
    if config_path.is_file():
        if json.loads(config_path.read_text())!=config:
            raise ValueError('--out 已有不同输入、代码或选择范围的任务，请指定独立结果目录')
    elif any(p.name not in {'.pq.lock','gpu_validation.json','gpu_capture_validation.json','validation_progress.json'}
             for p in args.out.iterdir()):
        raise ValueError('--out 已有其他文件，请指定独立结果目录')
    if not args.validate_only:
        write_json(config_path,config)
    complete=set()
    seen=set(complete)
    partial=set()
    imported=0
    start=time.monotonic()
    def progress(status,phase,**extra):
        summary=dict(status=status,phase=phase,expected_scopes=len(scopes),processed_scopes=len(seen),
                     success_scopes=len(complete),partial_scopes=len(partial),profile=args.profile,
                     carrier=args.carrier,device=args.device,stats_device=args.stats_device,
                     imported_scopes_this_launch=imported,schemes=schemes,steps=steps,
                     elapsed_s=round(time.monotonic()-start,1),**extra)
        if cuda:
            summary.update(gpu_ids=[g['id'] for g in args.hardware['devices']],gpu_tile_mib=args.gpu_tile_mib,
                           workers=args.workers,blas_threads=args.blas_threads)
        write_json(args.out/('validation_progress.json' if args.validate_only else 'summary.json'),summary)
        return summary
    progress('running','核对完成项')
    try:
        from pq_report import publish
        if not args.validate_only:
            complete.update(s for s in scopes if is_commit(args.out,s,signature))
            seen.update(complete)
        pending=[s for s in scopes if s not in complete]
        if cuda:
            progress('running','GPU 合成数据数值验证')
            if pending or target is not None:
                write_json(args.out/'gpu_capture_validation.json',dict(status='not_run',configuration_signature=signature))
            print('正在对选中的每张 GPU 验证数值计算。',flush=True)
            validate_gpus(args,folder,signature)
        if args.reuse_from is not None and not args.validate_only:
            from pq_reuse import reuse_completed
            progress('running','导入旧版已完成位置')
            imported=reuse_completed(args.reuse_from,args.out,config,signature,scopes)
            complete.update(s for s in pending if is_commit(args.out,s,signature))
            seen.update(complete)
            pending=[s for s in pending if s not in complete]
            print(f'本次导入 {imported} 个旧位置；此前完整的数值统计随任务保留。', flush=True)
        if args.validate_only or (target is not None and not pending):
            scope = target or min(scopes,key=lambda s:(s[2]!='attn.wq_a','expert' in s[2]))
            def sample_progress(**info):
                return progress('running','读取真实 BF16 样本',sample_scope=scope_name(scope),**info)
            sample_progress()
            with tempfile.TemporaryDirectory(prefix='pq-validate-',dir=resource.work_dir) as buf:
                staged = stage_selected(source,Path(buf),[scope],steps,report=sample_progress)
                progress('running','真实采集 CPU/GPU 对照',sample_scope=scope_name(scope))
                validate_capture(args,staged,steps,signature)
            if args.validate_only:
                progress('success','数值验证通过',sample_scope=scope_name(scope))
                print(f'数值验证通过，详见 {args.out/"gpu_capture_validation.json"}',flush=True)
                return 0
        print(f'已复用 {len(complete)}/{len(scopes)} 个位置（层、rank、组件），待处理 {len(pending)} 个。',flush=True)
        if pending:
            if not cuda:
                try:
                    import torch
                except ImportError as e:
                    raise ImportError('计算需要现有 Ubuntu 环境中的 CPU PyTorch（建议使用读取采集数据的环境）') from e
                if args.workers==1:
                    worker_init(args.blas_threads)
            checked_capture = False
            with tempfile.TemporaryDirectory(prefix='pq-replay-',dir=resource.work_dir) as jobdir, ExitStack() as stack:
                pools = []
                if cuda:
                    for dev in args.hardware['devices'][:args.workers]:
                        pool = stack.enter_context(gpu_pool(args.blas_threads,dev['id']))
                        pools.append((dev['id'],pool))
                for start_idx in range(0,len(layers),args.layers_per_batch):
                    group_layers=layers[start_idx:start_idx+args.layers_per_batch]
                    group=[s for s in pending if s[0] in group_layers]
                    if not group:
                        continue
                    with tempfile.TemporaryDirectory(prefix='batch-',dir=jobdir) as buf:
                        work=Path(buf)
                        def scan_progress(**info):
                            return progress('running','读取 BF16 分卷',batch_layers=group_layers,**info)
                        scan_progress()
                        print(f'层 {group_layers}，读取 BF16，包含 {len(group)} 个位置。',flush=True)
                        first_check = cuda and not checked_capture
                        selected = group
                        if first_check and target is not None and target not in group:
                            selected = [*group, target]
                        staged=stage_selected(source,work,selected,steps,report=scan_progress)
                        if first_check:
                            progress('running','真实采集 CPU/GPU 对照',batch_layers=group_layers)
                            print('正在第一批真实 BF16 数据上验证 CPU/GPU 数值口径。',flush=True)
                            probe = staged if target is None else {target: staged[target]}
                            validate_capture(args,probe,steps,signature)
                            checked_capture = True
                        tasks=[(staged[s],s,schemes,work,args.out,opts,signature) for s in group]
                        # Recheck capacity after staging actual files; unknown shapes may exceed estimates.
                        free=plan_ram_work(work)
                        active=min(args.workers,len(tasks),max(1,int(free.available_tmpfs_bytes//(12*GIB))),
                                   max(1,int(free.available_ram_bytes//(16*GIB))))
                        if not cuda and active==1 and args.workers>1:
                            # Parent runs this batch and must honour the same native thread budget.
                            torch.set_num_threads(args.blas_threads)
                        resources = dict(batch_layers=group_layers,active_workers=active)
                        if cuda:
                            resources['active_gpu_ids'] = [i for i,_ in pools[:active]]
                        progress('running','伪量化和误差统计',**resources)
                        print(f'开始共同输入回放，工作进程 {active}，每进程最多 {args.blas_threads} 个计算线程。',flush=True)
                        results = gpu_products(tasks,pools[:active]) if cuda else products(tasks,active,args.blas_threads)
                        with closing(results):
                            for scope,(state,nrecords),device in results:
                                seen.add(scope)
                                (complete if state=='success' else partial).add(scope)
                                print(f'位置 {len(seen)}/{len(scopes)}  {device}  {scope_name(scope)}  {state}  {nrecords} 条记录',flush=True)
                                progress('running','伪量化和误差统计',last_scope=scope_name(scope),last_device=device,**resources)
        state='success' if len(complete)==len(scopes) else 'partial'
        summary=progress('running','生成报告')
        report_summary=publish(args.out,[checkpoint(args.out,s) for s in scopes if s in seen],
                               {**summary,'status':state,'phase':'完成'})
        progress(state,'完成',report='report/index.html',total_records=report_summary['total_records'],
                 issue_counts=report_summary['issue_counts'],record_kinds=report_summary['record_kinds'])
        print(f'{state}  {args.out/"report"/"index.html"}',flush=True)
        return 0 if state=='success' else 3
    except (Exception,KeyboardInterrupt) as exc:
        progress('interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed','作业中止',reason=str(exc))
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--out',type=Path,help='默认以 CPU/GPU 模式选择独立的结果目录')
    p.add_argument('--work-dir',type=Path,default=Path('/dev/shm'),help='张量临时数据的 tmpfs 目录')
    p.add_argument('--profile',choices=('sft-v2','h20-r2'),default='sft-v2')
    p.add_argument('--carrier',choices=('fp32','bf16-round-fp32'),default='fp32')
    p.add_argument('--ranks',help='逗号分隔的 rank 编号')
    p.add_argument('--layers',help='逗号分隔的层号')
    p.add_argument('--components',help='逗号分隔的完整组件名')
    p.add_argument('--steps',help='逗号分隔的采集步号')
    p.add_argument('--schemes',help='逗号分隔的方案名，默认全部四种')
    p.add_argument('--directions',help='逗号分隔的 Y,dX,dW，默认三种')
    p.add_argument('--skip-operand-stats',action='store_true',help='仅报告所选 GEMM 输出与误差')
    p.add_argument('--temporal-positions',choices=('verified','slots'),default='verified')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--stats-device',choices=('auto','cpu','cuda'),default='auto',
                   help='统计设备。auto 随回放设备选择，在 CUDA 上启用 GPU 统计。')
    p.add_argument('--gpu-temporal-mib',type=int,default=512,
                   help='每个工作进程用于长期驻留 FP64 累计张量的显存 MiB，0 采用 tmpfs 后备分块处理')
    p.add_argument('--gpus',help='CUDA_VISIBLE_DEVICES 内的逻辑编号（如 0,1），默认所有可见 GPU')
    p.add_argument('--gpu-tile-mib',type=int,default=128,help='CUDA 分块目标 MiB，默认 128')
    p.add_argument('--workers',type=int)
    p.add_argument('--blas-threads',type=int,help='每个工作进程的 PyTorch/BLAS 数值线程上限')
    p.add_argument('--layers-per-batch',type=int)
    p.add_argument('--plan',action='store_true',help='显示资源和采集选择后退出')
    p.add_argument('--capture-check-scope',type=parse_capture_scope,metavar='LAYER,RANK,COMPONENT',
                   help='锁定 CUDA 真实数值校验位置，需在所选范围内，失败立即停止')
    p.add_argument('--validate-only',action='store_true',help='CUDA 各卡数值验证和一个真实采集位置的 CPU/GPU 对照后退出')
    p.add_argument('--reuse-from',type=Path,help='导入指定旧 GPU 作业的完整位置及图表，源目录只读，用于继续跑剩余位置')
    args=p.parse_args(argv)
    args.root=args.root.expanduser().resolve()
    if args.stats_device=='auto':
        args.stats_device=args.device
    if args.stats_device=='cuda' and args.device!='cuda':
        p.error('--stats-device cuda 需要 --device cuda')
    if args.gpu_temporal_mib<0:
        p.error('--gpu-temporal-mib 必须大于或等于 0')
    if args.out is None:
        if args.stats_device=='cuda':
            args.out=BASE/'deepseek_bf16_pseudoquant_gpu_fast'
        else:
            args.out=BASE/('deepseek_bf16_pseudoquant_gpu' if args.device=='cuda' else 'deepseek_bf16_pseudoquant')
    args.out=args.out.expanduser().resolve()
    if args.reuse_from is not None:
        args.reuse_from=args.reuse_from.expanduser().resolve()
        if args.validate_only or args.stats_device!='cuda' or args.reuse_from==args.out:
            p.error('--reuse-from 仅用于正式 CUDA 加速统计，--out 须与旧任务目录不同')
    work=args.work_dir.expanduser().resolve()
    if args.root==args.out or args.out in args.root.parents or args.root in args.out.parents or work==args.root or args.root in work.parents:
        p.error('结果与工作目录须独立于输入目录')
    for val in (args.workers,args.blas_threads,args.layers_per_batch,args.gpu_tile_mib):
        if val is not None and val<1:
            p.error('进程、线程、批次和 CUDA 分块参数必须为正数')
    if args.device=='cpu' and (args.gpus is not None or args.validate_only or args.capture_check_scope is not None):
        p.error('--gpus、--capture-check-scope 和 --validate-only 需要 --device cuda')
    if args.device=='cuda' and args.carrier!='fp32':
        p.error('CUDA 回放使用已验证的 FP32 操作数载体，请设置 --carrier fp32')
    if args.profile=='h20-r2' and args.carrier!='fp32':
        p.error('H20 R2 配方使用 FP32 GEMM，请设置 --carrier fp32')
    source,contract=locate(args.root)
    choices=(choose(args.ranks,list(range(contract['ranks'])),'rank'),
             choose(args.layers,sorted(contract['layers']),'layer'),
             choose(args.components,contract['modules'],'component'),
             choose(args.steps,sorted(contract['collected_steps']),'step'),
             choose(args.schemes,SCHEMES,'scheme'),choose(args.directions,['Y','dX','dW'],'direction'))
    r,l,c,s,_,_=choices
    if args.capture_check_scope is not None:
        layer, rank, component = args.capture_check_scope
        if layer not in l or rank not in r or component not in c:
            p.error('--capture-check-scope 必须属于选定的层、rank 和组件')
    res=plan_ram_work(work)
    stage_gib=max(1,24*len(r)/8*len(c)/4*len(s)/3)
    args.hardware=None
    if args.device=='cuda':
        selection=None
        if args.gpus is not None:
            items=[v.strip() for v in args.gpus.split(',')]
            if not all(v.isascii() and v.isdigit() for v in items):
                p.error('--gpus 使用逗号分隔的非负逻辑 GPU 编号，如 0,1')
            selection=[int(v) for v in items]
            if len(set(selection))!=len(selection):
                p.error('--gpus 的逻辑设备编号必须互不重复')
        os.environ['NVIDIA_TF32_OVERRIDE']='0'
        os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']='0'
        with ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as probe:
            args.hardware=probe.submit(gpu_inventory,selection).result()
        devices=args.hardware['devices']
        if args.workers and args.workers>len(devices):
            p.error(f'每张卡最多一个计算进程，--workers 上限为 {len(devices)}')
        args.workers=args.workers or min(len(devices),len(r)*len(c)*len(l))
        for dev in devices:
            print(f'cuda:{dev["id"]}  {dev["name"]}  {dev["total_memory_bytes"]/GIB:.1f} GiB',flush=True)
        print(f'可使用的工作卡 {[dev["id"] for dev in devices[:args.workers]]}，每卡一个进程，'
              f'CUDA 分块 {args.gpu_tile_mib} MiB。',flush=True)
    else:
        args.workers=args.workers or max(1,min(8,res.cpu_count//(args.blas_threads or 6),
            int(res.available_ram_bytes/GIB/24),int(res.available_tmpfs_bytes/GIB/16),len(r)*len(c)*len(l)))
    args.blas_threads=args.blas_threads or max(1,min(8,res.cpu_count//args.workers))
    args.layers_per_batch=args.layers_per_batch or max(1,min(6,len(l),
        int((res.available_tmpfs_bytes/GIB*.75-args.workers*12)/stage_gib),
        int((res.available_ram_bytes/GIB*.75-args.workers*18)/stage_gib)))
    print(f'范围 {len(l)} 层 × {len(r)} ranks × {len(c)} 组件 × {len(s)} 步，'
          f'仅 BF16 分卷，{args.profile}/{args.carrier}，GEMM={args.device}，统计={args.stats_device}。',flush=True)
    if args.stats_device=='cuda':
        print(f'每个进程的常驻 FP64 累计显存预算 {args.gpu_temporal_mib} MiB，输出 {args.out}。',flush=True)
    print(f'CPU {res.cpu_count}，可用内存 {res.available_ram_bytes/GIB:.1f} GiB，'
          f'tmpfs {res.available_tmpfs_bytes/GIB:.1f} GiB；每批 {args.layers_per_batch} 层，'
          f'最多 {args.workers} 进程 × {args.blas_threads} 线程。',flush=True)
    if args.workers*args.blas_threads>res.cpu_count:
        print('设置的计算线程总数大于当前可用 CPU 配额。',flush=True)
    if args.plan:
        return 0
    apply_thread_limits(args.blas_threads)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.pq.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('同一输出目录已有伪量化任务')
        return run(args,source,contract,res,choices)


if __name__=='__main__':
    def stop(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError,TypeError,OSError,KeyError,ImportError,RuntimeError,FloatingPointError) as exc:
        sys.exit(f'伪量化回放未完成：{exc}')
