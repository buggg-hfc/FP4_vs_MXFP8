#!/usr/bin/env python3
"""Analyze the complete capture and replay full local dW using one staged layer batch at a time."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

import bulk_dw
from deepseek_numeric.archives import source_signature
from deepseek_numeric.capture_index import CORE_FILES, path_identity, release_report
from deepseek_numeric.dashboard import render_dashboard
from deepseek_numeric.pipeline import csv_table, digest, js, process, write_text

BASE = Path('/data/deepseek')
DEFAULT_CAPTURE = BASE / 'DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30'
GIB = 2 ** 30


def available_memory():
    # Containers can have a much smaller RAM allowance than their Linux host.
    try:
        mem = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
                   if s.startswith('MemAvailable:'))
    except (OSError, StopIteration, ValueError):
        return 0
    for limit_file, use_file in (('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),
                                 ('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')):
        try:
            mem = min(mem, int(Path(limit_file).read_text())-int(Path(use_file).read_text()))
        except (OSError, ValueError):
            continue
    return max(mem, 0)


def auto_work(out, batch):
    shm = Path('/dev/shm')
    if shm.is_dir() and os.access(shm, os.W_OK):
        # Only use RAM-backed staging automatically when there is headroom.
        if shutil.disk_usage(shm).free >= (64*batch+48)*GIB and available_memory() >= (64*batch+128)*GIB:
            return shm / ('deepseek_numeric_' + str(os.getuid()) + '_' + digest(str(out))[:12])
    return out / 'work'


def expected_paths(contract, layer):
    return {f'{run}.tar.zst/{run}/module_dump/step_{step:04d}/rank_{rank}/layer_{layer:02d}/{component}/{file}'
            for run in contract['precision'] for step in contract['collected_steps']
            for rank in range(contract['ranks']) for component in contract['modules'] for file in CORE_FILES}


def make_view(staged, view, expected):
    names = set()
    for file in staged.rglob('*.pt'):
        meta = path_identity(file.as_posix())
        if not meta:
            raise ValueError(f'Unrecognized staged member {file}')
        run = meta['run']
        name = (f'{run}.tar.zst/{run}/module_dump/step_{meta["step"]:04d}/rank_{meta["rank"]}/'
                f'layer_{meta["layer"]:02d}/{meta["component"]}/{file.name}')
        if name not in expected or name in names:
            raise ValueError(f'Unexpected or duplicate staged capture member {name}')
        dest = view / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(file.resolve())
        names.add(name)
    return names


def finished(out, signature, lean=False):
    try:
        stamp = json.loads((out/'finished.json').read_text())
        report = out/'report'
        required = (('pairing.csv.gz','issues.csv.gz','summary.json','records.jsonl') if lean else
                    ('index.html','pairing.csv','coverage.csv','issues.csv','metrics.csv','summary.json','records.jsonl'))
        if (stamp.get('signature') != signature or any(not (report / n).is_file() for n in required)):
            return False
        if json.loads((report/'summary.json').read_text())['status'] != 'success':
            return False
        checked = set()
        n = 0
        with (report / 'records.jsonl').open(encoding='utf8') as src:
            for line in src:
                row = json.loads(line)
                n += 1
                if row.get('chart_js') and not (report/row['chart_js']).is_file():
                    return False
                path = row.get('latest_file')
                if path and path not in checked:
                    arr = np.load(out/path, mmap_mode='r', allow_pickle=False)
                    if (list(arr.shape) != row['shape'] or arr.dtype != np.float64 or
                            (out/path).stat().st_size != arr.offset + arr.nbytes):
                        return False
                    del arr
                    checked.add(path)
        return n == stamp['rows'] and n > 0
    except (OSError, ValueError, KeyError, EOFError):
        return False


def analyze_layer(layer, staged, output, work, contract, source_id, keep_sums, positions, lean=False):
    output.mkdir(parents=True, exist_ok=True)
    (output/'finished.json').unlink(missing_ok=True)
    expected = expected_paths(contract, layer)
    with tempfile.TemporaryDirectory(prefix='operand_views_',dir=work) as folder:
        view = Path(folder)
        names = make_view(staged, view, expected)
        missing = sorted(expected - names)
        idx = dict(signature=digest('full-layer-v1',source_id,layer), entries=[
            dict(path=n, fingerprint=digest(source_id,n)) for n in sorted(names)], documents={},
            issues=[dict(path=p,reason='采集契约中的文件缺失') for p in missing],
            mode='staged_contract', release_schema2=True)
        args = SimpleNamespace(layers=str(layer), path_glob='*', raw_only=False, aligned_rows=False,
                               require_ids=False, temporal=True, temporal_positions=positions,
                               expected=sorted(contract['collected_steps']),
                               retain_temporal_sums=keep_sums, cache_gib=8, temporal_cache_gib=16,
                               lean_report=lean, progress_every=10, chunk_size=262144, sample_size=131072, seed=42)
        if names:
            status = process(args, idx, view, output, work, [])
        else:
            print(f'第 {layer} 层缺失全部 {len(expected)} 个核心文件', flush=True)
            report = output/'report'
            report.mkdir(parents=True,exist_ok=True)
            write_text(report/'records.jsonl','')
            extension = '.csv.gz' if lean else '.csv'
            csv_table(report/('pairing'+extension), [], ('status','reason'))
            csv_table(report/('issues'+extension), idx['issues'], ('path','reason'))
            if not lean:
                csv_table(report/'metrics.csv', [], ('kind','run','role'))
                csv_table(report/'coverage.csv', [], ('run','role','elements','tensors'))
                render_dashboard(report, [])
            write_text(report/'summary.json', js(dict(status='empty', members=0, candidate_members=0,
                       kinds={}, failed_members=0, issues=len(missing), filters={'layer':[str(layer)]})))
            status = 3
    summary_path = output/'report'/'summary.json'
    summary = json.loads(summary_path.read_text())
    summary.update(expected_contract_members=len(expected), missing_contract_members=len(missing),
                   retained_operand_sums=keep_sums, source_signature=source_id)
    if missing:
        status = 3
        summary['status'] = 'partial'
    write_text(summary_path, js(summary))
    if status == 0:
        write_text(output/'finished.json', js(dict(signature=source_id,rows=sum(summary['kinds'].values()))))
    return status


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=DEFAULT_CAPTURE)
    cli.add_argument('--out',type=Path,default=BASE/'deepseek_full_results')
    cli.add_argument('--work-dir',type=Path,help='默认根据可用空间在 /dev/shm 与输出盘中选择')
    cli.add_argument('--layers-per-batch',type=int,default=1,help='每次扫压缩流时暂存几层，默认一层')
    cli.add_argument('--keep-operand-sums',action='store_true',
                     help='额外长期保存 W/A/dY 的全尺寸 FP64 累计张量。默认保留其累计统计和完整局部 dW 张量')
    cli.add_argument('--temporal-positions',choices=('verified','slots'),default='verified',
                     help='激活/梯度跨步默认核对 token 或样本身份及专家路由，slots 显式按同 shape 的槽位跟踪')
    args = cli.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if args.layers_per_batch < 1:
        cli.error('--layers-per-batch 需要为正数')
    args.work_dir = (args.work_dir or auto_work(args.out,args.layers_per_batch)).expanduser().resolve()
    if (not args.root.is_dir() or any(p == args.root or args.root in p.parents for p in (args.work_dir,args.out))):
        cli.error('请指定有效的采集根目录，并将输出和临时目录放在数据集外')
    release = release_report(args.root)
    if not release:
        cli.error('采集根目录缺少此版本 Schema 2 的 FINAL_REPORT.json')
    contract = release['contract']
    args.out.mkdir(parents=True,exist_ok=True)
    args.work_dir.mkdir(parents=True,exist_ok=True)
    with (args.out/'.full_analysis.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            cli.error('此输出目录已有全量任务运行')
        try:
            return run(args,contract)
        except (OSError, KeyError, ValueError, ImportError, KeyboardInterrupt) as exc:
            print(f'全量作业中止：{type(exc).__name__} {exc}',file=sys.stderr,flush=True)
            raise


def run(args,contract):
    online = getattr(args,'stats_only', False)
    workers = getattr(args,'workers',1)
    fingerprint = source_signature(args.root)
    source_id = digest('complete-capture-v1',fingerprint,bulk_dw.package_hash(),
                       hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       args.keep_operand_sums,args.temporal_positions)
    config_file = args.out/'configuration.json'
    config = dict(capture=str(args.root),source_signature=fingerprint,keep_operand_sums=args.keep_operand_sums,
                  temporal_positions=args.temporal_positions)
    if online:
        config.update(stats_only=True)
        source_id = digest('online-stats-v1',source_id)
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError('同一输出目录的采集来源、分卷签名或张量保留选项已改变，请选择新的 --out')
    write_text(config_file, js(config))
    print(f'临时目录 {args.work_dir}（可用 {shutil.disk_usage(args.work_dir).free/GIB:.1f} GiB）', flush=True)
    print(f'持久结果 {args.out}（可用 {shutil.disk_usage(args.out).free/GIB:.1f} GiB）', flush=True)
    output = args.out/'operands'
    layers_dir = output/'layers'
    layers_dir.mkdir(parents=True,exist_ok=True)
    layers_ok = set()
    def layer_dir(layer):
        return layers_dir/f'layer_{layer:02d}'
    def skip_layer(layer):
        if finished(layer_dir(layer),source_id,lean=online):
            layers_ok.add(layer)
            return True
        return False
    def visit(layer,stage):
        print(f'分析第 {layer} 层的原值、配对和跨步误差',flush=True)
        rc = analyze_layer(layer,stage,layer_dir(layer),args.work_dir,contract,source_id,
                           args.keep_operand_sums,args.temporal_positions,online)
        if rc == 0:
            layers_ok.add(layer)
    def visit_batch(batch):
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from multiprocessing import get_context
        from deepseek_numeric.ram_work import operand_worker_count
        n = operand_worker_count(args.work_dir,workers,len(batch))
        if n <= 1:
            for layer,stage in batch:
                visit(layer,stage)
            return
        print(f'并行统计 {len(batch)} 层输入，最多 {n} 个进程',flush=True)
        with ProcessPoolExecutor(max_workers=n,mp_context=get_context('spawn')) as pool:
            tasks = {pool.submit(analyze_layer,layer,stage,layer_dir(layer),args.work_dir,contract,
                                 source_id,False,args.temporal_positions,True):layer for layer,stage in batch}
            for task in as_completed(tasks):
                if task.result()==0:
                    layers_ok.add(tasks[task])

    status_file = args.out/'summary.json'
    write_text(status_file, js(dict(status='running', requested_layers=contract['layers'], **config)))
    command = ['--root',str(args.root),'--out',str(args.out/'dw_all'),
               '--work-dir',str(args.work_dir),'--layers-per-batch',str(args.layers_per_batch)]
    if online:
        rc_dw = bulk_dw.main([*command,'--stats-only','--workers',str(workers)],
                             on_stage_batch=visit_batch,skip_stage=skip_layer)
    else:
        rc_dw = bulk_dw.main(command,on_stage=visit,skip_stage=skip_layer)
    # Use the same argument validation and publication path as the standalone merger.
    import subprocess
    rc_merge = subprocess.run([sys.executable,str(Path(__file__).with_name('combine_capture_reports.py')),
                               '--out',str(output),'--layers-dir',str(layers_dir),
                               '--capture-root',str(args.root)]).returncode
    complete = (rc_dw == 0 and rc_merge == 0 and layers_ok == set(contract['layers']))
    final = dict(status='success' if complete else 'partial', **config,
                 complete_operand_layers=sorted(layers_ok), requested_layers=contract['layers'],
                 dw_exit=rc_dw, merged_report_exit=rc_merge,
                 operands_summary='operands/report/summary.json', dW_summary='dw_all/summary.json')
    write_text(status_file, js(final))
    print(js(final), flush=True)
    return 0 if complete else 3


if __name__=='__main__':
    try:
        sys.exit(main())
    except (OSError, ImportError, KeyError, ValueError) as exc:
        sys.exit(f'全量分析未完成：{exc}')
