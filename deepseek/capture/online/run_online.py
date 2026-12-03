#!/usr/bin/env python3
"""Full DeepSeek capture statistics with tmpfs-only tensor staging."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

from deepseek_numeric.ram_work import apply_thread_limits, plan_ram_work


BASE = Path('/data/deepseek')
ROOT = BASE / 'DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30'


@contextmanager
def job_work_dir(parent):
    # Hand every child and library the same private RAM-backed temp directory.
    old_env = {key:os.environ.get(key) for key in ('TMPDIR','TMP','TEMP')}
    previous = tempfile.tempdir
    with tempfile.TemporaryDirectory(prefix='deepseek-online-', dir=parent) as folder:
        try:
            for key in old_env:
                os.environ[key] = folder
            tempfile.tempdir = folder
            yield Path(folder)
        finally:
            tempfile.tempdir = previous
            for key,value in old_env.items():
                if value is None:
                    os.environ.pop(key,None)
                else:
                    os.environ[key] = value


def main(argv=None):
    p = argparse.ArgumentParser(description='全量 W/A/dY 和局部 GEMM 统计。张量临时文件仅写入 tmpfs。')
    p.add_argument('--root',type=Path,default=ROOT,help='采集分卷和 FINAL_REPORT.json 所在目录')
    p.add_argument('--out',type=Path,default=BASE/'deepseek_online_results',help='统计结果和续跑索引')
    p.add_argument('--work-dir',type=Path,default=Path('/dev/shm'),help='已有或位于 tmpfs 的临时目录')
    p.add_argument('--plan',action='store_true',help='打印本机可用资源及并行参数后退出')
    p.add_argument('--layers-per-batch',type=int,help='每个压缩流扫描批次暂存的层数，默认自动')
    p.add_argument('--workers',type=int,help='并行工作进程上限，默认按内存与 CPU 配额选择')
    p.add_argument('--blas-threads',type=int,help='每个进程的 BLAS/OpenMP 线程数，默认自动')
    p.add_argument('--temporal-positions',choices=('verified','slots'),default='verified',
                   help='激活梯度默认追踪可验证的输入坐标，slots 模式按相同数组下标累计')
    args = p.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    work = args.work_dir.expanduser().resolve()
    if args.root == args.out or args.root in args.out.parents or args.out in args.root.parents:
        p.error('--out 与采集目录须使用相互独立的路径')
    if work == args.root or args.root in work.parents:
        p.error('--work-dir 应在采集目录外')
    plan = plan_ram_work(work,args.layers_per_batch,args.workers,args.blas_threads)
    print(f'可用 CPU 配额 {plan.cpu_count}，系统/容器内存余量 {plan.available_ram_bytes/2**30:.1f} GiB，'
          f'tmpfs {plan.work_dir} 可用 {plan.available_tmpfs_bytes/2**30:.1f} GiB',flush=True)
    print(f'每批 {plan.layers_per_batch} 层，最多 {plan.workers} 个工作进程，'
          f'每进程 {plan.blas_threads} 个 BLAS 线程。持久结果 {args.out}',flush=True)
    for note in plan.notes:
        print(note,flush=True)
    if args.plan:
        return 0
    # Worker processes inherit these settings before importing numerical libraries.
    apply_thread_limits(plan.blas_threads)
    from deepseek_numeric.capture_index import release_report
    from deepseek_numeric.pipeline import js, write_text
    from run_full_analysis import run
    release = release_report(args.root)
    if not release:
        p.error('采集根目录缺少本版本的 FINAL_REPORT.json，请检查 --root')
    args.layers_per_batch = plan.layers_per_batch
    args.workers = plan.workers
    args.stats_only = True
    args.keep_operand_sums = False
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.full_analysis.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('另一个任务正在写入相同的 --out')
        if not (args.out/'configuration.json').exists() and any(
                (args.out/name).exists() for name in ('operands','dw_all','summary.json')):
            p.error('--out 已有其他分析产物，请使用独立结果目录')
        with job_work_dir(plan.work_dir) as scratch:
            args.work_dir = scratch
            print(f'本次 RAM 临时目录 {scratch}',flush=True)
            status_file = args.out/'summary.json'
            previous = status_file.stat().st_mtime_ns if status_file.exists() else None
            try:
                return run(args,release['contract'])
            except (Exception,KeyboardInterrupt) as exc:
                # Only update the current job's status, after it claimed this output.
                if status_file.is_file() and status_file.stat().st_mtime_ns != previous:
                    summary = json.loads(status_file.read_text())
                    if summary.get('status')=='running':
                        summary.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                                       reason=f'{type(exc).__name__}: {exc}')
                        write_text(status_file,js(summary))
                raise


if __name__ == '__main__':
    def terminate(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError,OSError,KeyError,ImportError) as exc:
        sys.exit(f'在线统计未完成：{exc}')
