#!/usr/bin/env python3
"""Replay existing local output pairs and append small-value band statistics as sidecars."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


SCHEMA = 'deepseek-full-bands-scope-v1'
BAND_SCHEMA = 'pq.bands.v1'
BOUNDARIES = ('raw_gemm', 'applied_bf16')
ROW_FIELDS = ('id', 'layer', 'rank', 'component', 'expert', 'microbatch', 'step',
              'run', 'reference_run', 'direction', 'role', 'boundary', 'kind',
              'quant_part', 'shape', 'dtype', 'representation')


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('需要正整数')
    return value


def gpu_ids(text):
    items = text.split(',')
    if not all(v.strip().isascii() and v.strip().isdigit() for v in items):
        raise argparse.ArgumentTypeError('GPU 逻辑编号示例：0,1,2')
    values = [int(v) for v in items]
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError('GPU 编号不能重复')
    return values


def read_gz(path):
    with gzip.open(path, 'rt', encoding='utf8') as src:
        return json.load(src)


def pair_rows(data, scope, signature):
    if (data['signature'] != signature or data['scope'] != list(scope)
            or data['status'] != 'success'):
        raise ValueError(f'原位置 {scope} 不完整或与 configuration.json 不匹配')
    rows = {}
    ids = set()
    for row in data['rows']:
        if (row.get('kind') != 'pair' or row.get('quant_part') != 'output'
                or row.get('boundary') not in BOUNDARIES):
            continue
        key = tuple(row[k] for k in ('expert', 'microbatch', 'step', 'role', 'run', 'boundary'))
        if (key in rows or row['id'] in ids or row.get('reference_run') != 'bf16'
                or tuple(row[k] for k in ('layer','rank','component')) != tuple(scope)):
            raise ValueError(f'原位置 {scope} 的输出对身份无效或重复：{key}')
        rows[key] = row
        ids.add(row['id'])
    return rows


def completed(dest, scope, signature, binding, expected_ids):
    if not dest.exists():
        return False
    try:
        data = read_gz(dest)
        rows = data['rows']
        return (data['schema'] == SCHEMA and data['status'] == 'success'
                and data['scope'] == list(scope) and data['signature'] == signature
                and data['band_signature'] == binding and len(rows) == len(expected_ids)
                and {row['id'] for row in rows} == expected_ids
                and all(row['bands']['schema'] == BAND_SCHEMA and len(row['bands']['scale']) == 7
                        and len(row['bands']['rank']) == 5 for row in rows))
    except (OSError, EOFError, KeyError, TypeError, ValueError):
        return False


def compute_candidate(backend, g, role, scheme, try_resident, original_operands):
    import pq_formats as fmt
    from pq_engine import _native_output, _nonempty, _parts
    a, b = g.left.data, g.right.data
    if not _nonempty(a) or not _nonempty(b):
        return g.raw_reference
    lhs_is_dy = g.left.meta['role'] == 'dY'
    if try_resident:
        result = backend.try_resident_step(a, b, scheme, lhs_is_dy=lhs_is_dy)
        if result is not None:
            return _native_output(role, result[-1])
    if backend is not fmt and not original_operands:
        result = backend.quantized_gemm(a, b, scheme, lhs_is_dy=lhs_is_dy)
    else:
        result = backend.matmul_parts(_parts(g.left, 'left', scheme, backend),
                                      _parts(g.right, 'right', scheme, backend))
    return _native_output(role, result)


def check_legacy_row(old, bands, size):
    """Compare full unsampled scalars, including zero-reference coordinates, for each old output."""
    m = old['metrics']
    actual = bands['source_metrics']
    n = actual['paired_finite_count']
    label = f'{old["id"]} {old["run"]}/{old["role"]}/step={old["step"]}/{old["boundary"]}'
    if (size != m['paired_count'] or n != m['paired_finite_count'] or bands['valid_n'] != n
            or actual['ref_nonzero_count'] != m['ref_nonzero_count']):
        raise ValueError(f'原行元素数/有限数/非零参考数不一致：{label} '
                         f'{(size,n,actual["ref_nonzero_count"])} vs '
                         f'{(m["paired_count"],m["paired_finite_count"],m["ref_nonzero_count"])}')
    if (sum(b['n'] for b in bands['rank']) != bands['sample_n']
            or sum(b['n'] for b in bands['scale']) != actual['ref_nonzero_count']):
        raise ValueError(f'分段覆盖不一致：{label}')
    if n == 0:
        return
    # Identical FP32 GEMMs match to FP64 reduction roundoff. Full versus striped
    # GEMMs can associate differently. Keep a small signal-relative floor plus a
    # relative allowance on the error metric itself. Counts always match exactly.
    for metric, got, want in (('scale', bands['scale_value'], m['segment_reference_scale']),
                              ('mae', actual['mae'], m['abs_mean']),
                              ('rmse', actual['rmse'], m['rmse']),
                              ('abs_max', actual['abs_max'], m['abs_max'])):
        atol = 2e-6 * actual['ref_rms'] if metric != 'scale' else 0.
        if not math.isclose(got, want, rel_tol=3e-4, abs_tol=atol):
            raise ValueError(f'补算与原行不一致：{label} {metric} '
                             f'原={want!r} 补={got!r} (rtol=3e-4, atol={atol:g})')


def replay_code_hash(folder):
    """Use exactly the V4 launcher's file-order and path hashing convention."""
    code = hashlib.sha256()
    paths = sorted(p for p in folder.rglob('*.py')
                   if not set(p.relative_to(folder).parts) & {'tests','__pycache__'})
    for path in paths:
        code.update(path.relative_to(folder).as_posix().encode())
        code.update(path.read_bytes())
    return code.hexdigest()


def calculate_scope(staged, scope, opts, expected, device, original_stats):
    import pq_formats as fmt
    from pq_engine import _input_views, _build, _native_output, REGIONS, USAGE
    from pq_full_bands import full_band_stats
    fmt.set_profile(opts['profile'], opts['carrier'])
    backend = fmt
    if device != 'cpu':
        from pq_cuda_engine import CudaBackend
        backend = CudaBackend(opts['profile'], opts.get('gpu_tile_mib', 128),
                              device=device, carrier=opts['carrier'])
    resident = device != 'cpu' and original_stats == 'cuda'
    kwargs = {k:opts[k] for k in ('chunk_size','sample_size','seed')}
    groups = _input_views(staged, scope, [])
    requested = {}
    for expert, micro, step, role, scheme, boundary in expected:
        by_step = requested.setdefault((expert, micro, role), {})
        by_step.setdefault(step, {}).setdefault(scheme, []).append(boundary)
    for (expert, micro, role), steps in requested.items():
        slots = groups.get((expert, micro), {})
        base = dict(layer=scope[0], rank=scope[1], component=scope[2], expert=expert,
                    microbatch=micro, direction=REGIONS[role], schema_version=2,
                    phase='forward' if role == 'Y' else 'backward', consumer_role=USAGE[role])
        # Match the original admission budget for this expert, microbatch and direction.
        cache_bytes = 512 * 2**20
        reference_steps = {}
        for step in sorted(steps):
            issues = []
            g = _build(step, slots.get(step, {}), role, base, issues)
            if g is None:
                raise ValueError(f'原行找不到可配对输入：{scope} {expert}/{micro}/{role}/{step} {issues}')
            ref = None
            if resident:
                ref = backend.try_resident_reference(g.left.data, g.right.data, cache_bytes=cache_bytes)
            if ref is None:
                ref = backend.reference_gemm(g.left.data, g.right.data)
            if ref.is_cuda:
                cache_bytes -= ref.numel() * ref.element_size()
            g.raw_reference = _native_output(role, ref)
            reference_steps[step] = g
            del ref
        for step, g in reference_steps.items():
            for scheme, boundaries in steps[step].items():
                val = compute_candidate(backend, g, role, scheme, resident, opts['operand_stats'])
                for boundary in boundaries:
                    key = (expert, micro, step, role, scheme, boundary)
                    old = expected[key]
                    if (list(g.raw_reference.shape) != old['shape']
                            or old['direction'] != REGIONS[role]
                            or g.output['source_keys'] != old['source_keys']
                            or g.output['source_paths'] != old['source_paths']):
                        raise ValueError(f'原始张量来源/形状不一致：{old["id"]} {key}')
                    if boundary == 'raw_gemm':
                        x, y = g.raw_reference, val
                    else:
                        x, y = backend.applied_output(g.raw_reference), backend.applied_output(val)
                    bands = full_band_stats(x, y, device=device, **kwargs)
                    check_legacy_row(old, bands, x.numel())
                    yield {**{k:old[k] for k in ROW_FIELDS}, 'bands':bands}
                    del x, y, bands
                del val
        reference_steps.clear()


def run_scope(files, scope, original, out, opts, signature, binding):
    import run_pseudoquant as runner
    import torch
    device = 'cpu' if runner.WORKER_GPU is None else f'cuda:{runner.WORKER_GPU}'
    data = read_gz(runner.checkpoint(original, scope))
    expected = pair_rows(data, scope, signature)
    original_stats = data.get('statistics_device', opts.get('stats_device', 'cpu'))
    del data
    header = dict(schema=SCHEMA, signature=signature, band_signature=binding, scope=list(scope),
                  status='success', execution_device=device, pair_rows=len(expected))
    dest = runner.checkpoint(out, scope)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.gz.partial')
    seen = set()
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    try:
        with torch.inference_mode(), gzip.open(tmp, 'wt', encoding='utf8', compresslevel=3) as dst:
            dst.write(encoder.encode(header)[:-1] + ',"rows":[')
            for row in calculate_scope(files, scope, opts, expected, device, original_stats):
                dst.write((',' if seen else '') + encoder.encode(row))
                if row['id'] in seen:
                    raise ValueError(f'重复结果：{row["id"]}')
                seen.add(row['id'])
            dst.write(']}')
        if seen != {r['id'] for r in expected.values()}:
            raise ValueError(f'位置 {scope} 未产出每个所需原行')
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return len(seen), device


def same_bands(x, y, path=()):
    if isinstance(x, dict):
        if not isinstance(y, dict) or x.keys() != y.keys():
            raise AssertionError(f'分段字段不一致 {path}')
        for k in x:
            same_bands(x[k], y[k], (*path,k))
    elif isinstance(x, list):
        if not isinstance(y, list) or len(x) != len(y):
            raise AssertionError(f'分段长度不一致 {path}')
        for i, (a, b) in enumerate(zip(x,y)):
            same_bands(a, b, (*path,i))
    elif isinstance(x, float):
        if not isinstance(y, (int,float)) or not math.isclose(x, y, rel_tol=2e-9, abs_tol=2e-12):
            raise AssertionError(f'分段 FP64 统计不一致 {path}: {x} vs {y}')
    elif x != y:
        raise AssertionError(f'分段计数或字段不一致 {path}: {x} vs {y}')


def check_new_bands(staged, opts, gpu):
    """Use identical real GEMM bytes on both reducers to isolate binning from GEMM tolerances."""
    import pq_formats as fmt
    from pq_full_bands import full_band_stats
    from pq_real_validation import _real_candidates
    rejected = []
    steps = sorted(opts['steps'])
    item = next(_real_candidates(staged, steps, rejected), None)
    if item is None:
        raise ValueError(f'没有可用于分段 CPU/GPU 核验的真实样本：{rejected[:3]}')
    location, inputs, _, _, _ = item
    fmt.set_profile(opts['profile'], opts['carrier'])
    lhs, rhs = inputs[steps[0]]['dW']
    ref = fmt.reference_gemm(lhs, rhs).T
    val = fmt.gemm(lhs, rhs, 'nvint4_dy_ts_ue5m3_3mm', 'wgrad').T
    checked = []
    for boundary in BOUNDARIES:
        if boundary == 'applied_bf16':
            ref, val = fmt.applied_output(ref), fmt.applied_output(val)
        # A small non-dividing chunk tests multi-chunk merging on the real crop.
        kw = dict(seed=opts['seed'], chunk_size=257, sample_size=1024)
        expect = full_band_stats(ref, val, device='cpu', **kw)
        actual = full_band_stats(ref, val, device=f'cuda:{gpu}', **kw)
        same_bands(expect, actual)
        checked.append(dict(boundary=boundary, valid_n=actual['valid_n']))
    return dict(status='passed', gpu=gpu, scope=location, step=steps[0], checks=checked)


def distribute(pools, scopes, staged, tail):
    todo = iter(scopes)
    jobs = {}
    def submit_next(pool):
        scope = next(todo, None)
        if scope is not None:
            jobs[pool.submit(run_scope, staged[scope], scope, *tail)] = (pool, scope)
    try:
        for pool in pools:
            submit_next(pool)
        while jobs:
            done, _ = wait(jobs, return_when=FIRST_COMPLETED)
            for job in done:
                pool, scope = jobs.pop(job)
                count, device = job.result()
                yield scope, count, device
                submit_next(pool)
    finally:
        for job in jobs:
            job.cancel()
        if jobs:
            wait(jobs)


def launch(args):
    tool = args.replay_tool.resolve()
    if not (tool/'run_pseudoquant.py').is_file():
        raise ValueError(f'--replay-tool 需要指向原 V4 回放程序目录：{tool}')
    # External add-on directory stays first for its kernel. V4 is next, and is never modified.
    sys.path.insert(1, str(tool))
    import run_pseudoquant as runner
    from deepseek_numeric.archives import source_signature
    from deepseek_numeric.pipeline import digest
    from deepseek_numeric.ram_work import apply_thread_limits, plan_ram_work
    import pq_formats as fmt
    if Path(runner.__file__).resolve().parent != tool:
        raise ValueError('--replay-tool 与已载入的回放模块目录不同，请从独立的补算目录运行')
    original = args.run.resolve()
    config = json.loads((original/'configuration.json').read_text(encoding='utf8'))
    sig = digest('deepseek-common-input-v1', config)
    if replay_code_hash(tool) != config['code']:
        raise ValueError('V4 源码指纹与原运行 configuration.json 的 code 不一致，请指定原程序目录（补算文件须置于目录外）')
    opts = config['options']
    fmt.set_profile(opts['profile'], opts['carrier'])
    if fmt.numeric_manifest() != config['numerical_recipe']:
        raise ValueError('原运行数值配方与选用的伪量化源码不同')
    device = args.device or opts['device']
    cuda = device == 'cuda'
    if device != opts['device']:
        print(f'按显式 --device 选择 {device}，原运行为 {opts["device"]}；逐行校验同样生效。',flush=True)
    if args.gpus is not None and not cuda:
        raise ValueError('--gpus 仅适用于 --device cuda')
    if cuda and opts['carrier'] != 'fp32':
        raise ValueError('CUDA 运行需要原配置使用 fp32 carrier')
    layers = runner.choose(args.layers, config['layers'], 'layers')
    ranks = runner.choose(args.ranks, config['ranks'], 'ranks')
    components = runner.choose(args.components, config['components'], 'components')
    scopes = list(itertools.product(layers, ranks, components))
    out = args.out.resolve() if args.out else original/'full_bands'
    if out == original or out == original/'report' or (out/'configuration.json').exists() and not (out/'.full_bands.lock').exists():
        raise ValueError('--out 需要独立的补算目录')
    src_root = (args.source or Path(config['source'])).resolve()
    source, contract = runner.locate(src_root)
    if source_signature(source) != config['bf16_signature'] or contract != config['contract']:
        raise ValueError('BF16 源分卷签名或采集契约与原结果不匹配')
    source_files = [Path(__file__), Path(__file__).with_name('pq_full_bands.py')]
    numerical_files = [tool/n for n in ('pq_engine.py','pq_cuda_engine.py','pq_cuda_formats.py','pq_formats.py',
                                         'pq_gpu_pair.py','deepseek_numeric/pairmetrics.py')]
    def hashes(paths):
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    band_config = dict(schema=SCHEMA, band_schema=BAND_SCHEMA, original_signature=sig, device=device,
                       addon=hashes(source_files), replay=hashes(numerical_files))
    binding = digest('full-band-supplement-v1', band_config)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.full_bands.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'已有补算正在写入 {out}')
        cfg = out/'configuration.json'
        if cfg.exists() and json.loads(cfg.read_text()) != band_config:
            raise ValueError('此补算目录已有其他设备/配方/源码版本，请指定新的 --out')
        runner.write_json(cfg, band_config)
        start = time.monotonic()
        pending = []
        success = 0
        def progress(status, phase, **kw):
            runner.write_json(out/'summary.json', dict(status=status, phase=phase, selected_scopes=len(scopes),
                              completed_scopes=success, device=device, elapsed_s=round(time.monotonic()-start,1), **kw))
        try:
            progress('running','检查原始及已补算位置')
            for scope in scopes:
                old_path = runner.checkpoint(original, scope)
                if not old_path.exists():
                    raise ValueError(f'原位置尚无成功检查点：{old_path}')
                rows = pair_rows(read_gz(old_path), scope, sig)
                valid = completed(runner.checkpoint(out,scope), scope, sig, binding,
                                  {r['id'] for r in rows.values()})
                if valid:
                    success += 1
                else:
                    pending.append(scope)
                del rows
            print(f'选择 {len(scopes)} 个位置，已有 {success}，待补 {len(pending)}。输出 {out}',flush=True)
            if pending:
                resources = plan_ram_work(args.work_dir, args.layers_per_batch, args.workers, args.blas_threads)
                ids = []
                if cuda:
                    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
                    os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'] = '0'
                    hardware = runner.gpu_inventory(args.gpus)
                    ids = [d['id'] for d in hardware['devices']]
                    if args.workers and args.workers > len(ids):
                        raise ValueError('--workers 不能超过选择的 GPU 数')
                    ids = ids[:min(args.workers or len(ids),len(pending))]
                    workers = len(ids)
                else:
                    workers = min(args.workers or resources.workers, len(pending))
                resources = plan_ram_work(args.work_dir, args.layers_per_batch, workers, args.blas_threads)
                threads, batch = resources.blas_threads, min(len(layers), resources.layers_per_batch)
                apply_thread_limits(threads)
                print(f'{device} 工作进程 {workers}，每进程 {threads} CPU 线程，分批层数 {batch}。',flush=True)
                if cuda:
                    gate = argparse.Namespace(out=out, hardware=hardware, profile=opts['profile'],
                                              carrier=opts['carrier'], stats_device='cuda',
                                              gpu_tile_mib=opts.get('gpu_tile_mib',128), blas_threads=threads)
                    progress('running','原版各卡固定输入 CPU/GPU 校验')
                    runner.validate_gpus(gate, tool, binding)
                tail = (original, out, opts, sig, binding)
                with ExitStack() as stack:
                    pools = [stack.enter_context(runner.gpu_pool(threads, gpu)) for gpu in (ids if cuda else [None]*workers)]
                    for j in range(0,len(layers),batch):
                        batch_layers = layers[j:j+batch]
                        group = [s for s in pending if s[0] in batch_layers]
                        if not group:
                            continue
                        with tempfile.TemporaryDirectory(prefix='pq-bands-', dir=resources.work_dir) as folder:
                            def stage_report(**kw):
                                progress('running','顺序暂存 BF16 输入',batch_layers=batch_layers,**kw)
                            stage_report()
                            staged = runner.stage_selected(source, Path(folder), group, opts['steps'], report=stage_report)
                            if cuda and gate is not None:
                                progress('running','真实裁剪 CPU/GPU 算子与分段校验')
                                runner.validate_capture(gate, staged, opts['steps'], binding)
                                audit = out/'band_gpu_validation.json'
                                runner.write_json(audit,dict(status='running',band_signature=binding))
                                selected = json.loads((out/'gpu_capture_validation.json').read_text())['scope']
                                target = tuple(selected[k] for k in ('layer','rank','component'))
                                probe_data = {target:staged[target]}
                                checks = [pool.submit(check_new_bands, probe_data, opts, gpu) for pool,gpu in zip(pools,ids)]
                                try:
                                    validated = [f.result() for f in checks]
                                except (Exception, KeyboardInterrupt) as exc:
                                    # The staged tmpfs files must outlive all other per-card checks.
                                    for future in checks:
                                        future.cancel()
                                    wait(checks)
                                    runner.write_json(audit,dict(status='failed',reason=str(exc),band_signature=binding))
                                    raise
                                runner.write_json(audit,dict(status='passed',cards=validated,band_signature=binding))
                                gate = None
                            progress('running','补算输出分段',batch_layers=batch_layers)
                            # Exhaust (and close on interrupt) before destroying staged files in this batch.
                            with ExitStack() as tasks:
                                jobs = distribute(pools, group, staged, tail)
                                tasks.callback(jobs.close)
                                for scope, count, last_device in jobs:
                                    success += 1
                                    label = runner.scope_name(scope)
                                    print(f'位置 {success}/{len(scopes)} {last_device} {label}  {count} 个输出对',flush=True)
                                    progress('running','补算输出分段',last_scope=label,batch_layers=batch_layers)
            progress('success','所选位置补算完成')
        except (Exception,KeyboardInterrupt) as err:
            progress('interrupted' if isinstance(err,KeyboardInterrupt) else 'failed','补算中止',reason=str(err))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='原成功回放结果目录（包含 configuration.json、checkpoints）')
    parser.add_argument('--replay-tool', type=Path, default=Path.cwd(), help='原 V4 回放程序目录，默认当前工作目录')
    parser.add_argument('--source', type=Path, help='原 BF16 采集根目录，默认使用原配置路径')
    parser.add_argument('--out', type=Path, help='补算保存目录，默认 RUN/full_bands')
    parser.add_argument('--device', choices=('cpu','cuda'), help='默认沿用原计算设备')
    parser.add_argument('--gpus', type=gpu_ids)
    parser.add_argument('--work-dir', type=Path, default=Path('/dev/shm'), help='仅使用 tmpfs 暂存输入')
    for name in ('layers','ranks','components'):
        parser.add_argument('--'+name, help='从原配置选择，逗号分隔')
    for name in ('workers','blas-threads','layers-per-batch'):
        parser.add_argument('--'+name, type=positive)
    args = parser.parse_args()
    try:
        launch(args)
    except (OSError, ValueError, RuntimeError, KeyError, AssertionError) as err:
        parser.exit(1,f'分段补算未完成：{err}\n')


if __name__ == '__main__':
    main()
