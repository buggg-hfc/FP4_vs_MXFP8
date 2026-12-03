#!/usr/bin/env python3
"""Replay the four quantizers on the captured BF16 inputs for the applied-BF16 report."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack, closing
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
KIT = HERE / "kit"
REPLAY = KIT / "DeepSeek_BF16_PseudoQuant"
sys.path[0:0] = [str(KIT), str(REPLAY)]
import run_full_bands as old
import run_pseudoquant as runner

GROUP = {"Y": "Y", "dX": "dA", "dW": "dW"}


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def scope_paths(out, scope):
    stem = runner.scope_name(scope)
    return out / "records" / (stem + ".jsonl.gz"), out / "coverage" / (stem + ".json")


def committed(out, scope, signature):
    data, marker = scope_paths(out, scope)
    try:
        meta = json.loads(marker.read_text(encoding="utf8"))
        return (meta["scope"] == list(scope) and meta["signature"] == signature
                and meta["record_count"] > 0 and meta["sha256"] == checksum(data))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def collect(groups, scope, steps, backend, use_cuda, notes):
    """A single accumulator (one expert and one scheme) lives across captured dW steps."""
    from deepseek_numeric.temporal import temporal_coordinate_key
    from pq_engine import REGIONS, USAGE, _build, _native_output
    from unified_metrics.records import pair_records, temporal_record
    from unified_metrics.temporal import DWAccumulator

    layer, rank, component = scope
    for (expert, microbatch), by_step in groups.items():
        location = dict(layer=layer, rank=rank, component=component, expert=expert, microbatch=microbatch)
        for role, group in GROUP.items():
            origin = dict(location, schema_version=2, phase="forward" if role == "Y" else "backward",
                          direction=REGIONS[role], consumer_role=USAGE[role])
            builds = {}
            identity = None
            cache_bytes = 512 * 2**20
            for step in steps:
                if step not in by_step:
                    notes.append(dict(location, step=step, role=role, status="not_observed"))
                    continue
                op = _build(step, by_step[step], role, origin, notes)
                if op is None:
                    raise ValueError(f"不能重算 {scope} {expert}/{microbatch}/{step}/{role}: {notes[-1]}")
                if role == "dW":
                    key, reason = temporal_coordinate_key(op.output, op.output)
                    if key is None or (identity is not None and key != identity):
                        raise ValueError(f"dW 参数分片或形状发生变化 {location} step={step}: {reason}")
                    identity = key
                args = (op.left.data, op.right.data)
                ref = backend.try_resident_reference(*args, cache_bytes=cache_bytes) if use_cuda else None
                if ref is None:
                    ref = backend.reference_gemm(*args)
                if getattr(ref, "is_cuda", False):
                    cache_bytes -= ref.numel() * ref.element_size()
                op.raw_reference = _native_output(role, ref)
                builds[step] = op
                del ref
            for scheme in runner.SCHEMES:
                accumulator = DWAccumulator() if role == "dW" else None
                for step, op in builds.items():
                    ref = op.raw_reference
                    val = old.compute_candidate(backend, op, role, scheme, use_cuda, False)
                    meta = dict(location, experiment="deepseek", trajectory="shared_bf16", seed=None,
                                step=step, scheme=scheme, group=group)
                    yield from pair_records(meta, ref, val)
                    if accumulator is not None:
                        yield temporal_record(meta, accumulator.update(step, ref, val))
                    del ref, val
                del accumulator
            for op in builds.values():
                op.raw_reference = None
            builds.clear()


def work(scope, files, out, signature, steps, tile_mib):
    import torch
    import pq_formats
    from pq_engine import _input_views
    from unified_metrics.records import write_records

    pq_formats.set_profile("sft-v2", "fp32")
    gpu = runner.WORKER_GPU
    backend = pq_formats
    if gpu is not None:
        from pq_cuda_engine import CudaBackend
        backend = CudaBackend("sft-v2", tile_mib, device=f"cuda:{gpu}", carrier="fp32")
    data, marker = scope_paths(out, scope)
    notes = []
    groups = _input_views(files, scope, notes)
    errors = [n for n in notes if n.get("severity") == "error"]
    if errors or not groups:
        raise ValueError(f"不能读取 {scope} 的 BF16 操作数: {errors or notes}")
    with torch.inference_mode():
        rows = list(collect(groups, scope, steps, backend, gpu is not None, notes))
    if not rows:
        raise ValueError(f"所选位置没有可用的算子配对: {scope}")
    data.parent.mkdir(parents=True, exist_ok=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    write_records(data, rows)
    runner.write_json(marker, dict(scope=list(scope), signature=signature, record_count=len(rows),
                                   sha256=checksum(data), coverage_notes=notes))
    return len(rows)


def dispatch(pools, scopes, staged, *args):
    queue = iter(scopes)
    pending = {}

    def submit(pool):
        scope = next(queue, None)
        if scope is not None:
            pending[pool.submit(work, scope, staged[scope], *args)] = scope, pool

    try:
        for pool in pools:
            submit(pool)
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in ready:
                scope, pool = pending.pop(job)
                yield scope, job.result()
                submit(pool)
    finally:
        for job in pending:
            job.cancel()
        wait(pending)


def gpu_stats_check(gpu):
    """Round-trip casts, tied amplitudes on rank cutoffs, zeros and signed time sums."""
    import numpy as np
    import torch
    from unified_metrics.stats import summarize_pair
    from unified_metrics.temporal import DWAccumulator

    ref = torch.tensor(([1.001, -2., 1.002, 2.01, 0., -0., 3.125] * 9), dtype=torch.float32)
    val = torch.tensor(([1.002, 2., 0., 2.20, 1., 0., 3.125] * 9), dtype=torch.float32)
    a = summarize_pair(ref, val, dw_bands=True, chunk_elements=13)
    b = summarize_pair(ref.to(gpu), val.to(gpu), dw_bands=True, chunk_elements=13)
    left, right = DWAccumulator(), DWAccumulator()
    for step, candidate in ((1, val), (15, ref), (30, -val)):
        key = "temporal_" + str(step)
        a[key] = left.update(step, ref, candidate)
        b[key] = right.update(step, ref.to(gpu), candidate.to(gpu))

    def compare(x, y):
        if isinstance(x, dict):
            if x.keys() != y.keys():
                raise ValueError(f"GPU 统一统计字段不匹配: {gpu}")
            for k in x:
                compare(x[k], y[k])
        elif isinstance(x, float):
            np.testing.assert_allclose(x, y, rtol=2e-10, atol=1e-12)
        elif x != y:
            raise ValueError(f"GPU 统一统计校验不匹配: {gpu}: {x!r} != {y!r}")
    compare(a, b)
    return gpu


def run(args):
    import numpy as np
    import torch
    import pq_formats
    from deepseek_numeric.archives import source_signature
    from deepseek_numeric.pipeline import digest
    from deepseek_numeric.ram_work import apply_thread_limits, plan_ram_work

    original = {}
    if args.run:
        original = json.loads((args.run / "configuration.json").read_text(encoding="utf8"))
    if not args.root and not original:
        raise ValueError("请指定 --root 采集目录，或者 --run 原 V4 回放目录")
    if not args.out and not args.run:
        raise ValueError("使用 --root 时请指定 --out")
    root = (args.root or Path(original["source"])).expanduser().resolve()
    out = (args.out or args.run / "applied_metrics").expanduser().resolve()
    if out == root or (args.run and out == args.run.resolve()):
        raise ValueError("请指定独立的新输出目录")
    source, contract = runner.locate(root)
    source_hash = source_signature(source)
    pq_formats.set_profile("sft-v2", "fp32")
    recipe = pq_formats.numeric_manifest()
    replay_hash = old.replay_code_hash(REPLAY)
    if original and (original["contract"] != contract or original["bf16_signature"] != source_hash
                     or original["numerical_recipe"] != recipe or original["code"] != replay_hash):
        raise ValueError("BF16 分卷签名、契约或伪量化源码/配方与原 V4 作业不同；独立回放可直接指定 --root")
    default = original.get("options", {})
    steps = runner.choose(args.steps, sorted(default.get("steps", contract["collected_steps"])), "steps")
    layers = runner.choose(args.layers, original.get("layers", sorted(contract["layers"])), "layers")
    ranks = runner.choose(args.ranks, original.get("ranks", list(range(contract["ranks"]))), "ranks")
    comps = runner.choose(args.components, original.get("components", contract["modules"]), "components")
    scopes = list(itertools.product(layers, ranks, comps))
    device = args.device or default.get("device", "cpu")
    if device == "cpu" and (args.gpus is not None or args.validate_only):
        raise ValueError("--gpus / --validate-only 需要 --device cuda")
    hardware, ids = None, []
    runtime = dict(torch=str(torch.__version__), numpy=np.__version__)
    if device == "cuda":
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
        hardware = runner.gpu_inventory(args.gpus)
        ids = [dev["id"] for dev in hardware["devices"]]
        if args.workers and args.workers > len(ids):
            raise ValueError("每张 GPU 最多一个工作进程")
        ids = ids[:args.workers]
        hardware["devices"] = [dev for dev in hardware["devices"] if dev["id"] in ids]
        runtime["cuda_build"] = hardware["cuda_build"]
        runtime["gpu_architectures"] = sorted({tuple(dev["capability"]) for dev in hardware["devices"]})
        runtime["gpu_architectures"] = [list(cap) for cap in runtime["gpu_architectures"]]
    implementation = [Path(__file__), KIT / "run_full_bands.py"]
    implementation += [HERE / "unified_metrics" / (name + ".py") for name in ("records", "stats", "temporal")]
    config = dict(schema="deepseek-applied-operators-v1", boundary="applied_bf16",
                  source_signature=source_hash, contract=contract, recipe=recipe,
                  replay_sha256=replay_hash, runtime=runtime,
                  files={p.name:checksum(p) for p in implementation},
                  device=device, gpu_tile_mib=args.gpu_tile_mib, steps=steps,
                  layers=layers, ranks=ranks, components=comps, schemes=list(runner.SCHEMES))
    signature = digest(config)
    if (out / "configuration.json").exists() or (out / ".pq.lock").exists():
        raise ValueError("新报告必须使用独立目录，--out 指向了旧回放作业")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".applied.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"已有任务正在写入 {out}") from None
        cfg_path = out / "applied_configuration.json"
        if cfg_path.exists():
            if json.loads(cfg_path.read_text(encoding="utf8")) != config:
                raise ValueError(f"输出目录绑定了其他采集范围、配方或版本: {out}")
        elif any(p.name != ".applied.lock" for p in out.iterdir()):
            raise ValueError(f"新作业需要独立的空输出目录: {out}")
        runner.write_json(cfg_path, config)
        pending = [s for s in scopes if not committed(out, s, signature)]
        done = len(scopes) - len(pending)
        start = time.monotonic()

        def progress(phase, status="running", **fields):
            path = out / ("validation_progress.json" if args.validate_only else "summary.json")
            runner.write_json(path, dict(status=status, phase=phase, completed_scopes=done,
                              expected_scopes=len(scopes), elapsed_s=round(time.monotonic()-start, 1), **fields))
        try:
            print(f"已有 {done}/{len(scopes)} 个完整位置，输出 {out}", flush=True)
            if not pending and not args.validate_only:
                progress("已完成", "success")
                return
            if args.validate_only:
                pending = scopes
            res = plan_ram_work(args.work_dir, args.layers_per_batch, len(ids) if hardware else args.workers,
                                args.blas_threads)
            slots = ids if hardware else [None] * min(len(pending), res.workers)
            apply_thread_limits(res.blas_threads)
            gate = None
            if hardware:
                gate = argparse.Namespace(out=out, profile="sft-v2", carrier="fp32", hardware=hardware,
                                          stats_device="cpu", gpu_tile_mib=args.gpu_tile_mib,
                                          blas_threads=res.blas_threads)
                progress("校验各卡伪量化")
                runner.validate_gpus(gate, REPLAY, signature)
            with ExitStack() as stack:
                pools = [stack.enter_context(runner.gpu_pool(res.blas_threads, gpu)) for gpu in slots]
                if hardware:
                    progress("校验 BF16 写回后的统计与分段")
                    validation = out / "applied_gpu_validation.json"
                    runner.write_json(validation, dict(status="running", signature=signature))
                    checks = [p.submit(gpu_stats_check, f"cuda:{gpu}") for p, gpu in zip(pools, slots)]
                    try:
                        validated = [job.result() for job in checks]
                    except (Exception, KeyboardInterrupt) as err:
                        runner.write_json(validation, dict(status="failed", signature=signature, reason=str(err)))
                        raise
                    runner.write_json(validation, dict(status="passed", signature=signature, devices=validated))
                for i in range(0, len(layers), res.layers_per_batch):
                    selected = [s for s in pending if s[0] in layers[i:i + res.layers_per_batch]]
                    if not selected:
                        continue
                    with tempfile.TemporaryDirectory(prefix="applied-bf16-", dir=res.work_dir) as scratch:
                        def scan(**fields):
                            progress("顺序读取 BF16 分卷", batch_layers=layers[i:i + res.layers_per_batch], **fields)
                        scan()
                        staged = runner.stage_selected(source, Path(scratch), selected, steps, scan)
                        if gate:
                            progress("核验真实 BF16 裁剪样本的 CPU/GPU 算子")
                            runner.validate_capture(gate, staged, steps, signature)
                            gate = None
                        if args.validate_only:
                            progress("校验通过", "validated")
                            return
                        progress("计算 BF16 写回后统计")
                        with closing(dispatch(pools, selected, staged, out, signature, steps, args.gpu_tile_mib)) as jobs:
                            for scope, count in jobs:
                                done += 1
                                print(f"位置 {done}/{len(scopes)} {runner.scope_name(scope)} {count} 条", flush=True)
                                progress("计算 BF16 写回后统计", last_scope=runner.scope_name(scope))
            progress("已完成", "success")
        except (Exception, KeyboardInterrupt) as err:
            progress("任务中止", "failed", reason=str(err))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="含 FINAL_REPORT.json 及 BF16 分卷的采集根目录")
    p.add_argument("--run", type=Path, help="已有 V4 回放目录，沿用采集路径和选择范围")
    p.add_argument("--out", type=Path, help="独立的新目录，默认 RUN/applied_metrics")
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--gpus", type=old.gpu_ids, help="可见 CUDA 逻辑编号，逗号分隔")
    p.add_argument("--work-dir", type=Path, default=Path("/dev/shm"))
    p.add_argument("--gpu-tile-mib", type=old.positive, default=128)
    p.add_argument("--validate-only", action="store_true")
    for option in ("layers", "ranks", "components", "steps"):
        p.add_argument("--" + option, help="逗号分隔；从采集范围中筛选")
    for option in ("workers", "blas-threads", "layers-per-batch"):
        p.add_argument("--" + option, type=old.positive)
    args = p.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
        p.exit(1, f"DeepSeek BF16 写回统计未完成：{exc}\n")


if __name__ == "__main__":
    main()
