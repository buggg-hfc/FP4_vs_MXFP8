"""Replay one BF16 training microbatch with the committed post-update weights."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


CANDIDATES = ("mxfp8_train", "hif4_thr_3mm", "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, type=Path, help="Original olmoe_native project")
    parser.add_argument("--run", required=True, type=Path, help="Completed BF16 run containing run.json")
    parser.add_argument("--out", required=True, type=Path, help="New directory for this post-update replay")
    parser.add_argument("--data", type=Path, help="Original packed data directory (or set DATA_DIR)")
    parser.add_argument("--tag", help="Optionally require this exact latest checkpoint tag")
    parser.add_argument("--schemes", nargs="+", default=CANDIDATES, help="Space- or comma-separated candidates")
    parser.add_argument("--max-elements", type=int, help="Override the saved per-GEMM coordinate cap")
    parser.add_argument("--check-only", action="store_true", help="Validate source files, data and checkpoint on CPU")
    opts = parser.parse_args()
    opts.code, opts.run, opts.out = (p.expanduser().resolve() for p in (opts.code, opts.run, opts.out))
    opts.schemes = tuple(s for item in opts.schemes for s in item.split(","))
    if len(set(opts.schemes)) != len(opts.schemes) or not set(opts.schemes) <= set(CANDIDATES):
        parser.error(f"--schemes requires distinct candidates from {', '.join(CANDIDATES)}")
    if opts.max_elements is not None and opts.max_elements < 1:
        parser.error("--max-elements must be positive")
    if opts.out == opts.run or opts.out.is_relative_to(opts.run) or opts.run.is_relative_to(opts.out):
        parser.error("Use a separate replay output directory outside the training run")
    if not (opts.code / "train.py").is_file():
        parser.error(f"missing {opts.code / 'train.py'}")
    return opts


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def data_dir(opts, spec):
    if opts.data or os.environ.get("DATA_DIR"):
        return Path(opts.data or os.environ["DATA_DIR"]).expanduser().resolve()
    work = os.environ.get("OLMOE_WORK")
    if not work and (len(opts.run.parents) < 4 or opts.run.parents[2].name != "runs"):
        raise ValueError("Pass --data for a run outside the original directory layout")
    per_micro = spec["world"] * spec["micro_batch"] * spec["seq_len"]
    nt, nv = per_micro * spec["accum"] * spec["steps"], per_micro * spec["eval_batches"]
    return Path(work or opts.run.parents[3]) / "data" / f"olmoe-mix-0924-{nt}-{nv}"


def preflight(opts, spec, train):
    if (spec.get("protocol"), spec.get("backend"), spec.get("precision_backend"), spec.get("scheme")) != (
        "olmoe-0924-native-bf16-v1", "zero3", "native_bf16", "bf16"
    ):
        raise ValueError("Expected the native BF16 ZeRO-3 pretraining run")
    if opts.out.exists() and (not opts.out.is_dir() or any(opts.out.iterdir())):
        raise FileExistsError(f"Use a new or empty --out directory: {opts.out}")
    ckpts = opts.run / "checkpoints"
    tag = (ckpts / "latest").read_text().strip()
    if opts.tag and opts.tag != tag:
        raise ValueError(f"Expected latest tag {opts.tag}, found {tag}")
    run_hash = train.fingerprint(spec)
    if (spec["steps"], tag) not in train.complete_checkpoints(ckpts, run_hash):
        raise ValueError("Latest checkpoint is incomplete or does not match this run's final step")
    step = spec["steps"]
    sidefile = opts.run / "diagnostic_config.json"
    side = read_json(sidefile) if sidefile.is_file() else {}
    if side and side.get("run_hash") != run_hash:
        raise ValueError("diagnostic_config.json does not match run.json")
    plan = dict(side.get("diagnostics") or spec.get("diagnostics") or {})
    required = {"layers", "experts", "sample_seed", "max_elements_per_gemm"}
    if not required <= plan.keys():
        raise ValueError(f"Missing saved sampling plan fields: {sorted(required - plan.keys())}")
    if opts.max_elements is not None:
        plan["max_elements_per_gemm"] = opts.max_elements
    data = data_dir(opts, spec)
    manifest = read_json(data / "manifest.json")
    if train.fingerprint(manifest) != spec["data_sha256"]:
        raise ValueError(f"Data manifest differs from the training run: {data}")
    tokens = data / "train.bin"
    if (manifest["dtype"] != "<u2" or tokens.stat().st_size != 2 * manifest["train_tokens"]
            or train.sha256(tokens) != spec["train_sha256"]):
        raise ValueError(f"Packed train.bin differs from the training run: {tokens}")
    needed = step * spec["accum"] * spec["world"] * spec["micro_batch"] * spec["seq_len"] + 1
    if manifest["train_tokens"] < needed:
        raise ValueError("Training tokens do not reach the final update")
    archived_hashes = side.get("code_sha256") or spec.get("code_sha256", {})
    numerical_files = ["train.py", "modeling.py", "quant_sim/quant_formats.py", "quant_sim/quant_linear.py"]
    actual_hashes = {name: train.sha256(opts.code / name) for name in numerical_files}
    changes = [name for name in numerical_files if actual_hashes[name] != archived_hashes.get(name)]
    if changes:
        print(f"Source SHA256 differs from recorded version for {', '.join(changes)}. "
              "The replay records the working source hashes.", file=sys.stderr, flush=True)
    return {"tag": tag, "step": step, "run_hash": run_hash, "data": str(data), "plan": plan,
            "source_sha256": actual_hashes, "source_hash_differences": changes}


def publish(out, step, result, metadata, writer):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replay-", dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        writer(stage, step, result, metadata)
        # A concurrent successful replay leaves a nonempty directory and cannot be replaced.
        stage.rename(out)
    print(f"Post-update replay written to {out}", flush=True)


def run(opts, spec, train, device, rank, world):
    import deepspeed
    import numpy as np
    import torch
    import torch.distributed as dist
    import transformers
    from modeling import make_config
    from replay_probe import make_probe, write_result

    context = train.root_call(rank, world, lambda: preflight(opts, spec, train))
    a = SimpleNamespace(**spec, output=opts.run)
    cfg = make_config(a.preset)
    current_cfg = json.loads(cfg.to_json_string(use_diff=False))
    different = sorted(k for k in current_cfg.keys() | spec["model_config"].keys()
                       if k != "transformers_version" and current_cfg.get(k) != spec["model_config"].get(k))
    if different:
        raise ValueError(f"Model configuration differs from run.json for: {', '.join(different)}")
    if train.zero_config(a, world) != spec["zero_config"]:
        raise ValueError("Reconstructed DeepSpeed ZeRO configuration differs from the saved training config")

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if rank == 0:
        print(f"Restoring {context['tag']} on {world} ranks; candidates: {', '.join(opts.schemes)}", flush=True)

    # HfDeepSpeedConfig is weakly referenced in Transformers; retain it during replay.
    engine, model, opt, hf_ds = train.build_engine(a, cfg, device, world)
    step = train.load_state(a, (context["step"], context["tag"]), engine, opt, device, rank, context["run_hash"])
    engine.train()
    train_ids = np.memmap(Path(context["data"]) / "train.bin", mode="r", dtype="<u2")
    first_by_rank = [((step - 1) * a.accum * world + r) * a.micro_batch for r in range(world)]
    x, y = train.packed_batch(train_ids, first_by_rank[rank], a.micro_batch, a.seq_len, device)
    probe = make_probe(device=device, step=step, plan=context["plan"], candidates=opts.schemes)
    with probe.capture():
        ce, aux, z = train.objective(engine, x, y, True, native_top_k=cfg.num_experts_per_tok)
        loss = ce + cfg.router_aux_loss_coef * aux + spec["router_z_loss_coef"] * z
        values = torch.stack([t.detach().double() for t in (ce, aux, z, loss)])
        dist.all_reduce(values)
        values /= world
        if not torch.isfinite(values).all().item():
            raise FloatingPointError("Nonfinite BF16 replay objective")
        engine.backward(loss)
    result = probe.finish()
    if engine.global_steps != step:
        raise RuntimeError("DeepSpeed optimizer step changed during the read-only replay")
    plan = context["plan"]
    metadata = {
        "seed": a.seed, "checkpoint_tag": context["tag"], "checkpoint_run_hash": context["run_hash"],
        "weight_step": step, "data_step": step, "microbatch": 0, "world": world,
        "weights_timing": "post_update", "data_split": "train", "train_sha256": spec["train_sha256"],
        "comparison": "post-update BF16 checkpoint, common BF16 operands, first training microbatch of data_step",
        "first_prediction_offset_by_rank": [s * a.seq_len for s in first_by_rank],
        "seq_len": a.seq_len, "micro_batch_per_rank": a.micro_batch, "original_accum": a.accum,
        "tokens": world * a.micro_batch * a.seq_len, "layers": plan["layers"], "experts": plan["experts"],
        "plan": plan, "candidates": list(opts.schemes), "optimizer_updates_performed": 0,
        "replay_mean_ce": values[0].item(), "replay_ppl": math.exp(values[0].item()) if values[0].item() < 709 else None,
        "replay_router_aux_loss": values[1].item(), "replay_router_z_loss": values[2].item(),
        "replay_loss": values[3].item(), "source_sha256": context["source_sha256"],
        "source_hash_differences": context["source_hash_differences"],
        "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                    "deepspeed": deepspeed.__version__},
    }
    train.root_call(rank, world, lambda: publish(opts.out, step, result, metadata, write_result))


def main():
    opts = arguments()
    sys.path.insert(0, str(opts.code))
    import train

    spec = read_json(opts.run / "run.json")
    if opts.check_only:
        checked = preflight(opts, spec, train)
        print(json.dumps(checked, ensure_ascii=False, indent=2))
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != spec["world"]:
        raise ValueError(f"Launch with the checkpoint topology, --nproc_per_node={spec['world']}; got {world}")
    device, rank, world = train.process_setup(SimpleNamespace(**spec))
    import torch.distributed as dist

    try:
        run(opts, spec, train, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
