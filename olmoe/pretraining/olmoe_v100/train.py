"""Random-init OLMoE pretraining on packed uint16 tokens. Run ZeRO-3 via torchrun."""
import argparse
from contextlib import contextmanager
from datetime import timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import tempfile
import time
import uuid


SCHEMES = ("bf16", "mxfp8_train", "hif4_thr_3mm", "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
TAG = re.compile(r"step-(\d{8,})-([a-f0-9]{12})$")
STOP_REQUESTED = False


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", "--data-dir", dest="data", required=True, type=Path)
    p.add_argument("--output", "--out", dest="output", required=True, type=Path)
    p.add_argument("--scheme", choices=SCHEMES, default="bf16")
    p.add_argument("--preset", choices=("official", "tiny"), default="official")
    p.add_argument("--backend", choices=("zero3", "plain"), default="zero3")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--steps", type=int, default=128, help="Total optimizer updates in this experiment.")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--micro-batch", type=int, default=1, help="Sequences per GPU per microstep.")
    p.add_argument("--accum", type=int, default=1, help="Microsteps per optimizer update.")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.1)
    p.add_argument("--grad-clip", type=float, default=1.)
    p.add_argument("--warmup-steps", type=int, help="Default: 3 percent of planned updates.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=32, help="Also save at stop and at the final update.")
    p.add_argument("--eval-every", type=int, default=32, help="Zero evaluates only at the final update.")
    p.add_argument("--eval-batches", type=int, default=4, help="Validation microbatches per rank per forward format.")
    p.add_argument("--keep-checkpoints", type=int, default=2, help="Complete generations retained; zero keeps all.")
    p.add_argument("--resume", choices=("auto", "never", "required"), default="auto")
    p.add_argument("--stop-after", type=int, help="Stop after this absolute update, preserving the original LR schedule.")
    p.add_argument("--local_rank", "--local-rank", type=int, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if min(a.steps, a.seq_len, a.micro_batch, a.accum, a.eval_batches) < 1:
        p.error("steps, sequence length, batch size, accumulation and evaluation batches must be positive")
    if min(a.save_every, a.eval_every, a.keep_checkpoints, a.seed) < 0 or a.seed >= 2**32:
        p.error("intervals/retention must be nonnegative and seed must fit uint32")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must be a step in the full schedule")
    if a.warmup_steps is None:
        a.warmup_steps = int(.03 * a.steps)
    if not 0 <= a.warmup_steps <= a.steps:
        p.error("--warmup-steps must be within the full schedule")
    if not all(math.isfinite(x) for x in (a.lr, a.weight_decay, a.grad_clip)) or min(a.lr, a.grad_clip) <= 0 or a.weight_decay < 0:
        p.error("invalid AdamW settings")
    if a.backend == "plain" and a.preset != "tiny":
        p.error("--backend plain is a single-device engineering test for --preset tiny")
    if a.backend == "zero3" and a.device != "cuda":
        p.error("the ZeRO-3 configuration requires CUDA")
    return a


def process_setup(args):
    import torch
    import torch.distributed as dist

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if args.backend == "plain" and world != 1:
        raise ValueError("--backend plain requires one process")
    device = torch.device("cpu")
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if args.backend == "zero3":
        if "RANK" not in os.environ:
            raise ValueError("Launch zero3 with torchrun --standalone --nproc-per-node=N train.py ...")
        # Create the NCCL communicator before HF, DeepSpeed, model and data initialization on V100.
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=60))
        probe = torch.ones(1, device=device, dtype=torch.int64)
        dist.all_reduce(probe)
        if probe.item() != world:
            raise RuntimeError("NCCL rank-count probe failed")
    return device, rank, world


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def root_call(rank, world, action):
    """Every rank receives the same result or error, including failures before training."""
    import torch.distributed as dist

    result = [None, None]
    if rank == 0:
        try:
            result[0] = action()
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(result, src=0)
    if result[1]:
        raise RuntimeError(result[1])
    return result[0]


def atomic_text(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            f.write(value)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def json_file(path, obj):
    atomic_text(path, json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def run_lock(output, rank, world):
    handle = None

    def acquire():
        nonlocal handle
        output.mkdir(parents=True, exist_ok=True)
        handle = (output / ".train.lock").open("a")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    try:
        root_call(rank, world, acquire)
        yield
    finally:
        if handle is not None:
            handle.close()


def checked_manifest(args, world, vocab_size):
    m = json.loads((args.data / "manifest.json").read_text())
    if m["format_version"] != 1 or m["dtype"] != "<u2" or not 0 <= m["max_token_id"] < vocab_size:
        raise ValueError("data must use little-endian uint16 ids within the model vocabulary")
    for split in ("train", "valid"):
        path = args.data / f"{split}.bin"
        count = m[f"{split}_tokens"]
        if path.stat().st_size != 2 * count or count - 1 != m[f"{split}_predictions"]:
            raise ValueError(f"{split} token count differs from the binary")
        if sha256(path) != m[f"{split}_sha256"]:
            raise ValueError(f"{split} checksum differs from the manifest")
        batches = args.accum * args.steps if split == "train" else args.eval_batches
        need = batches * world * args.micro_batch * args.seq_len
        if need > count - 1:
            raise ValueError(f"{split} needs {need:,} prediction targets; only {count-1:,} available")
    return m


def packed_batch(tokens, first, batch_size, seq_len, device):
    import numpy as np
    import torch

    start = first * seq_len
    count = batch_size * seq_len
    # The following token at every packed boundary is the last target of one sequence.
    block = torch.from_numpy(np.array(tokens[start:start + count + 1], dtype=np.int64)).to(device)
    return block[:-1].reshape(batch_size, seq_len), block[1:].reshape(batch_size, seq_len)


def zero_config(a, world):
    # High-throughput bucket/prefetch defaults compete with the 64-expert all-gather on 16 GiB cards.
    return {
        "train_micro_batch_size_per_gpu": a.micro_batch, "gradient_accumulation_steps": a.accum,
        "train_batch_size": world * a.micro_batch * a.accum, "steps_per_print": 10**9,
        "gradient_clipping": a.grad_clip, "communication_data_type": "fp32",
        "bf16": {"enabled": False}, "fp16": {"enabled": False},
        "optimizer": {"type": "AdamW", "params": {"lr": a.lr, "betas": [.9, .95], "eps": 1e-8,
                                                  "weight_decay": a.weight_decay}},
        "zero_optimization": {
            "stage": 3, "offload_optimizer": {"device": "cpu", "pin_memory": False},
            "overlap_comm": False, "contiguous_gradients": True, "reduce_bucket_size": 2**20,
            "stage3_prefetch_bucket_size": 0, "stage3_param_persistence_threshold": 0,
            "stage3_max_live_parameters": 2**20, "stage3_max_reuse_distance": 0,
            "sub_group_size": 16 * 2**20, "override_module_apply": True, "memory_efficient_linear": False,
            # 0.17.6's serialized optimizer-shard load assumes local rank == global rank.
            "pipeline_loading_checkpoint": int(os.environ.get("LOCAL_WORLD_SIZE", world)) == world,
            "stage3_gather_16bit_weights_on_model_save": False,
        },
    }


def build_engine(a, cfg, device, world):
    import torch
    from modeling import build_model, set_zero3_leaf_modules, validate_coverage

    if a.backend == "plain":
        model = build_model(cfg, a.scheme, gradient_checkpointing=a.gradient_checkpointing).to(device)
        validate_coverage(model, a.scheme)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .95),
                                weight_decay=a.weight_decay, eps=1e-8, foreach=False)
        return model, model, opt, None
    import deepspeed
    from transformers.integrations import HfDeepSpeedConfig

    settings = zero_config(a, world)
    hf_ds = HfDeepSpeedConfig(settings)   # Transformers stores only a weak reference.
    deepspeed.init_distributed(dist_backend="nccl")
    # With DeepSpeed 0.17.6 the explicit dtype path depends on accelerator FP16
    # support. The config path (FP16 and BF16 both disabled) always selects FP32.
    with deepspeed.zero.Init(config_dict_or_path=settings, mem_efficient_linear=False):
        model = build_model(cfg, a.scheme, gradient_checkpointing=False)
    if a.gradient_checkpointing:
        # Re-execute the complete decoder layer so all ZeRO-3 post-forward hooks run.
        # Nonreentrant checkpoint early-stop can interrupt before the last hook.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    validate_coverage(model, a.scheme)
    set_zero3_leaf_modules(model)
    if any(p.dtype != torch.float32 or not hasattr(p, "ds_id") for p in model.parameters()):
        raise RuntimeError("expected FP32 parameters partitioned during model construction")
    engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                                  config=settings, dist_init_required=False)
    return engine, model, optimizer, hf_ds


def learning_rate(step, steps, warmup, peak):
    if step <= warmup:
        return peak * step / warmup
    phase = (step - warmup - 1) / max(1, steps - warmup - 1)
    return peak * (.1 + .9 * .5 * (1 + math.cos(math.pi * phase)))


def capture_rng(device):
    import numpy as np
    import torch

    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "python": random.getstate(), "numpy": np.random.get_state()}


def restore_rng(state, device):
    import numpy as np
    import torch

    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def shard_files(folder):
    return {str(p.relative_to(folder)): p.stat().st_size for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "committed.json"}


def complete_checkpoints(directory, run_hash):
    checkpoints = []
    if not directory.exists():
        return checkpoints
    for folder in directory.iterdir():
        match = TAG.fullmatch(folder.name)
        if not match or folder.is_symlink() or not folder.is_dir():
            continue
        try:
            mark = json.loads((folder / "committed.json").read_text())
            if (mark["version"] == 1 and mark["run_hash"] == run_hash and mark["step"] == int(match[1])
                    and mark["files"] and mark["files"] == shard_files(folder)):
                checkpoints.append((mark["step"], folder.name))
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return sorted(checkpoints, reverse=True)


def choose_resume(a, identity):
    out = a.output
    run_hash = fingerprint(identity)
    spec = out / "run.json"
    existing = spec.is_file()
    if existing:
        if json.loads(spec.read_text()) != identity:
            raise ValueError("run identity mismatch (model, format, data, topology, code or schedule); use a separate output")
        if a.resume == "never":
            raise ValueError("--resume never requires a fresh output")
    else:
        if a.resume == "required" or any(p.name != ".train.lock" for p in out.iterdir()):
            raise ValueError("missing run identity in a nonempty output or --resume required")
        json_file(spec, identity)
    directory = out / "checkpoints"
    directory.mkdir(exist_ok=True)
    # Only reclaim our private, uncommitted writes. The output lock excludes live writers.
    for stage in directory.glob(".saving-step-*"):
        tag = stage.name.removeprefix(".saving-")
        if not TAG.fullmatch(tag) or stage.is_symlink() or not stage.is_dir():
            continue
        try:
            ours = json.loads((stage / "owner.json").read_text()) == {"tag": tag, "run_hash": run_hash}
        except (OSError, ValueError):
            ours = False
        if ours:
            shutil.rmtree(stage)
    valid = complete_checkpoints(directory, run_hash)
    if valid:
        atomic_text(directory / "latest", valid[0][1] + "\n")
        return valid[0]
    # A crash during the first staging write can replay from the deterministic initialization.
    if a.resume == "required" or (existing and any(TAG.fullmatch(p.name) for p in directory.iterdir())):
        raise ValueError("no intact committed checkpoint for this run")
    return 0, None


def save_state(a, engine, optimizer, device, rank, world, step, run_hash):
    import torch
    import torch.distributed as dist

    directory = a.output / "checkpoints"
    tag = root_call(rank, world, lambda: f"step-{step:08d}-{uuid.uuid4().hex[:12]}")
    stage = directory / f".saving-{tag}"
    folder = stage / tag
    def open_stage():
        folder.mkdir(parents=True)
        json_file(stage / "owner.json", {"tag": tag, "run_hash": run_hash})

    root_call(rank, world, open_stage)
    client = {"step": step, "run_hash": run_hash}
    if a.backend == "zero3":
        engine.save_checkpoint(str(stage), tag, client_state=client, save_latest=False)
    else:
        torch.save(dict(model=engine.state_dict(), optimizer=optimizer.state_dict(), **client), folder / "state.pt")
    torch.save(capture_rng(device), folder / f"rng-{rank:05d}.pt")
    if world > 1:
        dist.barrier()

    def commit():
        files = shard_files(folder)
        if not all(files.get(f"rng-{r:05d}.pt", 0) > 0 for r in range(world)):
            raise IOError("missing per-rank RNG state")
        if a.backend == "zero3":
            for suffix in ("model_states.pt", "optim_states.pt"):
                if sum(name.endswith(suffix) and n > 0 for name, n in files.items()) < world:
                    raise IOError(f"incomplete ZeRO-3 checkpoint: {suffix}")
        json_file(folder / "committed.json", {"version": 1, "run_hash": run_hash, "step": step, "files": files})
        os.rename(folder, directory / tag)
        atomic_text(directory / "latest", tag + "\n")
        shutil.rmtree(stage)  # private staging directory from this save
        if a.keep_checkpoints:
            for _, old in complete_checkpoints(directory, run_hash)[a.keep_checkpoints:]:
                shutil.rmtree(directory / old)

    root_call(rank, world, commit)


def load_state(a, resume, engine, optimizer, device, rank, run_hash):
    import torch

    step, tag = resume
    if tag is None:
        return 0
    directory = a.output / "checkpoints"
    if a.backend == "zero3":
        path, client = engine.load_checkpoint(str(directory), tag, load_optimizer_states=True)
        if path is None or engine.global_steps != step:
            raise RuntimeError("ZeRO-3 checkpoint did not restore the committed optimizer step")
    else:
        checkpoint = torch.load(directory / tag / "state.pt", map_location=device, weights_only=True)
        engine.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        client = checkpoint
    if client.get("step") != step or client.get("run_hash") != run_hash:
        raise ValueError("checkpoint client metadata disagrees with run identity")
    # Python/NumPy RNG are Python objects, sourced from this run's own checkpoint.
    state = torch.load(directory / tag / f"rng-{rank:05d}.pt", map_location="cpu", weights_only=False)
    restore_rng(state, device)
    return step


def trim_log(path, step):
    if not path.is_file():
        return
    # Logs are in update order. Discard trailing partial lines and rolled-back updates.
    with path.open("rb+") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                keep = line.endswith(b"\n") and int(json.loads(line)["step"]) <= step
            except (ValueError, KeyError, TypeError):
                keep = False
            if not keep:
                f.seek(pos)
                f.truncate()
                break


def append(path, record):
    line = json.dumps(record, separators=(",", ":"), allow_nan=False)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
    print(line, flush=True)


def objective(engine, x, targets, router):
    import torch
    import torch.nn.functional as F

    out = engine(input_ids=x, use_cache=False, output_router_logits=router, return_dict=True)
    ce = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), targets.reshape(-1))
    if router and (out.aux_loss is None or not torch.is_tensor(out.aux_loss)):
        raise RuntimeError("expected a differentiable HF router load-balancing loss")
    return ce, out.aux_loss if router else None


def evaluate(a, engine, model, tokens, device, rank, world, step, valid_hash):
    import torch
    import torch.distributed as dist
    from modeling import set_precision

    engine.eval()
    try:
        with torch.no_grad():
            for scheme in dict.fromkeys(("bf16", a.scheme)):
                set_precision(model, scheme)
                total = torch.zeros(2, dtype=torch.float64, device=device)
                for b in range(a.eval_batches):
                    first = (b * world + rank) * a.micro_batch
                    x, y = packed_batch(tokens, first, a.micro_batch, a.seq_len, device)
                    ce, _ = objective(engine, x, y, False)
                    total[0] += ce.double() * y.numel()
                    total[1] += y.numel()
                if world > 1:
                    dist.all_reduce(total)
                ce = (total[0] / total[1]).item()
                if not math.isfinite(ce):
                    raise FloatingPointError("nonfinite evaluation CE")
                if rank == 0:
                    append(a.output / "evaluation.jsonl", dict(step=step, train_scheme=a.scheme, eval_scheme=scheme,
                           mean_ce=ce, ppl=math.exp(ce), valid_tokens=int(total[1].item()), valid_sha256=valid_hash))
    finally:
        set_precision(model, a.scheme)
        engine.train()


def train(a, device, rank, world):
    import numpy as np
    import torch
    import torch.distributed as dist
    import transformers
    from modeling import make_config

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = make_config(a.preset)
    if a.seq_len > cfg.max_position_embeddings:
        raise ValueError("sequence length exceeds model context")
    manifest = root_call(rank, world, lambda: checked_manifest(a, world, cfg.vocab_size))
    code_dir = Path(__file__).resolve().parent
    identity = {
        "protocol": "olmoe-v100-pretrain-v1", "preset": a.preset, "scheme": a.scheme, "seed": a.seed,
        "model_config": json.loads(cfg.to_json_string(use_diff=False)),
        "data_sha256": fingerprint(manifest), "synthetic_data": manifest["synthetic"],
        "train_sha256": manifest["train_sha256"], "valid_sha256": manifest["valid_sha256"],
        "world": world, "micro_batch": a.micro_batch, "accum": a.accum, "seq_len": a.seq_len, "steps": a.steps,
        "lr": a.lr, "warmup_steps": a.warmup_steps, "weight_decay": a.weight_decay, "grad_clip": a.grad_clip,
        "backend": a.backend, "device": device.type, "gradient_checkpointing": a.gradient_checkpointing,
        "eval_batches": a.eval_batches, "torch": str(torch.__version__), "transformers": transformers.__version__,
        "code_sha256": {str(p.relative_to(code_dir)): sha256(p) for p in
                        [code_dir/"train.py", code_dir/"modeling.py", *sorted((code_dir/"quant_sim").glob("*.py"))]},
    }
    if a.backend == "zero3":
        import deepspeed
        identity.update(deepspeed=deepspeed.__version__, zero_config=zero_config(a, world))
    run_hash = fingerprint(identity)
    resume = root_call(rank, world, lambda: choose_resume(a, identity))
    def clean_logs():
        for name in ("metrics.jsonl", "evaluation.jsonl"):
            trim_log(a.output / name, resume[0])
    root_call(rank, world, clean_logs)
    if resume[0] >= (a.stop_after or a.steps):
        if rank == 0:
            print(f"Already committed at step {resume[0]}", flush=True)
        return
    engine, model, optimizer, hf_ds = build_engine(a, cfg, device, world)
    start = load_state(a, resume, engine, optimizer, device, rank, run_hash)
    if rank == 0:
        n = sum(p.ds_numel if hasattr(p, "ds_numel") else p.numel() for p in model.parameters())
        print(f"Random-init {a.preset} OLMoE | {n:,} parameters | {a.scheme} | {a.backend} | resume step {start}", flush=True)
    train_ids = np.memmap(a.data / "train.bin", mode="r", dtype="<u2")
    valid_ids = np.memmap(a.data / "valid.bin", mode="r", dtype="<u2")
    targets_per_step = a.micro_batch * a.seq_len * world * a.accum
    engine.train()
    for step in range(start + 1, (a.stop_after or a.steps) + 1):
        lr = learning_rate(step, a.steps, a.warmup_steps, a.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        before = time.perf_counter()
        observed = torch.zeros(2, device=device, dtype=torch.float64)
        for micro in range(a.accum):
            first = (((step - 1) * a.accum + micro) * world + rank) * a.micro_batch
            x, y = packed_batch(train_ids, first, a.micro_batch, a.seq_len, device)
            ce, aux = objective(engine, x, y, True)
            loss = ce + cfg.router_aux_loss_coef * aux
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"nonfinite loss on rank {rank}, step {step}")
            observed[0] += ce.detach().double() * y.numel()
            observed[1] += aux.detach().double()
            if a.backend == "zero3":
                # DeepSpeed normalizes by its configured accumulation count and steps only on the boundary.
                engine.backward(loss)
                engine.step()
            else:
                (loss / a.accum).backward()
            del x, y, ce, aux, loss
        if a.backend == "plain":
            # ZeRO-3's sparse leaf treats an unused expert gradient as zero on this rank.
            # Match its AdamW moment/decay semantics for idle experts in the tiny engine.
            for p in model.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        elif engine.global_steps != step:
            raise RuntimeError("DeepSpeed optimizer step and data cursor diverged")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        # Count training only. The slowest rank determines global throughput for this update.
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
        stopping = STOP_REQUESTED or (a.output / "STOP").exists()
        worst = torch.tensor([time.perf_counter()-before, peak, reserved, int(stopping)], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
            dist.all_reduce(observed)
        if rank == 0:
            append(a.output / "metrics.jsonl", dict(step=step, train_scheme=a.scheme, mean_ce=observed[0].item()/targets_per_step,
                   router_aux_loss=observed[1].item()/(a.accum*world), lr=lr, tokens=targets_per_step,
                   total_tokens=step*targets_per_step, tokens_per_second=targets_per_step/worst[0].item(),
                   max_rank_peak_allocated_bytes=int(worst[1].item()), max_rank_peak_reserved_bytes=int(worst[2].item())))
        if step == a.steps or (a.eval_every and step % a.eval_every == 0):
            evaluate(a, engine, model, valid_ids, device, rank, world, step, manifest["valid_sha256"])
        stopped = bool(worst[3].item())
        if step in (a.steps, a.stop_after) or stopped or (a.save_every and step % a.save_every == 0):
            save_state(a, engine, optimizer, device, rank, world, step, run_hash)
        if stopped:
            if rank == 0:
                (a.output / "STOP").unlink(missing_ok=True)
            break


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main():
    a = arguments()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    device, rank, world = process_setup(a)
    try:
        with run_lock(a.output, rank, world):
            train(a, device, rank, world)
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
