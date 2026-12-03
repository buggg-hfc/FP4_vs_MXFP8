"""Random-init OLMoE pretraining on packed uint16 tokens. Run ZeRO-3 via torchrun."""
import argparse
from contextlib import contextmanager, nullcontext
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

from diagnostic_plan import add_arguments, validate_arguments, sampling_plan, sample_operators


SCHEMES = ("bf16", "mxfp8_train", "hif4_thr_3mm", "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
TAG = re.compile(r"step-(\d{8,})-([a-f0-9]{12})$")
STOP_REQUESTED = False
OFFICIAL_WARMUP_TOKENS = 10_485_760_000
OFFICIAL_COSINE_TOKENS = 5_000_000_000_000


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", "--data-dir", dest="data", required=True, type=Path)
    p.add_argument("--corpus", choices=("olmoe-mix-0924", "dclm-baseline"),
                   help="Require this corpus in the packed data provenance.")
    p.add_argument("--output", "--out", dest="output", required=True, type=Path)
    p.add_argument("--scheme", choices=SCHEMES, default="bf16")
    p.add_argument("--preset", choices=("official", "tiny"), default="official")
    p.add_argument("--backend", choices=("zero3", "plain"), default="zero3")
    p.add_argument("--precision-backend", choices=("fp32_sim", "native_bf16"), default="fp32_sim")
    p.add_argument("--optimizer-offload", choices=("cpu", "none"), default=None)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--steps", type=int, default=128, help="Total optimizer updates in this experiment.")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--micro-batch", type=int, default=1, help="Sequences per GPU per microstep.")
    p.add_argument("--accum", type=int, default=1, help="Microsteps per optimizer update.")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.1)
    p.add_argument("--grad-clip", type=float, default=1.)
    p.add_argument("--warmup-steps", type=int, help="Default: 3 percent of planned updates.")
    p.add_argument("--schedule", choices=("pilot", "official_tokens"), default="pilot")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=32, help="Also save at stop and at the final update.")
    p.add_argument("--save-minutes", type=float, default=30, help="Maximum training time between saves, checked at update boundaries; 0 disables.")
    p.add_argument("--walltime-hours", type=float, default=0, help="Allocation length for this invocation; 0 disables.")
    p.add_argument("--exit-margin-minutes", type=float, default=20, help="Reserved time for a final checkpoint before allocation expiry.")
    p.add_argument("--eval-every", type=int, default=32, help="Zero evaluates only at the final update.")
    p.add_argument("--eval-mode", choices=("same", "both"), help="Validation forward format(s); native BF16 defaults to same.")
    p.add_argument("--eval-batches", type=int, default=4, help="Validation microbatches per rank per forward format.")
    p.add_argument("--keep-checkpoints", type=int, default=2, help="Complete generations retained; zero keeps all.")
    p.add_argument("--resume", choices=("auto", "never", "required"), default="auto")
    p.add_argument("--stop-after", type=int, help="Stop after this absolute update, preserving the original LR schedule.")
    p.add_argument("--local_rank", "--local-rank", type=int, help=argparse.SUPPRESS)
    add_arguments(p)
    a = p.parse_args(argv)
    validate_arguments(p, a)
    if a.precision_backend == "native_bf16" and (a.device != "cuda" or a.backend != "zero3"):
        p.error("native_bf16 training requires CUDA and ZeRO-3 for FP32 optimizer master weights")
    if a.schedule == "official_tokens" and (a.warmup_steps is not None or a.precision_backend != "native_bf16"):
        p.error("official_tokens has a fixed token warmup and requires native_bf16")
    if a.optimizer_offload is None:
        a.optimizer_offload = "cpu" if a.precision_backend == "fp32_sim" else "none"
    if min(a.steps, a.seq_len, a.micro_batch, a.accum, a.eval_batches) < 1:
        p.error("steps, sequence length, batch size, accumulation and evaluation batches must be positive")
    if min(a.save_every, a.eval_every, a.keep_checkpoints, a.seed) < 0 or a.seed >= 2**32:
        p.error("intervals/retention must be nonnegative and seed must fit uint32")
    if not all(math.isfinite(v) and v >= 0 for v in (a.save_minutes, a.walltime_hours, a.exit_margin_minutes)):
        p.error("clock intervals must be finite and nonnegative")
    if a.walltime_hours and a.exit_margin_minutes >= a.walltime_hours * 60:
        p.error("--exit-margin-minutes must be shorter than --walltime-hours")
    if a.eval_mode is None:
        a.eval_mode = "same" if getattr(a, "precision_backend", None) == "native_bf16" else "both"
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must be a step in the full schedule")
    if a.warmup_steps is None and a.schedule == "pilot":
        a.warmup_steps = int(.03 * a.steps)
    if a.warmup_steps is not None and not 0 <= a.warmup_steps <= a.steps:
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
        if args.precision_backend == "native_bf16":
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"{torch.cuda.get_device_name(device)} does not support native BF16")
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            probe = torch.ones((16, 16), device=device, dtype=torch.bfloat16)
            result = torch.mm(probe, probe, out_dtype=torch.float32)
            if result.dtype != torch.float32 or result[0, 0].item() != 16:
                raise RuntimeError("native BF16 GEMM with FP32 output failed")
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
            sync_path(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def json_file(path, obj):
    atomic_text(path, json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class SessionClock:
    """Operational controls only; a new allocation can use a different duration."""
    def __init__(self, args):
        started = time.monotonic()
        self.last_save = started
        self.interval = args.save_minutes * 60
        self.margin = args.exit_margin_minutes * 60
        self.deadline = started + args.walltime_hours * 3600 if args.walltime_hours else math.inf
        absolute = os.environ.get("OLMOE_SESSION_DEADLINE")
        if absolute:
            epoch = float(absolute)
            if not math.isfinite(epoch):
                raise ValueError("OLMOE_SESSION_DEADLINE must be a finite UNIX timestamp")
            self.deadline = min(self.deadline, started + epoch - time.time())

    def time_to_save(self):
        return bool(self.interval and time.monotonic() - self.last_save >= self.interval)

    def time_to_stop(self, next_unit_seconds=0):
        return time.monotonic() + self.margin + next_unit_seconds >= self.deadline

    def committed(self, since):
        self.last_save = time.monotonic()
        self.margin = max(self.margin, 1.5 * (self.last_save - since))


def collective_stop(a, clock, device, rank, world, next_unit_seconds=0):
    import torch
    import torch.distributed as dist

    stop = STOP_REQUESTED or clock.time_to_stop(next_unit_seconds) or (rank == 0 and (a.output / "STOP").exists())
    if world == 1:
        return bool(stop)
    flag = torch.tensor(int(stop), dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def acknowledge_stop(a, rank, world, step):
    def log_pause():
        (a.output / "STOP").unlink(missing_ok=True)
        at = f"at committed update {step}" if step else "before the first update"
        print(f"PAUSED {at}. Relaunch the same training run to continue.", flush=True)
    root_call(rank, world, log_pause)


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
    if args.corpus or (args.precision_backend == "native_bf16" and args.preset == "official"):
        from prepare_data import CORPUS, DCLM, DCLM_REV, EOS, MIX_REV
        source = m.get("recipe", {}).get("source", {})
        corpus = None
        if (source.get("repo") == CORPUS and source.get("subset") == "official-seven-component-mix"
                and source.get("revision") == MIX_REV):
            corpus = "olmoe-mix-0924"
        elif ((source.get("repo") == DCLM and source.get("revision") == DCLM_REV)
              or (source.get("kind") == "local" and source.get("declared_corpus") == DCLM)):
            corpus = "dclm-baseline"
        if (m.get("synthetic") or m.get("eos_token_id") != EOS or not corpus
                or (args.corpus and corpus != args.corpus)):
            raise ValueError(f"packed data provenance/EOS does not match {args.corpus or 'native training corpora'}; "
                             "run run_native.sh data for the intended corpus")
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
    settings = {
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
    if a.precision_backend == "native_bf16":
        settings["bf16"]["enabled"] = True
        settings["data_types"] = {"grad_accum_dtype": "fp32"}
        settings["zero_optimization"]["reduce_bucket_size"] = 8 * 2**20
        settings["zero_optimization"]["stage3_max_live_parameters"] = 32 * 2**20
    if a.optimizer_offload == "none":
        del settings["optimizer"]
        del settings["zero_optimization"]["offload_optimizer"]
        settings["zero_allow_untested_optimizer"] = True
    return settings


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
    # zero.Init takes the partition dtype from the DeepSpeed precision settings.
    with deepspeed.zero.Init(config_dict_or_path=settings, mem_efficient_linear=False):
        model = build_model(cfg, a.scheme, gradient_checkpointing=False, precision_backend=a.precision_backend)
    if a.gradient_checkpointing:
        # Re-execute the complete decoder layer so all ZeRO-3 post-forward hooks run.
        # Nonreentrant checkpoint early-stop can interrupt before the last hook.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    validate_coverage(model, a.scheme)
    set_zero3_leaf_modules(model)
    expected = torch.bfloat16 if a.precision_backend == "native_bf16" else torch.float32
    if any(p.dtype != expected or not hasattr(p, "ds_id") for p in model.parameters()):
        raise RuntimeError(f"expected partitioned {expected} parameters during model construction")
    client_optimizer = None
    if a.optimizer_offload == "none":
        client_optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .95),
                                             weight_decay=a.weight_decay, eps=1e-8, foreach=False)
    engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                                  optimizer=client_optimizer, config=settings, dist_init_required=False)
    if a.precision_backend == "native_bf16":
        from modeling import restore_native_rope
        restore_native_rope(model)
    return engine, model, optimizer, hf_ds


def learning_rate(step, steps, warmup, peak, native=False):
    if native:
        if warmup and step <= warmup:
            return peak * (.1 + .9 * step / warmup)
        fraction = min(1., (step - warmup) / max(1, steps - warmup))
        return peak * (.1 + .45 * (1 + math.cos(math.pi * fraction)))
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


def save_state(a, engine, optimizer, device, rank, world, step, run_hash, temporal=None):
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
    client = {"step": step, "run_hash": run_hash, "global_microsteps": step * a.accum,
              "next_prediction_offset": step * a.accum * world * a.micro_batch * a.seq_len}
    error = None
    try:
        if a.backend == "zero3":
            engine.save_checkpoint(str(stage), tag, client_state=client, save_latest=False)
        else:
            torch.save(dict(model=engine.state_dict(), optimizer=optimizer.state_dict(), **client), folder / "state.pt")
        torch.save(capture_rng(device), folder / f"rng-{rank:05d}.pt")
        if temporal is not None:
            # Include this rank's closed tensor snapshot in the same native commit.
            temporal.snapshot(folder, step)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    if world > 1:
        errors = [None] * world
        dist.all_gather_object(errors, error)
        error = "; ".join(msg for msg in errors if msg)
    if error:
        raise RuntimeError(f"Checkpoint staging failed: {error}")

    def commit():
        files = shard_files(folder)
        if not all(files.get(f"rng-{r:05d}.pt", 0) > 0 for r in range(world)):
            raise IOError("missing per-rank RNG state")
        if a.backend == "zero3":
            for suffix in ("model_states.pt", "optim_states.pt"):
                if sum(name.endswith(suffix) and n > 0 for name, n in files.items()) < world:
                    raise IOError(f"incomplete ZeRO-3 checkpoint: {suffix}")
        elif not files.get("state.pt", 0):
            raise IOError("missing plain checkpoint state")
        for name in files:
            sync_path(folder / name)
        for subdir in sorted((p for p in folder.rglob("*") if p.is_dir()), reverse=True):
            sync_path(subdir)
        training_log = a.output / "metrics.jsonl"
        if training_log.exists():
            sync_path(training_log)
        sync_path(a.output)
        json_file(folder / "committed.json", {"version": 1, **client, "files": files})
        os.rename(folder, directory / tag)
        sync_path(directory)
        atomic_text(directory / "latest", tag + "\n")
        shutil.rmtree(stage)  # private staging directory from this save
        if a.keep_checkpoints:
            for _, old in complete_checkpoints(directory, run_hash)[a.keep_checkpoints:]:
                shutil.rmtree(directory / old)
        print(f"CHECKPOINT step={step} targets={client['next_prediction_offset']} path={directory / tag}", flush=True)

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
    world = int(os.environ.get("WORLD_SIZE", 1))
    for name, expected in (("global_microsteps", step * a.accum),
                           ("next_prediction_offset", step * a.accum * world * a.micro_batch * a.seq_len)):
        if name in client and client[name] != expected:
            raise ValueError(f"checkpoint data cursor mismatch for {name}")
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


def objective(engine, x, targets, router, native_top_k=None, *, kl_probe=None, first_token=0):
    import torch
    import torch.nn.functional as F

    native_args = {"packed_router_logits": True} if native_top_k is not None else {}
    out = engine(input_ids=x, use_cache=False, output_router_logits=router, return_dict=True, **native_args)
    if kl_probe is not None:
        kl_probe.observe(out.logits.detach(), first_token)
    ce = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), targets.reshape(-1))
    if native_top_k is not None:
        from modeling import router_regularization
        balance, z = router_regularization(out.router_logits, native_top_k)
        return ce, balance, z
    if router and (out.aux_loss is None or not torch.is_tensor(out.aux_loss)):
        raise RuntimeError("expected a differentiable HF router load-balancing loss")
    return ce, out.aux_loss if router else None


def eval_schemes(scheme, mode):
    return tuple(dict.fromkeys(("bf16", scheme))) if mode == "both" else (scheme,)


def evaluation_done(output, scheme, mode, step, valid_hash, targets, *, need_kl=False):
    if need_kl:
        from diagnostic_kl import valid_probe
        if not valid_probe(output, step):
            return False
    found = set()
    path = output / "evaluation.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                if (row["step"] == step and row["train_scheme"] == scheme and row["valid_sha256"] == valid_hash
                        and row["valid_tokens"] == targets and math.isfinite(row["mean_ce"])):
                    found.add(row["eval_scheme"])
    return set(eval_schemes(scheme, mode)) <= found


def run_finished(output):
    output = Path(output)
    if not (output / "run.json").is_file():
        return False
    spec = json.loads((output / "run.json").read_text())
    plan = spec.get("diagnostics") or {}
    sidecar = output / "diagnostic_config.json"
    if sidecar.is_file():
        plan = json.loads(sidecar.read_text()).get("diagnostics") or {}
    latest = complete_checkpoints(output / "checkpoints", fingerprint(spec))
    return bool(latest and latest[0][0] == spec["steps"] and evaluation_done(
        output, spec["scheme"], spec.get("eval_mode", "both"), spec["steps"], spec["valid_sha256"],
        spec["world"] * spec["eval_batches"] * spec["micro_batch"] * spec["seq_len"],
        need_kl=spec["steps"] in plan.get("kl_steps", ())))


def evaluate(a, engine, model, tokens, device, rank, world, step, valid_hash, clock, plan=None):
    import torch
    import torch.distributed as dist
    from modeling import set_precision

    kl = None
    if plan and step in plan["kl_steps"]:
        from diagnostic_kl import ValidationKL, save_probe
        kl = ValidationKL(a.eval_batches * world * a.micro_batch * a.seq_len, positions=plan["kl_positions"])
    engine.eval()
    try:
        rows = []
        batch_seconds = 0.
        with torch.no_grad():
            for scheme in eval_schemes(a.scheme, a.eval_mode):
                set_precision(model, scheme)
                total = torch.zeros(2, dtype=torch.float64, device=device)
                for b in range(a.eval_batches):
                    if collective_stop(a, clock, device, rank, world, batch_seconds):
                        return False
                    before = time.monotonic()
                    first = (b * world + rank) * a.micro_batch
                    x, y = packed_batch(tokens, first, a.micro_batch, a.seq_len, device)
                    ce, _ = objective(engine, x, y, False, kl_probe=kl if scheme == a.scheme else None,
                                      first_token=first * a.seq_len)
                    total[0] += ce.double() * y.numel()
                    total[1] += y.numel()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    batch_seconds = time.monotonic() - before
                if world > 1:
                    dist.all_reduce(total)
                ce = (total[0] / total[1]).item()
                if not math.isfinite(ce):
                    raise FloatingPointError("nonfinite evaluation CE")
                if rank == 0:
                    rows.append(dict(step=step, train_scheme=a.scheme, eval_scheme=scheme, mean_ce=ce,
                                     ppl=math.exp(ce), valid_tokens=int(total[1].item()), valid_sha256=valid_hash))
        kl_payload = kl.collect(model, device, weight_samples=plan["kl_weight_samples"]) if kl is not None else None
        def publish():
            if kl is not None:
                save_probe(a.output, step, None, kl_payload)
            path = a.output / "evaluation.jsonl"
            # Replace any incomplete set left by a process killed midway through publishing a prior evaluation.
            trim_log(path, step - 1)
            for row in rows:
                append(path, row)
            sync_path(path)
        root_call(rank, world, publish)
        return True
    finally:
        set_precision(model, a.scheme)
        engine.train()


def train(a, device, rank, world, clock=None):
    import numpy as np
    import torch
    import torch.distributed as dist
    import transformers
    from modeling import make_config

    if clock is None:
        clock = SessionClock(a)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native = a.precision_backend == "native_bf16"
    if native:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = make_config(a.preset)
    plan = sampling_plan(a, cfg, world)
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
    if native:
        identity.update(protocol="olmoe-0924-native-bf16-v1", precision_backend=a.precision_backend,
                        optimizer_offload=a.optimizer_offload, eval_mode=a.eval_mode,
                        router_z_loss_coef=.001, schedule=a.schedule)
        if a.schedule == "official_tokens":
            identity.update(warmup_tokens=OFFICIAL_WARMUP_TOKENS, cosine_horizon_tokens=OFFICIAL_COSINE_TOKENS)
    elif a.eval_mode != "both":
        identity["eval_mode"] = a.eval_mode
    if a.backend == "zero3":
        import deepspeed
        identity.update(deepspeed=deepspeed.__version__, zero_config=zero_config(a, world))
    if plan is not None:
        identity["diagnostics"] = plan
        for path in sorted(code_dir.glob("diagnostic_*.py")):
            if path.name != "diagnostic_report.py":
                identity["code_sha256"][path.name] = sha256(path)
    if plan and plan.get("temporal"):
        identity["code_sha256"]["temporal_state.py"] = sha256(code_dir / "temporal_state.py")
    current_identity = identity
    from diagnostic_upgrade import resolve_identity, ensure_diagnostic_config
    identity = root_call(rank, world, lambda: resolve_identity(a.output, current_identity))
    run_hash = fingerprint(identity)
    resume = root_call(rank, world, lambda: choose_resume(a, identity))
    first_probe_step = 1
    if plan is not None:
        sidecar = root_call(rank, world, lambda: ensure_diagnostic_config(a.output, current_identity, identity, resume[0]))
        first_probe_step = sidecar["first_eligible_operator_update"]
    def clean_logs():
        for name in ("metrics.jsonl", "evaluation.jsonl"):
            trim_log(a.output / name, resume[0])
        if plan is not None:
            from diagnostic_store import prune_after
            from diagnostic_kl import prune_probes
            from diagnostic_shadow import prune_shadow
            prune_after(a.output, resume[0])
            prune_shadow(a.output, resume[0])
            prune_probes(a.output, resume[0])
    root_call(rank, world, clean_logs)
    def eval_due(step):
        return step > 0 and (step == a.steps or bool(a.eval_every and step % a.eval_every == 0)
                             or bool(plan and step in plan["kl_steps"]))
    valid_targets = a.eval_batches * world * a.micro_batch * a.seq_len
    pending_eval = eval_due(resume[0]) and not root_call(rank, world, lambda: evaluation_done(
        a.output, a.scheme, a.eval_mode, resume[0], manifest["valid_sha256"], valid_targets,
        need_kl=bool(plan and resume[0] in plan["kl_steps"])))
    if resume[0] >= (a.stop_after or a.steps) and not pending_eval:
        if rank == 0:
            print(f"Already committed at step {resume[0]}", flush=True)
        return
    if collective_stop(a, clock, device, rank, world):
        acknowledge_stop(a, rank, world, resume[0])
        return
    temporal = None
    if plan and plan.get("temporal"):
        from diagnostic_temporal import open_capture
        tag = resume[1]
        committed = a.output / "checkpoints" / tag if tag else None
        temporal = open_capture(a.output, rank, world, committed, resume[0], plan)
    engine, model, optimizer, hf_ds = build_engine(a, cfg, device, world)
    start = load_state(a, resume, engine, optimizer, device, rank, run_hash)
    if rank == 0:
        n = sum(p.ds_numel if hasattr(p, "ds_numel") else p.numel() for p in model.parameters())
        print(f"Random-init {a.preset} OLMoE | {n:,} parameters | {a.scheme} | {a.precision_backend} | {a.backend} | resume step {start}", flush=True)
    train_ids = np.memmap(a.data / "train.bin", mode="r", dtype="<u2")
    valid_ids = np.memmap(a.data / "valid.bin", mode="r", dtype="<u2")
    targets_per_step = a.micro_batch * a.seq_len * world * a.accum
    if pending_eval and not evaluate(a, engine, model, valid_ids, device, rank, world, start,
                                     manifest["valid_sha256"], clock, plan):
        acknowledge_stop(a, rank, world, start)
        return
    last_committed, update_seconds = start, 0.
    def commit(cursor):
        nonlocal last_committed
        since = time.monotonic()
        save_state(a, engine, optimizer, device, rank, world, cursor, run_hash, temporal)
        last_committed = cursor
        clock.committed(since)
    engine.train()
    for step in range(start + 1, (a.stop_after or a.steps) + 1):
        if collective_stop(a, clock, device, rank, world, update_seconds):
            if step - 1 > last_committed:
                commit(step - 1)
            acknowledge_stop(a, rank, world, step - 1)
            break
        if a.schedule == "official_tokens":
            lr = learning_rate(step * targets_per_step, OFFICIAL_COSINE_TOKENS, OFFICIAL_WARMUP_TOKENS,
                               a.lr, native=True)
        else:
            lr = learning_rate(step, a.steps, a.warmup_steps, a.lr, native=native)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        before = time.perf_counter()
        observed = torch.zeros(3, device=device, dtype=torch.float64)
        probe = None
        if step >= first_probe_step and sample_operators(plan, step, a.steps):
            from diagnostic_shadow import TrainingProbe
            if temporal is not None:
                temporal.begin(step)
            probe = TrainingProbe(trajectory=a.scheme, temporal=temporal, device=device, step=step,
                                  layers=plan["layers"], experts=plan["experts"],
                                  max_elements=plan["max_elements_per_gemm"], sample_seed=plan["sample_seed"],
                                  detail_groups=plan.get("detail_groups"),
                                  tensor_chunk_elements=plan.get("tensor_chunk_elements", 262144))
        for micro in range(a.accum):
            first = (((step - 1) * a.accum + micro) * world + rank) * a.micro_batch
            x, y = packed_batch(train_ids, first, a.micro_batch, a.seq_len, device)
            with probe.capture() if probe is not None and micro == 0 else nullcontext():
                if native:
                    ce, aux, z = objective(engine, x, y, True, native_top_k=cfg.num_experts_per_tok)
                    loss = ce + cfg.router_aux_loss_coef * aux + .001 * z
                    observed[2] += z.detach().double()
                    del z
                else:
                    ce, aux = objective(engine, x, y, True)
                    loss = ce + cfg.router_aux_loss_coef * aux
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"nonfinite loss on rank {rank}, step {step}")
                observed[0] += ce.detach().double() * y.numel()
                observed[1] += aux.detach().double()
                if a.backend == "zero3":
                    engine.backward(loss)
                else:
                    (loss / a.accum).backward()
            if a.backend == "zero3":
                engine.step()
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
        elapsed = time.perf_counter() - before
        stopping = STOP_REQUESTED or clock.time_to_stop(elapsed) or (rank == 0 and (a.output / "STOP").exists())
        worst = torch.tensor([elapsed, peak, reserved, int(stopping), int(clock.time_to_save())], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
            dist.all_reduce(observed)
        if probe is not None and temporal is not None:
            temporal.finish()
        op_rows, shadow_rows = probe.finish() if probe is not None else (None, None)
        def write_metrics():
            if probe is not None:
                from diagnostic_store import write_step
                from diagnostic_shadow import write_shadow
                write_step(a.output, step, op_rows, metadata={"scheme": a.scheme, "world": world, "microbatch": 0})
                write_shadow(a.output, step, shadow_rows)
            ce_value = observed[0].item()/targets_per_step
            aux_value = observed[1].item()/(a.accum*world)
            loss_value = ce_value + cfg.router_aux_loss_coef * aux_value
            if native:
                loss_value += .001 * observed[2].item()/(a.accum*world)
            append(a.output / "metrics.jsonl", dict(step=step, train_scheme=a.scheme, mean_ce=ce_value,
                   loss=loss_value, ppl=math.exp(ce_value) if ce_value < 709 else None,
                   **({"router_z_loss": observed[2].item()/(a.accum*world)} if native else {}),
                   router_aux_loss=observed[1].item()/(a.accum*world), lr=lr, tokens=targets_per_step,
                   total_tokens=step*targets_per_step, tokens_per_second=targets_per_step/worst[0].item(),
                   max_rank_peak_allocated_bytes=int(worst[1].item()), max_rank_peak_reserved_bytes=int(worst[2].item())))
        root_call(rank, world, write_metrics)
        update_seconds = worst[0].item()
        stopped = bool(worst[3].item())
        if ((native and step == 1) or step in (a.steps, a.stop_after) or stopped or worst[4].item()
                or (a.save_every and step % a.save_every == 0)):
            commit(step)
        if not stopped and eval_due(step):
            stopped = not evaluate(a, engine, model, valid_ids, device, rank, world, step, manifest["valid_sha256"], clock, plan)
        if stopped:
            if step != last_committed:
                commit(step)
            acknowledge_stop(a, rank, world, step)
            break


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def main():
    a = arguments()
    clock = SessionClock(a)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, request_stop)
    device, rank, world = process_setup(a)
    try:
        with run_lock(a.output, rank, world):
            train(a, device, rank, world, clock)
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
