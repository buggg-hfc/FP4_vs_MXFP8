"""Fine-tune a local OLMoE base checkpoint on GSM8K answer tokens."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time
import uuid

import train as state
from diagnostic_plan import add_arguments, sample_operators, sampling_plan, validate_arguments

PROTOCOL = "olmoe-0924-gsm8k-sft-v1"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--model-dir", type=Path, help="Local HF base model and tokenizer; required for formal SFT")
    p.add_argument("--scheme", choices=state.SCHEMES, default="bf16")
    p.add_argument("--tiny", action="store_true", help="Use an isolated random-initialized engineering fixture")
    p.add_argument("--backend", choices=("zero3", "plain"), default="zero3")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--optimizer-offload", choices=("cpu", "none"), default="cpu")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--global-batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--seq-len", type=int, help="Require the prepared data to use this maximum length")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--grad-clip", type=float, default=1.)
    p.add_argument("--warmup-steps", type=int, help="Default: ceil(0.03 * total steps)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-seed", type=int, help="Permutation seed, defaults to the training seed")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--save-minutes", type=float, default=30.)
    p.add_argument("--walltime-hours", type=float, default=0.)
    p.add_argument("--exit-margin-minutes", type=float, default=20.)
    p.add_argument("--keep-checkpoints", type=int, default=2)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", choices=("auto", "required", "never"), default="auto")
    p.add_argument("--shadow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--local_rank", "--local-rank", type=int, help=argparse.SUPPRESS)
    add_arguments(p)
    p.set_defaults(diag_every=20, kl_snapshots=11, diag_detailed=True)
    a = p.parse_args(argv)
    if not a.tiny and a.model_dir is None:
        p.error("formal SFT requires --model-dir pointing to the local HF base model")
    if a.backend == "plain" and not (a.tiny and a.device == "cpu"):
        p.error("plain is only for the single-process CPU tiny integration check")
    if a.backend == "zero3" and a.device != "cuda":
        p.error("ZeRO-3 SFT requires CUDA")
    a.precision_backend = "native_bf16" if a.backend == "zero3" else "fp32_sim"
    a.betas = (.9, .999)
    if a.data_seed is None:
        a.data_seed = a.seed
    if a.warmup_steps is None:
        a.warmup_steps = math.ceil(.03*a.steps)
    validate_arguments(p, a)
    if min(a.steps, a.global_batch, a.micro_batch) < 1 or a.micro_batch > a.global_batch:
        p.error("global batch, microbatch and steps must be positive; microbatch cannot exceed global batch")
    if not 0 <= a.warmup_steps <= a.steps or min(a.eval_every, a.save_every, a.keep_checkpoints) < 0:
        p.error("invalid warmup, intervals or checkpoint retention")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("stop-after is an absolute optimizer update within the original schedule")
    if not all(0 <= v < 2**32 for v in (a.seed, a.data_seed)):
        p.error("seeds must fit uint32")
    if not all(math.isfinite(v) and v >= 0 for v in
               (a.lr, a.weight_decay, a.grad_clip, a.save_minutes, a.walltime_hours, a.exit_margin_minutes)):
        p.error("optimizer and clock settings must be finite and nonnegative")
    if a.lr <= 0 or a.grad_clip <= 0 or (a.walltime_hours and a.exit_margin_minutes >= 60*a.walltime_hours):
        p.error("lr and grad clip must be positive; exit margin must fit the session")
    return a


def learning_rate(step, steps, lr, warmup):
    """Match wgbias r2's linear warmup/decay, including its final nonzero step."""
    if warmup and step <= warmup:
        return lr*step/warmup
    return lr*max(0., (steps-step+1)/max(1, steps-warmup))


def answer_nll(logits, targets):
    """Summed next-token cross entropy; preprocessing already shifted the labels."""
    import torch.nn.functional as F
    if logits.shape[:-1] != targets.shape:
        raise ValueError("answer labels and logits must have identical batch/sequence dimensions")
    valid = targets.ne(-100)
    return F.cross_entropy(logits[valid].float(), targets[valid], reduction="sum")


def forward_logits(engine, batch):
    return engine(input_ids=batch["x"], attention_mask=batch["attention_mask"],
                  output_router_logits=False, use_cache=False, return_dict=True).logits


def run_finished(output):
    output = Path(output)
    if not (output/"run.json").is_file():
        return False
    spec = json.loads((output/"run.json").read_text())
    if spec.get("protocol") != PROTOCOL:
        raise ValueError(f"Not an OLMoE GSM8K SFT run: {output}")
    latest = state.complete_checkpoints(output/"checkpoints", state.fingerprint(spec))
    return bool(latest and latest[0][0] == spec["steps"] and state.evaluation_done(
        output, spec["scheme"], "same", spec["steps"], spec["valid_sha256"], spec["validation_answer_tokens"],
        need_kl=spec["steps"] in (spec.get("diagnostics") or {}).get("kl_steps", ())))


def make_identity(a, cfg, dataset, pretrained, world, plan):
    import torch
    import transformers
    manifest = dataset.manifest
    directory = Path(__file__).resolve().parent
    names = ["train.py", "modeling.py", "sft_train.py", "sft_model.py", "sft_data.py", "sft_shadow.py",
             "sft_diagnostics.py"]
    files = [directory/name for name in names]
    files.extend(sorted((directory/"quant_sim").glob("*.py")))
    files.extend(p for p in sorted(directory.glob("diagnostic_*.py")) if p.name != "diagnostic_report.py")
    model_config = json.loads(cfg.to_json_string(use_diff=False))
    model_config.pop("_name_or_path", None)
    spec = dict(protocol=PROTOCOL, task="sft", preset="tiny" if a.tiny else "official", pretrained=pretrained,
                model_config=model_config, scheme=a.scheme, seed=a.seed, data_seed=a.data_seed, seq_len=a.seq_len,
                train_sha256=manifest["train_sha256"], valid_sha256=manifest["valid_sha256"],
                tokenizer_sha256=manifest["tokenizer_sha256"], counts=manifest["counts"],
                data_sha256=state.fingerprint(manifest), synthetic_data=manifest["synthetic"],
                validation_answer_tokens=manifest["validation_answer_tokens"],
                world=world, micro_batch=a.micro_batch, accum=a.accum, global_batch=a.global_batch,
                lr=a.lr, betas=list(a.betas), weight_decay=a.weight_decay, grad_clip=a.grad_clip,
                warmup_steps=a.warmup_steps, schedule="wgbias_linear", objective="answer_ce_with_eos",
                backward_loss_scale="world/global_answer_tokens_before_zero_dp_average",
                backend=a.backend, precision_backend=a.precision_backend, steps=a.steps,
                gradient_checkpointing=a.gradient_checkpointing, optimizer_offload=a.optimizer_offload,
                eval_batches=a.eval_batches, eval_every=a.eval_every, eval_mode="same", shadow=a.shadow,
                torch=str(torch.__version__), transformers=transformers.__version__,
                code_sha256={str(path.relative_to(directory)): state.sha256(path) for path in files})
    if a.backend == "zero3":
        import deepspeed
        spec["deepspeed"] = deepspeed.__version__
    if plan is not None:
        spec["diagnostics"] = plan
    return spec


def recover_logs(output, step, dataset, a):
    """Validate actual training examples and answer-token counts from the committed cursor."""
    from diagnostic_store import prune_after
    from diagnostic_kl import prune_probes
    from report import records
    from sft_shadow import prune_shadow
    for name in ("metrics.jsonl", "evaluation.jsonl"):
        state.trim_log(output/name, step)
    prune_after(output, step)
    prune_probes(output, step)
    prune_shadow(output, step)
    total = seen = 0
    for row in records(output/"metrics.jsonl"):
        seen += 1
        expected = dataset.answer_count(seen-1, a.global_batch, a.data_seed)
        total += expected
        if (row["step"] != seen or row["tokens"] != expected or row["total_tokens"] != total
                or row["next_example"] != seen*a.global_batch):
            raise ValueError(f"committed SFT log/data cursor mismatch at update {seen}")
    if seen != step:
        raise ValueError(f"checkpoint {step} has only {seen} intact SFT metric records")
    return total


def checkpoint_cursor(step, run_hash, global_batch, accum, total_tokens):
    return dict(step=step, run_hash=run_hash, global_microsteps=step*accum,
                next_example=step*global_batch, supervised_targets=total_tokens)


def save_sft_state(a, engine, optimizer, device, rank, world, client):
    """Stage all ZeRO/RNG shards, then publish a single generation with SFT cursor units."""
    import torch
    import torch.distributed as dist
    directory = a.output/"checkpoints"
    step = client["step"]
    tag = state.root_call(rank, world, lambda: f"step-{step:08d}-{uuid.uuid4().hex[:12]}")
    stage = directory/f".saving-{tag}"
    folder = stage/tag
    def prepare():
        folder.mkdir(parents=True)
        state.json_file(stage/"owner.json", {"tag": tag, "run_hash": client["run_hash"]})
    state.root_call(rank, world, prepare)
    error = None
    try:
        if a.backend == "zero3":
            engine.save_checkpoint(str(stage), tag, client_state=client, save_latest=False)
        else:
            torch.save(dict(model=engine.state_dict(), optimizer=optimizer.state_dict(), **client), folder/"state.pt")
        torch.save(state.capture_rng(device), folder/f"rng-{rank:05d}.pt")
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    errors = [error]*world
    if world > 1:
        dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError("SFT checkpoint staging failed: " + ", ".join(e for e in errors if e))

    def publish():
        files = state.shard_files(folder)
        missing = any(not files.get(f"rng-{r:05d}.pt") for r in range(world))
        if a.backend == "zero3":
            for suffix in ("model_states.pt", "optim_states.pt"):
                missing |= sum(name.endswith(suffix) and n > 0 for name, n in files.items()) < world
        else:
            missing |= not files.get("state.pt")
        if missing:
            raise IOError("incomplete SFT checkpoint: model, optimizer, or RNG shard missing")
        for name in files:
            state.sync_path(folder/name)
        for subdir in sorted((d for d in folder.rglob("*") if d.is_dir()), reverse=True):
            state.sync_path(subdir)
        state.sync_path(a.output/"metrics.jsonl")
        state.sync_path(a.output)
        state.json_file(folder/"committed.json", dict(version=1, files=files, **client))
        os.rename(folder, directory/tag)
        state.sync_path(directory)
        state.atomic_text(directory/"latest", tag+"\n")
        shutil.rmtree(stage)
        if a.keep_checkpoints:
            for _, old in state.complete_checkpoints(directory, client["run_hash"])[a.keep_checkpoints:]:
                shutil.rmtree(directory/old)
        print(f"SFT CHECKPOINT step={step} examples={client['next_example']} "
              f"supervised_targets={client['supervised_targets']} path={directory/tag}", flush=True)
    state.root_call(rank, world, publish)


def load_sft_state(a, tag, engine, optimizer, device, rank, expected):
    import torch
    step = expected["step"]
    if tag is None:
        return 0
    directory = a.output/"checkpoints"
    folder = directory/tag
    if a.backend == "zero3":
        path, client = engine.load_checkpoint(str(directory), tag, load_optimizer_states=True)
        if path is None or engine.global_steps != step:
            raise RuntimeError("ZeRO optimizer did not restore the SFT update")
    else:
        client = torch.load(folder/"state.pt", map_location=device, weights_only=True)
        engine.load_state_dict(client["model"], strict=True)
        optimizer.load_state_dict(client["optimizer"])
    if any(client.get(k) != v for k, v in expected.items()):
        raise ValueError("SFT checkpoint client state and supervised data cursor differ")
    rng = torch.load(folder/f"rng-{rank:05d}.pt", map_location="cpu", weights_only=False)
    state.restore_rng(rng, device)
    return step


def evaluate(a, engine, model, data, device, rank, world, step, total_train_tokens, plan, clock):
    import torch
    import torch.distributed as dist
    from diagnostic_kl import save_probe
    from sft_diagnostics import AnswerValidationKL
    valid_tokens = data.manifest["validation_answer_tokens"]
    probe = AnswerValidationKL(valid_tokens, plan["kl_positions"]) if plan and step in plan["kl_steps"] else None
    total = torch.zeros(2, device=device, dtype=torch.float64)
    batch_seconds = 0.
    engine.eval()
    try:
        with torch.no_grad():
            for index in range(a.eval_batches):
                if state.collective_stop(a, clock, device, rank, world, batch_seconds):
                    return False
                before = time.monotonic()
                batch = data.valid_batch(index, a.micro_batch, world, rank, device)
                logits = forward_logits(engine, batch)
                total[0] += answer_nll(logits, batch["y"]).double()
                total[1] += batch["y"].ne(-100).sum()
                if probe is not None:
                    probe.observe(logits, batch["y"], batch["first_answer"])
                del batch, logits
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                batch_seconds = time.monotonic()-before
        if world > 1:
            dist.all_reduce(total)
        count = int(total[1].item())
        if count != valid_tokens:
            raise ValueError(f"expected {valid_tokens} scored validation tokens, got {count}")
        ce = total[0].item()/count
        if not math.isfinite(ce):
            raise FloatingPointError("nonfinite validation CE")
        snapshot = probe.collect(model, device, weight_samples=plan["kl_weight_samples"]) if probe is not None else None

        def publish():
            if probe is not None:
                save_probe(a.output, step, None, snapshot)
            path = a.output/"evaluation.jsonl"
            state.trim_log(path, step-1)
            state.append(path, dict(step=step, train_scheme=a.scheme, eval_scheme=a.scheme,
                                    mean_ce=ce, ppl=math.exp(ce), valid_tokens=count,
                                    train_tokens=total_train_tokens, valid_sha256=data.manifest["valid_sha256"]))
            state.sync_path(path)
        state.root_call(rank, world, publish)
        return True
    finally:
        engine.train()


def train(a, device, rank, world, clock):
    import numpy as np
    import torch
    import torch.distributed as dist
    from diagnostic_store import write_step
    from diagnostic_upgrade import ensure_diagnostic_config
    from sft_data import SFTData, tokenizer_signature
    from sft_model import build_sft_engine, load_config, model_identity
    from sft_shadow import SFTProbe, write_shadow

    if not 1 <= world <= 4:
        raise ValueError("SFT supports one node with 1–4 GPUs")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    data = SFTData(a.data)
    manifest = data.manifest
    if bool(a.tiny) != bool(manifest["synthetic"]):
        raise ValueError("use the dedicated fixture only with --tiny; formal SFT requires prepared GSM8K")
    if a.seq_len is not None and a.seq_len != manifest["max_length"]:
        raise ValueError("--seq-len differs from the prepared data")
    a.seq_len = manifest["max_length"]
    a.eval_batches = data.validation_batches(a.micro_batch, world)
    a.accum = math.ceil(a.global_batch/(world*a.micro_batch))
    cfg = load_config(a.model_dir, tiny=a.tiny)
    if a.seq_len > cfg.max_position_embeddings:
        raise ValueError("SFT data exceeds the model context")
    if not a.tiny:
        def verify_tokenizer():
            if tokenizer_signature(a.model_dir) != manifest["tokenizer_sha256"]:
                raise ValueError("prepared data and base model tokenizer fingerprints differ")
            for split in (data.train, data.valid):
                if (int(split.ids.min()) < 0 or int(split.ids.max()) >= cfg.vocab_size
                        or not 0 <= data.pad < cfg.vocab_size):
                    raise ValueError("tokenizer IDs exceed the OLMoE base vocabulary")
        state.root_call(rank, world, verify_tokenizer)
    pretrained = state.root_call(rank, world, lambda: model_identity(a.model_dir, tiny=a.tiny))
    plan = sampling_plan(a, cfg, world)
    if plan is not None:
        plan["kl_positions"] = min(plan["kl_positions"], manifest["validation_answer_tokens"])
    spec = make_identity(a, cfg, data, pretrained, world, plan)
    run_hash = state.fingerprint(spec)
    cursor = state.root_call(rank, world, lambda: state.choose_resume(a, spec))
    if plan is not None:
        state.root_call(rank, world, lambda: ensure_diagnostic_config(a.output, spec, spec, cursor[0]))
    total_tokens = state.root_call(rank, world, lambda: recover_logs(a.output, cursor[0], data, a))

    expected = checkpoint_cursor(cursor[0], run_hash, a.global_batch, a.accum, total_tokens)
    if cursor[1] is not None:
        def verify_mark():
            mark = json.loads((a.output/"checkpoints"/cursor[1]/"committed.json").read_text())
            if any(mark.get(k) != v for k, v in expected.items()):
                raise ValueError("SFT checkpoint marker and supervised data cursor differ")
        state.root_call(rank, world, verify_mark)

    def eval_due(step):
        return bool(step and (step == a.steps or (a.eval_every and step % a.eval_every == 0)
                              or (plan and step in plan["kl_steps"])))
    pending = eval_due(cursor[0]) and not state.root_call(rank, world, lambda: state.evaluation_done(
        a.output, a.scheme, "same", cursor[0], manifest["valid_sha256"], manifest["validation_answer_tokens"],
        need_kl=bool(plan and cursor[0] in plan["kl_steps"])))
    until = a.stop_after or a.steps
    if cursor[0] >= until and not pending:
        if rank == 0:
            print(f"SFT already committed at update {cursor[0]}", flush=True)
        return
    if state.collective_stop(a, clock, device, rank, world):
        state.acknowledge_stop(a, rank, world, cursor[0])
        return
    engine, model, optimizer, hf_ds = build_sft_engine(a, cfg, device, world)
    start = load_sft_state(a, cursor[1], engine, optimizer, device, rank, expected)
    if rank == 0:
        kind = "Tiny synthetic SFT smoke" if a.tiny else "Pretrained OLMoE GSM8K SFT"
        print(f"{kind} | {a.scheme} | world {world}, global batch {a.global_batch}, "
              f"{a.accum} microsteps | resume {start} | answer tokens seen {total_tokens}", flush=True)
    if pending and not evaluate(a, engine, model, data, device, rank, world, start, total_tokens, plan, clock):
        state.acknowledge_stop(a, rank, world, start)
        return
    committed, duration = start, 0.

    def commit(step):
        nonlocal committed
        begin = time.monotonic()
        client = checkpoint_cursor(step, run_hash, a.global_batch, a.accum, total_tokens)
        save_sft_state(a, engine, optimizer, device, rank, world, client)
        committed = step
        clock.committed(begin)

    engine.train()
    for step in range(start+1, until+1):
        if state.collective_stop(a, clock, device, rank, world, duration):
            if committed != step-1:
                commit(step-1)
            state.acknowledge_stop(a, rank, world, step-1)
            return
        lr = learning_rate(step, a.steps, a.lr, a.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start_time = time.monotonic()
        target_count = data.answer_count(step-1, a.global_batch, a.data_seed)
        if target_count < 1:
            raise ValueError(f"empty supervised update {step}")
        observation = torch.zeros(2, device=device, dtype=torch.float64)
        probe = None
        if sample_operators(plan, step, a.steps):
            probe = SFTProbe(trajectory=a.scheme, shadow=a.shadow, device=device, step=step,
                             max_elements=plan["max_elements_per_gemm"], layers=plan["layers"],
                             experts=plan["experts"], sample_seed=plan["sample_seed"],
                             detail_groups=plan.get("detail_groups"),
                             tensor_chunk_elements=plan.get("tensor_chunk_elements", 262144))
        for micro in range(a.accum):
            batch = data.train_batch(step-1, micro, a.micro_batch, a.accum, world, rank, a.data_seed, device,
                                     global_batch=a.global_batch)
            # Shorten a partially-filled microbatch to real rows so no dummy expert/attention observations
            # enter the first-microbatch probes. An entirely empty rank must still run ZeRO's collectives.
            real_rows = batch["y"].ne(-100).any(dim=1)
            active = bool(real_rows.any().item())
            if active and not bool(real_rows.all().item()):
                for key in ("x", "y", "attention_mask"):
                    batch[key] = batch[key][real_rows]
            with probe.capture() if probe is not None and micro == 0 and active else nullcontext():
                logits = forward_logits(engine, batch)
                nll = answer_nll(logits, batch["y"])
                observation[0] += nll.detach().double()
                observation[1] += batch["y"].ne(-100).sum()
                if a.backend == "zero3":
                    # The denominator spans all accumulation microsteps. ZeRO averages over ranks.
                    engine.backward(nll*(world/target_count), scale_wrt_gas=False)
                else:
                    (nll/target_count).backward()
            if a.backend == "zero3":
                engine.step()
            del logits, nll, batch
        if a.backend == "plain":
            # Match zero gradients/AdamW moment decay for idle experts in ZeRO sparse leaves.
            for parameter in model.parameters():
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        elif engine.global_steps != step:
            raise RuntimeError("DeepSpeed optimizer update and SFT data cursor diverged")
        if world > 1:
            dist.all_reduce(observation)
        if int(observation[1].item()) != target_count:
            raise RuntimeError(f"answer-token denominator mismatch at step {step}")
        ce = observation[0].item()/target_count
        if not math.isfinite(ce):
            raise FloatingPointError(f"nonfinite SFT loss at update {step}")
        total_tokens += target_count
        op_rows, shadow_rows = probe.finish() if probe is not None else (None, None)
        duration = time.monotonic()-start_time
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
        largest = torch.tensor([duration, peak, reserved, int(clock.time_to_save())],
                               dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(largest, op=dist.ReduceOp.MAX)
        duration = largest[0].item()
        def publish():
            if probe is not None:
                write_step(a.output, step, op_rows, metadata=dict(scheme=a.scheme, world=world, microbatch=0))
                write_shadow(a.output, step, shadow_rows)
            state.append(a.output/"metrics.jsonl", dict(
                step=step, train_scheme=a.scheme, mean_ce=ce, loss=ce, ppl=math.exp(ce),
                lr=lr, tokens=target_count, total_tokens=total_tokens, next_example=step*a.global_batch,
                tokens_per_second=target_count/duration, max_rank_peak_allocated_bytes=int(largest[1]),
                max_rank_peak_reserved_bytes=int(largest[2])))
        state.root_call(rank, world, publish)
        stopped = state.collective_stop(a, clock, device, rank, world, duration)
        if step in (1, until, a.steps) or stopped or largest[3].item() or (a.save_every and step % a.save_every == 0):
            commit(step)
        if not stopped and eval_due(step):
            stopped = not evaluate(a, engine, model, data, device, rank, world, step, total_tokens, plan, clock)
        if stopped:
            if step != committed:
                commit(step)
            state.acknowledge_stop(a, rank, world, step)
            return


def main():
    a = arguments()
    clock = state.SessionClock(a)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, state.request_stop)
    device, rank, world = state.process_setup(a)
    try:
        with state.run_lock(a.output, rank, world):
            train(a, device, rank, world, clock)
    finally:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
