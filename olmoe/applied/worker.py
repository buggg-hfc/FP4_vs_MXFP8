"""Explicit torchrun entry point for writeback observations in the three OLMoE workflows."""
import importlib
import json
from pathlib import Path
import sys

# A full repo checkout supplies the common metrics implementation.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unified_metrics.records import write_records
from olmoe.applied.capture import Capture, bind_identity, instrument, rank_call


def training(module, mode):
    sft = mode == "sft"
    state = module.state if sft else module
    shadow = importlib.import_module("sft_shadow" if sft else "diagnostic_shadow")
    lookup = importlib.import_module("diagnostic_probe")._module_path
    cls_name = "SFTProbe" if sft else "TrainingProbe"
    factory = getattr(shadow, cls_name)
    capture = None

    def make_probe(**options):
        probe = factory(**options)
        return instrument(probe, capture, lookup, options["trajectory"], options["step"])

    setattr(shadow, cls_name, make_probe)
    choose = state.choose_resume

    def choose_resume(args, spec):
        step, tag = choose(args, spec)
        if not args.diag_every:
            raise ValueError("enable operator diagnostics with --diag-every")
        if sft and args.scheme == "bf16" and not args.shadow:
            raise ValueError("BF16 common-input collection requires --shadow / SHADOW=1")
        # This callback runs under the training lock on rank 0, including the
        # already-complete fast path after a crash between the two publications.
        item = Capture("olmoe_sft" if sft else "olmoe_pretrain", args.seed, 0)
        item.root = args.output / "applied_bf16"
        if step >= spec["steps"] and not (item.root / "identity.json").exists():
            raise ValueError("训练已结束，旧摘要不能还原 BF16 写回指标。B200 可做终点回放，全程轨迹需使用新 RUN_NAME。")
        run_hash = state.fingerprint(spec)
        item.capture_id = bind_identity(item.root, item.experiment, run_hash, step)
        item.reconcile(step, run_hash)
        return step, tag

    state.choose_resume = choose_resume

    def restore(args, rank, step, run_hash):
        nonlocal capture
        capture = Capture("olmoe_sft" if sft else "olmoe_pretrain", args.seed, rank)
        rank_call(lambda: capture.restore(args.output, step, run_hash))

    if sft:
        original_load, original_save = module.load_sft_state, module.save_sft_state

        def load_sft(a, tag, engine, opt, device, rank, expected):
            step = original_load(a, tag, engine, opt, device, rank, expected)
            restore(a, rank, step, expected["run_hash"])
            return step

        def save_sft(a, engine, opt, device, rank, world, client):
            step = client["step"]
            rank_call(lambda: capture.prepare_checkpoint(step))
            original_save(a, engine, opt, device, rank, world, client)
            rank_call(lambda: capture.publish_checkpoint(a.output, step))

        module.load_sft_state, module.save_sft_state = load_sft, save_sft
    else:
        original_load, original_save = module.load_state, module.save_state

        def load_pretrain(a, resume, engine, opt, device, rank, run_hash):
            step = original_load(a, resume, engine, opt, device, rank, run_hash)
            restore(a, rank, step, run_hash)
            return step

        def save_pretrain(a, engine, opt, device, rank, world, step, run_hash, temporal=None):
            rank_call(lambda: capture.prepare_checkpoint(step))
            original_save(a, engine, opt, device, rank, world, step, run_hash, temporal)
            rank_call(lambda: capture.publish_checkpoint(a.output, step))

        module.load_state, module.save_state = load_pretrain, save_pretrain
    module.main()


def endpoint(module):
    # replay_final.main inserts the *recorded trainer's* directory before importing
    # its quantizers. Delay loading replay_v2.probe until that path is installed.
    import replay_probe
    make = replay_probe.make_probe
    write = replay_probe.write_result
    rows_by_rank = None

    def make_probe(**options):
        import torch.distributed as dist
        from replay_v2.probe import _module_path
        probe = make(**options)
        rank = dist.get_rank() if dist.is_initialized() else 0
        capture = Capture("olmoe_pretrain", seed, rank, endpoint=True)
        instrument(probe, capture, _module_path, "endpoint_bf16", options["step"])
        original_finish = probe.finish

        def finish():
            nonlocal rows_by_rank
            result = original_finish()
            if dist.is_initialized() and dist.get_world_size() > 1:
                rows_by_rank = [None] * dist.get_world_size() if rank == 0 else None
                dist.gather_object(capture.rows, rows_by_rank, dst=0)
            else:
                rows_by_rank = [capture.rows]
            return result

        probe.finish = finish
        return probe

    def write_result(out, step, result, meta):
        result = write(out, step, result, meta)
        root = out / "applied_bf16"
        capture_id = bind_identity(root, "olmoe_pretrain", meta["checkpoint_run_hash"], step,
                                   checkpoint_tag=meta["checkpoint_tag"])
        for rank, rows in enumerate(rows_by_rank):
            write_records(root / "records" / f"rank-{rank:05d}.jsonl.gz",
                          (dict(row, capture_id=capture_id) for row in rows))
        return result

    opts = module.arguments()
    seed = json.loads((opts.run / "run.json").read_text())["seed"]
    replay_probe.make_probe, replay_probe.write_result = make_probe, write_result
    module.main()


def main():
    if len(sys.argv) < 2:
        raise SystemExit("expected the OLMoE worker script path")
    script = Path(sys.argv.pop(1)).resolve()
    sys.argv[0] = str(script)
    sys.path.insert(0, str(script.parent))
    mode = {"sft_train.py": "sft", "train.py": "pretrain", "replay_final.py": "endpoint"}.get(script.name)
    if mode is None or not script.is_file():
        raise SystemExit(f"unsupported training worker {script}")
    module = importlib.import_module(script.stem)
    if mode == "endpoint":
        endpoint(module)
    else:
        training(module, mode)


if __name__ == "__main__":
    main()
