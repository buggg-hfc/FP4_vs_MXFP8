"""Inspect training logs, estimated time and committed checkpoint sizes without touching the GPUs."""
import argparse
import json
import shutil
import statistics
from collections import deque
from pathlib import Path

from report import records
from train import complete_checkpoints, fingerprint

GIB = 2 ** 30


def snapshot_storage(directory, pattern):
    size = count = 0
    for path in directory.glob(pattern):
        try:
            size += path.stat().st_size
        except FileNotFoundError:
            continue
        count += 1
    return count, size / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    if not root.exists():
        print("尚无正式运行目录", root)
        return
    print(f"实验盘当前可用 {shutil.disk_usage(root).free / GIB:.1f} GiB")
    for spec in sorted(root.glob("*/run.json")):
        cfg = json.loads(spec.read_text())
        recent = deque(records(spec.parent / "metrics.jsonl"), maxlen=16)
        if not recent:
            print(spec.parent.name, "尚无完整训练步")
            continue
        latest = recent[-1]
        speed = statistics.median(row["tokens_per_second"] for row in recent)
        # Answer lengths vary across SFT updates. Use each measured update's
        # duration so masked prompt and padding positions do not inflate the ETA.
        seconds_per_step = statistics.median(row["tokens"] / row["tokens_per_second"] for row in recent)
        hours = (cfg["steps"] - latest["step"]) * seconds_per_step / 3600
        token_unit = "答案 token/s" if cfg.get("task") == "sft" else "token/s"
        peak = max(row["max_rank_peak_reserved_bytes"] for row in recent) / GIB
        print(f"{spec.parent.name}: step {latest['step']}/{cfg['steps']}, CE {latest['mean_ce']:.4f}, "
              f"最近 {len(recent)} 步中位数 {speed:.1f} {token_unit}, "
              f"训练显存 reserved 峰值 {peak:.2f} GiB, 余下纯训练约 {hours:.1f} 小时")
        directory = spec.parent / "checkpoints"
        tags = complete_checkpoints(directory, fingerprint(cfg))
        if tags:
            step, tag = tags[0]
            sizes = json.loads((directory / tag / "committed.json").read_text())["files"]
            print(f"  最新完整检查点 step {step}，单代文件合计 {sum(sizes.values()) / GIB:.2f} GiB")
        else:
            print("  尚无完整检查点")
        snapshots, operator_mib = snapshot_storage(spec.parent / "diagnostics" / "steps", "step-*.json.gz")
        kl_snapshots, kl_mib = snapshot_storage(spec.parent / "diagnostic_kl", "step-*.npz")
        print(f"  当前磁盘上的算子摘要 {snapshots} 份，{operator_mib:.2f} MiB；"
              f"KL 快照 {kl_snapshots} 份，{kl_mib:.2f} MiB")
        shadow = spec.parent / "shadow"
        if shadow.is_dir():
            n, mib = snapshot_storage(shadow, "*/diagnostics/steps/step-*.json.gz")
            print(f"  BF16 共同输入回放摘要 {n} 份，{mib:.2f} MiB")


if __name__ == "__main__":
    main()
