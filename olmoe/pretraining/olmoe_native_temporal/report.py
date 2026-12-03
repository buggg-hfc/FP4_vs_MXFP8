"""Summarize matched OLMoE validation results with same-format and common-BF16 forward passes."""
import argparse
import csv
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

REFERENCES = {"mxfp8_train": ("mxfp8", "comparison"), "bf16": ("bf16", "comparison_vs_bf16")}
FIELDS = (
    "run", "train_scheme", "preset", "seed", "step", "train_tokens", "valid_tokens",
    "bf16_eval_ce", "bf16_eval_ppl", "own_eval_ce", "own_eval_ppl",
    "delta_ce_vs_mxfp8", "delta_ppl_vs_mxfp8", "comparison",
    "delta_ce_vs_bf16", "delta_ppl_vs_bf16", "comparison_vs_bf16",
    "train_sha256", "valid_sha256",
    "eval_mode", "own_eval_delta_ce_vs_mxfp8", "own_eval_delta_ppl_vs_mxfp8", "own_comparison",
    "own_eval_delta_ce_vs_bf16", "own_eval_delta_ppl_vs_bf16", "own_comparison_vs_bf16",
)


def records(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                if not line.endswith("\n"):
                    # The writer appends one newline-terminated JSON object per evaluation.
                    print(f"跳过未写完的日志行 {path}:{number}")
                    return
                raise ValueError(f"{path}:{number}: {exc}") from exc


def read_run(folder):
    spec = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    # Binary hashes identify the consumed token streams even if their source paths moved.
    # Keep the full remaining training protocol, including model, optimizer and code versions.
    from diagnostic_kl import protocol_signature
    protocol = protocol_signature(folder, spec)
    scheme = spec["scheme"]
    for field in ("seed", "train_sha256", "valid_sha256", "seq_len", "world", "micro_batch",
                  "accum", "preset", "model_config"):
        if spec.get(field) is None:
            raise ValueError(f"{folder}/run.json 缺少 {field}")
    sft = spec.get("task") == "sft"
    if sft:
        from train import complete_checkpoints, fingerprint
        committed = complete_checkpoints(folder / "checkpoints", fingerprint(spec))
        bound = committed[0][0] if committed else 0
    rows = {}
    for ev in records(folder / "evaluation.jsonl"):
        step, fmt, count = ev["step"], ev["eval_scheme"], ev["valid_tokens"]
        if sft and step > bound:
            continue
        if (ev["train_scheme"] != scheme or ev["valid_sha256"] != spec["valid_sha256"]
                or fmt not in ("bf16", scheme) or count <= 0 or step <= 0
                or not math.isfinite(ev["mean_ce"]) or not math.isfinite(ev["ppl"])):
            raise ValueError(f"{folder}: 无效的评估记录 step={step}, eval_scheme={fmt}")
        if sft:
            seen_tokens = ev["train_tokens"]
            if type(seen_tokens) is not int or seen_tokens < 1:
                raise ValueError(f"{folder}: step={step} 的 SFT 累计监督 token 数无效")
        else:
            seen_tokens = step * spec["seq_len"] * spec["world"] * spec["micro_batch"] * spec["accum"]
        if step not in rows:
            rows[step] = {
                "run": folder.name, "train_scheme": scheme, "preset": spec["preset"], "seed": spec["seed"],
                "eval_mode": spec.get("eval_mode", "both"),
                "step": step, "valid_tokens": count, "train_sha256": spec["train_sha256"],
                "valid_sha256": spec["valid_sha256"],
                "train_tokens": seen_tokens,
            }
        row = rows[step]
        if count != row["valid_tokens"] or seen_tokens != row["train_tokens"]:
            raise ValueError(f"{folder}: step={step} 同一步的训练或验证 token 数不一致")
        for prefix, is_format in (("bf16", fmt == "bf16"), ("own", fmt == scheme)):
            if is_format:
                for name, value in (("ce", ev["mean_ce"]), ("ppl", ev["ppl"])):
                    key = f"{prefix}_eval_{name}"
                    if key in row and value != row[key]:
                        raise ValueError(f"{folder}: step={step} 的 {key} 重复且值不一致")
                    row[key] = value
    return [(row, (protocol, row["step"], row["valid_tokens"])) for row in rows.values()]


def summarize(root):
    entries = []
    for folder in sorted(root.iterdir()):
        if (folder / "run.json").is_file():
            entries.extend(read_run(folder))
    baselines = defaultdict(list)
    for row, key in entries:
        if row["train_scheme"] in REFERENCES:
            baselines[key, row["train_scheme"]].append(row)
    for row, key in entries:
        for scheme, (ref, status) in REFERENCES.items():
            for prefix, column, check in (("bf16_eval", "", status), ("own_eval", "own_eval_", "own_" + status)):
                matches = [r for r in baselines[key, scheme] if prefix + "_ce" in r]
                if prefix + "_ce" not in row:
                    row[check] = ("未请求" if prefix == "bf16_eval" and row["eval_mode"] == "same"
                                  else "缺少相应前向评估")
                elif (not matches and prefix == "bf16_eval" and baselines[key, scheme]
                      and all(r["eval_mode"] == "same" and r["train_scheme"] != "bf16" for r in baselines[key, scheme])):
                    row[check] = "未请求"
                elif not matches:
                    row[check] = f"缺少同条件 {ref.upper()} 基线"
                elif len(matches) > 1:
                    row[check] = f"存在多个同条件 {ref.upper()} 基线"
                else:
                    row[check] = "已匹配"
                    for metric in ("ce", "ppl"):
                        field = f"{prefix}_{metric}"
                        row[f"{column}delta_{metric}_vs_{ref}"] = row[field] - matches[0][field]
    return sorted((row for row, _ in entries), key=lambda r: (r["seed"], r["step"], r["run"]))


def write_csv(rows, path):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8-sig",
                                     newline="", delete=False) as tmp:
        try:
            writer = csv.DictWriter(tmp, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="每个子目录包含一个训练任务的 run.json")
    args = parser.parse_args()
    rows = summarize(args.root)
    target = args.root / "summary.csv"
    write_csv(rows, target)
    if rows:
        print("训练目录   seed   step   验证tokens   BF16评估CE/PPL   本格式评估CE/PPL   "
              "本格式ΔCE/ΔPPL(vs MXFP8)   MXFP8匹配   本格式ΔCE/ΔPPL(vs BF16)   BF16匹配")
    for row in rows:
        def pair(first, second):
            if first not in row:
                return "—"
            return f"{row[first]:.5f}/{row[second]:.5f}"
        print(row["run"], row["seed"], row["step"], row["valid_tokens"],
              pair("bf16_eval_ce", "bf16_eval_ppl"), pair("own_eval_ce", "own_eval_ppl"),
              pair("own_eval_delta_ce_vs_mxfp8", "own_eval_delta_ppl_vs_mxfp8"), row["own_comparison"],
              pair("own_eval_delta_ce_vs_bf16", "own_eval_delta_ppl_vs_bf16"), row["own_comparison_vs_bf16"], sep="   ")
    print(f"{len(rows)} 条评估结果已写入 {target}")
    if any(args.root.glob("*/diagnostic_config.json")) or any(
        json.loads(spec.read_text(encoding="utf-8")).get("task") == "sft"
        for spec in args.root.glob("*/run.json")
    ):
        from diagnostic_report import publish
        publish(args.root)
    for tag_file in sorted(args.root.glob("*/checkpoints/latest")):
        run = tag_file.parent.parent
        spec = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if not spec.get("diagnostics", {}).get("temporal"):
            continue
        from temporal_report import Snapshot, Selection, report as temporal_report
        snap = Snapshot(run)
        out = run / f"temporal_bias_step{snap.step:08d}.xlsx"
        tensors, rows = temporal_report(snap, Selection(), out)
        print(f"逐坐标时间累计 {out}，张量组 {tensors}，历史摘要行 {rows}")


if __name__ == "__main__":
    main()
