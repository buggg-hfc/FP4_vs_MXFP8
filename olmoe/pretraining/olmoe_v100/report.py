"""Summarize OLMoE validation results using common BF16 evaluation."""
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
    protocol = json.dumps({k: v for k, v in spec.items() if k not in ("scheme", "data_sha256")},
                          sort_keys=True)
    scheme = spec["scheme"]
    for field in ("seed", "train_sha256", "valid_sha256", "seq_len", "world", "micro_batch",
                  "accum", "preset", "model_config"):
        if spec.get(field) is None:
            raise ValueError(f"{folder}/run.json 缺少 {field}")
    rows = {}
    for ev in records(folder / "evaluation.jsonl"):
        step, fmt, count = ev["step"], ev["eval_scheme"], ev["valid_tokens"]
        if (ev["train_scheme"] != scheme or ev["valid_sha256"] != spec["valid_sha256"]
                or fmt not in ("bf16", scheme) or count <= 0 or step <= 0
                or not math.isfinite(ev["mean_ce"]) or not math.isfinite(ev["ppl"])):
            raise ValueError(f"{folder}: 无效的评估记录 step={step}, eval_scheme={fmt}")
        if step not in rows:
            rows[step] = {
                "run": folder.name, "train_scheme": scheme, "preset": spec["preset"], "seed": spec["seed"],
                "step": step, "valid_tokens": count, "train_sha256": spec["train_sha256"],
                "valid_sha256": spec["valid_sha256"],
                "train_tokens": step * spec["seq_len"] * spec["world"] * spec["micro_batch"] * spec["accum"],
            }
        row = rows[step]
        if count != row["valid_tokens"]:
            raise ValueError(f"{folder}: step={step} 同一步的验证 token 数不一致")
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
        if row["train_scheme"] in REFERENCES and "bf16_eval_ce" in row:
            baselines[key, row["train_scheme"]].append(row)
    for row, key in entries:
        for scheme, (ref, status) in REFERENCES.items():
            matches = baselines[key, scheme]
            if "bf16_eval_ce" not in row:
                row[status] = "缺少 BF16 评估"
            elif not matches:
                row[status] = f"缺少同条件 {ref.upper()} 基线"
            elif len(matches) > 1:
                row[status] = f"存在多个同条件 {ref.upper()} 基线"
            else:
                row[status] = "已匹配"
                for metric in ("ce", "ppl"):
                    row[f"delta_{metric}_vs_{ref}"] = row[f"bf16_eval_{metric}"] - matches[0][f"bf16_eval_{metric}"]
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
              "ΔCE/ΔPPL(vs MXFP8)   MXFP8匹配   ΔCE/ΔPPL(vs BF16)   BF16匹配")
    for row in rows:
        def pair(first, second):
            if first not in row:
                return "—"
            return f"{row[first]:.5f}/{row[second]:.5f}"
        print(row["run"], row["seed"], row["step"], row["valid_tokens"],
              pair("bf16_eval_ce", "bf16_eval_ppl"), pair("own_eval_ce", "own_eval_ppl"),
              pair("delta_ce_vs_mxfp8", "delta_ppl_vs_mxfp8"), row["comparison"],
              pair("delta_ce_vs_bf16", "delta_ppl_vs_bf16"), row["comparison_vs_bf16"], sep="   ")
    print(f"{len(rows)} 条评估结果已写入 {target}")


if __name__ == "__main__":
    main()
