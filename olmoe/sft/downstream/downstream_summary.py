"""Report downstream accuracy and paired differences from per-question predictions."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import tempfile


BASELINES = ("bf16", "mxfp8_train")
SAME_PROTOCOL = (
    "version", "task", "seed", "step", "train_sha256", "valid_sha256", "base_sha256",
    "tokenizer_sha256", "dataset_sha256", "training_protocol_sha256", "settings",
    "count", "full_count",
)
BASE_FIELDS = (
    "task", "metric", "scheme", "seed", "step", "checkpoint_tag", "status",
    "evaluated", "expected", "full_test_size", "correct_count", "accuracy_pct",
    "unparsed_count", "generation_limit_count",
)
PAIR_FIELDS = ("comparison", "delta_pp", "candidate_only_correct", "baseline_only_correct")
FIELDS = list(BASE_FIELDS) + [f"{k}_vs_{b}" for b in BASELINES for k in PAIR_FIELDS]


def read_observations(directory, spec):
    """Readers can see an unfinished write; only consume newline-terminated records."""
    rows = {}
    path = directory / "predictions.jsonl"
    if not path.exists():
        return rows
    flags = ("correct", "parsed") if spec["task"] == "gsm8k" else ("correct", "correct_norm")
    with path.open("rb") as stream:
        for n, line in enumerate(stream, 1):
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            item = row["id"]
            if type(item) not in (int, str) or item in rows:
                raise ValueError(f"{path}:{n}: invalid or duplicate question ID {item!r}")
            if any(type(row.get(k)) is not bool for k in flags):
                raise ValueError(f"{path}:{n}: expected true/false for {flags}")
            if spec["task"] == "gsm8k" and row.get("stop_reason") not in ("eos", "max_new_tokens"):
                raise ValueError(f"{path}:{n}: invalid stop_reason")
            rows[item] = {k: row[k] for k in flags}
            rows[item]["stop_reason"] = row.get("stop_reason")
    if len(rows) > spec["count"]:
        raise ValueError(f"{path}: more predictions than requested")
    return rows


def compare(candidate, baseline, flag):
    spec, rows = candidate
    if baseline is None:
        return {"comparison": "missing_baseline"}
    ref, other = baseline
    if any(spec[k] != ref[k] for k in SAME_PROTOCOL):
        return {"comparison": "different_protocol"}
    if len(rows) != spec["count"] or len(other) != ref["count"]:
        return {"comparison": "incomplete"}
    if rows.keys() != other.keys():
        return {"comparison": "different_question_ids"}
    wins = sum(r[flag] and not other[k][flag] for k, r in rows.items())
    losses = sum(other[k][flag] and not r[flag] for k, r in rows.items())
    return {"comparison": "paired", "delta_pp": round(100.0 * (wins-losses) / len(rows), 8),
            "candidate_only_correct": wins, "baseline_only_correct": losses}


def summarize(out):
    runs = {}
    for path in sorted(out.glob("*/*/protocol.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        task, scheme = spec["task"], spec["scheme"]
        if task not in ("gsm8k", "arc_challenge") or path.parent.name != task or path.parent.parent.name != scheme:
            raise ValueError(f"{path}: unexpected task or scheme")
        if any(k not in spec or spec[k] is None for k in SAME_PROTOCOL):
            raise ValueError(f"{path}: missing required comparison metadata")
        if (type(spec["count"]) is not int or type(spec["full_count"]) is not int
                or not 0 < spec["count"] <= spec["full_count"]):
            raise ValueError(f"{path}: invalid test size")
        runs[task, scheme] = (spec, read_observations(path.parent, spec))
    for (task, scheme), (spec, rows) in runs.items():
        complete = len(rows) == spec["count"]
        scope = "full_test" if spec["count"] == spec["full_count"] else "subset"
        metrics = (("exact_match", "correct"),) if task == "gsm8k" else (
            ("accuracy_sum_logprob", "correct"), ("accuracy_mean_logprob_per_token", "correct_norm"))
        for metric, flag in metrics:
            correct = sum(r[flag] for r in rows.values())
            result = dict(task=task, metric=metric, scheme=scheme, seed=spec["seed"], step=spec["step"],
                          checkpoint_tag=spec["checkpoint_tag"], status=f"{scope}_complete" if complete else "partial",
                          evaluated=len(rows), expected=spec["count"], full_test_size=spec["full_count"],
                          correct_count=correct, accuracy_pct=round(100.0*correct/len(rows), 8) if complete else "")
            if task == "gsm8k":
                result["unparsed_count"] = sum(not r["parsed"] for r in rows.values())
                result["generation_limit_count"] = sum(r["stop_reason"]=="max_new_tokens" for r in rows.values())
            for base in BASELINES:
                stats = compare((spec, rows), runs.get((task, base)), flag)
                result.update({f"{key}_vs_{base}": val for key, val in stats.items()})
            yield result


def publish(out):
    out = Path(out)
    if not out.is_dir():
        raise FileNotFoundError(out)
    target = out / "accuracy_summary.csv"
    with (out / ".accuracy-summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = list(summarize(out))
        with tempfile.NamedTemporaryFile(dir=out, mode="w", encoding="utf-8-sig", newline="", delete=False) as stream:
            name = Path(stream.name)
            try:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(name, target)
            finally:
                name.unlink(missing_ok=True)
    print(f"{target} ({len(rows)} metric rows)", flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    publish(parser.parse_args().out)
