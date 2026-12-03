"""Read model-level curves from published workbooks, committed OLMoE runs, or DeepSeek captures."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import tempfile


# Column names are the schemas of diagnostics.xlsx and the older bf16_history.xlsx.
TRAIN = {"训练总损失": "train_loss", "训练CE": "train_ce", "训练PPL": "train_ppl"}
VALID = {"验证CE": "validation_ce", "验证PPL": "validation_ppl"}
KL = {"权重直方图KL": "weight_hist_kl", "下一个token KL": "next_token_kl"}
DEEPSEEK_PHASE = {"train": "train", "training": "train", "val": "validation",
                  "validation": "validation", "eval": "validation", "evaluation": "validation"}


def _point(run, scheme, seed, step, scope, metric, value):
    if type(step) is not int or step < 0 or not run or not scheme:
        raise ValueError(f"曲线点缺少运行、格式或步数 {run}, {scheme}, {step}")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"曲线值无效 {run}/{metric}/{step}: {value}")
    if scope == scheme and metric.startswith("validation_"):
        scope = "同格式推理"
    if run == scheme:
        run = "own"
    return dict(trajectory=str(run), scheme=str(scheme), seed=seed, step=step, scope=str(scope),
                metric=metric, value=float(value))


def _xlsx(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        legacy = {}
        if "说明与覆盖" in book.sheetnames:
            legacy = {row[0]: row[1] for row in book["说明与覆盖"].values if len(row) >= 2}
        found = False
        for sheet in book:
            name = re.sub(r"_\d+$", "", sheet.title)
            if name not in {"训练_逐步", "验证_逐步", "KL_逐步", "训练逐步", "验证逐步"}:
                continue
            found = True
            rows = iter(sheet.values)
            header = next(rows, ())
            for values in rows:
                cols = dict(zip(header, values))
                if not any(v is not None for v in values):
                    continue
                if name in {"训练逐步", "验证逐步"}:
                    # bf16_history exports the run and seed once on its coverage sheet.
                    run = Path(str(legacy["运行"]).replace("\\", "/")).name
                    identity = (run, cols.get("train_scheme", "bf16"), legacy["seed"], cols["step"])
                    fields = ({"loss": "train_loss", "mean_ce": "train_ce", "ppl": "train_ppl"}
                              if name == "训练逐步" else {"mean_ce": "validation_ce", "ppl": "validation_ppl"})
                    scope = cols.get("eval_scheme", "总体")
                else:
                    identity = tuple(cols[key] for key in ("运行", "训练格式", "种子", "更新步"))
                    fields = {"训练_逐步": TRAIN, "验证_逐步": VALID, "KL_逐步": KL}[name]
                    scope = cols.get("推理格式") or cols.get("层级或权重族") or "总体"
                    if name == "KL_逐步" and cols.get("状态") != "已匹配":
                        continue
                for col, metric in fields.items():
                    if cols.get(col) is not None:
                        yield _point(*identity, scope, metric, cols[col])
        if not found:
            raise ValueError(f"{path} 中没有训练、验证或 KL 曲线表")
    finally:
        book.close()


def _summary_csv(path):
    """Read matched-format and common-BF16 validation; each series keeps its inference format."""
    fields = {"run", "train_scheme", "seed", "step", "own_eval_ce", "own_eval_ppl", "bf16_eval_ce", "bf16_eval_ppl"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not fields.issubset(rows.fieldnames or []):
            raise ValueError(f"{path} 缺少 OLMoE 验证汇总字段")
        for row in rows:
            scheme = row["train_scheme"]
            identity = (row["run"], scheme, int(row["seed"]), int(row["step"]))
            for prefix, scope in (("own", "同格式推理"), ("bf16", "BF16 推理")):
                if prefix == "bf16" and scheme == "bf16" and row.get("eval_mode") == "same":
                    continue  # The baseline records the same observation in both columns.
                for name in ("ce", "ppl"):
                    value = row[f"{prefix}_eval_{name}"]
                    if value and value.strip():
                        yield _point(*identity, scope, "validation_" + name, float(value))


def _json_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{n} JSON 格式错误") from exc


def _training_logs(run, spec, bound):
    for name in ("metrics.jsonl", "evaluation.jsonl"):
        path = run / name
        if not path.is_file():
            continue
        last_step = -1
        for row in _json_lines(path):
            step = row["step"]
            if step > bound:
                break
            if step < last_step or (name == "metrics.jsonl" and step == last_step):
                raise ValueError(f"{path} 的步数重复或乱序 {step}")
            last_step = step
            if row["train_scheme"] != spec["scheme"]:
                raise ValueError(f"{path} 与 run.json 的训练格式不匹配")
            ce = row["mean_ce"]
            identity = (run.name, spec["scheme"], spec["seed"], step)
            if name == "metrics.jsonl":
                loss = row.get("loss")
                aux = spec.get("model_config", {}).get("router_aux_loss_coef")
                z = spec.get("router_z_loss_coef", 0)
                if loss is None and aux is not None and row.get("router_aux_loss") is not None:
                    if not z or row.get("router_z_loss") is not None:
                        loss = ce + aux * row["router_aux_loss"] + z * (row.get("router_z_loss") or 0)
                yield _point(*identity, "总体", "train_ce", ce)
                if loss is not None:
                    yield _point(*identity, "总体", "train_loss", loss)
                ppl = row.get("ppl")
                if ppl is None and ce < 709.78:
                    ppl = math.exp(ce)
                if ppl is not None:
                    yield _point(*identity, "总体", "train_ppl", ppl)
            else:
                if row["valid_sha256"] != spec["valid_sha256"]:
                    raise ValueError(f"{path} 与 run.json 的验证集不匹配")
                yield _point(*identity, row["eval_scheme"], "validation_ce", ce)
                yield _point(*identity, row["eval_scheme"], "validation_ppl", row["ppl"])


def _olmoe_runs(runs):
    from olmoe.pretraining.B200_OLMoE_Metrics_v2.bf16_history import checkpoint
    from olmoe.pretraining.olmoe_native import diagnostic_kl

    armed = []
    baselines = {}
    for run in runs:
        spec = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if not (run / "checkpoints/latest").exists():
            continue
        # A copied report sometimes has the published commit marker only. Validate
        # the cursor, run hash, and the size of every shard actually present.
        bound, _, _ = checkpoint(run, spec, metadata_only=True)
        yield from _training_logs(run, spec, bound)
        if (run / "diagnostic_kl").is_dir():
            protocol = diagnostic_kl.protocol_signature(run, spec)
            armed.append((run, spec, bound, protocol))
            if spec["scheme"] == "bf16":
                baselines.setdefault(protocol, []).append((run, spec, bound))
    for run, spec, bound, protocol in armed:
        matches = baselines.get(protocol, [])
        if len(matches) != 1:
            continue
        reference, ref_spec, ref_bound = matches[0]
        for path in sorted((run / "diagnostic_kl").glob("step-*.npz")):
            match = re.fullmatch(r"step-(\d{8,})", path.stem)
            if not match:
                continue
            step = int(match[1])
            other = diagnostic_kl.probe_path(reference, step)
            if step > min(bound, ref_bound) or not other.is_file():
                continue
            if not (diagnostic_kl.valid_probe(reference, step, ref_spec)
                    and diagnostic_kl.valid_probe(run, step, spec)):
                raise ValueError(f"KL 探针身份或步数无效 {path}, {other}")
            for row in diagnostic_kl.compare_probes(other, path):
                scope = "总体" if row["scope"] == "overall" else row["scope"]
                for metric in KL.values():
                    if row[metric] is not None:
                        yield _point(run.name, spec["scheme"], spec["seed"], step, scope, metric, row[metric])


def _deepseek(records):
    for row in records:
        step = row.get("step")
        if type(step) is not int or step < 0:
            continue
        metrics = row.get("metrics", {})
        if (row.get("kind") == "pair" and row.get("run") == "paired" and row.get("role") in ("W", "logits")
                and row.get("estimate_id") and row.get("ref_id")):
            role = row["role"]
            field, metric = ("hist_kl", "weight_hist_kl") if role == "W" else ("next_token_kl", "next_token_kl")
            # Preserve individual capture comparisons. A global KL cannot be
            # aggregated by averaging tensor KLs. Rank and consumption layout matter.
            dims = ("component", "layer", "expert", "rank", "microbatch", "consumer_role",
                    "ref_consumer_role", "ref_record_index", "estimate_record_index")
            scope = " / ".join(f"{k}={row[k]}" for k in dims if row.get(k) is not None) or role
            if metrics.get(field) is not None:
                yield _point("capture:bf16_vs_mxfp8", "mxfp8", row.get("seed"), step, scope, metric, metrics[field])
            continue
        if row.get("kind") != "observed" or row.get("role") != "reported":
            continue
        scheme = row.get("run")
        if scheme not in {"bf16", "mxfp8"}:
            continue
        scope = str(row.get("dataset") or row.get("task") or "总体")
        for context in ("split", "rank", "eval_scheme"):
            if row.get(context) is not None:
                scope += f" / {context}={row[context]}"
        for key, value in metrics.items():
            phase = DEEPSEEK_PHASE.get(str(row.get("phase") or row.get("split")).lower())
            prefix, sep, suffix = key.partition("_")
            if sep and prefix in DEEPSEEK_PHASE:
                phase, key = DEEPSEEK_PHASE[prefix], suffix
            field = {"loss": "loss", "mean_ce": "ce", "ce": "ce", "ppl": "ppl", "perplexity": "ppl"}.get(key)
            if phase and field and value is not None:
                yield _point("capture:" + scheme, scheme, row.get("seed"), step, scope, f"{phase}_{field}", value)


def _source(path):
    if path.is_dir():
        if (path / "diagnostics.xlsx").is_file():
            return _xlsx(path / "diagnostics.xlsx")
        runs = ([path] if (path / "run.json").is_file() else
                sorted(p for p in path.iterdir() if (p / "run.json").is_file()))
        if runs:
            return _olmoe_runs(runs)
        for candidate in ("report/records.jsonl", "records.jsonl", "bf16_history.xlsx", "summary.csv",
                          "accuracy_result.json", "FINAL_REPORT.json"):
            if (path / candidate).is_file():
                return _source(path / candidate)
        raise ValueError(f"{path} 中找不到可识别的运行记录或工作簿")
    if path.suffix.lower() == ".csv":
        return _summary_csv(path)
    if path.suffix.lower() == ".xlsx":
        return _xlsx(path)
    if path.name == "records.jsonl":
        return _deepseek(_json_lines(path))
    from deepseek.capture.online.deepseek_numeric.runmetrics import is_report_name, report_records
    if is_report_name(path.name):
        if path.suffix.lower() == ".json":
            return _deepseek(report_records(str(path), json.loads(path.read_text(encoding="utf-8-sig"))))
        return _deepseek(rec for n, row in enumerate(_json_lines(path), 1)
                         for rec in report_records(f"{path}#L{n}", row))
    raise ValueError(f"未识别曲线来源 {path}")


def load_curves(path, *, experiment):
    """Yield unique measurements; the caller assigns the capture's experiment identity."""
    if not isinstance(experiment, str) or not experiment.strip():
        raise ValueError("必须提供实验标识")
    seen = {}
    for row in _source(Path(path)):
        identity = tuple(row[k] for k in ("trajectory", "scheme", "seed", "step", "scope", "metric"))
        if identity in seen:
            if seen[identity] != row["value"]:
                raise ValueError(f"相同步、范围和格式出现不同的曲线值 {identity}")
            continue
        seen[identity] = row["value"]
        yield dict(experiment=experiment, **row)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="diagnostics.xlsx、bf16_history.xlsx、OLMoE seed/运行目录或 DeepSeek 记录")
    parser.add_argument("--experiment", required=True, help="与统一算子报告一致的实验标识")
    parser.add_argument("--out", required=True, type=Path, help="生成的曲线 JSONL 文件")
    args = parser.parse_args(argv)
    if not args.source.exists() or args.source.resolve() == args.out.resolve():
        parser.error("请指定存在的数据源及不同的输出文件")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
            tmp = Path(stream.name)
            for row in load_curves(args.source, experiment=args.experiment):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
        os.replace(tmp, args.out)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    print(f"{args.out}   {count} 个真实曲线点")


if __name__ == "__main__":
    main()
