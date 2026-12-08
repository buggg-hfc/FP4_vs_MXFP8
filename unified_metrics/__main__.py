"""Build a BF16-writeback report from one experimental context."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .curves import load_curves
from .records import SCHEMES, SCOPE, iter_records
from .stats import BAND_LABELS, finalize, merge_states
from .temporal import merge_temporal


def _components(component, by_component):
    return ("all", component) if by_component and component != "all" else ("all",)


def _dw_history(rows, step_filter, by_component):
    # Keep updates for each physical tensor and scheme before pooling any coordinates.
    locations = defaultdict(dict)
    for row in rows:
        step, summary = row["step"], row["summary"]
        if row["group"] != "dW" or summary["step"] != step:
            raise ValueError("dW 时间前缀与记录的步或方向不符")
        location = tuple(row[k] for k in ("component", "scheme", "layer", "rank", "expert", "microbatch"))
        observed = locations[location + (row.get("position"),)]
        if step in observed:
            raise ValueError(f"发现同一 dW 张量和步数的重复记录 {location} / {step}")
        observed[step] = summary

    updates = defaultdict(lambda: defaultdict(dict))
    sampled_steps = set()
    for location, observed in locations.items():
        previous = ()
        for step, summary in sorted(observed.items()):
            prefix = tuple(summary["sampled_steps"])
            if (not prefix or prefix[-1] != step or prefix != tuple(sorted(set(prefix)))
                    or prefix[:len(previous)] != previous):
                raise ValueError(f"dW 张量的累计历史不一致 {location} / step {step}: {prefix}")
            previous = prefix
        sampled_steps.update(previous)
        component, scheme = location[:2]
        for group in _components(component, by_component):
            for step in previous:
                # None denotes a known observation with a missing summary.
                updates[group, scheme][step][location] = observed.get(step)

    steps = sorted(sampled_steps)
    timeline, gaps = [], []
    for (component, scheme), changes in sorted(updates.items()):
        current = {}
        for step in steps:
            current.update(changes.get(step, {}))
            if not current or (step_filter is not None and str(step) not in step_filter):
                continue
            if any(row is None for row in current.values()):
                gaps.append(dict(component=component, scheme=scheme, step=step))
                continue
            # Relabel the carried tensors by their common valuation step. Their cumulative
            # sums already contain only the actual updates for each tensor.
            pooled = merge_temporal(dict(row, step=step, sampled_steps=[step]) for row in current.values())
            timeline.append(dict(pooled, component=component, scheme=scheme))
    return timeline, gaps


def aggregate(sources, filters, *, by_component=True):
    states = {}
    time_rows = defaultdict(list)
    step_filter = filters.get("step")
    scope_filters = {k: v for k, v in filters.items() if k != "step"}
    seen, contexts = set(), set()
    counts = Counter()
    coverage = defaultdict(set)
    captures = {}
    replay_status = []
    for source in sources:
        root = Path(source)
        if root.name == "records":
            root = root.parent
        config_path = root / "applied_configuration.json"
        capture_id = None
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf8"))
            capture_id = config["source_signature"]
            summary_path = root / "summary.json"
            if summary_path.is_file():
                progress = json.loads(summary_path.read_text(encoding="utf8"))
                replay_status.append({k:progress.get(k) for k in ("status", "completed_scopes", "expected_scopes")})
        for row in iter_records(source):
            if any(str(row.get(key)) not in allowed for key, allowed in scope_filters.items()):
                continue
            context = (row["experiment"], row["trajectory"], row["seed"])
            identity = row.get("capture_id") or capture_id
            if row["kind"] == "temporal":
                time_rows[context].append((row, identity))
            if step_filter is not None and str(row["step"]) not in step_filter:
                continue
            if identity is not None:
                run = context + (row["scheme"],)
                if captures.setdefault(run, identity) != identity:
                    raise ValueError("所选输入包含同一方案的不同采集身份，请单独生成报告")
            contexts.add(context)
            if len(contexts) > 1:
                raise ValueError("输入包含多个实验、轨迹或种子；使用 --experiment、--trajectory、--seed 选择一组")
            band = row.get("band", "all")
            key = tuple(row[field] for field in SCOPE) + (row.get("position"), row["kind"], band)
            if key in seen:
                raise ValueError(f"发现同一观测的重复记录，检查是否重复导入同一运行 {key}")
            seen.add(key)
            if row["kind"] == "temporal":
                continue
            for component in _components(row["component"], by_component):
                if band != "all" and (band not in BAND_LABELS or row["group"] != "dW"):
                    raise ValueError(f"未知的分段或方向 {band}, {row['group']}")
                groups = (row["group"], "overall") if band == "all" else ("dW",)
                for group in groups:
                    k = (component, group, band, row["scheme"])
                    states[k] = merge_states(states[k], row["state"]) if k in states else row["state"]
                    counts[k] += 1
                if component == "all" and band == "all":
                    coverage[row["scheme"]].add(tuple(row[x] for x in
                        ("step","rank","layer","expert","microbatch","component","group")) + (row.get("position"),))
    if not states:
        raise ValueError("筛选范围没有写回后的配对记录")
    operators, bands = [], []
    for (component, group, band, scheme), state in sorted(states.items()):
        record = dict(finalize(state), component=component, scheme=scheme, group=group, band=band,
                      observations=counts[component, group, band, scheme])
        (operators if band == "all" else bands).append(record)
    experiment, trajectory, seed = next(iter(contexts))
    for row, identity in time_rows[experiment, trajectory, seed]:
        run = (experiment, trajectory, seed, row["scheme"])
        if identity is not None and captures.setdefault(run, identity) != identity:
            raise ValueError("所选输入包含同一方案的不同采集身份，请单独生成报告")
    temporal, temporal_gaps = _dw_history(
        (row for row, _ in time_rows[experiment, trajectory, seed]), step_filter, by_component)
    context = dict(experiment=experiment, trajectory=trajectory, seed=seed,
                   filters={k:sorted(v) for k,v in filters.items()}, boundary="applied_bf16",
                   ulp_policy="仅统计严格大于零的 BF16 ULP 误差",
                   replay_status=replay_status, observed_calls={s:len(coverage.get(s, ())) for s in SCHEMES},
                   identical_scope_coverage=all(coverage.get(s, set()) == coverage.get(SCHEMES[0], set())
                                                for s in SCHEMES))
    if temporal_gaps:
        context["dw_missing_summaries"] = temporal_gaps
    return operators, bands, temporal, context


def _values(text):
    if text is None:
        return None
    values = {x.strip() for x in text.split(",") if x.strip()}
    if not values:
        raise ValueError("筛选列表不能为空")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description="汇总 BF16 写回后的算子统计，生成两张指标表和 SVG 图册")
    parser.add_argument("--input", action="append", type=Path, required=True,
                        help="含 records/ 的新采集目录；可重复传入同一实验的不同格式")
    parser.add_argument("--out", required=True, type=Path, help="本次报告的输出目录")
    parser.add_argument("--curves", action="append", type=Path, default=[],
                        help="同一实验的 diagnostics.xlsx、训练目录、summary.csv 或标准曲线 JSONL")
    for flag in ("experiment","trajectory","seed","steps","layers","ranks","components","experts","microbatches","schemes"):
        parser.add_argument("--" + flag, help="精确匹配，可用逗号分隔")
    parser.add_argument("--pooled-only", action="store_true", help="只生成合并组件的表和图")
    args = parser.parse_args(argv)
    try:
        from .report import build_report
        mapping = dict(experiment="experiment",trajectory="trajectory",seed="seed",steps="step",layers="layer",
                       ranks="rank",components="component",experts="expert",microbatches="microbatch",schemes="scheme")
        filters = {key:_values(getattr(args, flag)) for flag,key in mapping.items() if getattr(args, flag) is not None}
        ops, bands, times, context = aggregate(args.input, filters, by_component=not args.pooled_only)
        curves = []
        for path in args.curves:
            if path.suffix.lower() == ".jsonl" and path.name not in ("metrics.jsonl", "evaluation.jsonl", "records.jsonl"):
                with path.open(encoding="utf8") as stream:
                    model_rows = [json.loads(line) for line in stream if line.strip()]
            else:
                model_rows = load_curves(path, experiment=context["experiment"])
            for row in model_rows:
                if row["experiment"] != context["experiment"] or row.get("seed") != context["seed"]:
                    continue
                if "scheme" in filters and str(row["scheme"]) not in filters["scheme"]:
                    continue
                if "step" in filters and str(row["step"]) not in filters["step"]:
                    continue
                curves.append(row)
        build_report(ops, bands, times, curves, args.out, context=context)
        if not context["identical_scope_coverage"]:
            print("各格式的算子位置覆盖不同，见报告中的 observed_calls。", file=sys.stderr)
        print(args.out / "index.html")
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.exit(1, f"报告未生成：{exc}\n")


if __name__ == "__main__":
    main()
