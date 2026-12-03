"""Summarize measured tensors by layer, with equal weight for each observed rank."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


GROUP = ("step", "layer", "role", "key", "channel_axis", "n_channels", "dtype")
METRICS = (
    "rms", "absmax", "absmax_over_rms", "zero_rate", "abs_p99", "abs_p999",
    "rate_gt_6rms", "energy_gt_6rms", "energy_top_0p1pct",
    "channel_top1pct_hit_share", "row_top1pct_hit_share", "block_peak50_rate",
)
COUNTS = ("n_total", "n_finite", "n_nan", "n_posinf", "n_neginf", "hits_gt_6rms")
SCORE = "energy_gt_6rms"


def _available(value):
    return value is not None and math.isfinite(value)


def _rank_medians(records):
    ranks = defaultdict(list)
    for result in records:
        ranks[result["meta"]["rank"]].append(result["summary"])
    values, coverage = {}, {}
    for metric in METRICS:
        per_rank = []
        for items in ranks.values():
            vals = [item[metric] for item in items if _available(item.get(metric))]
            if vals:
                per_rank.append(median(vals))
        values[metric] = median(per_rank) if per_rank else None
        coverage[metric] = len(per_rank)
    return values, coverage


def _counts(records):
    return {key: sum(int(r["summary"].get(key, 0)) for r in records) for key in COUNTS}


def _fmt(x, percent=False):
    if not _available(x):
        return "—"
    return f"{x * 100:.4g}%" if percent else f"{x:.6g}"


def _label(value, fallback="—"):
    if value is None or value == "":
        return fallback
    return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def _strata(results):
    buckets = defaultdict(list)
    for result in results:
        m, s = result["meta"], result["summary"]
        group = (m["step"], m["layer"], m["role"], m.get("key", ""),
                 s.get("channel_axis"), s.get("n_channels"), m["dtype"])
        buckets[group].append(result)
    rows = []
    for group, records in buckets.items():
        ranks = sorted({r["meta"]["rank"] for r in records})
        values, cover = _rank_medians(records)
        rows.append({
            **dict(zip(GROUP, group)), "n_tensors": len(records), "n_ranks": len(ranks),
            "rank_ids": ",".join(map(str, ranks)), **_counts(records),
            **{"median_" + k: v for k, v in values.items()},
            **{"ranks_with_" + k: v for k, v in cover.items()},
        })
    return sorted(rows, key=lambda row: (row["step"], row["role"], row["layer"],
                                         str(row["key"]), str(row["channel_axis"]),
                                         str(row["n_channels"]), str(row["dtype"])))


def _ranked_layers(lines, groups):
    steps = sorted({r["step"] for r in groups})
    if not steps:
        return
    lines.extend(["", "| Step | 层 | 张量键 | 通道轴 / 宽度 / dtype | 有效 rank / 已见 rank | 张量数 | 超阈值点占比 | 超阈值能量 |",
                  "|---:|---:|---|---|---:|---:|---:|---:|"])
    for step in steps:
        candidates = [r for r in groups if r["step"] == step and r["ranks_with_" + SCORE]]
        if not candidates:
            lines.append(f"| {step} | — | 无可比较能量 | — | — | — | — | — |")
            continue
        # Prefer strata with maximum coverage at each step. One rare key on a single
        # rank should not displace a replicated signal in the layer ranking.
        best_coverage = max(r["ranks_with_" + SCORE] for r in candidates)
        comparable = [r for r in candidates if r["ranks_with_" + SCORE] == best_coverage]
        ranked = sorted(comparable, key=lambda r: -r["median_" + SCORE])
        for row in ranked[:3]:
            lines.append(f"| {step} | {row['layer']} | {_label(row['key'], '直接张量')} | "
                         f"{row['channel_axis']} / {row['n_channels']} / {_label(row['dtype'])} | "
                         f"{best_coverage} / {row['n_ranks']} | {row['n_tensors']} | "
                         f"{_fmt(row['median_rate_gt_6rms'], True)} | {_fmt(row['median_' + SCORE], True)} |")


def _number_seen(value):
    return len(value) if isinstance(value, (list, tuple, dict, set)) else value


def write_findings(out: Path, results: list, run: dict, group_summaries=None):
    out = Path(out)
    layers = _strata(results)
    fields = [*GROUP, "n_tensors", "n_ranks", "rank_ids", *COUNTS]
    fields += ["median_" + k for k in METRICS] + ["ranks_with_" + k for k in METRICS]
    with (out / "by_layer.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(layers)

    success, expected = (_number_seen(run.get(k)) for k in ("successful_members", "expected_members"))
    errors, skipped = (_number_seen(run.get(k, 0)) for k in ("errors", "skipped_leaves"))
    lines = ["# A 与 dA 的异常值分布", "",
             f"完成 {success}/{expected} 个文件成员，共 {len(results):,} 个张量。"]
    routes = run.get("conversion_counts", {})
    if routes:
        route_names = (("stored_BF16", "已存 BF16"), ("MXFP8_to_BF16", "MXFP8 解码为 BF16"),
                       ("stored_real", "按其他浮点精度读取"))
        details = [f"{label} {routes[k]:,} 个" for k, label in route_names if routes.get(k)]
        if details:
            lines[-1] += "其中" + "，".join(details) + "。"
    if errors or success != expected:
        lines.append(f"本次有缺项或处理错误（错误数 {errors}）。覆盖情况见 [问题明细](issues.csv)。")
    if skipped:
        lines.append(f"跳过 {skipped} 个内部对象，原因见 [张量清单](tensor_inventory.csv)。")

    step_groups = sorted((g for g in (group_summaries or []) if g["grouping"] == "role_step"),
                         key=lambda g: (g["role"], g["step"]))
    if step_groups:
        lines.extend(["", "## 按元素合并的分布", "",
                      "每个观测元素等权。每行用这一组全部有限值计算 RMS，统计 |x| > 6×组内 RMS 的点占比和平方能量占比。",
                      "", "| 角色 | Step | 有限元素 | 零值率 | RMS | 绝对值 P99.9 | 超阈值元素占比 | 超阈值能量占比 | Top 0.1% 能量占比 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for g in step_groups:
            role = g["role"] + ("（近似频数）" if g["profile_mode"] == "approx" else "")
            lines.append(f"| {role} | {g['step']} | {g['n_finite']:,} | {_fmt(g['zero_rate'], True)} | "
                         f"{_fmt(g['rms'])} | {_fmt(g['abs_p999'])} | {_fmt(g['rate_gt_6rms'], True)} | "
                         f"{_fmt(g['energy_gt_6rms'], True)} | {_fmt(g['energy_top_0p1pct'], True)} |")
        lines.extend(["", "完整预设分组见 [group_summary.csv](group_summary.csv)。在 [交互报告](report.html) "
                      "可以多选角色、step、rank、层、内部键或具体张量，重新合并并导出所选分布。"])

    lines.extend(["", "## 哪些层容易出现极端值", "",
                  "以下用每个张量自己的 6×RMS 判定异常。各层按 rank 等权比较，先在 rank 内取中位数，再跨有效 rank 取中位数。"
                  "每步从有效 rank 数最多的组中列出尾部能量占比最高的三组。跨 rank 重复保存的观测分别计数。"])
    for role in ("A", "dA"):
        subset = [r for r in results if r["meta"]["role"] == role]
        lines.extend(["", f"### {role}", ""])
        if not subset:
            lines.append("本次没有成功分析该角色的张量。")
            continue
        counts = _counts(subset)
        nonfinite = counts["n_total"] - counts["n_finite"]
        lines.append(f"共 {len(subset):,} 个张量，观测到 {counts['n_finite']:,} 个有限值和 {nonfinite:,} 个非有限值"
                     f"（NaN {counts['n_nan']:,}，+Inf {counts['n_posinf']:,}，−Inf {counts['n_neginf']:,}）。")
        if not counts["n_finite"]:
            lines.append("本角色的张量均无有限值。")
            continue
        _ranked_layers(lines, [g for g in layers if g["role"] == role])
        eligible = [r for r in subset if _available(r["summary"].get(SCORE))]
        if not eligible:
            lines.extend(["", "本角色的有限元素平方和均为零。"])
            continue
        peak = max(eligible, key=lambda r: r["summary"][SCORE])
        s, m = peak["summary"], peak["meta"]
        if s[SCORE] == 0:
            lines.extend(["", "有定义的张量中，均未观测到超过 6×RMS 的元素。"])
            continue
        lines.extend(["", f"单张量中超阈值能量占比最高的一项来自 step {m['step']}、rank {m['rank']}、"
                      f"层 {m['layer']}、键 {_label(m.get('key'), '直接张量')}（{_label(m.get('name'))}）。"
                      f"{_fmt(s.get('rate_gt_6rms'), True)} 的有限元素占 {_fmt(s[SCORE], True)} 的能量。"
                      f"该张量绝对峰值为 {_fmt(s.get('absmax'))}，达到本张量 RMS 的 {_fmt(s.get('absmax_over_rms'))} 倍。"])
        if peak.get("peaks"):
            loc = peak["peaks"][0]
            lines.append(f"一个峰值的原始坐标为 {_label(loc.get('index'))}，带符号值为 {_fmt(loc.get('value'))}。")
        if peak.get("channels") and peak.get("rows"):
            ch, rr = peak["channels"][0], peak["rows"][0]
            lines.append(f"命中最多的局部通道 {ch['channel']} 占该张量全部命中的 {_fmt(ch['share'], True)}，"
                         f"命中最多的展平行 {rr['row']} 占 {_fmt(rr['share'], True)}。")
    lines.extend(["", "各层完整排名依据及通道、行集中度见 [by_layer.csv](by_layer.csv)。"
                  "median 列为两级中位数，ranks_with 列为该指标的有效 rank 数。"
                  "峰值与热点坐标属于各自张量，展平行的业务含义取决于形状与布局。", ""])
    (out / "findings.md").write_text("\n".join(lines), encoding="utf-8")
