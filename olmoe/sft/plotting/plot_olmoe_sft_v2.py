#!/usr/bin/env python3
"""从 OLMoE SFT v2 的 diagnostics.xlsx 绘制 SVG 和可离线打开的中文图册。
用法：python plot_olmoe_sft_v2.py [diagnostics.xlsx] [--out 目录] [--by-module]
仅依赖 openpyxl。每个种子单独成图，原始工作簿只读。
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import textwrap
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

DEFAULT_XLSX = Path("diagnostics.xlsx")


_ERROR_METRICS = ("ULP均值", "相对绝对误差均值", "绝对误差均值", "方差留存率")


class WorkbookProfile:
    """Workbook schema and display labels specific to an experiment."""

    def __init__(self, *, pretraining=False, coordinate_labels=False):
        self.title = "OLMoE 预训练指标图册" if pretraining else "OLMoE SFT 指标图册"
        self.schedule_title = "整模型 · 学习率与训练 token" if pretraining else "整模型 · 学习率与监督 token"
        self.default_workbook = None if pretraining else DEFAULT_XLSX
        self.coordinate_labels = coordinate_labels
        self.bias_sheet = "SFT坐标偏差_累积" if coordinate_labels else "偏差_累积"
        self.step_metric = "本步采样坐标平均Δ" if coordinate_labels else "逐步E[Δ]"
        self.error_metrics = (*_ERROR_METRICS, self.step_metric)
        self.prefix_metric = "跨步采样坐标平均Δ" if coordinate_labels else "累计E[Δ]"
        self.bias_title = "SFT 跨步采样坐标平均Δ" if coordinate_labels else "累计有符号偏差"
        self.prefix_label = "跨步采样坐标平均Δ" if coordinate_labels else "累计 E[Δ]"
        self.bias_label = "采样坐标平均Δ" if coordinate_labels else "有符号偏差"

    def header(self, columns):
        if self.coordinate_labels:
            aliases = {"逐步E[Δ]": self.step_metric, "累计E[Δ]": self.prefix_metric}
            return tuple(aliases.get(column, column) for column in columns)
        return columns


SFT = WorkbookProfile()

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj")
DIRECTION_MAP = {"fwd": "前向", "dx": "反向dX", "dw": "反向dW"}
FORMAT_NAMES = {"bf16": "BF16", "mxfp8_train": "MXFP8", "hif4_thr_3mm": "HiF4 3MM",
                "nvint4_dy_ts_ue5m3_3mm": "NVINT4 3MM", "nvfp4_dy_ts_ue5m3_3mm": "NVFP4 3MM"}
PALETTE = ("#3d4b58", "#0072b2", "#cf4a25", "#8d53a6", "#008674", "#915619", "#326772")
TASK_SHEETS = {"训练_逐步", "验证_逐步", "KL_逐步"}
DETAIL_SHEETS = {"dW分段_逐步", "dW分段_累计", "张量指标_逐步"}
BASE_SHEETS = TASK_SHEETS | {"误差_逐步", "符号_逐步", "GEMM分类_逐步", "偏差_累积", "小值分段_逐步"}

def label(run):
    if "/shadow/" in run:
        source, fmt = run.rsplit("/shadow/", 1)
        return f"{FORMAT_NAMES.get(fmt, fmt)}（{FORMAT_NAMES.get(source, source)} 回放）"
    return FORMAT_NAMES.get(run, run)

def format_key(run):
    fmt = run.rsplit("/", 1)[-1]
    return (list(FORMAT_NAMES).index(fmt) if fmt in FORMAT_NAMES else 99, run)

def fmt_number(value, digits=5):
    if value == 0:
        return "0"
    if abs(value) < 1e-3 or abs(value) >= 1e6:
        return f"{value:.{digits-1}e}"
    return f"{value:.{digits}g}"

class Chart:
    def __init__(self, title, note):
        self.title = title
        self.note = note
        self.panels = {}

    def put(self, panel, run, step, value):
        points = self.panels.setdefault(panel, {}).setdefault(run, {})
        if step in points:
            raise ValueError(f"同一曲线有重复记录：{self.title} / {panel} / {run} / 步 {step}")
        points[step] = value

class SeedData:
    def __init__(self, args, *, profile=SFT):
        self.detail = DetailPlots(args, profile=profile)
        self.browser = DetailBrowserData()
        self.charts = {}
        self.operator_runs = set()
        self.detail_runs = set()

    def add(self, chart_id, title, panel, series, step, value, *, note=""):
        if value is not None:
            value = float(value)
            if not math.isfinite(value):
                value = None
        if chart_id not in self.charts:
            self.charts[chart_id] = Chart(title, note)
        chart = self.charts[chart_id]
        chart.put(panel, series, step, value)

# Workbook v2 uses two different sheets for the overall and per-direction GEMM rows.
_STD_ERRORS = SFT.error_metrics
_STD_SIGNS = ("同号缩小率", "同号相等率", "同号放大率", "清零率", "翻号率")
_STD_DIRECTIONS = {"前向": "fwd", "反向dX": "dx", "反向dW": "dw"}
_STD_VALIDATION_NOTE = "模型级指标取自各格式自己的训练或验证记录；验证曲线仅含训推同格式的观测。"
_STD_OPERATOR_NOTE = "误差为候选减 BF16；相对绝对误差只计 BF16 参考非零坐标。"
_STD_SIGN_NOTE = "五类互斥；百分比的分母为该组 BF16 非零参考坐标数。"
_STD_BAND_NOTE = "每个局部 GEMM 的采样坐标按 BF16 参考绝对值分段；同一幅值段按入样坐标汇总。"


def standard_row(sheet, r, run, step, args, add, *, profile=SFT):
    """Pass the workbook's aggregated rows straight through at exactly one scope."""
    def emit(chart, title, metrics, note="", percent=False):
        for metric in metrics:
            value = r.get(metric)
            if value is not None and percent:
                value *= 100
            panel = metric + "（%）" if percent else metric
            add(chart, title, panel, run, step, value, note=note)

    if sheet in ("训练_逐步", "验证_逐步", "KL_逐步"):
        if "/shadow/" in run:
            return
        if sheet == "训练_逐步":
            emit("train_loss", "整模型 · 训练损失", ("训练CE", "训练PPL", "训练总损失"), _STD_VALIDATION_NOTE)
            emit("train_router", "整模型 · 路由损失", ("路由辅助损失", "路由Z损失"))
            emit("train_schedule", profile.schedule_title, ("学习率", "本步token", "累计训练token", "token每秒"))
        elif sheet == "验证_逐步":
            if r["训练格式"] == r["推理格式"]:
                emit("validation", "整模型 · 验证曲线", ("验证CE", "验证PPL"), _STD_VALIDATION_NOTE)
        elif r["状态"] == "已匹配":
            kl_note = "各格式使用自己的模型和推理格式，与同条件 BF16 基线在同一步配对。BF16 自比作零线参考。"
            family = r["层级或权重族"]
            if family == "总体":
                emit("model_kl", "整模型 · 相对 BF16 的 KL", ("权重直方图KL", "下一个token KL"), kl_note)
            elif (args.by_module or family == args.module) and args.layer is None and args.expert is None:
                emit(f"weight_kl_{family}", f"{family} · 权重直方图 KL", ("权重直方图KL",), kl_note)
        return

    if sheet not in ("误差_逐步", "符号_逐步", "GEMM分类_逐步", "小值分段_逐步", profile.bias_sheet):
        return
    if args.layer is not None or args.expert is not None:
        # Legacy operator metrics pool layers and experts irreversibly.
        return
    family = r["模块族"]
    scope = r["汇总层级"]
    direction = r["GEMM"]
    total = scope in ("总体", "方向")
    if total and args.module is not None:
        return
    if not total and not (family == args.module or args.by_module):
        return
    if args.direction is not None and direction != args.direction:
        return

    selected = "总体" if total else family
    family_id = "overall" if total else family
    suffix = _STD_DIRECTIONS.get(direction)
    desc = selected if not suffix else f"{selected} · {direction}"
    key = family_id if not suffix else f"{family_id}_{suffix}"

    if sheet in ("误差_逐步", "GEMM分类_逐步"):
        emit(f"errors_{key}", f"{desc} · 逐步算子误差", profile.error_metrics, _STD_OPERATOR_NOTE)
    if sheet in ("符号_逐步", "GEMM分类_逐步"):
        emit(f"signs_{key}", f"{desc} · 逐步符号分类", _STD_SIGNS, _STD_SIGN_NOTE, percent=True)

    if sheet not in ("小值分段_逐步", profile.bias_sheet):
        return
    band = r["幅值百分位"]
    if sheet == profile.bias_sheet and band == "全部":
        add(f"bias_prefix_{family_id}", f"{selected} · {profile.bias_title}", direction, run, step, r.get(profile.prefix_metric),
            note="各采样步有符号误差和除以累计入样坐标数，按总体或所选投影与方向展示。")
        return
    # Default small-value panels use the workbook's joint forward/dX rows. A
    # direction selection picks the corresponding disjoint per-direction rows.
    if args.direction is None and direction != "前向+dX":
        return
    if sheet == "小值分段_逐步":
        for metric, slug in (("绝对误差均值", "mae"), (profile.step_metric, "signed")):
            add(f"small_{slug}_{family_id}", f"{selected} · {direction} 分段{metric}", band, run, step, r.get(metric),
                note=_STD_BAND_NOTE)
    else:
        add(f"small_prefix_{family_id}", f"{selected} · {direction} 分段{profile.prefix_label}", band, run, step, r.get(profile.prefix_metric),
            note=_STD_BAND_NOTE + " 跨步按累计坐标数加权。")


class _DetailSum:
    """Compensated streaming addition for signed diagnostic values."""
    __slots__ = ("value", "correction")

    def __init__(self):
        self.value = self.correction = 0.0

    def add(self, x):
        total = self.value + x
        if abs(self.value) >= abs(x):
            self.correction += (self.value - total) + x
        else:
            self.correction += (x - total) + self.value
        self.value = total

    def total(self):
        return self.value + self.correction


class _DetailMeans:
    __slots__ = ("n", "a", "b")

    def __init__(self):
        self.n = 0
        self.a = _DetailSum()
        self.b = _DetailSum()

    def add(self, a, b):
        self.n += 1
        self.a.add(a)
        self.b.add(b)

    def means(self):
        if self.n == 0:
            return None, None
        return self.a.total() / self.n, self.b.total() / self.n


class DetailPlots:
    """Pool raw counts for dW. For geometry, average tensors within each sampled step."""
    tables = ("dW分段_逐步", "dW分段_累计", "张量指标_逐步")
    bands = ("全部", "0-10%", "10-30%", "30-50%", "50-70%", "70-100%")
    directions = ("前向", "反向dX", "反向dW")

    def __init__(self, args, *, profile=SFT):
        self.args = args
        self.profile = profile
        # The key includes the run so own-trajectory and shadow points stay independent.
        self.dw = defaultdict(lambda: [_DetailSum(), 0])
        self.tensors = defaultdict(lambda: defaultdict(_DetailMeans))

    @staticmethod
    def _finite(value):
        return isinstance(value, (int, float)) and math.isfinite(value)

    def observe(self, sheet, r, run, step):
        if sheet not in self.tables:
            return
        args = self.args
        module, direction = r["投影位置"], r["GEMM"]
        if args.module is not None and args.module != module:
            return
        if args.direction is not None and args.direction != direction:
            return
        if args.layer is not None and r["层编号"] != args.layer:
            return
        if args.expert is not None and r["专家编号"] != args.expert:
            return

        if args.module is not None:
            scopes = [module]
        else:
            scopes = ["总体", module] if args.by_module else ["总体"]
        for scope in scopes:
            if sheet == "张量指标_逐步":
                state = self.tensors[scope, direction, run][step]
                if r["状态"] != "已采集":
                    continue
                alpha = r["信号保留系数alpha"]
                orth = r["正交相对L2误差"]
                if self._finite(alpha) and self._finite(orth):
                    state.add(alpha, orth)
                continue

            cumulative = sheet == "dW分段_累计"
            band = r["幅值百分位"]
            state = self.dw[scope, cumulative, band, run, step]
            count = r["累计采样坐标"] if cumulative else r["采样坐标"]
            signed = r["累计有符号误差和"] if cumulative else r["有符号误差和"]
            if self._finite(count) and count > 0 and self._finite(signed):
                state[0].add(signed)
                state[1] += count

    def emit(self, add):
        args = self.args
        filters = []
        if args.layer is not None:
            filters.append(f"第 {args.layer} 层")
        if args.expert is not None:
            filters.append(f"专家 {args.expert}")
        suffix = (" · " + " · ".join(filters)) if filters else ""

        def band_key(item):
            scope, cumulative, band, run, step = item[0]
            i = self.bands.index(band) if band in self.bands else len(self.bands)
            return scope, cumulative, i, band, run, step

        for (scope, cumulative, band, run, step), (signed, count) in sorted(self.dw.items(), key=band_key):
            mode = "累计" if cumulative else "逐步"
            value = signed.total() / count if count else None
            note = "按局部参考 |dW| 的入样坐标分位分段。均值为有符号误差和除以坐标数。"
            if cumulative:
                note += "每个更新步展示截至该步的累计值。"
            add(f"dw_{mode}_{scope}", f"dW 分段{self.profile.bias_label}（{mode}） · {scope}{suffix}",
                band, run, step, value, note=note)

        def tensor_key(item):
            scope, direction, run = item[0]
            return scope, self.directions.index(direction), run

        for (scope, direction, run), steps in sorted(self.tensors.items(), key=tensor_key):
            prefix = _DetailMeans()
            for step, local in sorted(steps.items()):
                alpha, orth = local.means()
                if local.n:
                    prefix.add(alpha, orth)
                for mode, pair in (("逐步", (alpha, orth)), ("累计", prefix.means())):
                    averaging = ("所选范围内的有效局部张量等权。" if mode == "逐步" else
                                 "先在每个采样步对所选有效张量等权，再对有效采样步等权。")
                    metrics = (
                        ("alpha", "信号保留系数 α", pair[0], "参考值为 1。"),
                        ("orth", "正交相对 L2 误差", pair[1], "参考值为 0。"),
                    )
                    for key, title, value, ideal in metrics:
                        add(f"{key}_{mode}_{scope}", f"{title}（{mode}） · {scope}{suffix}",
                            direction, run, step, value, note=ideal + averaging)



def svg_text(x, y, content, *, size=14, color="#253545", anchor="start", bold=False):
    weight = ' font-weight="bold"' if bold else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}"{weight}>{escape(str(content))}</text>')

def svg_line(x1, y1, x2, y2, color, width=1):
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}" />')

def render(chart, seed, context, *, profile=SFT):
    active = {p: runs for p, runs in chart.panels.items()
              if any(v is not None for points in runs.values() for v in points.values())}
    if not active:
        return None
    runs = sorted({r for p in active.values() for r, pts in p.items()
                   if any(v is not None for v in pts.values())}, key=format_key)
    colors = {}
    for i, run in enumerate(runs):
        order = format_key(run)[0]
        colors[run] = PALETTE[(order if order != 99 else i) % len(PALETTE)]
    width = 1120
    cols = 1 if len(active) == 1 else 2
    panel_width = (width - 48) / cols
    panel_height = 248
    legend_lines = (len(runs) + 3) // 4
    chart_top = 95 + 28 * legend_lines
    bottom = chart_top + panel_height * math.ceil(len(active) / cols)
    notes = textwrap.wrap(chart.note, 74) if chart.note else []
    height = bottom + 30 + 20 * len(notes)
    doc = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img" aria-label={quoteattr(chart.title)}>',
           f'<rect width="{width}" height="{height}" fill="white"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Arial,sans-serif">',
           svg_text(28, 39, chart.title, size=24, bold=True),
           svg_text(28, 66, context if seed is None and profile.coordinate_labels else f"种子 {seed}　{context}", size=14, color="#546477")]
    for i, run in enumerate(runs):
        x, y = 28 + 272 * (i % 4), 91 + 28 * (i // 4)
        doc += [svg_line(x, y - 4, x + 22, y - 4, colors[run], 3),
                svg_text(x + 29, y, label(run), size=14)]
    for idx, (panel, lines) in enumerate(active.items()):
        x0 = 24 + (idx % cols) * panel_width
        y0 = chart_top + (idx // cols) * panel_height
        left, right = x0 + 85, x0 + panel_width - 21
        top, base = y0 + 30, y0 + panel_height - 52
        steps = sorted({s for run_points in lines.values() for s in run_points})
        values = [v for pts in lines.values() for v in pts.values() if v is not None]
        xmin, xmax = steps[0], steps[-1]
        ymin, ymax = min(values), max(values)
        pad = ((ymax - ymin) * 0.09 if ymax != ymin
               else abs(ymin) * 0.045 if ymin else 0.001)
        ymin, ymax = ymin - pad, ymax + pad
        xp = lambda x: (left + right) / 2 if xmin == xmax else left + (x - xmin) * (right - left) / (xmax - xmin)
        yp = lambda v: base - (v - ymin) * (base - top) / (ymax - ymin)
        doc.append(svg_text(x0 + 13, y0 + 14, panel, size=16, bold=True))
        ticks = [ymin + (ymax - ymin) * j / 4 for j in range(5)]
        digits = 4
        while digits < 13 and len({fmt_number(t, digits) for t in ticks}) < len(ticks):
            digits += 1
        for tick in ticks:
            y = yp(tick)
            doc += [svg_line(left, y, right, y, "#dce4ea"),
                    svg_text(left - 5, y + 4, fmt_number(tick, digits), color="#4e5e6d", size=12, anchor="end")]
        tick_count = min(5, len(steps))
        tick_ids = [round(i * (len(steps) - 1) / max(1, tick_count - 1)) for i in range(tick_count)]
        for j in sorted(tick_ids):
            x = xp(steps[j])
            doc.append(svg_text(x, base + 17, steps[j], size=12, color="#4e5e6d", anchor="middle"))
        doc.append(svg_text((left + right) / 2, base + 36, "优化器更新步", color="#4e5e6d", size=12, anchor="middle"))
        for run in runs:
            if run not in lines:
                continue
            parts, dots = [], []
            move = True
            for step in sorted(lines[run]):
                value = lines[run][step]
                if value is None:
                    move = True
                    continue
                x, y = xp(step), yp(value)
                parts.append(f'{"M" if move else "L"}{x:.2f},{y:.2f}')
                move = False
                tip = f'{label(run)} · {panel} · 步 {step} · {value:.10g}'
                dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{2 if len(steps)>75 else 3.2}" '
                            f'fill="{colors[run]}"><title>{escape(tip)}</title></circle>')
            doc.append(f'<path d="{" ".join(parts)}" fill="none" stroke="{colors[run]}" stroke-width="1.8"/>')
            doc.extend(dots)
    for i, note in enumerate(notes):
        doc.append(svg_text(28, bottom + 16 + 20 * i, note, size=13, color="#546477"))
    doc.append("</g></svg>")
    return "".join(doc)

class DetailBrowserData:
    """Cache group-level sufficient statistics, without storing coordinates or individual rank tensors.

    groups[id] = [seed, run, layer, expert, module, direction].
    tensor records = [id, step, valid_tensor_count, sum_alpha, sum_orth].
    dw / dwCum records = [id, step, n0, signed_sum0, n1, signed_sum1, ...],
    with pairs in bands order. An absent band has null fields, a sampled empty
    band has n=0. Each dwCum row already includes preceding steps.
    """
    def __init__(self):
        self.group_ids = {}
        self.bands = list(DetailPlots.bands)
        self.tensor = {}
        self.dw = {}
        self.dw_cumulative = {}

    def observe(self, sheet, r, run, step, args):
        if sheet not in DetailPlots.tables:
            return
        layer, expert, module, direction = (r[key] for key in ("层编号", "专家编号", "投影位置", "GEMM"))
        if any(value is not None and value != actual for value, actual in
               ((args.layer, layer), (args.expert, expert), (args.module, module), (args.direction, direction))):
            return
        group = (r["种子"], run, layer, "非专家" if expert is None else expert, module, direction)
        key = self.group_ids.setdefault(group, len(self.group_ids)), step
        if sheet == "张量指标_逐步":
            if key not in self.tensor:
                self.tensor[key] = _DetailMeans()
            alpha, orth = r["信号保留系数alpha"], r["正交相对L2误差"]
            if r["状态"] == "已采集" and DetailPlots._finite(alpha) and DetailPlots._finite(orth):
                self.tensor[key].add(alpha, orth)
            return
        cumulative = sheet == "dW分段_累计"
        table = self.dw_cumulative if cumulative else self.dw
        band = r["幅值百分位"]
        if band not in self.bands:
            raise ValueError(f"未知 dW 幅值分段：{band}")
        n = r["累计采样坐标"] if cumulative else r["采样坐标"]
        signed = r["累计有符号误差和"] if cumulative else r["有符号误差和"]
        record = table.get(key)
        if record is None:
            record = table[key] = [None] * (len(self.bands) * 2)
        offset = 2 * self.bands.index(band)
        if record[offset] is not None:
            raise ValueError(f"重复 dW 分段记录：{group}，步 {step}，{band}")
        if DetailPlots._finite(n) and n >= 0 and DetailPlots._finite(signed):
            record[offset:offset+2] = [n, signed]

    def payload(self):
        return {
            "groups": list(self.group_ids), "bands": self.bands,
            "tensor": [[i, step, v.n, v.a.total(), v.b.total()]
                       for (i, step), v in self.tensor.items()],
            "dw": [[i, step, *v] for (i, step), v in self.dw.items()],
            "dwCum": [[i, step, *v] for (i, step), v in self.dw_cumulative.items()],
        }


DETAIL_JS = r"""
function materializeDetail(payload, selection, kind) {
  const cumulative = kind.endsWith('_cum'), isDw = kind.startsWith('dw_');
  const blank = value => value == null || value === '' || value === '总体' || value === '全部';
  const matches = (value, actual) => blank(value) || String(value) === String(actual);
  const selected = payload.groups.map(([seed, run, layer, expert, module, direction]) =>
    matches(selection.seed, seed) && matches(selection.layer, layer) &&
    matches(selection.expert, expert) && matches(selection.module, module) &&
    matches(selection.direction, direction) ? {seed, run, direction} : null);
  const multiSeed = new Set(selected.filter(Boolean).map(g => g.seed)).size > 1;
  const buckets = new Map();   // panel -> run -> step -> [count, sum, correction]
  function compensated(bucket, n, v) {
    const previous = bucket[1], total = previous + v;
    bucket[0] += n;
    bucket[2] += Math.abs(previous) >= Math.abs(v) ? (previous - total) + v : (v - total) + previous;
    bucket[1] = total;
  }
  function add(panel, run, step, n, v) {
    if (!buckets.has(panel)) buckets.set(panel, new Map());
    const runs = buckets.get(panel);
    if (!runs.has(run)) runs.set(run, new Map());
    const steps = runs.get(run);
    if (!steps.has(step)) steps.set(step, [0, 0, 0]);
    if (n > 0 && Number.isFinite(v)) compensated(steps.get(step), n, v);
  }
  const records = isDw ? (cumulative ? payload.dwCum : payload.dw) : payload.tensor;
  for (const row of records) {
    const group = selected[row[0]];
    if (!group) continue;
    const run = multiSeed ? group.run + ' · seed ' + group.seed : group.run;
    if (isDw) {
      for (let b = 0; b < payload.bands.length; ++b) {
        const n = row[2 + 2*b];
        if (n != null) add(payload.bands[b], run, row[1], n, row[3 + 2*b]);
      }
    } else {
      add(group.direction, run, row[1], row[2], row[kind.startsWith('alpha_') ? 3 : 4]);
    }
  }
  const panels = Object.create(null);
  for (const panel of isDw ? payload.bands : ['前向', '反向dX', '反向dW']) {
    if (!buckets.has(panel)) continue;
    const runs = panels[panel] = Object.create(null);
    for (const [run, steps] of buckets.get(panel)) {
      const points = runs[run] = Object.create(null);
      const prefix = [0, 0, 0];
      for (const step of Array.from(steps.keys()).sort((a,b) => a-b)) {
        const [n, sum, correction] = steps.get(step);
        const mean = n ? (sum + correction) / n : null;
        if (cumulative && !isDw) {
          if (mean != null) compensated(prefix, 1, mean);
          points[step] = prefix[0] ? (prefix[1] + prefix[2]) / prefix[0] : null;
        } else {
          // For dW cumulative the selected group rows at this cutoff already include their history.
          points[step] = mean;
        }
      }
    }
  }
  return panels;
}
"""


HTML_HEAD = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OLMoE SFT 指标图册</title><style>[hidden]{display:none!important}*{box-sizing:border-box}body{margin:0 auto;padding:28px 20px 60px;max-width:1220px;color:#193344;background:#f5f8fa;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:27px;margin:0 0 .4rem}p{margin:0 0 1rem}#filters,details{background:white;border:1px solid #d6e1e5;border-radius:8px}#filters{padding:12px;display:flex;align-items:end;flex-wrap:wrap;gap:9px;margin:.8rem 0}label{display:grid;gap:3px;color:#435864;font-size:13px}select,input,button{font:inherit;color:#173a4b;border:1px solid #acc2cb;background:white;padding:6px 9px;border-radius:5px}button,select,summary{cursor:pointer}button:hover,button:focus-visible{background:#e6f3f3}label:first-child{flex:1 1 180px}#count{display:block;margin:14px 0;font-variant-numeric:tabular-nums}details{margin:8px 0}summary{padding:12px 16px;color:#1d3848}summary span{color:#446575;padding-left:.7em;font-size:.9em}.tools{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;padding:0 16px 6px}.zoom-status{font-size:13px;color:#486973}.drawing svg:not(.plotarea){display:block;width:100%;height:auto}.legend{cursor:pointer}.plotarea{cursor:crosshair;touch-action:none;user-select:none}.summary-table p,.summary-table .overview-filters{margin:6px 16px 12px}.overview-filters{display:flex;flex-wrap:wrap;gap:10px}.scroll{overflow:auto;max-height:65vh}.scroll table{font-size:13px;white-space:nowrap;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}.scroll th,.scroll td{padding:5px 9px;text-align:right;border-bottom:1px solid #dce6eb}.scroll th{position:sticky;top:0;background:#edf3f6}button:focus-visible,input:focus-visible,summary:focus-visible,select:focus-visible{outline:2px solid #137588}#empty{color:#5d676b}</style></head><body><h1>OLMoE SFT 指标图册</h1>\n<p>拖框放大单个子图，Shift 拖动平移，Ctrl + 滚轮缩放，双击复位。点击图例切换格式，悬停在采样点上查看原值。</p>\n<div id="filters" role="search">'

PLOT_JS = r"""
function mountPlot(container, chart) {
const all = (el, selector) => Array.from(el.querySelectorAll(selector));
const ns = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, text) {
  const el = document.createElementNS(ns, tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
  if (text !== undefined) el.textContent = text;
  return el;
}
function ticks(lo,hi,integer) {
  const span = hi-lo, rough = span/4, power = 10 ** Math.floor(Math.log10(rough));
  let unit = ([1,2,2.5,5,10].find(n=>n >= rough/power - 1e-12) || 10) * power;
  if (integer) unit = Math.max(1,Math.ceil(unit));
  const first = Math.ceil(lo/unit-1e-10), last = Math.floor(hi/unit+1e-10);
  const offset = first<=last && !integer && Math.max(Math.abs(lo),Math.abs(hi)) > span*10000 ? first*unit : 0;
  const peak = Math.max(Math.abs(lo-offset),Math.abs(hi-offset));
  let e = peak ? Math.floor(Math.log10(peak)) : 0;
  if (integer || (e >= -3 && e < 5)) e=0;
  const scale = 10**e;
  const decimals = Math.min(16,Math.max(0,-Math.floor(Math.log10(unit/scale)))+1);
  const values = [];
  for (let j=0; j<=Math.min(10,last-first); j++) {
    const value = (first+j)*unit, v=(value-offset)/scale;
    const label = integer ? String(Math.round(value)) : String(Math.abs(v)<1e-8*unit/scale ? 0 : Number(v.toFixed(decimals)));
    values.push([value,label]);
  }
  const caption = (offset ? "基数 "+Number(offset.toPrecision(15))+"  " : "") + (e ? "×10"+String(e).replace(/[-0-9]/g,ch=>"⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(ch)]) : "");
  return {values,caption};
}
function interactive(panel) {
  const w=Number(panel.dataset.w), h=Number(panel.dataset.h);
  const original=panel.dataset.domain.split(",").map(Number);
  let d=original.slice(), gesture=null;
  const plot=panel.querySelector(".plotarea"), axis=panel.querySelector(".axis");
  const segments = all(plot,".segment").map(g => ({line:g.querySelector("polyline"),
    dots:all(g,"circle").map(node => ({node,x:Number(node.dataset.x),y:Number(node.dataset.y)}))}));
  const box=svgEl("rect",{fill:"#087e9430",stroke:"#087e94","pointer-events":"none",visibility:"hidden"});
  plot.append(box);
  function paint(next) {
    if (!next.every(Number.isFinite) || next[1]<=next[0] ||
       next[3]-next[2] <= Math.max(Number.MIN_VALUE,Number.EPSILON*Math.max(Math.abs(next[2]),Math.abs(next[3]))*16)) return;
    if (next[1]-next[0] < .5) {
      const middle = (next[0]+next[1])/2;
      next=[middle-.25,middle+.25,next[2],next[3]];
    }
    d=next; panel.dataset.view=d.join(",");
    const X=x=>(x-d[0])*w/(d[1]-d[0]), Y=y=>(d[3]-y)*h/(d[3]-d[2]);
    const lines=document.createDocumentFragment();
    function label(x,y,str,anchor) {lines.append(svgEl("text",{x,y,"text-anchor":anchor,"font-size":12,fill:"#536473"},str));}
    const yt=ticks(d[2],d[3],false); label(w,-14,yt.caption,"end");
    for (const [v,t] of yt.values) {
      lines.append(svgEl("path",{d:"M0 "+Y(v)+"h"+w,stroke:"#dfe6eb"})); label(-7,Y(v)+4,t,"end");
    }
    for(const [v,t] of ticks(d[0],d[1],true).values) label(X(v),h+19,t,"middle");
    const ref=panel.dataset.ref;
    if(ref!=="" && Number(ref)>=d[2] && Number(ref)<=d[3]) {
      lines.append(svgEl("path",{d:"M0 "+Y(Number(ref))+"h"+w,stroke:"#869aaa","stroke-dasharray":"2 3"}));
    }
    axis.textContent=""; axis.append(lines);
    for(const seg of segments) {
      const coords=[];
      for(const pt of seg.dots) {
        const x=X(pt.x), y=Y(pt.y);
        pt.node.setAttribute("cx",x); pt.node.setAttribute("cy",y);
        coords.push(x+","+y);
      }
      seg.line.setAttribute("points",coords.join(" "));
    }
  }
  function xy(ev) {
    const matrix=panel.getScreenCTM();
    if (!matrix) return [w/2,h/2];
    const point=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(matrix.inverse());
    return [Math.max(0,Math.min(w,point.x)),Math.max(0,Math.min(h,point.y))];
  }
  function zoom(f,x=w/2,y=h/2) {
    const cx=d[0]+x/w*(d[1]-d[0]),cy=d[3]-y/h*(d[3]-d[2]);
    paint([cx+(d[0]-cx)*f,cx+(d[1]-cx)*f,cy+(d[2]-cy)*f,cy+(d[3]-cy)*f]);
  }
  plot.addEventListener("wheel",ev=>{
    if(!ev.ctrlKey || ev.deltaY===0) return;
    ev.preventDefault(); zoom(ev.deltaY<0 ? .8 : 1.25,...xy(ev));
  },{passive:false});
  plot.addEventListener("pointerdown",ev=>{
    if(ev.button!==0 || !ev.isPrimary || gesture) return;
    gesture={id:ev.pointerId,at:xy(ev),pan:ev.shiftKey,domain:d.slice()};
    plot.setPointerCapture(ev.pointerId);
  });
  plot.addEventListener("pointermove",ev=>{
    if(!gesture || gesture.id!==ev.pointerId) return;
    const [x,y]=xy(ev),[u,v]=gesture.at, [x0,x1,y0,y1]=gesture.domain;
    if(gesture.pan) {
      const dx=(u-x)/w*(x1-x0),dy=(y-v)/h*(y1-y0);
      paint([x0+dx,x1+dx,y0+dy,y1+dy]); return;
    }
    for(const [k,val] of Object.entries({x:Math.min(x,u),y:Math.min(y,v),width:Math.abs(x-u),height:Math.abs(y-v),visibility:"visible"}))
      box.setAttribute(k,val);
  });
  function end(ev,apply) {
    if(!gesture || gesture.id!==ev.pointerId) return;
    const [x,y]=xy(ev), [u,v]=gesture.at, [x0,x1,y0,y1]=gesture.domain;
    if(apply && !gesture.pan && Math.abs(x-u)>5 && Math.abs(y-v)>5) {
      const X=z=>x0+z/w*(x1-x0), Y=z=>y1-z/h*(y1-y0);
      paint([X(Math.min(x,u)),X(Math.max(x,u)),Y(Math.max(y,v)),Y(Math.min(y,v))]);
    }
    gesture=null; box.setAttribute("visibility","hidden");
    if(plot.hasPointerCapture(ev.pointerId)) plot.releasePointerCapture(ev.pointerId);
  }
  plot.addEventListener("pointerup",ev=>end(ev,true));
  plot.addEventListener("pointercancel",ev=>end(ev,false));
  plot.addEventListener("dblclick",()=>paint(original.slice()));
  paint(original.slice());
  return {zoom,reset:()=>paint(original.slice())};
}
const styles = {
  bf16:["BF16","#3d4b58","none"],
  mxfp8_train:["MXFP8","#0072b2","8 4"],
  hif4_thr_3mm:["HiF4 3MM","#cf4a25","3 3"],
  nvint4_dy_ts_ue5m3_3mm:["NVINT4 3MM","#8d53a6","12 3 3 3"],
  nvfp4_dy_ts_ue5m3_3mm:["NVFP4 3MM","#008674","6 3"]
};
const schemes = Object.keys(styles), base = run => run.split("/").pop();
function format(run) {
  const scheme=base(run);
  return styles[scheme] || [run,"#525c62","none"];
}
const paired=Boolean(chart.overlayPanels);
function seriesFor(lines, mode) {
  return Object.entries(lines||{}).map(([run,points]) => {
    // Null marks a missing observation; a finite zero is a valid point.
    const samples=Object.entries(points).map(([step,value])=>[Number(step),value])
      .filter(([step])=>Number.isFinite(step)).sort((a,b)=>a[0]-b[0]);
    return [run,samples,mode];
  });
}
const metrics=new Set([...Object.keys(chart.panels||{}),...Object.keys(chart.overlayPanels||{})]);
const entries=[...metrics].map(metric=>{
  const own=seriesFor((chart.panels||{})[metric], paired?"逐步":"");
  const cum=seriesFor((chart.overlayPanels||{})[metric],"累计");
  return [metric,[...own,...cum]];
}).filter(([,series])=>series.some(([,pts])=>pts.some(([,v])=>Number.isFinite(v))));
container.textContent="";
if (!entries.length) {
  container.textContent="此筛选条件下没有有效观测。";
  return {zoom(){},reset(){},async download(){}};
}
const runs = [...new Set(entries.flatMap(([,lines])=>lines.filter(([,pts])=>pts.some(([,v])=>Number.isFinite(v))).map(([run])=>run)))]
  .sort((a,b)=>(schemes.includes(base(a))?schemes.indexOf(base(a)):99)-
               (schemes.includes(base(b))?schemes.indexOf(base(b)):99)||a.localeCompare(b));
const showRun = run => {
  const caption=format(run)[0];
  return runs.some(r=>r!==run && base(r)===base(run)) ? (run.includes("/shadow/")?caption+"（共同输入回放）":run) : caption;
};
const width=1100, columns=entries.length===1?1:2, cellW=(width-38)/columns, cellH=218;
const legendCols=Math.min(5,runs.length), legendTop=chart.note?115:94;
const chartTop=legendTop+24*Math.ceil(runs.length/legendCols)+22;
const height=chartTop+cellH*Math.ceil(entries.length/columns)+18;
const svg=svgEl("svg",{class:"metric-chart", width,height,viewBox:"0 0 "+width+" "+height,role:"img",
  "aria-label":chart.title,"font-family":"'Noto Sans CJK SC','Microsoft YaHei','PingFang SC',sans-serif"});
svg.append(svgEl("title",{},chart.title),svgEl("rect",{width:"100%",height:"100%",fill:"white"}));
const text=(parent,x,y,message,size,color,extra={}) => parent.append(svgEl("text", {
  x,y,"font-size":size,fill:color,...extra},message));
text(svg,28,40,chart.title,26,"#142d3b",{"font-weight":650});
text(svg,28,67,chart.subtitle||"",15,"#385b6f");
if(chart.note) text(svg,28,90,chart.note,13,"#50616b");
const widgets=[];
for(let i=0;i<runs.length;i++){
  const run=runs[i], name=showRun(run), [,color,dash]=format(run);
  const x=30+(width-48)/legendCols*(i%legendCols), y=legendTop+24*Math.floor(i/legendCols);
  const legend=svgEl("g",{class:"legend","data-run":i,role:"button",tabindex:0,"aria-pressed":"true",
    "aria-label":"显示或隐藏 "+name,style:"cursor:pointer"});
  legend.append(svgEl("title",{},"显示或隐藏 "+name),
                svgEl("path",{d:"M"+x+" "+(y-4)+"h22",stroke:color,"stroke-width":2.3,"stroke-dasharray":dash}));
  text(legend,x+29,y,name,14,"#20323e");
  const toggle=()=>{
    const on=legend.getAttribute("aria-pressed")!=="true";
    legend.setAttribute("aria-pressed",String(on)); legend.setAttribute("opacity",on?"1":".38");
    for(const seg of all(svg,'.segment[data-run="'+i+'"]')) seg.setAttribute("visibility",on?"visible":"hidden");
  };
  legend.addEventListener("click",toggle);
  legend.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();toggle();}});
  svg.append(legend);
}
entries.forEach(([metric,series],i)=>{
  const left=94+i%columns*cellW, top=chartTop+Math.floor(i/columns)*cellH+14;
  const w=cellW-98, h=139;
  const allSteps=new Set(); let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
  for(const [,pts] of series)for(const [s,v] of pts){
    allSteps.add(s);xmin=Math.min(xmin,s);xmax=Math.max(xmax,s);
    if(Number.isFinite(v)){ymin=Math.min(ymin,v);ymax=Math.max(ymax,v);}
  }
  if(xmin===xmax){xmin-=1;xmax+=1;}
  const ref=Number.isFinite(chart.ref)?chart.ref : metric==="方差留存率"?1:null;
  if(ref!==null){ymin=Math.min(ymin,ref);ymax=Math.max(ymax,ref);}
  const pad=(ymax-ymin)*.07 || Math.abs(ymin)*.025 || 1e-6;
  const panel=svgEl("g",{class:"panel",transform:"translate("+left+" "+top+")","data-w":w,"data-h":h,
    "data-domain":[xmin,xmax,ymin-pad,ymax+pad].join(","),"data-ref":ref===null?"":ref});
  text(panel,0,-14,metric,16,"#193544",{"font-weight":650}); panel.append(svgEl("g",{class:"axis"}));
  text(panel,w/2,h+39,"优化器更新步",12,"#536473",{"text-anchor":"middle"});
  const area=svgEl("svg",{class:"plotarea",width:w,height:h,overflow:"hidden",
    style:"touch-action:none;user-select:none;cursor:crosshair"});
  area.append(svgEl("rect",{width:w,height:h,fill:"transparent"}));
  const steps=[...allSteps].sort((a,b)=>a-b);
  for(const [run,pts,mode] of series){
    const index=runs.indexOf(run);if(index<0)continue;
    const [,color,dash]=format(run), byStep=new Map(pts);
    let segment=null;
    for(const s of steps){
      const v=byStep.get(s);
      if(!Number.isFinite(v)){segment=null;continue;}
      if(!segment){
        segment=svgEl("g",{class:"segment","data-run":index,"data-mode":mode});
        segment.append(svgEl("polyline",{stroke:mode==="逐步"?"none":color,fill:"none","stroke-width":2.1,"stroke-dasharray":dash}));
        area.append(segment);
      }
      const dot=svgEl("circle",{"data-x":s,"data-y":v,r:mode==="累计"?1.45:pts.length>65?1.8:3.0,fill:color});
      dot.append(svgEl("title",{},showRun(run)+" · "+metric+" · "+(mode?mode+" · ":"")+"第 "+s+" 步 · "+String(v)));
      segment.append(dot);
    }
  }
  panel.append(area);svg.append(panel);widgets.push(interactive(panel));
});
container.append(svg);
async function download(kind){
  if(!["svg","png"].includes(kind))throw new Error("未知图片类型："+kind);
  const blob=new Blob([new XMLSerializer().serializeToString(svg)],{type:"image/svg+xml;charset=utf-8"});
  let result=blob;
  if(kind==="png"){
    const imageUrl=URL.createObjectURL(blob);
    try{
      const img=new Image();
      await new Promise((resolve,reject)=>{
        img.onload=resolve;img.onerror=()=>reject(Error("浏览器无法读取导出的 SVG。"));img.src=imageUrl;
      });
      const cv=document.createElement("canvas");cv.width=width*2;cv.height=height*2;
      cv.getContext("2d").drawImage(img,0,0,cv.width,cv.height);
      result=await new Promise(resolve=>cv.toBlob(resolve,"image/png"));
      if(!result)throw Error("浏览器无法转换 PNG。");
    }finally{URL.revokeObjectURL(imageUrl);}
  }
  const url=URL.createObjectURL(result), link=document.createElement("a");
  const stem=(chart.filename||chart.title).replace(/\.(svg|png)$/i,"");
  link.href=url;link.download=stem+"."+kind;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
}
return {zoom(factor){widgets.forEach(p=>p.zoom(factor));},
        reset(){widgets.forEach(p=>p.reset());},download};
}

"""

APP_JS = r"""
"use strict";
const payload = JSON.parse(document.querySelector('#metrics-data').textContent);
const byId = id => document.getElementById(id);
const fmtNames = {bf16:"BF16",mxfp8_train:"MXFP8",hif4_thr_3mm:"HiF4 3MM",
  nvfp4_dy_ts_ue5m3_3mm:"NVFP4 3MM",nvint4_dy_ts_ue5m3_3mm:"NVINT4 3MM"};
function fmtName(run){return fmtNames[run.split('/').pop()] || run}
const filters = Object.fromEntries([...document.querySelectorAll('#filters select')].map(s=>[s.name,s]));
const localeOrder = new Intl.Collator("zh-CN",{numeric:true});
function addOptions(key,values) {
  const field=filters[key];
  for (const v of [...new Set(values.filter(x=>x!==null&&x!==undefined&&x!=='' ).map(String))].sort(localeOrder.compare))
    field.add(new Option(v,v));
}
const cards = payload.charts, allGroups = Object.values(payload.detail).flatMap(x=>x.groups);
addOptions('seed',cards.map(c=>c.seed)); addOptions('kind',cards.map(c=>c.kind));
addOptions('context',cards.map(c=>c.context)); addOptions('module',cards.map(c=>c.module).concat(allGroups.map(g=>g[4])));
addOptions('layer',allGroups.map(g=>g[2])); addOptions('expert',allGroups.map(g=>g[3]));
addOptions('direction',cards.flatMap(c=>c.ops).concat(allGroups.map(g=>g[5])));
const search=byId('search'), list=byId('charts'), summary=byId('summary');
function element(tag,text){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e}
function state(){return Object.fromEntries(Object.entries(filters).map(([k,v])=>[k,v.value]))}
function viewFor(meta,s,groups) {
  if ((s.seed&&String(meta.seed)!==s.seed)||(s.kind&&meta.kind!==s.kind)||(s.context&&meta.context!==s.context))return null;
  if (!meta.detail && (s.layer||s.expert)) return null;
  if (s.module && s.module!==meta.module) {
    if (!(meta.detail && meta.module==='总体' && !payload.byModule && s.module!=='整模型')) return null;
  }
  if(s.direction && !meta.ops.includes(s.direction)) return null;
  const module=s.module||meta.module, direction=s.direction||meta.direction;
  const selection={seed:meta.seed,module,layer:s.layer||payload.fixed.layer,expert:s.expert||payload.fixed.expert,direction};
  if(meta.detail && !groups.some(g=>(!selection.layer||String(g[2])===String(selection.layer))&&
        (!selection.expert||String(g[3])===String(selection.expert))&&
        (module==='总体'||g[4]===module)&& (!direction||g[5]===direction)))return null;
  const tags=[meta.context,module,direction,
     selection.layer!==''?'层 '+selection.layer:'',selection.expert!==''?'专家 '+selection.expert:''].filter(Boolean);
  const t=meta.detail ? meta.kind+' · '+module : meta.title;
  const visibleTitle=meta.detail && direction && !t.includes(direction) ? t+' · '+direction : t;
  const text=[visibleTitle,...tags,...meta.metrics,'seed '+meta.seed].join(' ').toLowerCase();
  if(!search.value.trim().toLowerCase().split(/\s+/).every(word=>text.includes(word))) return null;
  const lazy=()=>{
    let panels=meta.detail?materializeDetail(payload.detail[meta.seed],selection,meta.detail):meta.panels;
    if (s.direction && meta.directionPanels) panels=Object.fromEntries(Object.entries(panels).filter(([k])=>k===s.direction));
    return panels;
  };
  const filename=meta.filename+[s.layer&&'L'+s.layer,s.expert&&'E'+s.expert,
     s.module&&s.module!==meta.module&&s.module,s.direction&&s.direction!==meta.direction&&s.direction].filter(Boolean).map(v=>'_'+v).join('');
  return {title:visibleTitle,subtitle:'种子 '+meta.seed+' · '+tags.join(' · '),note:meta.note,filename,
          ref:meta.ref,lazy,meta, selection};
}
function ensurePanels(v){if(!v.panels) v.panels=v.lazy();return v.panels}
function toolsFor(v,box) {
  const drawing=element('div');drawing.className='drawing';
  const tools=element('div');tools.className='tools';
  box.append(tools,drawing);
  ensurePanels(v);
  if(!Object.values(v.panels).some(runs=>Object.values(runs).some(pts=>Object.values(pts).some(Number.isFinite)))) {
    drawing.append(element('p','当前范围没有有效观测。'));return;
  }
  let plot=mountPlot(drawing,v);
  if (v.meta.detail) {
    const seedData=payload.detail[v.meta.seed];
    const prefix=v.meta.detail.split('_')[0];
    if(prefix!=='dw'||(seedData.dw.length&&seedData.dwCum.length)){
      const control=element('button','逐步与累计叠加');control.type='button';
      control.setAttribute('aria-pressed','false');
      control.onclick=()=>{
        const on=control.getAttribute('aria-pressed')!=='true';
        control.setAttribute('aria-pressed',String(on));
        control.textContent=on?'退出叠加':'逐步与累计叠加';
        if(!on){plot=mountPlot(drawing,v);return}
        const combined={...v,title:v.title.replace(/（逐步）|（累计）/,'（逐步与累计）'),
          note:'点为逐步观测，线为累计值。 '+v.note,
          filename:v.filename+'_逐步与累计',panels:materializeDetail(seedData,v.selection,prefix+'_step'),
          overlayPanels:materializeDetail(seedData,v.selection,prefix+'_cum')};
        plot=mountPlot(drawing,combined);
      };
      tools.append(control);
    }
  }
  for (const [caption,fn] of [['放大',()=>plot.zoom(.65)],['缩小',()=>plot.zoom(1/.65)],['复位',()=>plot.reset()],
       ['下载当前 SVG',()=>plot.download('svg')],['下载当前 PNG',()=>plot.download('png')]]) {
    const btn=element('button',caption);btn.type='button';btn.onclick=async()=>{try{await fn()}catch(e){window.alert('操作失败：'+e.message)}};tools.append(btn);
  }
}
let views=[];
function refresh(){
  const s=state();let openedTitle=list.querySelector('details[open]')?.getAttribute('data-key');
  list.textContent="";views=[];
  for (const c of cards){
    const v=viewFor(c,s,payload.detail[c.seed]?.groups||[]);
    if(!v)continue;
    views.push(v);
    const d=element('details');d.className='card';d.setAttribute('data-key',c.filename);
    const head=element('summary');head.append(element('strong',v.title),element('span',v.subtitle));d.append(head);
    const draw=()=>{if(d.open&&!d.dataset.ready){toolsFor(v,d);d.dataset.ready="1"}};
    d.addEventListener('toggle',draw);list.append(d);
    if(c.filename===openedTitle)d.open=true;
  }
  if(views.length&&!list.querySelector('details[open]')){
    const initial=views.findIndex(v=>v.meta.key==='validation');
    list.children[initial<0?0:initial].open=true;
  }
  byId('count').textContent=views.length+' / '+cards.length+' 张图';
  byId('empty').hidden=views.length>0;
  if(summary.open) showTable();
}
function showTable(){
  const body=byId('table-body');body.textContent="";
  // Use each trace's last valid point, so the actual update is always explicit.
  const frag=document.createDocumentFragment();
  for(const v of views){
    const p=ensurePanels(v);
    for(const [metric,runs] of Object.entries(p))for(const [run,pts] of Object.entries(runs)){
      const step=Object.keys(pts).map(Number).filter(i=>Number.isFinite(pts[i])).reduce((a,b)=>Math.max(a,b),-Infinity);
      if(!Number.isFinite(step))continue;
      const row=element('tr');for(const cell of [v.meta.seed,v.title,v.selection.layer||'全部',v.selection.expert||'全部',
          metric,v.meta.context,fmtName(run),step,Number(pts[step].toPrecision(8))]) row.append(element('td',cell));
      row.lastChild.title=String(pts[step]);frag.append(row);
    }
  }
  body.append(frag);
}
summary.addEventListener('toggle',()=>{if(summary.open)showTable()});
Object.values(filters).forEach(s=>s.addEventListener('change',refresh));
search.addEventListener('input',refresh);
byId('clear').onclick=()=>{Object.values(filters).forEach(s=>s.value='');search.value='';refresh()};
refresh();

"""

def gallery_entry(key, chart, seed, context, stem, args, *, profile=SFT):
    """Attach workbook dimensions to a card; pass detailed statistics by reference."""
    categories = (
        ("dw_", "dW 分段" + profile.bias_label), ("alpha_", "信号保留系数 α"), ("orth_", "正交相对 L2"),
        ("train_loss", "训练损失"), ("train_router","路由损失"), ("train_schedule","训练进度"),
        ("validation","验证 CE / PPL"), ("model_kl","模型 KL"), ("weight_kl_","权重直方图 KL"),
        ("errors_", "逐步算子误差"), ("signs_", "符号五分类"),
        ("bias_prefix_", profile.bias_title if profile.coordinate_labels else profile.prefix_label), ("small_mae_", "小值分段绝对误差"),
        ("small_signed_", "小值分段" + profile.bias_label), ("small_prefix_", "小值分段" + profile.prefix_label),
    )
    prefix, kind = next((p, name) for p, name in categories if key.startswith(p))
    module = next((p for p in PROJECTIONS if p in key), "总体")
    panels = chart.panels
    ops = list(DIRECTION_MAP.values())
    direction = ""
    detail = None
    ref = None
    direction_panels = False
    if prefix in ("dw_", "alpha_", "orth_"):
        cumulative = "累计" in key
        kind += "（累计）" if cumulative else "（逐步）"
        detail = prefix + ("cum" if cumulative else "step")
        direction = "反向dW" if prefix == "dw_" else args.direction or ""
        direction_panels = prefix != "dw_"
        ops = [direction] if direction else [op for op in ops if op in panels]
        ref = 1 if prefix == "alpha_" else 0
    elif prefix.startswith(("train", "valid", "model", "weight")):
        ops = []
        module = key.removeprefix("weight_kl_") if prefix=="weight_kl_" else "整模型"
    elif prefix.startswith("small_"):
        direction = args.direction or "前向+dX"
        ops = [direction]
    elif prefix == "bias_prefix_":
        direction_panels = True
        ops = [op for op in ops if op in panels]
        ref = 0
    else:
        direction = next((name for short,name in DIRECTION_MAP.items() if key.endswith("_"+short)), "")
        ops = [direction] if direction else []
    return dict(key=key, seed=seed, title=chart.title, kind=kind, context=context, filename=stem,
                module=module, direction=direction, ops=ops, directionPanels=direction_panels,
                detail=detail, metrics=list(panels), panels=None if detail else panels, note=chart.note, ref=ref)


def write_dashboard(path, charts, data, args, *, profile=SFT):
    filters = (("kind","指标"),("context","轨迹"),("module","投影"),("direction","GEMM 方向"),
               ("layer","层号"),("expert","专家号"),("seed","种子"))
    fixed = {field: "" if getattr(args, field) is None else str(getattr(args, field)) for field in ("layer","expert")}
    model = {"charts":charts, "detail":{s:v.browser.payload() for s,v in data.items()},
             "fixed":fixed, "byModule":args.by_module}
    # Workbook labels may contain arbitrary text; never interpolate it as executable JS or HTML.
    encoded = json.dumps(model,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    with path.open("w",encoding="utf-8") as page:
        page.write(HTML_HEAD.replace(SFT.title, profile.title))
        page.write('<label>搜索<input id="search" type="search" placeholder="例如 down_proj dW"></label>')
        for key,name in filters:
            page.write(f'<label>{name}<select name="{key}"><option value="">全部</option></select></label>')
        page.write('<button type="button" id="clear">清除筛选</button></div>'
                   '<output id="count" aria-live="polite"></output><p id="empty" hidden>当前筛选没有匹配的图。</p>'
                   '<details id="summary" class="summary-table"><summary><strong>当前筛选 · 末次有效观测</strong></summary>'
                   '<div class="scroll"><table><thead><tr>')
        for h in ("种子","图表","层","专家","指标或分段","轨迹","格式","更新步","数值"):
            page.write(f'<th>{h}</th>')
        page.write('</tr></thead><tbody id="table-body"></tbody></table></div></details><main id="charts"></main>'
                   '<noscript>请启用 JavaScript 使用交互图册。</noscript><script type="application/json" id="metrics-data">')
        page.write(encoded)
        page.write('</script><script>\n'+DETAIL_JS+'\n'+PLOT_JS+'\n'+APP_JS+'\n</script></body></html>')

def read_data(path, args, *, profile=SFT):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=True)
    data = {}
    known = set()
    focus = any(v is not None for v in (args.module, args.direction, args.layer, args.expert))
    try:
        for tab in book.worksheets:
            sheet = re.sub(r"_\d+$", "", tab.title)
            if sheet == "偏差_累积":
                sheet = profile.bias_sheet
            if sheet not in (BASE_SHEETS | DETAIL_SHEETS | {profile.bias_sheet}):
                continue
            if (args.expert is not None or args.layer is not None) and sheet not in DETAIL_SHEETS:
                continue
            if focus and sheet in TASK_SHEETS:
                continue
            rows = tab.values
            header = profile.header(next(rows, ()))
            if not {"运行", "种子", "训练格式", "更新步"} <= set(header):
                raise ValueError(f"工作表 {tab.title} 缺少 v2 的运行标识列")
            known.add(sheet)
            for i, values in enumerate(rows, 2):
                r = dict(zip(header, values))
                run, seed, step = r["运行"], r["种子"], r["更新步"]
                if not run and seed is None and step is None:
                    continue
                if not isinstance(run, str) or type(seed) is not int or type(step) is not int:
                    raise ValueError(f"{tab.title} 第 {i} 行的运行、种子或更新步无效")
                if args.seed is not None and args.seed != seed:
                    continue
                if seed not in data:
                    data[seed] = SeedData(args, profile=profile)
                state = data[seed]
                is_shadow = "/shadow/" in run
                if sheet not in TASK_SHEETS and is_shadow != (args.trajectory == "shadow"):
                    continue
                try:
                    if sheet in DETAIL_SHEETS:
                        state.detail.observe(sheet, r, run, step)
                        state.browser.observe(sheet, r, run, step, args)
                        state.detail_runs.add(run)
                    else:
                        if sheet not in TASK_SHEETS:
                            state.operator_runs.add(run)
                        standard_row(sheet, r, run, step, args, state.add, profile=profile)
                except (KeyError, TypeError, ValueError) as err:
                    raise ValueError(f"{tab.title} 第 {i} 行：{err}") from err
    finally:
        book.close()
    if not known:
        raise ValueError("没有找到可绘制的 OLMoE v2 指标工作表，请选择 diagnostics.xlsx")
    for seed, state in data.items():
        state.detail.emit(state.add)
        if not state.detail_runs:
            print(f"种子 {seed}：所选轨迹没有新增指标记录；请核对运行、SHADOW 和 DIAG_DETAILED。", file=sys.stderr)
    return data

def chart_sort(item):
    key = item[0]
    # Put requested geometry and dW figures at the top of each seed's index.
    for i, prefix in enumerate(("dw_", "alpha_", "orth_", "validation", "train_loss", "model_kl",
                                "errors_", "signs_", "bias_prefix_", "small_")):
        if key.startswith(prefix):
            return i, ("总体" not in key and "overall" not in key), ("累计" in key), key
    return 10, False, False, key

def png_writer():
    """Use an available offline SVG renderer only when batch PNG export is requested."""
    try:
        from cairosvg import svg2png
    except (ImportError, OSError):
        svg2png = None
    if svg2png is not None:
        def convert(source, target):
            svg2png(url=str(source.resolve()), write_to=str(target), scale=2)
        return convert
    binary = shutil.which("rsvg-convert") or shutil.which("inkscape")
    if not binary:
        raise ValueError("批量 PNG 需要 CairoSVG、rsvg-convert 或 Inkscape；也可直接从离线图册逐张导出 PNG。")
    def convert(source, target):
        if Path(binary).name == "rsvg-convert":
            command = [binary, "-z", "2", "-o", str(target), str(source)]
        else:
            command = [binary, str(source), "--export-dpi=192", f"--export-filename={target}"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return convert


def write_gallery(root, data, args, *, profile=SFT):
    root.mkdir(parents=True, exist_ok=True)
    imgdir = root / "svg"
    imgdir.mkdir(exist_ok=True)
    convert = png_writer() if args.png else None
    if convert:
        (root / "png").mkdir(exist_ok=True)
    entries = []
    for seed, state in sorted(data.items()):
        for key, chart in sorted(state.charts.items(), key=chart_sort):
            task = key.startswith(("train_", "validation", "model_kl", "weight_kl_"))
            context = ("各格式独立训练的模型" if task else "BF16 主轨迹 · 共同输入回放"
                       if args.trajectory == "shadow" else "各格式自身训练轨迹 · 局部同输入 BF16 参考")
            svg = render(chart, seed, context, profile=profile)
            if svg is None:
                continue
            stem = re.sub(r"[^\w-]+", "_", f"seed{seed}_{key}")
            path = imgdir / (stem + ".svg")
            path.write_text(svg, encoding="utf-8")
            if convert:
                convert(path, root / "png" / (stem + ".png"))
            entries.append(gallery_entry(key, chart, seed, context, stem, args, profile=profile))
    count = len(entries)
    if not count:
        raise ValueError("所选种子、层、专家、方向或轨迹没有有效数据。请核对“运行覆盖”及筛选条件。")
    write_dashboard(root / "index.html", entries, data, args, profile=profile)
    return count

def main(*, profile=SFT, description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if profile.default_workbook is None:
        parser.add_argument("workbook", type=Path, help="B200 预训练或终点回放的 diagnostics.xlsx")
    else:
        parser.add_argument("workbook", nargs="?", type=Path, default=profile.default_workbook,
                            help=f"正式工作簿，默认 {profile.default_workbook}")
    parser.add_argument("--out", type=Path, help="输出目录；默认在工作簿旁按筛选条件命名")
    parser.add_argument("--png", action="store_true", help="额外批量生成双倍分辨率的 PNG，可用 CairoSVG、rsvg-convert 或 Inkscape")
    parser.add_argument("--trajectory", choices=("shadow", "own"), default="shadow",
                        help="算子图使用 BF16 共同输入回放 shadow（默认）或各格式自身轨迹 own")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--module", choices=PROJECTIONS, help="仅绘制所选投影")
    scope.add_argument("--by-module", action="store_true", help="分别绘制总体与各投影")
    parser.add_argument("--layer", type=int, help="仅绘制此层的新增指标，层号从 0 开始")
    parser.add_argument("--expert", type=int, help="仅绘制此专家的新增指标，专家号从 0 开始")
    parser.add_argument("--direction", choices=DIRECTION_MAP, help="仅绘制一个 GEMM 方向")
    parser.add_argument("--seed", type=int, help="只查看指定种子；默认分别绘制工作簿内所有种子")
    args = parser.parse_args()
    for value in (args.layer, args.expert):
        if value is not None and value < 0:
            parser.error("层号与专家号应为非负整数")
    if args.expert is not None and args.module in PROJECTIONS[:4]:
        parser.error("专家筛选只适用于 up_proj、gate_proj、down_proj")
    if not args.workbook.is_file():
        parser.error(f"找不到工作簿：{args.workbook}")
    parts = ["plots_v2", args.trajectory]
    if args.by_module:
        parts.append("by-module")
    if args.module:
        parts.append(args.module)
    if args.layer is not None:
        parts.append(f"L{args.layer}")
    if args.expert is not None:
        parts.append(f"E{args.expert}")
    if args.seed is not None:
        parts.append(f"s{args.seed}")
    if args.direction:
        parts.append(args.direction)
        args.direction = DIRECTION_MAP[args.direction]
    root = args.out or args.workbook.parent / "_".join(parts)
    try:
        groups = read_data(args.workbook, args, profile=profile)
        count = write_gallery(root, groups, args, profile=profile)
    except ModuleNotFoundError as err:
        environment = "训练环境" if profile.coordinate_labels else " wgbias 环境"
        raise SystemExit(f"缺少依赖 {err.name}，请使用装有 openpyxl 的{environment}运行") from err
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        raise SystemExit(str(err)) from err
    print(f"已生成 {count} 张 SVG：{(root / 'svg').resolve()}\n离线图册：{(root / 'index.html').resolve()}")

if __name__ == "__main__":
    main()
