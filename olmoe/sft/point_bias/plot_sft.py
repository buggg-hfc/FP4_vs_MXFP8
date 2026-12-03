#!/usr/bin/env python3
"""从 OLMoE SFT diagnostics.xlsx 绘制中文图。默认包含各投影和总体；依赖 openpyxl。"""
import argparse
import csv
from collections import Counter, defaultdict
from html import escape
import math
from pathlib import Path
import re

from openpyxl import load_workbook


SCHEMES = {
    "bf16": ("BF16", "#3d4b58"),
    "mxfp8_train": ("MXFP8", "#0072b2"),
    "hif4_thr_3mm": ("HiF4 3MM", "#cf4a25"),
    "nvint4_dy_ts_ue5m3_3mm": ("NVINT4 3MM", "#8d53a6"),
    "nvfp4_dy_ts_ue5m3_3mm": ("NVFP4 3MM", "#008674"),
}
DASH = ("", "8 4", "3 3", "12 3 3 3", "6 3")
ERRORS = ("ULP均值", "相对绝对误差均值", "绝对误差均值", "方差留存率")
SIGNS = ("同号缩小率", "同号相等率", "同号放大率", "清零率", "翻号率")
OP_NAMES = ("前向", "反向dX", "反向dW")
COMBINED = "前向+dX+dW"
FONT = "'Noto Sans CJK SC','Microsoft YaHei','PingFang SC',sans-serif"
LOCAL = "各格式自身训练轨迹"
SHADOW = "BF16 共同输入回放"
TITLES = {
    "tensor": "张量 E[Δ] 与系统性偏差",
    "train": "训练损失与困惑度", "valid": "同格式验证", "delta": "同条件验证 CE 差",
    "perf": "训练吞吐与学习率", "err": "算子误差", "bias": "有符号误差",
    "point": "同一算子的逐步与加权 E[Δ]",
    "sign": "符号五分类", "band": "小值分段累计 E[Δ]",
}
NOTES = {
    "tensor": "点为本步，线为累计。E[Δ] 按坐标数加权，β、正交误差、总误差按参考能量加权。",
    "train": "训练 CE 按回答和 EOS 的有效预测 token 加权。", "valid": "训练与验证使用相同格式；PPL = exp(CE)。",
    "delta": "候选 CE 减 BF16 CE，负值表示候选更低。基线按训练协议、验证集、更新步和有效 token 数配对。",
    "perf": "吞吐按每秒监督 token 计。", "err": "算子误差对比相同局部操作数的 BF16 GEMM；方差留存率的参考值为 1。",
    "bias": "Δ = 候选 − BF16。累积值按已采样坐标总数加权。",
    "point": "本步均值按当前有效坐标计算；加权均值为截至本步的误差总和除以累计有效坐标数。",
    "sign": "五类互斥，以参考值非零的采样坐标为分母。各子图独立缩放纵轴。",
    "band": "按 BF16 参考幅值划分百分位。每段分别用截至该步的有符号误差总和除以累计有效坐标数。",
}


def read_rows(book, base):
    pattern = re.compile(re.escape(base) + r"(?:_(\d+))?$")
    for name in book.sheetnames:
        if pattern.fullmatch(name):
            iterator = book[name].iter_rows(values_only=True)
            header = next(iterator, ())
            for cells in iterator:
                yield {key: cells[i] if i < len(cells) else None for i, key in enumerate(header)}


def trace(row):
    name = str(row["运行"])
    if "/shadow/" in name:
        return SHADOW, (name.rsplit("/shadow/", 1)[1], name)
    return LOCAL, (str(row["训练格式"]), name)


ALL_PAIRS = "全部坐标"
TENSOR_PAIRS = {"本步E[Δ]": "样本加权累计E[Δ]", "逐步β": "累计β",
                "逐步正交误差": "累计正交误差", "逐步总误差": "累计总误差"}
POINT_METRICS = ("本步E[Δ]", "样本加权累计E[Δ]")


def legacy_point_rows(book):
    # Old workbooks contain one pooled mean and count per module family and direction.
    # Collect from that sheet only; the same observations occur in other rollups.
    prefixes = {}
    for row in read_rows(book, "GEMM分类_逐步"):
        if trace(row)[0] != SHADOW or row["汇总层级"] != "模块族×方向":
            continue
        key = (row["运行"], row["种子"], row["训练格式"], row["模块族"], row["GEMM"], row.get("样本范围", ALL_PAIRS))
        last, error_sum, count = prefixes.get(key, (0, 0., 0))
        step, n = int(row["更新步"]), int(row["采样坐标"])
        if step <= last:
            raise ValueError(f"旧工作簿采样步重复或乱序 {key} / {step}")
        mean = row["逐步E[Δ]"]
        if n:
            if n < 0 or mean is None or not math.isfinite(mean):
                raise ValueError(f"旧工作簿样本数或均值无效 {key} / {step}")
            error_sum += mean * n
            count += n
        prefixes[key] = (step, error_sum, count)
        yield {**row, "统计粒度": "跨层模块族", "本步E[Δ]": mean if n else None,
               "样本加权累计E[Δ]": error_sum/count if n else None}


def collect(book, components=True, point_experts=False):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    coverage = {(r["种子"], r["运行"]): r for r in read_rows(book, "运行覆盖")}

    def add(row, cat, cols, module="总体", direction="", panel_suffix="", renames=None):
        context, run = trace(row)
        if context == LOCAL and cat not in ("train", "valid", "perf", "delta"):
            return
        population = row.get("样本范围", ALL_PAIRS) if context == SHADOW else ""
        group = groups[(int(row["种子"]), context, module, direction, population, cat)]
        for col in cols:
            metric = (renames or {}).get(col, col) + panel_suffix
            values = group[metric][run]
            step = int(row["更新步"])
            val = row[col]
            if val is not None:
                val = float(val)
                if not math.isfinite(val):
                    val = None
                elif col in SIGNS:
                    val *= 100
            if step in values and values[step] != val:
                raise ValueError(f"同系列同更新步观测冲突：{run} / {step} / {metric}")
            values[step] = val

    for r in read_rows(book, "训练_逐步"):
        add(r, "train", ("训练CE", "训练PPL", "训练总损失"))
        add(r, "perf", ("token每秒", "学习率"))

    signed = any(r.get("对照协议SHA256") for r in coverage.values())
    kl_pairs = set() if signed else {(r["种子"], r["运行"], r["基线运行"]) for r in read_rows(book, "KL_逐步")
                if r["层级或权重族"] == "总体" and r["状态"] == "已匹配"}
    valid = [r for r in read_rows(book, "验证_逐步") if r["推理格式"] == r["训练格式"]]
    baselines = defaultdict(dict)
    def pairing_key(r):
        identity = coverage.get((r["种子"], r["运行"]), {})
        return (r["种子"], identity.get("验证集SHA256"), r["更新步"], r["验证token"],
                identity.get("对照协议SHA256"))
    for r in valid:
        add(r, "valid", ("验证CE", "验证PPL"))
        key = pairing_key(r)
        if r["训练格式"] == "bf16" and key[1] and key[3]:
            baselines[key][r["运行"]] = r["验证CE"]
    for r in valid:
        if r["训练格式"] == "bf16":
            continue
        refs = baselines.get(pairing_key(r), {})
        if len(refs) == 1:
            base, value = next(iter(refs.items()))
            if pairing_key(r)[-1] or (r["种子"], r["运行"], base) in kl_pairs:
                add(dict(r, **{"Δ验证CE": r["验证CE"] - value}), "delta", ("Δ验证CE",))

    for tab, category, cols in (("误差_逐步", "err", ERRORS), ("符号_逐步", "sign", SIGNS),
                               ("偏差_累积", "bias", ("累计E[Δ]",)),
                               ("GEMM分类_逐步", "err", ERRORS)):
        for r in read_rows(book, tab):
            if trace(r)[0] != SHADOW:
                continue
            scope = r["汇总层级"]
            if scope not in ("总体", "方向") and not components:
                continue
            module = "总体" if scope in ("总体", "方向") else r["模块族"]
            single = scope in ("方向", "模块族×方向")
            op = r["GEMM"] if single else COMBINED
            if single and op not in OP_NAMES:
                continue
            if tab == "偏差_累积":
                band = r["幅值百分位"]
                if band == "全部":
                    add(r, category, cols, module, op)
                    add(r, "band", cols, module, op, panel_suffix=" · 整体（全幅值）")
                else:
                    # Older workbooks label the pooled band as forward+dX.
                    band_op = r["GEMM"] if not single else op
                    add(r, "band", cols, module, band_op, panel_suffix=" · " + band)
                continue
            add(r, category, cols, module, op)
            if category == "err":
                add(r, "bias", ("逐步E[Δ]",), module, op)
                if single:
                    add(r, "sign", SIGNS, module, op)

    for r in read_rows(book, "张量指标_逐步"):
        layer, expert, module = r["层号"], r["专家号"], r["模块族"]
        if expert is not None and not point_experts:
            continue
        if not components and (layer is not None or module != "全部"):
            continue
        scope = ("跨层" if layer is None else f"层 {layer}") + " · " + module
        if expert is not None:
            scope += f" · 专家 {expert}"
        scope += " · 张量 " + r["张量组件"]
        add(r, "tensor", (*TENSOR_PAIRS, *TENSOR_PAIRS.values()), scope, r["GEMM"])

    detailed = "定点偏差_跨步" in book.sheetnames
    point_rows = read_rows(book, "定点偏差_跨步") if detailed else legacy_point_rows(book)
    layer_runs, observed_runs = set(), set()
    for r in point_rows:
        if trace(r)[0] != SHADOW:
            continue
        scope = r["统计粒度"]
        if r["本步E[Δ]"] is not None:
            label = (r["种子"], r["运行"])
            observed_runs.add(label)
            if scope == "单层":
                layer_runs.add(label)
        if scope == "跨层模块族":
            module = "跨层 · " + r["模块族"]
        elif scope in ("单层", "单层单专家"):
            if scope == "单层单专家" and not point_experts:
                continue
            module = f'层 {r["层号"]} · {r["模块族"]}'
            if scope == "单层单专家":
                module += f' · 专家 {r["专家号"]}'
            elif r["模块族"] in ("up_proj", "gate_proj", "down_proj"):
                module += " · 采样专家合并"
        else:
            raise ValueError(f"未知 E[Δ] 统计粒度 {scope}")
        add(r, "point", POINT_METRICS, module, r["GEMM"])
    if observed_runs - layer_runs:
        names = ", ".join(f"{name} (seed {seed})" for seed, name in sorted(observed_runs - layer_runs))
        print(f"以下轨迹只有跨层投影/方向统计，缺少逐层采样记录：{names}")

    return groups


def read_summary(path):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seed, step = int(row["seed"]), int(row["step"])
            run = row["train_scheme"], row["run"]
            metrics = [("valid", "验证CE", "own_eval_ce"), ("valid", "验证PPL", "own_eval_ppl")]
            if run[0] != "bf16" and row.get("own_comparison_vs_bf16") == "已匹配":
                metrics.append(("delta", "Δ验证CE", "own_eval_delta_ce_vs_bf16"))
            for category, metric, field in metrics:
                if not row.get(field):
                    continue
                value = float(row[field])
                points = groups[seed, LOCAL, "总体", "", "", category][metric][run]
                if not math.isfinite(value) or (step in points and points[step] != value):
                    raise ValueError(f"汇总 CSV 观测无效 {run}/{step}/{field}")
                points[step] = value
    return groups


def axis_ticks(lo, hi, *, integer=False):
    span = hi - lo
    rough = span / 4
    power = 10 ** math.floor(math.log10(rough))
    unit = next(x for x in (1, 2, 2.5, 5, 10) if x >= rough / power - 1e-12) * power
    if integer:
        unit = max(1, math.ceil(unit))
    first = math.ceil(lo / unit - 1e-10)
    last = math.floor(hi / unit + 1e-10)
    vals = [i * unit for i in range(first, last + 1)]
    peak = max(abs(lo), abs(hi))
    offset = vals[0] if vals and not integer and peak > 10000 * span else 0.
    peak = max(abs(lo - offset), abs(hi - offset))
    exponent = math.floor(math.log10(peak)) if peak else 0
    if integer or -3 <= exponent < 5:
        exponent = 0
    scale = 10 ** exponent
    precision = max(0, -math.floor(math.log10(unit / scale))) + 1
    def label(v):
        if integer:
            return str(round(v))
        val = (v - offset) / scale
        if abs(val) < 1e-8 * unit / scale:
            return "0"
        return f"{val:.{min(16, precision)}f}".rstrip("0").rstrip(".") if precision else f"{val:.0f}"
    caption = (f"基数 {offset:.15g}  " if offset else "") + ("×10"+str(exponent).translate(str.maketrans("-0123456789","⁻⁰¹²³⁴⁵⁶⁷⁸⁹")) if exponent else "")
    return [(v, label(v)) for v in vals], caption


def txt(x, y, string, size=14, color="#293847", anchor="start", bold=False):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{650 if bold else 400}">{escape(str(string))}</text>')


def limits(values, reference=None):
    lo, hi = min(values), max(values)
    if reference is not None:
        lo, hi = min(lo, reference), max(hi, reference)
    margin = (hi - lo) * .075 if hi > lo else (abs(lo) * .025 or 1e-6)
    return lo - margin, hi + margin


def drawing(title, sub, note, panels, category):
    panels = {metric: runs for metric, runs in panels.items()
              if any(v is not None for points in runs.values() for v in points.values())}
    if not panels:
        return None
    runs = sorted({r for series in panels.values() for r, points in series.items()
                   if any(v is not None for v in points.values())},
                  key=lambda r: (list(SCHEMES).index(r[0]) if r[0] in SCHEMES else 999, r))
    duplicates = Counter(fmt for fmt, _ in runs)
    def label(run):
        fmt, name = run
        return SCHEMES.get(fmt, (fmt,))[0] if duplicates[fmt] == 1 else name
    if category == "tensor":
        display = [(key, [(key, panels.get(key, {})), (cum, panels.get(cum, {}))])
                   for key, cum in TENSOR_PAIRS.items() if key in panels or cum in panels]
    else:
        display = [(key, [(key, data)]) for key, data in panels.items()]
    columns, width = (1, 950) if len(display) == 1 else (2, 1100)
    legcols = 3 if any(duplicates[k] > 1 for k in duplicates) else 5
    start = 120 + 24 * math.ceil(len(runs) / legcols)
    cell_w, cell_h = (width - 56) / columns, 222
    height = start + math.ceil(len(display) / columns) * cell_h + 36
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {width} {height}" '
             f'width="{width}" height="{height}" font-family="{FONT}">',
             f'<title>{escape(title)} · {escape(sub)}</title>', '<rect width="100%" height="100%" fill="white"/>',
             txt(30, 42, title, 28, "#12293b", bold=True), txt(30, 68, sub, 15, "#2b5971"),
             txt(30, 91, note, 13, "#475969")]
    styles = {}
    for i, run in enumerate(runs):
        fmt = run[0]
        color = SCHEMES.get(fmt, (fmt, "#555"))[1]
        dash = DASH[list(SCHEMES).index(fmt)] if fmt in SCHEMES else DASH[i % len(DASH)]
        styles[run] = f'stroke="{color}" stroke-width="2.1" stroke-dasharray="{dash or "none"}" fill="none"'
        x = 30 + i % legcols * (width - 60) / legcols
        y = 117 + 24 * (i // legcols)
        parts += [f'<g class="legend" data-run="{i}" tabindex="0" role="button" aria-pressed="true" '
                  f'aria-label="{escape(label(run),quote=True)}"><title>显示或隐藏 {escape(label(run))}</title>'
                  f'<path d="M{x:.1f} {y-4:.1f}h22" {styles[run]}/>', txt(x+29, y, label(run), 14), "</g>"]
    steps = sorted({s for series in panels.values() for points in series.values() for s in points})
    minstep, maxstep = steps[0], steps[-1]
    for i, (metric, overlays) in enumerate(display):
        left, top = 88 + i % columns * cell_w, start + i // columns * cell_h + 29
        w, h = cell_w - 100, 137
        values = [v for _, series in overlays for points in series.values() for v in points.values() if v is not None]
        ref = 1 if metric == "方差留存率" else (0 if category in ("bias", "delta", "tensor") or "E[Δ]" in metric else None)
        lo, hi = limits(values, ref)
        xmin, xmax = (minstep, maxstep) if minstep != maxstep else (minstep - 1, maxstep + 1)
        def X(step):
            return (step-xmin) * w / (xmax-xmin)
        def Y(value):
            return h - (value-lo) * h / (hi-lo)
        parts.append(f'<g class="panel" transform="translate({left:g} {top:g})" data-w="{w}" data-h="{h}" '
                     f'data-domain="{xmin},{xmax},{lo!r},{hi!r}" data-ref="{"" if ref is None else ref}">')
        panel_label = metric.removeprefix("本步").removeprefix("逐步") if category == "tensor" else metric
        parts.append(txt(0,-14, panel_label + ("（%）" if metric in SIGNS else ""),16,bold=True))
        parts.append('<g class="axis">')
        ticks, caption = axis_ticks(lo, hi)
        parts.append(txt(w, -14, caption, 12, "#536473", "end"))
        for val, text in ticks:
            parts += [f'<path d="M0 {Y(val):.3f}h{w:g}" stroke="#dfe6eb"/>',
                      txt(-7, Y(val)+4, text,12,"#536473","end")]
        for val, text in axis_ticks(xmin, xmax, integer=True)[0]:
            parts.append(txt(X(val), h+19, text,12,"#536473","middle"))
        if ref is not None:
            parts.append(f'<path d="M0 {Y(ref):.3f}h{w:g}" stroke="#869aaa" stroke-dasharray="2 3"/>')
        parts.extend(['</g>',txt(w/2,h+40,"优化器更新步",12,"#536473","middle"),
                      f'<svg class="plotarea" width="{w}" height="{h}" overflow="hidden">',
                      f'<rect width="{w}" height="{h}" fill="transparent"/>'])
        for series_name, series in overlays:
            for run_index, run in enumerate(runs):
                points = series.get(run, {})
                color = SCHEMES.get(run[0], ("", "#555"))[1]
                size = 2.8 if len(points) < 45 else 1.5
                if category == "tensor" and series_name != metric:
                    size = 1.2
                segment = []
                def flush():
                    if not segment:
                        return
                    parts.append(f'<g class="segment" data-run="{run_index}">')
                    coords = " ".join(f"{X(s):.3f},{Y(v):.3f}" for s,v in segment)
                    opacity = ' stroke-opacity="0"' if category == "tensor" and series_name == metric else ""
                    parts.append(f'<polyline points="{coords}" {styles[run]}{opacity}/>')
                    for s,v in segment:
                        tip = escape(f"{label(run)} · 第 {s} 步 · {series_name} = {v:.12g}")
                        parts.append(f'<circle data-x="{s}" data-y="{v!r}" cx="{X(s):.3f}" cy="{Y(v):.3f}" '
                                     f'r="{size}" fill="{color}"><title>{tip}</title></circle>')
                    parts.append('</g>')
                    segment.clear()
                for step in steps:
                    value = points.get(step)
                    if value is None:
                        flush()
                    else:
                        segment.append((step,value))
                flush()
        parts.append('</svg></g>')
    return "".join(parts) + "</svg>"


GALLERY_JS = r"""
"use strict";
const all = (el, selector) => Array.from(el.querySelectorAll(selector));
const cards = all(document, ".card"), fields = all(document, "#filters select");
const search = document.querySelector("#search"), count = document.querySelector("#count");
const collator = new Intl.Collator("zh-CN", {numeric:true});
for (const field of fields) {
  const values = [...new Set(cards.map(card => card.dataset[field.name]).filter(Boolean))].sort(collator.compare);
  for (const value of values) field.add(new Option(value, value));
  field.addEventListener("change", filterCards);
}
for (const overview of all(document, ".summary-table")) {
  const rows = all(overview, "tbody tr"), selects = all(overview, "select");
  for (const select of selects) {
    const values = [...new Set(rows.map(row=>row.dataset[select.name]))].sort(collator.compare);
    for (const value of values) select.add(new Option(value, value));
    select.addEventListener("change",()=>{
      for (const row of rows) row.hidden=selects.some(s=>s.value && row.dataset[s.name]!==s.value);
    });
  }
}
function filterCards() {
  const words = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  let visible = 0;
  for (const card of cards) {
    const matches = fields.every(f => !f.value || card.dataset[f.name] === f.value)
      && words.every(w => card.dataset.search.toLowerCase().includes(w));
    card.hidden = !matches;
    if (matches) visible++;
  }
  count.textContent = visible + " / " + cards.length + " 张图";
  document.querySelector("#empty").hidden = visible !== 0;
}
search.addEventListener("input", filterCards);
document.querySelector("#clear").onclick = () => {
  fields.forEach(f => f.value = ""); search.value = ""; filterCards();
};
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
       next[3]-next[2] <= Math.max(1e-300,Number.EPSILON*Math.max(Math.abs(next[2]),Math.abs(next[3]))*16)) return;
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
    axis.replaceChildren(lines);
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
  return {zoom,reset:()=>paint(original.slice())};
}
function mount(card) {
  if (card.dataset.ready) return;
  card.dataset.ready="1";
  const mount=card.querySelector(".drawing");
  mount.append(card.querySelector("template").content.cloneNode(true));
  for (const legend of all(mount,".legend")) {
    function toggle() {
      const on=legend.getAttribute("aria-pressed")!=="true";
      legend.setAttribute("aria-pressed",String(on)); legend.setAttribute("opacity",on ? 1 : .4);
      for(const seg of all(mount,'.segment[data-run="'+legend.dataset.run+'"]')) {
        seg.setAttribute("visibility",on ? "visible" : "hidden");
      }
    }
    legend.addEventListener("click",toggle);
    legend.addEventListener("keydown",ev=>{
      if(ev.key==="Enter" || ev.key===" ") { ev.preventDefault(); toggle(); }
    });
  }
  const panels=all(mount,".panel").map(interactive);
  const status=card.querySelector(".zoom-status");
  card.querySelector(".tools").addEventListener("click",evt=>{
    const action=evt.target.closest("button")?.value;
    if(!action) return;
    if(action==="download") {
      const blob=new Blob([new XMLSerializer().serializeToString(mount.querySelector("svg"))],{type:"image/svg+xml;charset=utf-8"});
      const url=URL.createObjectURL(blob), link=document.createElement("a");
      link.href=url; link.download=card.dataset.file; link.click();
      setTimeout(()=>URL.revokeObjectURL(url),1000); return;
    }
    panels.forEach(p => action==="reset" ? p.reset() : p.zoom(action==="in" ? .65 : 1/.65));
    status.textContent=action==="reset" ? "已复位" : action==="in" ? "已放大" : "已缩小";
  });
}
for(const card of cards) {
  card.addEventListener("toggle",()=>{if(card.open) mount(card);});
  if(card.open) mount(card);
}
filterCards();
"""


def write_component_table(stream, rows, *, tensors=False):
    if not rows:
        return
    labels = ("种子","运行","模块族","GEMM","样本范围","更新步","有效采样步数","累计坐标数",
              *ERRORS,"加权E[Δ]",*SIGNS)
    title, ident = "组件整体 · 全部采样步", "overview"
    description = "每行合并一个候选格式在指定投影与方向上的采样坐标。方差留存率使用合并后的两组方差。"
    filters = [("scheme","候选格式"), ("module","投影"), ("op","GEMM 方向"), ("population","样本范围")]
    if tensors:
        title, ident = "张量指标 · 最终汇总", "tensor-overview"
        description = "累计 β 保留方向，负值步占比按参考能量大于零的步数计算。dA/dX 为输入梯度。"
        labels = ("种子", "运行", "层号", "专家号", "模块族", "GEMM", "张量组件", "样本范围",
                  "首次覆盖步", "末次观测步", "累计坐标数", "样本加权累计E[Δ]", "累计β",
                  "负值步数", "有效步数", "负值步占比", "累计正交误差", "累计总误差")
        filters += [("role","张量组件"), ("layer","层号"), ("expert","专家号")]
    stream.write(f'<details id="{ident}" class="summary-table"><summary><strong>{title}</strong></summary>'
                 f'<p>{description}</p><div class="overview-filters">')
    for key, label in filters:
        stream.write(f'<label>{label}<select name="{key}"><option value="">全部</option></select></label>')
    stream.write('</div><div class="scroll"><table><thead><tr>')
    for k in labels:
        title = {"模块族":"投影","更新步":"截至步","运行":"候选格式"}.get(k,k)
        stream.write(f'<th>{title}{"（%）" if k in (*SIGNS, "负值步占比") else ""}</th>')
    stream.write('</tr></thead><tbody>')
    for r in rows:
        _, (scheme, _) = trace(r)
        fmt = SCHEMES.get(scheme, (scheme,))[0]
        mod = "总体" if r.get("汇总层级") in ("总体","方向") or r["模块族"] == "全部" else r["模块族"]
        op = COMBINED if r["GEMM"] == "全部" else r["GEMM"]
        attrs = {"scheme":fmt,"module":mod,"op":op,"population":r["样本范围"]}
        values = {"运行":fmt, "模块族":mod, "GEMM":op}
        if tensors:
            layer = "跨层" if r["层号"] is None else str(r["层号"])
            expert = "合并" if r["专家号"] is None else str(r["专家号"])
            attrs.update(role=r["张量组件"], layer=layer, expert=expert)
            values.update(层号=layer, 专家号=expert)
        stream.write('<tr '+ " ".join(f'data-{k}="{escape(str(v),quote=True)}"' for k,v in attrs.items())+'>')
        for k in labels:
            value = values.get(k, r[k])
            full = "" if value is None else str(value)
            if k in (*SIGNS, "负值步占比") and value is not None:
                value *= 100
                full = str(value)
            display = "—" if value is None else (f"{value:.7g}" if isinstance(value,float) else str(value))
            stream.write(f'<td title="{escape(full,quote=True)}">{escape(display)}</td>')
        stream.write('</tr>')
    stream.write('</tbody></table></div></details>')


def write_gallery(path, images, overview=(), tensors=()):
    fields = (("kind", "指标"), ("context", "轨迹"), ("module", "投影"), ("op", "GEMM 方向"),
              ("layer", "层号"), ("expert", "专家号"), ("role", "张量组件"), ("population", "样本范围"), ("seed", "种子"))
    with path.open("w", encoding="utf-8") as stream:
        stream.write('''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OLMoE SFT 指标图册</title>
<style>[hidden]{display:none!important}*{box-sizing:border-box}body{margin:0 auto;padding:28px 20px 60px;max-width:1220px;color:#193344;background:#f5f8fa;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:27px;margin:0 0 .4rem}p{margin:0 0 1rem}#filters,details{background:white;border:1px solid #d6e1e5;border-radius:8px}#filters{padding:12px;display:flex;align-items:end;flex-wrap:wrap;gap:9px;margin:.8rem 0}label{display:grid;gap:3px;color:#435864;font-size:13px}select,input,button{font:inherit;color:#173a4b;border:1px solid #acc2cb;background:white;padding:6px 9px;border-radius:5px}button,select,summary{cursor:pointer}button:hover,button:focus-visible{background:#e6f3f3}label:first-child{flex:1 1 180px}#count{display:block;margin:14px 0;font-variant-numeric:tabular-nums}details{margin:8px 0}summary{padding:12px 16px;color:#1d3848}summary span{color:#446575;padding-left:.7em;font-size:.9em}.tools{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;padding:0 16px 6px}.zoom-status{font-size:13px;color:#486973}.drawing svg:not(.plotarea){display:block;width:100%;height:auto}.legend{cursor:pointer}.plotarea{cursor:crosshair;touch-action:none;user-select:none}.summary-table p,.summary-table .overview-filters{margin:6px 16px 12px}.overview-filters{display:flex;flex-wrap:wrap;gap:10px}.scroll{overflow:auto;max-height:65vh}.scroll table{font-size:13px;white-space:nowrap;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}.scroll th,.scroll td{padding:5px 9px;text-align:right;border-bottom:1px solid #dce6eb}.scroll th{position:sticky;top:0;background:#edf3f6}button:focus-visible,input:focus-visible,summary:focus-visible,select:focus-visible{outline:2px solid #137588}#empty{color:#5d676b}</style></head>
<body><h1>OLMoE SFT 指标图册</h1><p>拖框放大单个子图，Shift 拖动平移，Ctrl + 滚轮缩放，双击复位。点击图例切换格式，悬停在采样点上查看原值。</p>
<div id="filters" role="search"><label>搜索<input id="search" type="search" placeholder="例如 up_proj dW" autocomplete="off"></label>''')
        for name, label in fields:
            stream.write(f'<label>{label}<select name="{name}"><option value="">全部</option></select></label>')
        stream.write('<button type="button" id="clear">清除筛选</button></div><output id="count" aria-live="polite"></output>'
                     '<p id="empty" hidden>没有符合条件的图。可调整筛选或搜索词。</p><main>')
        write_component_table(stream, tensors, tensors=True)
        write_component_table(stream, overview)
        for key, sub, name, svg, metrics in images:
            seed, ctx, mod, op, population, cat = key
            parts = mod.split(" · ")
            layer = next((s[2:] for s in parts if s.startswith("层 ")), "")
            expert = next((s[3:] for s in parts if s.startswith("专家 ")), "")
            module = next((s for s in parts if "_proj" in s), mod)
            role = next((s[3:] for s in parts if s.startswith("张量 ")), "")
            if role and "_proj" not in module:
                module = "全部投影"
            attrs = dict(role=role, kind=TITLES[cat], context=ctx, population=population, module=module, op=op, layer=layer, expert=expert,
                         seed=str(seed), file=name, search=f"{TITLES[cat]} {sub} {metrics}")
            attr = " ".join(f'data-{k}="{escape(v, quote=True)}"' for k,v in attrs.items())
            opened = " open" if cat == "valid" and ctx == LOCAL else ""
            stream.write(f'<details class="card" {attr}{opened}><summary><strong>{escape(TITLES[cat])}</strong>'
                         f'<span>{escape(sub)}</span></summary><div class="tools">'
                         '<button value="in">放大</button><button value="out">缩小</button><button value="reset">复位</button>'
                         '<button value="download">下载当前 SVG</button><output class="zoom-status" aria-live="polite"></output>'
                         f'</div><div class="drawing"></div><template>{svg}</template></details>')
        stream.write('</main><script>' + GALLERY_JS + '</script></body></html>')


def publish(root, out, components=True, point_experts=False):
    overview, tensors = [], []
    src = root / "diagnostics.xlsx"
    if src.is_file():
        book = load_workbook(src, read_only=True, data_only=True)
        try:
            groups = collect(book, components, point_experts)
            overview = list(read_rows(book, "组件整体"))
            tensors = list(read_rows(book, "张量指标_汇总"))
        finally:
            book.close()
    else:
        src = root / "summary.csv"
        if not src.is_file():
            raise SystemExit(f"{root} 中缺少 diagnostics.xlsx 或 summary.csv")
        groups = read_summary(src)
    order = {k:i for i,k in enumerate(TITLES)}
    def sort_key(item):
        seed, ctx, mod, op, population, cat = item
        return seed, mod != "总体", mod, ctx != LOCAL, op != "", op, order[cat], population != ALL_PAIRS
    out.mkdir(parents=True, exist_ok=True)
    images = []
    for key in sorted(groups, key=sort_key):
        seed, ctx, mod, op, population, cat = key
        subtitle = f"seed {seed}  ·  {ctx}  ·  {mod}" + (f"  ·  {op}" if op else "")
        if population:
            subtitle += f"  ·  {population}"
        svg = drawing(TITLES[cat], subtitle, NOTES[cat], groups[key], cat)
        if svg is None:
            continue
        # A unique ordinal keeps filenames portable even when two scope labels are similar.
        fields = [f"{len(images)+1:03d}", str(seed), "shadow" if ctx==SHADOW else "own",
                  "overall" if mod=="总体" else mod, op, population, cat]
        name = "_".join(re.sub(r"[^\w.-]", "_", s) for s in fields if s) + ".svg"
        (out / name).write_text(svg + "\n", encoding="utf-8")
        images.append((key, subtitle, name, svg, " ".join(groups[key])))
    if not images:
        raise SystemExit(f"{src} 中没有可绘制的有限观测值")
    write_gallery(out / "index.html", images, overview, tensors)
    print(f"图册：{out / 'index.html'}，共 {len(images)} 张独立 SVG")
    return len(images)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="包含 diagnostics.xlsx 的 SFT seed 目录")
    ap.add_argument("--out", required=True, type=Path, help="输出图册目录")
    ap.add_argument("--components", action=argparse.BooleanOptionalAction, default=True,
                    help="默认绘制各模块及其方向的图；--no-components 只绘制常规汇总曲线")
    ap.add_argument("--point-experts", action="store_true", help="加绘每个采样层内各专家的独立 E[Δ] 曲线")
    args = ap.parse_args()
    publish(args.root, args.out, args.components, args.point_experts)
