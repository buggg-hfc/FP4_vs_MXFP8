#!/usr/bin/env python3
"""从 OLMoE SFT diagnostics.xlsx 绘制中文图。依赖 openpyxl；--components 加绘各模块。"""
import argparse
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
FONT = "'Noto Sans CJK SC','Microsoft YaHei','PingFang SC',sans-serif"
LOCAL = "各格式自身训练轨迹"
SHADOW = "BF16 共同输入回放"
TITLES = {
    "train": "训练损失与困惑度", "valid": "同格式验证", "delta": "同条件验证 CE 差",
    "perf": "训练吞吐与学习率", "err": "算子误差", "bias": "有符号误差",
    "sign": "符号五分类", "kl": "与 BF16 的 KL 散度", "band": "小值分段均值",
}
NOTES = {
    "train": "训练 CE 按回答和 EOS 的有效预测 token 加权。", "valid": "训练与验证使用相同格式；PPL = exp(CE)。",
    "delta": "候选 CE 减 BF16 CE，负值表示候选更低。由同训练条件的 KL 配对确认基线，再对齐验证集、步数和 token 数。",
    "perf": "吞吐按每秒监督 token 计。", "err": "算子误差对比相同局部操作数的 BF16 GEMM；方差留存率的参考值为 1。",
    "bias": "Δ = 候选 − BF16。累积值按已采样坐标总数加权。",
    "sign": "五类互斥，以参考值非零的采样坐标为分母。各子图独立缩放纵轴。",
    "kl": "KL(BF16 ∥ 候选)。权重使用直方图；下一个 token 的 KL 只在总体层级绘制。",
    "band": "前向和 dX，按每次 GEMM 的 |BF16 参考值| 独立划分百分位。",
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


def collect(book, components):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    coverage = {(r["种子"], r["运行"]): r for r in read_rows(book, "运行覆盖")}
    fingerprints = {key: r["验证集SHA256"] for key, r in coverage.items()}

    def add(row, cat, cols, module="总体", direction="", panel_suffix="", renames=None):
        context, run = trace(row)
        group = groups[(int(row["种子"]), context, module, direction, cat)]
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

    kl_pairs = {(r["种子"], r["运行"], r["基线运行"]) for r in read_rows(book, "KL_逐步")
                if r["层级或权重族"] == "总体" and r["状态"] == "已匹配"}
    valid = [r for r in read_rows(book, "验证_逐步") if r["推理格式"] == r["训练格式"]]
    baselines = defaultdict(dict)
    def pairing_key(r):
        return (r["种子"], fingerprints.get((r["种子"], r["运行"])), r["更新步"], r["验证token"])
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
            if (r["种子"], r["运行"], base) in kl_pairs:
                add(dict(r, **{"Δ验证CE": r["验证CE"] - value}), "delta", ("Δ验证CE",))

    for tab, category, cols in (("误差_逐步", "err", ERRORS), ("符号_逐步", "sign", SIGNS),
                               ("偏差_累积", "bias", ("累计E[Δ]",)),
                               ("GEMM分类_逐步", "err", ERRORS)):
        for r in read_rows(book, tab):
            if tab == "偏差_累积" and r["幅值百分位"] != "全部":
                continue
            scope = r["汇总层级"]
            if scope not in ("总体", "方向") and not components:
                continue
            module = "总体" if scope in ("总体", "方向") else r["模块族"]
            op = r["GEMM"] if scope in ("方向", "模块族×方向") else ""
            if op and op not in OP_NAMES:
                continue
            add(r, category, cols, module, op)
            if category == "err":
                add(r, "bias", ("逐步E[Δ]",), module, op)
                if op:
                    add(r, "sign", SIGNS, module, op)

    for r in read_rows(book, "小值分段_逐步"):
        if r["汇总层级"] == "总体" or (components and r["汇总层级"] == "模块族"):
            module = "总体" if r["汇总层级"] == "总体" else r["模块族"]
            add(r, "band", ("绝对误差均值", "逐步E[Δ]"), module, panel_suffix=" · " + r["幅值百分位"])
    for r in read_rows(book, "KL_逐步"):
        module = r["层级或权重族"]
        if module == "总体":
            cols = ("权重直方图KL", "下一个token KL")
        elif components:
            cols = ("权重直方图KL",)
        else:
            continue
        if r["状态"] != "已匹配":
            r = dict(r)
            for col in cols:
                r[col] = None
        add(r, "kl", cols, module)
    return groups


def number(value):
    if value == 0:
        return "0"
    return f"{value:.4g}" if 1e-3 <= abs(value) < 1e5 else f"{value:.2e}"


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
    columns, width = (1, 950) if len(panels) == 1 else (2, 1100)
    legcols = 3 if any(duplicates[k] > 1 for k in duplicates) else 5
    start = 120 + 24 * math.ceil(len(runs) / legcols)
    cell_w, cell_h = (width - 56) / columns, 222
    height = start + math.ceil(len(panels) / columns) * cell_h + 36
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
        parts += [f'<path d="M{x:.1f} {y-4:.1f}h22" {styles[run]}/>', txt(x+29, y, label(run), 14)]
    steps = sorted({s for series in panels.values() for points in series.values() for s in points})
    minstep, maxstep = steps[0], steps[-1]
    for i, (metric, series) in enumerate(panels.items()):
        left, top = 106 + i % columns * cell_w, start + i // columns * cell_h + 29
        w, h = cell_w - 110, 137
        values = [v for points in series.values() for v in points.values() if v is not None]
        ref = 1 if metric == "方差留存率" else (0 if category in ("bias", "delta") or "E[Δ]" in metric else None)
        lo, hi = limits(values, ref)
        X = lambda s: left + (w/2 if minstep == maxstep else w*(s-minstep)/(maxstep-minstep))
        Y = lambda v: top + h - (v-lo)*h/(hi-lo)
        parts.append(txt(left, top-11, metric + ("（%）" if metric in SIGNS else ""), 16, bold=True))
        for j in range(4):
            val = lo + (hi-lo)*j/3
            y = Y(val)
            parts += [f'<path d="M{left:.1f} {y:.2f}h{w:.1f}" stroke="#dfe6eb"/>',
                      txt(left-8, y+4, number(val), 11, "#536473", "end")]
        tick_x = sorted({steps[round(j*(len(steps)-1)/min(4,max(1,len(steps)-1)))]
                         for j in range(min(4,len(steps)-1)+1)})
        for step in tick_x:
            parts.append(txt(X(step), top+h+18, step, 11, "#536473", "middle"))
        parts.append(txt(left+w/2, top+h+40, "优化器更新步", 12, "#536473", "middle"))
        if ref is not None:
            parts.append(f'<path d="M{left:.1f} {Y(ref):.2f}h{w:.1f}" stroke="#9b9b9b" stroke-dasharray="2 3"/>')
        for run in runs:
            points = series.get(run, {})
            strokes, path, dots = [], [], []
            for step in steps:
                value = points.get(step)
                if value is None:
                    if path:
                        strokes.append(path)
                        path = []
                    continue
                x, y = X(step), Y(value)
                path.append(f'{x:.2f},{y:.2f}')
                color = SCHEMES.get(run[0], ("", "#555"))[1]
                size = 2.4 if len(points) < 45 else 1.2
                tip = escape(f"{label(run)} · 第 {step} 步 · {metric} = {value:.8g}")
                dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size}" fill="{color}"><title>{tip}</title></circle>')
            if path:
                strokes.append(path)
            parts.extend(f'<polyline points="{" ".join(line)}" {styles[run]}/>' for line in strokes if len(line)>1)
            parts.extend(dots)
    return "".join(parts) + "</svg>"


def publish(root, out, components):
    src = root / "diagnostics.xlsx"
    if not src.is_file():
        raise SystemExit(f"找不到 {src}，请先生成 SFT 报表")
    book = load_workbook(src, read_only=True, data_only=True)
    try:
        groups = collect(book, components)
    finally:
        book.close()
    order = {k:i for i,k in enumerate(TITLES)}
    def sort_key(item):
        seed, ctx, mod, op, cat = item
        return seed, mod != "总体", mod, ctx != LOCAL, op != "", op, order[cat]
    out.mkdir(parents=True, exist_ok=True)
    images = []
    for key in sorted(groups, key=sort_key):
        seed, ctx, mod, op, cat = key
        subtitle = f"seed {seed}  ·  {ctx}  ·  {mod}" + (f"  ·  {op}" if op else "")
        svg = drawing(TITLES[cat], subtitle, NOTES[cat], groups[key], cat)
        if svg is None:
            continue
        # A unique ordinal keeps filenames portable even when two scope labels are similar.
        fields = [f"{len(images)+1:03d}", str(seed), "shadow" if ctx==SHADOW else "own",
                  "overall" if mod=="总体" else mod, op, cat]
        name = "_".join(re.sub(r"[^\w.-]", "_", s) for s in fields if s) + ".svg"
        (out / name).write_text(svg + "\n", encoding="utf-8")
        images.append((TITLES[cat], subtitle, name, svg, mod, ctx))
    if not images:
        raise SystemExit(f"{src} 中没有可绘制的有限观测值")
    with (out / "index.html").open("w", encoding="utf-8") as stream:
        stream.write(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OLMoE SFT 指标图册</title><style>body{{margin:2rem auto;padding:0 1rem;max-width:1150px;font-family:{FONT};color:#193344}}details{{background:#fafcfd;border:1px solid #dce4e9;margin:.7rem 0}}summary{{cursor:pointer;padding:1rem}}a{{color:#126286}}svg{{display:block;width:100%;height:auto}}.export{{display:inline-block;margin:0 1rem .8rem}}</style><h1>OLMoE SFT 指标图册</h1>
<p>选择图表展开；悬停在采样点上可以查看数值。每个图表提供独立 SVG。表内空值保留为空缺。</p>''')
        for title, subtitle, name, svg, mod, ctx in images:
            opened = " open" if mod=="总体" and ctx==LOCAL and title in (TITLES["valid"], TITLES["delta"]) else ""
            stream.write(f'<details{opened}><summary>{escape(title)} · {escape(subtitle)}</summary>{svg}'
                         f'<a class="export" href="{escape(name)}" download>下载 SVG</a></details>\n')
        stream.write('</html>\n')
    print(f"图册：{out / 'index.html'}，共 {len(images)} 张独立 SVG")
    return len(images)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="包含 diagnostics.xlsx 的 SFT seed 目录")
    ap.add_argument("--out", required=True, type=Path, help="输出图册目录")
    ap.add_argument("--components", action="store_true", help="额外按模块族和模块族×GEMM方向分别绘图")
    args = ap.parse_args()
    publish(args.root, args.out, args.components)
