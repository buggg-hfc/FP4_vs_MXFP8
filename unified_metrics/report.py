"""Write the two experiment tables and an offline gallery from pooled BF16 statistics."""
import csv
import json
import math
import tempfile
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from .stats import BAND_LABELS, METRIC_KEYS


SCHEMES = {
    "mxfp8_train": ("MXFP8", "#256c86"),
    "hif4_thr_3mm": ("HiF4 3MM", "#9c4b24"),
    "nvint4_dy_ts_ue5m3_3mm": ("NVINT4 3MM", "#497549"),
    "nvfp4_dy_ts_ue5m3_3mm": ("NVFP4 3MM", "#7256a0"),
}
GROUPS = {"overall": "总体", "Y": "前向 Y", "dW": "权重梯度 dW", "dA": "输入梯度 dA"}
LABELS = {
    "ulp_geomean": "ULP 几何均值（仅正误差）", "relative_mae": "相对误差均值", "mae": "绝对误差均值",
    "variance_retention": "方差留存率", "alpha": "信号保留系数 α",
    "orthogonal_relative_l2": "正交相对 L2 误差", "sign_flip_rate": "异号率",
    "zeroed_rate": "置零率", "same_direction_expand_rate": "同号放大率",
    "same_direction_shrink_rate": "同号缩小率", "same_direction_equal_rate": "同号相等率",
}
PERCENT = {"relative_mae", "variance_retention", "orthogonal_relative_l2",
           "sign_flip_rate", "zeroed_rate", "same_direction_expand_rate",
           "same_direction_shrink_rate", "same_direction_equal_rate"}
# Values at exact BF16 agreement, when the metric has a defined denominator.
# Positive-only ULP has no observations at exact agreement.
BF16_REFERENCE = {
    "variance_retention": 1, "alpha": 1, "same_direction_equal_rate": 1,
    "relative_mae": 0, "mae": 0, "orthogonal_relative_l2": 0, "sign_flip_rate": 0,
    "zeroed_rate": 0, "same_direction_expand_rate": 0, "same_direction_shrink_rate": 0,
}
REFERENCE_COLOR = "#7a3e79"
TEMPORAL = {"mean": "均值", "max": "最大值", "min": "最小值", "rms": "RMS", "std": "标准差"}
CURVES = {"train_loss": "训练 Loss", "train_ce": "训练 CE", "train_ppl": "训练 PPL",
          "validation_loss": "验证 Loss", "validation_ce": "验证 Loss（交叉熵 CE）", "validation_ppl": "验证 PPL",
          "weight_hist_kl": "权重直方图 KL", "next_token_kl": "下一 token 预测 KL"}
COLUMNS = ("experiment", "trajectory", "seed", "boundary", "component", "group", "band", "scheme",
           "status", "observations", "total_count", "paired_finite_count", "ref_nonzero_count", "ulp_positive_count", "ulp_zero_count",
           *METRIC_KEYS)
HEADINGS = dict(experiment="实验", trajectory="训练轨迹", seed="种子", boundary="比较边界",
                component="组件", group="方向", band="dW 参考幅值排名段", scheme="量化方案",
                status="覆盖", observations="观测张量数", total_count="坐标总数", paired_finite_count="有效配对数",
                ref_nonzero_count="非零参考数", ulp_positive_count="正 ULP 误差数", ulp_zero_count="零 ULP 误差数", **LABELS)


def _id(component):
    return "全部组件" if component == "all" else str(component)


def _scheme_label(key):
    return SCHEMES.get(key, ("BF16" if key == "bf16" else key, "#46566a"))


def _number(value, percent=False, digits=5):
    if value is None:
        return "—"
    v = value * 100 if percent else value
    if not math.isfinite(v):
        raise ValueError(f"图表遇到非有限值 {value}")
    return format(v, f".{digits}g") + ("%" if percent else "")


def _text(x, y, label, size=14, anchor="start", color="#203240", bold=False):
    weight = ' font-weight="650"' if bold else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}"{weight}>{escape(str(label))}</text>')


def _svg(path, title, subtitle, height, marks):
    prefix = (f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{height}" '
              f'viewBox="0 0 820 {height}" role="img" aria-labelledby="title desc">'
              f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>'
              '<style>text{font-family:"DejaVu Sans","Noto Sans CJK SC","Microsoft YaHei",'
              'sans-serif;font-variant-numeric:tabular-nums}</style>'
              '<rect width="100%" height="100%" fill="white"/>')
    # Keep the complete identifying text accessible even for long filesystem/model labels.
    path.write_text(prefix + _text(24, 34, title, 23, bold=True)
                    + _text(24, 59, subtitle if len(subtitle) <= 86 else subtitle[:85] + "…",
                            12, color="#4b6070") + "".join(marks) + "</svg>\n", encoding="utf-8")


def _extent(values, include_zero):
    lo, hi = min(values), max(values)
    if include_zero:
        lo, hi = min(0.0, lo), max(0.0, hi)
    if lo == hi:
        if lo == 0:
            return (0.0, 1.0)
        pad = abs(lo) * 0.1
        return lo - pad, hi + pad
    return lo, hi


def _bars(path, title, subtitle, by_scheme, metric):
    values = [row[metric] for row in by_scheme.values() if row.get(metric) is not None]
    if len(set(values)) < 2:
        lo, hi = _extent(values or [0], True)
    else:
        smallest, largest = min(values), max(values)
        pad = max((largest - smallest) / 8, 4 * math.ulp(max(abs(smallest), abs(largest))))
        lo, hi = smallest - pad, largest + pad
        if smallest >= 0:
            lo = max(0.0, lo)
        if largest <= 0:
            hi = min(0.0, hi)
        if metric.endswith("_rate"):
            hi = min(1.0, hi)
    reference = BF16_REFERENCE.get(metric) if values else None
    left, right = 160, 660
    break_x = None
    if reference is not None:
        # Extend slightly for a nearby reference. Give a distant one its own tick across a break.
        if lo - (hi - lo) / 4 <= reference <= hi + (hi - lo) / 4:
            lo, hi = min(lo, reference), max(hi, reference)
        elif reference < lo:
            break_x, left = left, left + 66
        else:
            break_x, right = right, right - 66
    bar_origin = min(max(0.0, lo), hi)
    def x(v):
        return left + (v - lo) / (hi - lo) * (right - left)
    marks = []
    percent = metric in PERCENT
    ticks = [lo, *(lo + (hi - lo) * (i / 4) for i in (1, 2, 3)), hi]
    # Use enough precision to distinguish both nearby tick labels and nearby scheme values.
    for digits in range(5, 18):
        if all(len({_number(v, percent, digits) for v in group}) == len(set(group))
               for group in (ticks, values)):
            break
    ticks = list(dict.fromkeys(ticks))
    for tick in ticks:
        pos = x(tick)
        marks += [f'<path d="M{pos:.2f} 81v174" stroke="#d7dfe3"/>',
                  _text(pos, 277, _number(tick, percent, digits), 12 if digits <= 13 else 10, "middle", "#526a74")]
    origin = x(bar_origin)
    marks.append(f'<path d="M{origin:.2f} 81v174" stroke="#697e87"/>')
    for i, (scheme, (label, color)) in enumerate(SCHEMES.items()):
        y = 101 + 44 * i
        value = by_scheme[scheme].get(metric)
        marks += [_text(24, y + 6, label, 15)]
        if value is not None:
            x0, x1 = sorted((origin, x(value)))
            if x0 == x1:
                marks.append(f'<circle cx="{x0:.2f}" cy="{y}" r="3" fill="{color}"/>')
            else:
                marks.append(f'<rect x="{x0:.2f}" y="{y-10}" width="{x1-x0:.2f}" '
                             f'height="20" fill="{color}"/>')
        marks.append(_text(793, y + 6, _number(value, percent, digits), 15 if digits <= 11 else 11, "end"))
    if reference is not None:
        pos = x(reference) if break_x is None else break_x
        placement = "axis" if break_x is None else "break"
        label = "BF16 基线 " + _number(reference, percent)
        marks.append(f'<g role="group" aria-label="{label}" data-baseline="{reference}" data-placement="{placement}">')
        marks.append(f'<path d="M{pos:.2f} 81v174" stroke="{REFERENCE_COLOR}" stroke-width="2" stroke-dasharray="6 4"/>')
        marks.append(_text(pos, 76, label, 12, "start" if pos < (left + right) / 2 else "end", REFERENCE_COLOR))
        if break_x is not None:
            mid = (break_x + (left if reference < lo else right)) / 2
            marks.append(f'<path d="M{mid-6:.1f} 258l6 -11m0 11l6 -11" stroke="#526a74" fill="none" stroke-width="2"/>')
            marks.append(_text(break_x, 277, "断轴", 12, "start" if reference < lo else "end", "#526a74"))
        marks.append("</g>")
    if bar_origin != 0:
        label = _number(bar_origin, percent, digits)
        marks.append(_text(left, 304, f"横轴局部放大，柱形起点为 {label}", 13, color="#526a74"))
    _svg(path, title, subtitle, 320 if bar_origin != 0 else 297, marks)


def _lines(path, title, subtitle, series, *, compare_bf16=False, reference_zero=False):
    order = ("bf16", *SCHEMES)
    shown = {s: series[s] for s in dict.fromkeys((*order, *series)) if series.get(s)}
    steps = sorted({step for points in shown.values() for step in points})
    if not steps:
        return False
    xmin, xmax = steps[0], steps[-1]
    left, right = 104, 772
    def x(step):
        return (left + right) / 2 if xmin == xmax else left + (step-xmin)/(xmax-xmin)*(right-left)
    marks = []
    for i, scheme in enumerate(shown):
        label, color = _scheme_label(scheme)
        legend_x = 24 + 147*i
        marks += [f'<path d="M{legend_x} 88h16" stroke="{color}" stroke-width="3"/>',
                  _text(legend_x+22, 92, label, 13)]
    def axes_and_points(traces, top, bottom, include_zero=False, reference_zero=False):
        ymin, ymax = _extent([v for points in traces.values() for v in points.values()], include_zero)
        panel_bottom = bottom
        reference_at = None
        if reference_zero:
            gap = max(ymin, -ymax, 0)
            if gap <= (ymax-ymin) / 4:
                ymin, ymax = min(0.0, ymin), max(0.0, ymax)
            else:
                # Place a distant zero beyond an axis break. Keep the full height for the data range.
                panel_bottom += 48
                if ymin > 0:
                    reference_at, cut = panel_bottom, bottom + 24
                else:
                    reference_at, cut = top, top + 24
                    top, bottom = top + 48, panel_bottom
                marks.extend([f'<path d="M{left-4} {cut+1}l8 -6m-8 12l8 -6" fill="none" stroke="#526a74"/>',
                              _text(left-12, cut+5, "纵轴断开", 12, "end", "#526a74"),
                              _text(left-9, reference_at+4, "0", 12, "end")])
        def y(value):
            return bottom - (value-ymin)/(ymax-ymin)*(bottom-top)
        for i in range(5):
            value = ymin + (ymax-ymin)*i/4
            pos = y(value)
            marks.extend([f'<path d="M{left} {pos:.2f}H{right}" stroke="#d7dfe3"/>',
                          _text(left-9, pos+4, _number(value), 12, "end")])
        if include_zero:
            marks.append(f'<path d="M{left} {y(0):.2f}H{right}" stroke="#86979e"/>')
        for scheme, points in traces.items():
            label, color = _scheme_label(scheme)
            coords = " ".join(f"{x(step):.2f},{y(points[step]):.2f}" for step in sorted(points))
            marks.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            for step, value in points.items():
                marks.append(f'<circle cx="{x(step):.2f}" cy="{y(value):.2f}" r="3" fill="{color}">'
                             f'<title>{escape(label)} · step {step} · {value:.12g}</title></circle>')
        if reference_zero:
            placement = "break" if reference_at is not None else "axis"
            level = y(0) if reference_at is None else reference_at
            marks.extend([f'<g data-baseline="0" data-placement="{placement}"><title>BF16 理想基线 0</title>',
                          f'<path d="M{left} {level:.2f}H{right}" fill="none" stroke="{REFERENCE_COLOR}" '
                          'stroke-width="2" stroke-dasharray="6 4"/>',
                          f'<path d="M24 112h24" stroke="{REFERENCE_COLOR}" stroke-width="2" stroke-dasharray="6 4"/>',
                          _text(55, 116, "BF16 理想基线 0", 13, color=REFERENCE_COLOR), '</g>'])
        return panel_bottom

    top = 140 if reference_zero else 116
    bottom = axes_and_points(shown, top, top+194, reference_zero=reference_zero)
    baseline = shown.get("bf16", {}) if compare_bf16 else {}
    differences = {scheme: {step: v - baseline[step] for step, v in points.items() if step in baseline}
                   for scheme, points in shown.items() if scheme != "bf16"}
    differences = {scheme: points for scheme, points in differences.items() if points}
    if differences:
        marks.append(_text(24, bottom + 38, "方案 − BF16（同一步，同单位）", 15, bold=True))
        axes_and_points(differences, bottom+57, bottom+177, include_zero=True)
        bottom += 177
    ticks = {steps[round(i*(len(steps)-1)/4)] for i in range(5)}
    for step in sorted(ticks):
        marks.append(_text(x(step), bottom+22, step, 12, "middle"))
    marks.append(_text(right, bottom+47, "采样步 / step", 12, "end"))
    _svg(path, title, subtitle, bottom+60, marks)
    return True


def _table(rows, groups, bands, context):
    index = {}
    for row in rows:
        key = row.get("component", "all"), row["group"], row["band"], row["scheme"]
        if key[1] not in groups or key[2] not in bands or key[3] not in SCHEMES:
            raise ValueError(f"未知报告维度 {key}")
        if key in index:
            raise ValueError(f"同一归约组重复出现 {key}")
        index[key] = row
    components = context.get("report_components") or sorted({key[0] for key in index},
                                                             key=lambda k: (k != "all", k))
    base = {key: context.get(key) for key in ("experiment", "trajectory", "seed")}
    base["boundary"] = "applied_bf16"
    result = []
    for component in components or ["all"]:
        for group in groups:
            for band in bands:
                for scheme in SCHEMES:
                    key = component, group, band, scheme
                    source = index.get(key)
                    selected = context.get("filters", {}).get("scheme")
                    status = ("已统计" if source is not None else
                              "未选方案" if selected is not None and scheme not in selected else "无记录")
                    if source is not None and not source.get("paired_finite_count"):
                        status = "无有效坐标"
                    result.append({**(source or {}), **base, "component": component, "group": group,
                                   "band": band, "scheme": scheme, "status": status})
    return result


def _tables(folder, tables):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    workbook.remove(workbook.active)
    for filename, sheet, table in tables:
        with (folder / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(table)
        ws = workbook.create_sheet(sheet)
        ws.append([HEADINGS[key] for key in COLUMNS])
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="204C5A")
            cell.font = Font(bold=True, color="FFFFFF")
        for row_index, row in enumerate(table, 2):
            display = dict(row, component=_id(row["component"]), group=GROUPS[row["group"]],
                           band="全幅值" if row["band"] == "all" else row["band"])
            ws.append([display.get(key) for key in COLUMNS])
            for col_index, key in enumerate(COLUMNS, 1):
                cell = ws.cell(row_index, col_index)
                if key in PERCENT:
                    cell.number_format = "0.0000%"
                if cell.data_type == "f":  # Context labels are text even when prefixed with '='.
                    cell.data_type = "s"
        ws.freeze_panes = "F2"
        ws.auto_filter.ref = ws.dimensions
        for i, key in enumerate(COLUMNS, 1):
            ws.column_dimensions[get_column_letter(i)].width = {
                "experiment": 24, "trajectory": 18, "component": 26, "scheme": 29,
            }.get(key, max(14, len(HEADINGS[key]) * 2 + 3))
    workbook.save(folder / "operator_metrics.xlsx")


def _series_point(series, scheme, step, value):
    if value is None:
        return
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"曲线中存在非有限观测 {scheme} / {step}")
    if step in series[scheme]:
        raise ValueError(f"同一方案及步数出现重复的曲线观测 {scheme} / {step}")
    series[scheme][step] = value


def _curves(temporal, curves):
    # A missing sample changes the coordinate prefix. Only connect prefix-compatible histories.
    by_component = defaultdict(dict)
    for row in temporal:
        prefix = tuple(int(s) for s in row["sampled_steps"])
        if not prefix or prefix[-1] != row["step"] or tuple(sorted(set(prefix))) != prefix:
            raise ValueError(f"dW 累计前缀无效 {prefix}")
        key = row.get("component", "all")
        group = by_component[key].setdefault(prefix, {})
        if row["scheme"] in group:
            raise ValueError(f"同一累计前缀重复出现 {key} / {prefix} / {row['scheme']}")
        group[row["scheme"]] = row
    for component, prefixes in sorted(by_component.items()):
        nonterminal = {p[:i] for p in prefixes for i in range(1, len(p))}
        for prefix in sorted(set(prefixes) - nonterminal):
            for metric, name in TEMPORAL.items():
                series = defaultdict(dict)
                for i, step in enumerate(prefix, 1):
                    for scheme, row in prefixes.get(prefix[:i], {}).items():
                        _series_point(series, scheme, step, row.get(metric))
                yield ("dW 时间和", component, f"dW 逐坐标误差时间和 · {name}",
                       "采样前缀 " + ", ".join(map(str, prefix)), series)

    models = defaultdict(lambda: defaultdict(dict))
    for row in curves:
        metric = row["metric"]
        if metric not in CURVES:
            raise ValueError(f"不支持的训练或 KL 曲线 {metric}")
        key = tuple(row.get(k) for k in ("experiment", "trajectory", "seed", "scope")) + (metric,)
        _series_point(models[key], row["scheme"], row["step"], row["value"])
    for (experiment, trajectory, seed, scope, metric), series in models.items():
        details = " · ".join(str(v) for v in (experiment, trajectory, f"seed {seed}" if seed is not None else None,
                                               scope) if v is not None and v != "")
        kind = "KL" if metric in ("weight_hist_kl", "next_token_kl") else "训练 / 验证"
        yield kind, "整模型", CURVES[metric], details, series


def _gallery(folder, cards, context, tables):
    names = ("类别", "组件", "方向 / 分段", "指标")
    filters = []
    for i, name in enumerate(names):
        choices = dict.fromkeys(card[i] for card in cards if card[i])
        options = "".join(f'<option>{escape(str(v))}</option>' for v in choices)
        filters.append(f'<label>{name}<select multiple size="4" data-filter="{i}">{options}</select></label>')
    heading = "BF16 写回后算子数值误差" if tables else "实验指标曲线"
    context_text = json.dumps(context, ensure_ascii=False, indent=2, default=str)
    with (folder / "index.html").open("w", encoding="utf-8") as stream:
        stream.write('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>''' + heading + '''</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f5f7f6;color:#1c313c;font:16px/1.5 system-ui,sans-serif}
main{max-width:1520px;margin:auto;padding:24px}h1{font-size:clamp(1.5rem,3vw,2.3rem);margin:0 0 .5em}
a{color:#185c74}nav,form{display:flex;flex-wrap:wrap;gap:18px;align-items:end;margin:14px 0}
label{font-size:.85rem}select{display:block;min-width:150px;max-width:100%;border:1px solid #bdcbd0;background:white}
button{padding:6px 10px}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr));gap:14px}
figure{margin:0;min-width:0;border:1px solid #d2dddf;border-radius:5px;background:white;overflow:hidden}
figure img{display:block;width:100%;height:auto}figure[hidden]{display:none}
figcaption,details{font-size:.82rem;padding:4px 12px 8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}
small{color:#4b6070}</style><main><h1>''' + heading + '''</h1>
''')
        if tables:
            stream.write('<nav><a href="operator_metrics.xlsx">两张指标表 · Excel</a>'
                         '<a href="operator_metrics.csv">算子指标 CSV</a>'
                         '<a href="dw_bands.csv">dW 幅值分段 CSV</a></nav>')
        stream.write('<details><summary>实验与筛选范围</summary><pre>' + escape(context_text) + '</pre></details>')
        stream.write('<form>' + "".join(filters) + '<button type="reset">清除筛选</button></form>'
                     '<small>每项可多选。未选择时显示全部，图中的 — 表示指标无值。</small>'
                     '<p aria-live="polite" id="count"></p><section id="cards">')
        for kind, component, group, metric, title, subtitle, rel in cards:
            attrs = " ".join(f'data-key{i}="{escape(str(v), quote=True)}"'
                             for i, v in enumerate((kind, component, group, metric)))
            text = escape(title, quote=True)
            stream.write(f'<figure {attrs}><a href="{quote(rel)}"><img loading="lazy" src="{quote(rel)}" '
                         f'alt="{text}"></a><figcaption>{escape(subtitle)}</figcaption></figure>')
        stream.write('''</section></main><script>
const fields=[...document.querySelectorAll('[data-filter]')],cards=[...document.querySelectorAll('figure')];
function refresh(){
 const chosen=fields.map(f=>new Set([...f.selectedOptions].map(o=>o.value)));
 let n=0;for(const c of cards){c.hidden=!chosen.every((s,i)=>!s.size||s.has(c.dataset['key'+i]));if(!c.hidden)n++;}
 document.getElementById('count').textContent=n+' / '+cards.length+' 张图';
}
document.querySelector('form').addEventListener('change',refresh);
document.querySelector('form').addEventListener('reset',()=>setTimeout(refresh,0));refresh();
</script></html>''')


def build_report(operator_rows, band_rows, temporal_rows, curve_rows, destination, *, context=None):
    """Publish a complete offline report into a new or empty directory."""
    context = dict(context or {})
    operator_rows, band_rows = list(operator_rows), list(band_rows)
    components = {row.get("component", "all") for row in operator_rows + band_rows} or {"all"}
    context["report_components"] = sorted(components, key=lambda c: (c != "all", c))
    tables = []
    if operator_rows or band_rows:
        operators = _table(operator_rows, GROUPS, ("all",), context)
        bands = _table(band_rows, ("dW",), BAND_LABELS, context)
        tables = [("operator_metrics.csv", "算子数值误差", operators), ("dw_bands.csv", "dW幅值分段", bands)]
    dest = Path(destination).expanduser().absolute()
    if dest.is_symlink() or dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError(f"请为报告指定新目录或空目录，目标已有文件 {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "report"
        figures = folder / "figures"
        figures.mkdir(parents=True)
        if tables:
            _tables(folder, tables)
        source_values = [str(context[k]) for k in ("experiment", "trajectory") if context.get(k)]
        if context.get("seed") is not None:
            source_values.append(f"seed {context['seed']}")
        source = " · ".join(source_values)
        cards = []
        for _, _, rows in tables:
            indexed = defaultdict(dict)
            for row in rows:
                indexed[row["component"], row["group"], row["band"]][row["scheme"]] = row
            for index, ((component, group, band), by_scheme) in enumerate(indexed.items(), 1):
                category = "算子数值误差" if band == "all" else "dW 幅值分段"
                group_label = GROUPS[group] if band == "all" else "dW " + band
                section = figures / (("operator" if band == "all" else "bands") + f"-{index:03d}")
                section.mkdir()
                for metric in METRIC_KEYS:
                    title = group_label + " · " + LABELS[metric]
                    subtitle = " · ".join(v for v in (source, _id(component), "BF16 写回后") if v)
                    path = section / f"{metric}.svg"
                    _bars(path, title, subtitle, by_scheme, metric)
                    cards.append((category, _id(component), group_label, LABELS[metric], title,
                                  subtitle, path.relative_to(folder).as_posix()))
        for i, (kind, component, title, detail, series) in enumerate(_curves(temporal_rows, curve_rows), 1):
            path = figures / f"curve-{i:04d}.svg"
            subtitle = " · ".join(v for v in (source, _id(component), detail) if v)
            if _lines(path, title, subtitle, series, compare_bf16=kind == "训练 / 验证",
                      reference_zero=kind in ("dW 时间和", "KL")):
                cards.append((kind, _id(component), "dW" if kind == "dW 时间和" else "",
                              title, title, subtitle, path.relative_to(folder).as_posix()))
        if not cards:
            raise ValueError("当前筛选范围没有可用的指标或曲线")
        _gallery(folder, cards, context, tables)
        # Same filesystem: a parallel report writer can never publish half a gallery.
        if dest.is_dir() and not any(dest.iterdir()):
            dest.rmdir()
        folder.rename(dest)
    return dest
