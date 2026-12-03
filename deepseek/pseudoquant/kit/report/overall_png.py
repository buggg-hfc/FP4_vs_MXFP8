"""Export overall operator and accumulated dW metrics to static PNG figures."""
from collections import defaultdict
import math
from pathlib import Path
import re


_PAIR_METRICS = (
    "mae", "rmse", "rel_l2", "ulp_mean", "signed_mean", "signed_std",
    "variance_retention", "hist_kl", "location_median_abs_p999",
)
_TEMPORAL_METRICS = (
    "temporal_sum_mean", "temporal_sum_rms", "temporal_sum_std",
    "temporal_sum_min", "temporal_sum_max",
)
_BAND_METRICS = (
    "segment_abs_mean", "segment_signed_mean", "tensor_median_segment_rel_l2",
    "tensor_median_segment_kl", "rank_band_mae", "rank_band_ulp_mean",
)
_STYLES = {
    "mxfp8_train": ("MXFP8 train", "#176f87", "o", "-"),
    "hif4_thr_3mm": ("HiF4 thr · 3MM", "#b65d13", "s", "--"),
    "nvint4_dy_ts_ue5m3_3mm": ("NVINT4 · 3MM", "#76548e", "^", "-."),
    "nvfp4_dy_ts_ue5m3_3mm": ("NVFP4 · 3MM", "#297547", "D", ":"),
}
_EN_LABELS = {
    "mae": "Mean absolute error", "rmse": "Root mean squared error",
    "rel_l2": "Relative L2 error", "ulp_mean": "Mean BF16 ULP error",
    "signed_mean": "Mean signed error", "signed_std": "Signed error standard deviation",
    "variance_retention": "Variance retention ratio", "hist_kl": "Histogram KL divergence",
    "temporal_sum_mean": "Accumulated signed error · mean",
    "temporal_sum_rms": "Accumulated signed error · RMS",
    "temporal_sum_std": "Accumulated signed error · standard deviation",
    "temporal_sum_min": "Accumulated signed error · minimum",
    "temporal_sum_max": "Accumulated signed error · maximum",
    "segment_abs_mean": "Mean absolute error in each magnitude band",
    "segment_signed_mean": "Mean signed error in each magnitude band",
    "tensor_median_segment_rel_l2": "Within-band relative L2 · median across tensors",
    "tensor_median_segment_kl": "Within-band KL divergence · median across tensors",
    "tensor_median_rank_band_variance_retention": "Within-band variance retention · median across tensors",
    "rank_band_mae": "Mean absolute error in each sampled rank band",
    "rank_band_ulp_mean": "Mean BF16 ULP error in each sampled rank band",
}
_DIRECTIONS = {"fwd": "Forward · Y", "dgrad": "Input gradient · dX", "wgrad": "Weight gradient · dW",
               "all": "Combined outputs · Y, dX and dW"}
_BOUNDARIES = {"raw_gemm": "FP32 GEMM output", "applied_bf16": "BF16-rounded output"}


def _en_label(metric):
    if metric.startswith("location_median_"):
        key = metric.removeprefix("location_median_")
        return "Median across tensors of " + key.replace("_", " ").replace("p999", "P99.9")
    return _EN_LABELS.get(metric, metric.replace("_", " "))


def _component_key(value):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_]+", value):
        raise ValueError(f"Unsupported path component {value!r}")
    return value


def _draw(table, metric, destination, direction, boundary, kind, definitions, cjk):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import ScalarFormatter

    steps = sorted({step for series in table.values() for step in series})
    schemes = [name for name in _STYLES if name in table] + sorted(table.keys() - _STYLES.keys())
    figure = Figure(figsize=(8.3, 4.9), dpi=135, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    figure.subplots_adjust(left=.14, right=.96, top=.77, bottom=.21)
    for scheme in schemes:
        label, color, marker, line = _STYLES.get(scheme, (scheme, None, "o", "-"))
        values = [table[scheme].get(step, math.nan) for step in steps]
        ax.plot(steps, values, label=label, color=color, marker=marker, linestyle=line,
                markersize=6, linewidth=2.1, markeredgewidth=.8, markeredgecolor="white")
    if cjk:
        title = definitions.get(metric, {}).get("label") or _en_label(metric)
        direction_label = {"fwd":"前向 Y", "dgrad":"输入梯度 dX", "wgrad":"权重梯度 dW", "all":"合并算子输出 Y、dX、dW"}.get(direction, direction)
        boundary_label = {"raw_gemm":"FP32 矩阵乘输出","applied_bf16":"BF16 舍入后"}.get(boundary,boundary)
        subtitle = " · ".join(("全部组件", direction_label, boundary_label))
        xlabel = "累计至采样步" if kind == "temporal" else "采样步"
    else:
        title = _en_label(metric)
        subtitle = "  /  ".join(("All components", _DIRECTIONS.get(direction, direction),
                                 _BOUNDARIES.get(boundary,boundary)))
        xlabel = "Prefix ending at captured step" if kind == "temporal" else "Captured step"
    figure.text(.14, .93, title, fontsize=16, fontweight="bold", va="center", color="#192e35")
    figure.text(.14, .857, subtitle, fontsize=10.5, color="#4c646c")
    ax.set_xlabel(xlabel, fontsize=10, color="#415b62", labelpad=5)
    ax.set_xticks(steps)
    formatter = ScalarFormatter(useOffset=False, useMathText=True)
    formatter.set_powerlimits((-3, 4))
    ax.yaxis.set_major_formatter(formatter)
    ax.grid(axis="y", alpha=.28, linewidth=.7, color="#80979d")
    for key in ("top", "right"):
        ax.spines[key].set_visible(False)
    for key in ("left", "bottom"):
        ax.spines[key].set_color("#adbec3")
    ax.tick_params(colors="#38515b", length=3)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=min(4, len(schemes)),
              fontsize=8.5, frameon=False)
    _save_png(figure, canvas, destination)


def _save_png(figure, canvas, destination):
    # Write beside the destination then replace. Preserve earlier plots on error.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        canvas.print_png(str(tmp_path))
        tmp_path.replace(destination)
    finally:
        tmp_path.unlink(missing_ok=True)
        figure.clear()


def _fonts():
    from matplotlib import font_manager
    allowed_fonts = ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei")
    available = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((face for face in allowed_fonts if face in available), None)
    return cjk, {"font.family": [cjk, "DejaVu Sans"] if cjk else ["DejaVu Sans"], "axes.unicode_minus": False}


def _requested_metrics(metrics, definitions):
    if metrics == "all":
        return set(definitions)
    elif isinstance(metrics, str):
        return {v.strip() for v in metrics.split(",") if v.strip()}
    return set(metrics) if metrics is not None else None


def write_pngs(folder, rows, definitions, *, metrics=None):
    """Write usable all-component curves; metrics is None, 'all', or a collection of keys."""
    from matplotlib import rc_context
    folder = Path(folder)
    requested = _requested_metrics(metrics, definitions)
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        # The HTML shows the separate cross-step pool; a trend uses only observed steps.
        if row["component"] != "全部组件" or row["step"] == "all":
            continue
        kind = _component_key(row["kind"])
        if kind not in {"pair", "temporal"}:
            continue
        direction, boundary = (_component_key(row[key]) for key in ("direction", "boundary"))
        fallback = _TEMPORAL_METRICS if kind == "temporal" else _PAIR_METRICS
        for metric in fallback if requested is None else requested:
            value = row["metrics"].get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            group = groups[(kind, direction, boundary, _component_key(metric))]
            series = group[row["run"]]
            step = int(row["step"])
            if step in series:
                raise ValueError(f"Duplicate overall point {(kind, direction, boundary, metric, row['run'], step)}")
            series[step] = value
    cjk, rc = _fonts()
    with rc_context(rc):
        for (kind, direction, boundary, metric), table in sorted(groups.items()):
            destination = folder / kind / direction / boundary / (metric + ".png")
            destination.parent.mkdir(parents=True, exist_ok=True)
            _draw(table, metric, destination, direction, boundary, kind, definitions, cjk)
    return len(groups)


def _draw_bands(rows, labels, family, metric, destination, direction, boundary, definitions, cjk):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    schemes = [s for s in _STYLES if s in rows] + sorted(rows.keys() - _STYLES.keys())
    figure = Figure(figsize=(11.4, 5), dpi=135, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2.15]})
    figure.subplots_adjust(left=.09, right=.975, top=.72, bottom=.25, wspace=.27)
    if cjk:
        title = definitions[metric]["label"]
        direction_label = {"fwd":"前向 Y", "dgrad":"输入梯度 dX", "wgrad":"权重梯度 dW", "all":"合并算子输出 Y、dX、dW"}.get(direction,direction)
        boundary_label = {"raw_gemm":"FP32 矩阵乘输出","applied_bf16":"BF16 舍入后"}.get(boundary,boundary)
        subtitle = f"全部组件 · 合并已采集步 · {direction_label} · {boundary_label}"
        x_label = "参考绝对值 / 张量参考尺度" if family == "scale" else "各张量内参考绝对值的采样排名"
        panels = ["最小两段", "全部分段"]
        empty = "无有效值"
    else:
        title = _en_label(metric)
        subtitle = "  /  ".join(("All components", "All captured steps", _DIRECTIONS[direction], _BOUNDARIES[boundary]))
        x_label = "|reference| / tensor scale" if family == "scale" else "Sampled |reference| rank within each tensor"
        panels = ["Smallest two bands", "All bands"]
        empty = "No finite values"
    figure.text(.09,.934,title,fontsize=16,fontweight="bold",va="center",color="#192e35")
    figure.text(.09,.86,subtitle,fontsize=10.5,color="#4c646c")
    for ax, panel, panel_labels in zip(axes, panels, (labels[:2], labels)):
        data_seen = False
        for j, scheme in enumerate(schemes):
            label, color, marker, _ = _STYLES.get(scheme, (scheme, None, "o", "-"))
            offset = ((j+.5)/len(schemes) - .5) * .5
            vals = rows[scheme][:len(panel_labels)]
            data_seen |= any(math.isfinite(v) for v in vals)
            ax.plot([i+offset for i in range(len(panel_labels))], vals,
                    linestyle="none", marker=marker, markersize=6, color=color, label=label)
        ax.set_xticks(range(len(panel_labels)), panel_labels)
        ax.set_xlim(-.52, len(panel_labels)-.48)
        ax.set_title(panel, loc="left", color="#38515b", fontsize=10, pad=9)
        ax.set_xlabel(x_label, fontsize=9, color="#415b62", labelpad=8)
        ax.tick_params(axis="both", labelsize=8, length=3, colors="#38515b")
        if data_seen:
            fmt = ScalarFormatter(useOffset=False, useMathText=True)
            fmt.set_powerlimits((-3,4))
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=metric.endswith("_count")))
            ax.grid(axis="y", color="#80979d", alpha=.28, linewidth=.7)
        else:
            ax.set_yticks([])
            ax.text(.5,.5,empty,transform=ax.transAxes,ha="center",color="#63777f")
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
        for side in ("left","bottom"):
            ax.spines[side].set_color("#adbec3")
    handles, names = axes[1].get_legend_handles_labels()
    figure.legend(handles,names,loc="lower center",bbox_to_anchor=(.5,.035),ncol=min(4,len(names)),
                  fontsize=9,frameon=False)
    _save_png(figure,canvas,destination)


def write_band_pngs(folder, band_rows, band_definitions, *, metrics=None):
    """Export all-component pooled-step magnitude- and rank-band comparisons."""
    from matplotlib import rc_context

    requested = _requested_metrics(metrics,band_definitions)
    groups, axes = {}, {}
    for row in band_rows:
        if row["component"] != "全部组件" or row["step"] != "all":
            continue
        direction, boundary = (_component_key(row[k]) for k in ("direction","boundary"))
        for family, bands in row["bands"].items():
            for metric in (_BAND_METRICS if requested is None else requested):
                series = bands["metrics"].get(metric)
                if not series or not any(isinstance(v,(int,float)) and math.isfinite(v) for v in series):
                    continue
                key = direction,boundary,_component_key(family),_component_key(metric)
                labels = tuple(bands["labels"])
                if len(series) != len(labels) or labels != axes.setdefault(key,labels):
                    raise ValueError(f"Inconsistent band labels for {key}")
                table = groups.setdefault(key,{})
                if row["run"] in table:
                    raise ValueError(f"Duplicate band series for {key}, {row['run']}")
                table[row["run"]] = [v if v is not None else math.nan for v in series]
    cjk,rc = _fonts()
    with rc_context(rc):
        for key, table in sorted(groups.items()):
            direction,boundary,family,metric = key
            path = Path(folder)/"small_values"/direction/boundary/family/(metric+".png")
            path.parent.mkdir(parents=True,exist_ok=True)
            _draw_bands(table,axes[key],family,metric,path,direction,boundary,band_definitions,cjk)
    return len(groups)
