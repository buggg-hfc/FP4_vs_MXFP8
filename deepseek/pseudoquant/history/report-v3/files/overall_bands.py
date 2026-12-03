"""Merge segmented operator-output charts without reloading BF16 captures."""
import math
from statistics import median


SCALE_LABELS = ("(0,0.1)", "[0.1,0.5)", "[0.5,1)", "[1,2)", "[2,4)", "[4,8)", "[8,+∞)")
RANK_LABELS = ("0–10%", "10–30%", "30–50%", "50–70%", "70–100%")
SIGNS = {"same_direction_shrink":"同号缩小", "same_direction_equal":"同号相等",
         "same_direction_expand":"同号放大", "zeroed":"非零归零", "sign_flip":"符号翻转"}

# output_key: (operation, original_chart_key, denominator_chart_key)
SCALE_RULES = {
    "segment_abs_mean": ("mean", "segment_abs_mean", "segment_count"),
    "segment_signed_mean": ("mean", "segment_signed_mean", "segment_count"),
    "segment_count": ("count", "segment_count", "segment_count"),
    "tensor_median_segment_rel_l2": ("median", "segment_rel_l2", "segment_count"),
    "tensor_median_segment_kl": ("median", "segment_kl", "segment_count"),
}
RANK_RULES = {
    "rank_band_mae": ("mean", "rank_band_mae", "rank_band_count"),
    "rank_band_signed_mean": ("mean", "rank_band_signed_mean", "rank_band_count"),
    "rank_band_ulp_mean": ("mean", "rank_band_ulp_mean", "rank_band_count"),
    "rank_band_relative_mae": ("mean", "rank_band_relative_mae", "rank_band_ref_nonzero_count"),
    "rank_band_error_sum": ("sum", "rank_band_error_sum", "rank_band_count"),
    "tensor_median_rank_band_variance_retention": ("median", "rank_band_variance_retention", "rank_band_count"),
}
for name in ("count", "ref_nonzero_count", "ref_zero_count", "ref_zero_est_nonzero_count",
             *(sign+"_count" for sign in SIGNS)):
    key = "rank_band_" + name
    RANK_RULES[key] = ("count", key, "rank_band_count")
for sign in SIGNS:
    RANK_RULES["rank_band_"+sign+"_rate"] = ("rate", "rank_band_"+sign+"_count", "rank_band_ref_nonzero_count")


def _def(label, note):
    return {"label": label, "note": note}


SCALE_NOTE = "每条张量先用自身参考尺度分段，参考为零的坐标排除。相同幅值段汇总各位置的全部有效元素。"
RANK_NOTE = "每条张量按其采样参考值的绝对值排名。相同百分比段汇总各位置的样本，排名中包含参考零值。"
MEDIAN_NOTE = "每个有定义的张量分段贡献一个值，再跨张量等权取中位数。"
BAND_DEFINITIONS = {
    "segment_count": _def("分段元素数", SCALE_NOTE),
    "segment_abs_mean": _def("分段平均绝对误差 MAE", SCALE_NOTE),
    "segment_signed_mean": _def("分段有符号误差均值", SCALE_NOTE),
    "tensor_median_segment_rel_l2": _def("分段相对 L2（张量中位数）", MEDIAN_NOTE),
    "tensor_median_segment_kl": _def("分段 KL（张量中位数）", MEDIAN_NOTE),
    "rank_band_count": _def("分段样本数", RANK_NOTE),
    "rank_band_mae": _def("分段样本 MAE", RANK_NOTE),
    "rank_band_signed_mean": _def("分段样本有符号误差均值", RANK_NOTE),
    "rank_band_error_sum": _def("分段样本有符号误差总和", RANK_NOTE),
    "rank_band_relative_mae": _def("分段样本平均相对误差", "按各百分比段内非零参考样本数加权。"),
    "rank_band_ulp_mean": _def("分段样本平均 BF16 ULP 误差", RANK_NOTE),
    "tensor_median_rank_band_variance_retention": _def("分段方差留存率（张量中位数）", MEDIAN_NOTE),
    "rank_band_ref_zero_count": _def("参考为零的样本数", RANK_NOTE),
    "rank_band_ref_nonzero_count": _def("参考非零的样本数", RANK_NOTE),
    "rank_band_ref_zero_est_nonzero_count": _def("参考零值变为非零的样本数", RANK_NOTE),
}
for sign, title in SIGNS.items():
    BAND_DEFINITIONS["rank_band_"+sign+"_count"] = _def(title+"样本数", RANK_NOTE)
    BAND_DEFINITIONS["rank_band_"+sign+"_rate"] = _def(title+"样本占比", "分母为该百分比段内的非零参考样本数。")


class _Family:
    def __init__(self, labels, rules, count_key):
        self.labels, self.rules, self.count_key = labels, rules, count_key
        self.sources = {src for _,src,_ in rules.values()} | {den for _,_,den in rules.values()}
        self.width = len(labels)
        self.records = self.contributing = 0
        self.sums = {key:[0]*self.width for key in rules}
        self.weights = {key:[0]*self.width for key in rules}
        self.medians = {key:[[] for _ in labels] for key,(op,_,_) in rules.items() if op == "median"}
        self.missing = {key:[False]*self.width for key in rules}
        self.support = {key:[0]*self.width for key in rules}

    def add(self, charts):
        self.records += 1
        if not charts or self.count_key not in charts:
            return
        data = {}
        for name in self.sources:
            if name not in charts:
                continue
            chart = charts[name]
            if tuple(chart["labels"]) != self.labels or len(chart["y"]) != self.width:
                raise ValueError(f"分段字段 {name} 的标签或箱数与回放定义不符")
            values = chart["y"]
            if any(v is not None and (not isinstance(v,(float,int)) or not math.isfinite(v)) for v in values):
                raise ValueError(f"分段字段 {name} 包含无效数值")
            if name.endswith("_count") and any(v is None or int(v)!=v or v<0 for v in values):
                raise ValueError(f"分段字段 {name} 包含无效计数")
            data[name] = values
        self.contributing += 1
        for i, n in enumerate(data[self.count_key]):
            if not n:
                continue
            for key, (op, src, den) in self.rules.items():
                if den not in data:
                    self.missing[key][i] = True
                    continue
                weight = data[den][i]
                if weight == 0:
                    continue
                if src not in data:
                    self.missing[key][i] = True
                    continue
                val = data[src][i]
                if val is None:
                    # A constant reference band has no defined variance retention.
                    if op != "median":
                        self.missing[key][i] = True
                    continue
                self.support[key][i] += 1
                if op == "median":
                    self.medians[key][i].append(val)
                else:
                    self.sums[key][i] += val * weight if op == "mean" else val
                    if op in ("mean", "rate"):
                        self.weights[key][i] += weight

    def merge(self, other):
        self.records += other.records
        self.contributing += other.contributing
        for key in self.rules:
            for i in range(self.width):
                self.sums[key][i] += other.sums[key][i]
                self.weights[key][i] += other.weights[key][i]
                self.support[key][i] += other.support[key][i]
                self.missing[key][i] |= other.missing[key][i]
        for key, bins in self.medians.items():
            for target, source in zip(bins, other.medians[key]):
                target.extend(source)

    def finish(self):
        metrics = {}
        for key, (op, _, _) in self.rules.items():
            result = []
            for i in range(self.width):
                if self.contributing == 0 or self.contributing != self.records or self.missing[key][i]:
                    value = None
                elif op == "median":
                    values = self.medians[key][i]
                    value = median(values) if values else None
                elif op in ("mean", "rate"):
                    den = self.weights[key][i]
                    value = self.sums[key][i]/den if den else None
                else:
                    value = self.sums[key][i]
                result.append(value)
            metrics[key] = result
        return dict(labels=list(self.labels), metrics=metrics, records=self.records,
                    contributing_records=self.contributing, metric_support=self.support)


class Bands:
    """Accumulate each saved single-step pair exactly once within a selected group."""
    def __init__(self):
        self.scale = _Family(SCALE_LABELS, SCALE_RULES, "segment_count")
        self.rank = _Family(RANK_LABELS, RANK_RULES, "rank_band_count")

    def add(self, charts):
        self.scale.add(charts)
        self.rank.add(charts)

    def merge(self, other):
        """Include every record in another group, retaining its original bin weights and samples."""
        self.scale.merge(other.scale)
        self.rank.merge(other.rank)

    def finish(self):
        return {"scale":self.scale.finish(), "rank":self.rank.finish()}
