"""Pool sufficient statistics from the optional segmented operator replay."""
from collections import Counter
import math
from statistics import median


LABELS = {
    "scale": ("(0,0.1)", "[0.1,0.5)", "[0.5,1)", "[1,2)", "[2,4)", "[4,8)", "[8,+∞)"),
    "rank": ("0–10%", "10–30%", "30–50%", "50–70%", "70–100%"),
}
PREFIX = {"scale": "segment_full_", "rank": "rank_band_full_"}
COHORT = {
    "scale": "每个位置以自身参考尺度分段，按段合并全部有限且参考非零的配对元素。",
    "rank": "每个位置从有效配对中确定性均匀抽样，按参考绝对值稳定排序并分段，再合并各位置的段内样本。参考零值参与排名。",
}
SIGNS = {
    "same_direction_shrink": "同号缩小", "same_direction_equal": "同号相等",
    "same_direction_expand": "同号放大", "zeroed": "非零归零", "sign_flip": "符号翻转",
}
MEASURES = {"abs": "绝对误差", "rel": "逐元素相对误差", "ulp": "BF16 ULP 误差"}
PCTS = {"p50": 500, "p90": 900, "p99": 990, "p999": 999}
Q_KEYS = tuple(f"{measure}_{pct}" for measure in MEASURES for pct in PCTS)
HIST_WIDTHS = {"hist_sft_ref": 229, "hist_sft_val": 229, "hist_norm_ref": 130,
               "hist_norm_val": 130, **{f"qhist_{m}": 5121 for m in MEASURES}}
SUMS = ("sum_abs", "sum_rel", "sum_ulp", "sum_delta", "ref2", "val2", "delta2")
COUNTS = ("n", "nz", "qn", "rel_qn", "ref_zero_est_nonzero_count", *(s+"_count" for s in SIGNS))
BOUNDS = ("signed_min", "signed_max", "abs_max", "rel_max", "ulp_max")
CAT_N, CAT_ERR, CAT_REL = "样本与零值", "绝对与有符号误差", "相对与 ULP 误差"
CAT_Q, CAT_LOC, CAT_DIST, CAT_SIGN = "分位数区间", "张量采样分位数", "分布与投影", "符号变化"
REGISTRY = {}


def _define(key, title, category, explanation=""):
    REGISTRY[key] = (title, category, explanation)


for key, title in {
    "count":"分段有效配对数", "element_share":"该段占本分组有效分段元素的比例",
    "ref_nonzero_count":"参考非零数", "ref_zero_count":"参考零值数", "ref_zero_rate":"参考零值比例",
    "candidate_zero_count":"方案零值数", "candidate_zero_rate":"方案零值比例",
    "ref_zero_est_zero_count":"参考与方案同时为零数", "ref_zero_est_nonzero_count":"参考零值变为非零数",
    "exact_count":"误差为零数", "exact_rate":"误差为零比例", "quantile_sample_n":"段内分位数抽样量",
    "rel_quantile_sample_n":"段内参考非零分位数抽样量",
}.items():
    _define(key, title, CAT_N)
_define("ref_zero_est_nonzero_rate", "参考零值变为非零的比例", CAT_N, "分母为段内参考零值数。")
for key, title in {
    "error_sum":"有符号误差总和", "signed_mean":"有符号误差均值", "signed_min":"有符号误差最小值",
    "signed_max":"有符号误差最大值", "signed_std":"有符号误差总体标准差", "mae":"平均绝对误差 MAE",
    "abs_sum":"绝对误差总和", "abs_max":"最大绝对误差", "mse":"均方误差 MSE",
    "rmse":"均方根误差 RMSE", "signed_mean_over_rmse":"有符号均值 / RMSE",
    "signed_skewness":"有符号误差总体偏度", "signed_kurtosis":"有符号误差总体峰度",
    "signed_excess_kurtosis":"有符号误差总体超额峰度",
}.items():
    _define(key, title, CAT_ERR, "Δ 按 FP32 计算为方案值减参考值。")
for key, title, note in (
    ("relative_mae", "平均逐元素相对误差", "先求 |Δ| / |参考值|，再对参考非零元素取均值。"),
    ("rel_max", "最大逐元素相对误差", "仅使用参考非零元素。"),
    ("rel_l2", "整体相对 L2", "先合并分段内的误差与参考能量，再计算两者比值的平方根。"),
    ("ulp_mean", "平均 BF16 ULP 误差", "按参考值的 BF16 间距换算绝对误差。"),
    ("ulp_max", "最大 BF16 ULP 误差", "按参考值的 BF16 间距换算绝对误差。"),
):
    _define(key, title, CAT_REL, note)
for key, title in {
    "ref_mean":"参考均值", "candidate_mean":"方案均值", "ref_std":"参考总体标准差",
    "candidate_std":"方案总体标准差", "ref_rms":"参考 RMS", "candidate_rms":"方案 RMS",
    "variance_retention":"方差留存率", "alpha":"信号投影系数 α",
    "orthogonal_relative_l2":"正交误差相对 L2", "corr_ref_delta":"参考值与有符号误差的相关系数",
    "corr_sign_ref_delta":"参考符号与有符号误差的相关系数",
}.items():
    _define(key, title, CAT_DIST, "使用统一分段内所有位置的合并矩计算。")
for hist, label, desc in (
    ("hist_kl", "固定 SFT 分箱", "229 个固定有符号箱，每箱加 0.5。"),
    ("norm_hist_kl", "参考尺度归一化分箱", "各位置先按自身参考尺度归一化，合并 130 箱后每箱加 1e-12。"),
):
    for suffix, direction in (("", "参考 ∥ 方案"), ("_reverse", "方案 ∥ 参考"), ("_jeffreys", "双向和")):
        _define(hist+suffix, f"{label} KL（{direction}）", CAT_DIST, desc+"单位为 nat。")
for sign, label in SIGNS.items():
    _define(sign+"_count", label+"数", CAT_SIGN)
    _define(sign+"_rate", label+"比例", CAT_SIGN, "分母为该段参考非零数。")
for measure, title in MEASURES.items():
    for pct, permille in PCTS.items():
        k = f"{measure}_{pct}"
        label = f"{title} P{permille/10:g}"
        _define(k+"_est", label+"（分箱区间中点估计）", CAT_Q,
                "用合并后的段内误差分箱给出分位数上下界，点估计取两端的算术中点。")
        for suffix, end in (("lo", "下界"), ("hi", "上界")):
            _define(k+"_"+suffix, label+end, CAT_Q,
                    "合并段内误差频数，每个二倍区间均分八箱。对相邻顺序统计量的箱界作线性插值，"
                    "并按观测最大值收紧上界。零值单列。"+("相对误差仅使用参考非零元素。" if measure=="rel" else ""))
        _define("location_median_"+k, label+"（张量采样分位数的中位数）", CAT_LOC,
                "按位置先计算本段样本的线性分位数，再取张量等权中位数。")
    _define(measure+"_max_over_p999_est", f"{title}最大值 / P99.9（按区间中点估计）", CAT_Q,
            "最大值除以 P99.9 分箱区间的算术中点，中点为零时留空。")
    for suffix, end in (("lo", "下界"), ("hi", "上界")):
        _define(measure+"_max_over_p999_"+suffix, f"{title}最大值 / P99.9 {end}", CAT_Q,
                "将最大值除以分位数区间的对应端点。分母为零时留空。")

FULL_BAND_DEFINITIONS = {
    PREFIX[family]+key: {"family": family, "source": "full", "category": category, "label": title,
                         "note": COHORT[family]+explanation}
    for family in LABELS for key, (title, category, explanation) in REGISTRY.items()
}


def _ratio(a, b):
    return a / b if b else None


def _corr(x_ss, delta_ss, cross):
    rho = _ratio(cross, math.sqrt(x_ss)*math.sqrt(delta_ss))
    return min(1., max(-1., rho)) if rho is not None else None


def _count(val):
    if type(val) is not int or val < 0:
        raise ValueError("分段统计包含无效计数")
    return val


def _finite(x):
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("分段统计包含非有限合并量")
    return x


def _kl(a, b, n, width, smoothing):
    if not n:
        return None, None, None
    # Unobserved shared bins have identical mass and contribute zero.
    coordinates = a.keys() | b.keys()
    normalizer = n + width * smoothing
    def divergence(p, q):
        return max(0., math.fsum((p[i]+smoothing) * math.log((p[i]+smoothing)/(q[i]+smoothing))
                                 for i in coordinates) / normalizer)
    f, r = divergence(a,b), divergence(b,a)
    return f, r, f+r


def _quantile_bounds(hist, n, maximum):
    """Bound NumPy's linear empirical quantile, including ranks spanning two bins."""
    if not n:
        return {p: (None,None) for p in PCTS}
    ranks = {p: divmod((n-1)*v, 1000) for p,v in PCTS.items()}
    targets = sorted({i+j for i,rem in ranks.values() for j in range(1+bool(rem))})
    lookup = {}
    seen = cursor = 0
    for code, count in sorted(hist.items()):
        seen += count
        while cursor<len(targets) and targets[cursor]<seen:
            if code == 0:
                lo = hi = 0.
            else:
                octave, offset = divmod(code-1,8)
                step = math.ldexp(1.,octave-323)
                lo, hi = (8+offset)*step, min(maximum,(9+offset)*step)
            # The last order statistic is the supplied exact maximum.
            lookup[targets[cursor]] = (maximum,maximum) if targets[cursor]==n-1 else (lo,hi)
            cursor += 1
        if cursor == len(targets):
            break
    result = {}
    for p,(i,rem) in ranks.items():
        if not rem:
            result[p] = lookup[i]
        else:
            result[p] = tuple(a+(b-a)*(rem/1000) for a,b in zip(lookup[i],lookup[i+1]))
    return result


class _Bin:
    def __init__(self):
        self.counts = Counter()
        self.sums = Counter()
        self.extremes = {}
        self.mean = [0.]*4
        self.m2 = [0.]*4
        self.cross = [0.]*2
        self.m3 = self.m4 = 0.
        self.alpha = self.orth2 = 0.
        self.hist = {name: Counter() for name in HIST_WIDTHS}
        self.samples = {key: [] for key in Q_KEYS}
        self.nonempty = self.nonzero = self.with_ref_zero = 0

    @classmethod
    def from_record(cls, row):
        out = cls()
        out.counts.update({k:_count(row[k]) for k in COUNTS})
        c = out.counts
        n, nz = c["n"], c["nz"]
        if (nz>n or c["ref_zero_est_nonzero_count"]>n-nz or c["qn"]>n or c["rel_qn"]>min(nz,c["qn"])
                or sum(c[k+"_count"] for k in SIGNS)!=nz):
            raise ValueError("分段统计的样本数与分母不符")
        out.nonempty, out.nonzero, out.with_ref_zero = int(n>0), int(nz>0), int(n>nz)
        out.sums.update({k:_finite(row[k]) for k in SUMS})
        out.mean = list(map(_finite,row["mean"]))
        out.m2 = list(map(_finite,row["m2"]))
        out.cross = list(map(_finite,row["cross"]))
        if (len(out.mean),len(out.m2),len(out.cross))!=(4,4,2) or min(out.m2)<0:
            raise ValueError("分段统计的中心矩无效")
        out.m3, out.m4 = _finite(row["signed_delta_m3"]), _finite(row["signed_delta_m4"])
        if min(out.sums[k] for k in ("ref2","val2","delta2"))<0 or out.m4 < 0:
            raise ValueError("分段统计中平方和或四阶矩为负")
        out.alpha = _finite(row["proj_alpha"]) if out.sums["ref2"] else 0.
        out.orth2 = _finite(row["orth2"]) if out.sums["ref2"] else out.sums["val2"]
        for k in BOUNDS:
            if (nz if k=="rel_max" else n):
                out.extremes[k] = _finite(row[k])
        for name, width in HIST_WIDTHS.items():
            counts = out.hist[name]
            for i,v in row[name]:
                if type(i) is not int or i<0 or i>=width or i in counts:
                    raise ValueError(f"{name} 分箱编号无效或重复")
                counts[i] = _count(v)
            if sum(counts.values())!=(nz if name=="qhist_rel" else n):
                raise ValueError(f"{name} 分箱计数未覆盖有效元素")
        for key in Q_KEYS:
            if c["rel_qn" if key.startswith("rel_") else "qn"]:
                out.samples[key].append(_finite(row["quantiles"][key]))
        return out

    def merge(self, b):
        a_n, b_n = self.counts["n"], b.counts["n"]
        if not b_n:
            return
        n = a_n+b_n
        shifts = [y-x for x,y in zip(self.mean,b.mean)]
        w = b_n/n
        mix = a_n*w
        # Combine the unnormalised centered sums before changing the second moments.
        d, m2a, m2b = shifts[2], self.m2[2], b.m2[2]
        a = a_n/n
        self.m4 += (b.m4 + d**4*mix*(a*a-a*w+w*w) + 6*d*d*(a*a*m2b+w*w*m2a)
                    + 4*d*(a*b.m3-w*self.m3))
        self.m3 += b.m3 + d**3*mix*(a-w) + 3*d*(a*m2b-w*m2a)
        for i,j in enumerate((0,3)):
            self.cross[i] += b.cross[i]+shifts[j]*d*mix
        for i,shift in enumerate(shifts):
            self.m2[i] += b.m2[i]+shift**2*mix
            self.mean[i] += shift*w
        r2, r2b = self.sums["ref2"], b.sums["ref2"]
        self.orth2 += b.orth2
        if r2b:
            energy_fraction = r2b/(r2+r2b)
            diff = b.alpha-self.alpha
            self.orth2 += diff**2*(r2*energy_fraction)
            self.alpha += diff*energy_fraction
        self.sums.update(b.sums)
        self.counts.update(b.counts)
        self.nonempty += b.nonempty
        self.nonzero += b.nonzero
        self.with_ref_zero += b.with_ref_zero
        for k, val in b.extremes.items():
            choose = min if k=="signed_min" else max
            self.extremes[k] = choose(val,self.extremes.get(k,val))
        for key in self.hist:
            self.hist[key].update(b.hist[key])
        for key in self.samples:
            self.samples[key].extend(b.samples[key])

    def result(self, total):
        c, s, e = self.counts, self.sums, self.extremes
        n, nz, z = c["n"], c["nz"], c["n"]-c["nz"]
        from_zero = c["ref_zero_est_nonzero_count"]
        both_zero = z-from_zero
        candidate_zero = both_zero+c["zeroed_count"]
        exact = self.hist["qhist_abs"][0]
        rms = math.sqrt(s["delta2"]/n) if n else None
        skew = kurt = None
        if n and self.m2[2]>0:
            variance = self.m2[2]/n
            skew = (self.m3/n) / (variance*math.sqrt(variance))
            kurt = (self.m4/n) / variance**2
        r = dict(count=n, element_share=_ratio(n,total), ref_nonzero_count=nz, ref_zero_count=z,
                 ref_zero_rate=_ratio(z,n), ref_zero_est_zero_count=both_zero, ref_zero_est_nonzero_count=from_zero,
                 ref_zero_est_nonzero_rate=_ratio(from_zero,z), candidate_zero_count=candidate_zero,
                 candidate_zero_rate=_ratio(candidate_zero,n), exact_count=exact, exact_rate=_ratio(exact,n),
                 quantile_sample_n=c["qn"], rel_quantile_sample_n=c["rel_qn"], signed_skewness=skew,
                 signed_kurtosis=kurt, signed_excess_kurtosis=kurt-3 if kurt is not None else None,
                 error_sum=s["sum_delta"] if n else None, abs_sum=s["sum_abs"] if n else None,
                 signed_mean=self.mean[2] if n else None, signed_std=math.sqrt(self.m2[2]/n) if n else None,
                 mae=_ratio(s["sum_abs"],n), mse=_ratio(s["delta2"],n), rmse=rms,
                 signed_mean_over_rmse=_ratio(self.mean[2],rms), relative_mae=_ratio(s["sum_rel"],nz),
                 ulp_mean=_ratio(s["sum_ulp"],n), rel_l2=math.sqrt(s["delta2"]/s["ref2"]) if s["ref2"] else None,
                 variance_retention=_ratio(self.m2[1],self.m2[0]), alpha=self.alpha if s["ref2"] else None,
                 orthogonal_relative_l2=math.sqrt(self.orth2/s["ref2"]) if s["ref2"] else None,
                 corr_ref_delta=_corr(self.m2[0],self.m2[2],self.cross[0]),
                 corr_sign_ref_delta=_corr(self.m2[3],self.m2[2],self.cross[1]))
        for i, (name,energy) in enumerate((("ref","ref2"),("candidate","val2"))):
            r[name+"_mean"] = self.mean[i] if n else None
            r[name+"_std"] = math.sqrt(self.m2[i]/n) if n else None
            r[name+"_rms"] = math.sqrt(s[energy]/n) if n else None
        r.update({k:e.get(k) for k in BOUNDS})
        for sign in SIGNS:
            k = sign+"_count"
            r[k], r[sign+"_rate"] = c[k], _ratio(c[k],nz)
        for name,prefix,width,smoothing in (("hist_kl","hist_sft",229,.5),("norm_hist_kl","hist_norm",130,1e-12)):
            vals = _kl(self.hist[prefix+"_ref"],self.hist[prefix+"_val"],n,width,smoothing)
            for suffix,value in zip(("","_reverse","_jeffreys"),vals):
                r[name+suffix] = value
        for measure in MEASURES:
            hi = e.get(measure+"_max")
            q = _quantile_bounds(self.hist["qhist_"+measure],nz if measure=="rel" else n,hi)
            for pct,(lower,upper) in q.items():
                key = measure+"_"+pct
                r[key+"_lo"],r[key+"_hi"] = lower,upper
                r[key+"_est"] = lower+(upper-lower)/2 if lower is not None else None
                r["location_median_"+key] = median(self.samples[key]) if self.samples[key] else None
            lower,upper = q["p999"]
            r[measure+"_max_over_p999_est"] = _ratio(hi,r[measure+"_p999_est"])
            r[measure+"_max_over_p999_lo"] = _ratio(hi,upper)
            r[measure+"_max_over_p999_hi"] = _ratio(hi,lower)
        return r

    def support(self, k):
        if k.startswith("location_median_"):
            return len(self.samples[k[len("location_median_"):]])
        if k=="ref_zero_est_nonzero_rate":
            return self.with_ref_zero
        if k.startswith("rel_") and k not in ("rel_l2","rel_quantile_sample_n") or k=="relative_mae":
            return self.nonzero
        if any(k==s+"_rate" for s in SIGNS):
            return self.nonzero
        return self.nonempty


class FullBands:
    """Accumulate distinct selected pair records. Missing payloads suppress incomplete groups."""
    def __init__(self):
        self.records = self.full_records = 0
        self.groups = {}

    def add(self, payload):
        if payload is None:
            self.records += 1
            return
        if payload.get("schema")!="pq.bands.v1":
            raise ValueError("无法识别小值分段补算记录的格式")
        valid, sampled = _count(payload["valid_n"]), _count(payload["sample_n"])
        if sampled>valid:
            raise ValueError("分段抽样量大于配对量")
        groups = {}
        for family, labels in LABELS.items():
            if len(payload[family]) != len(labels):
                raise ValueError(f"{family} 补算记录的分段数不符")
            groups[family] = [_Bin.from_record(b) for b in payload[family]]
        if (sum(b.counts["n"] for b in groups["rank"])!=sampled or
                sum(b.counts["n"] for b in groups["scale"])>valid or
                any(b.counts["nz"]!=b.counts["n"] for b in groups["scale"])):
            raise ValueError("补算记录与分段的入选计数不符")
        single = FullBands()
        single.records = single.full_records = 1
        single.groups = groups
        if not self.groups:
            self.records += 1
            self.full_records += 1
            self.groups = groups
        else:
            self.merge(single)

    def merge(self, other):
        self.records += other.records
        self.full_records += other.full_records
        for family, bins in other.groups.items():
            if family not in self.groups:
                self.groups[family] = [_Bin() for _ in bins]
            for dst,src in zip(self.groups[family],bins):
                dst.merge(src)

    def finish(self):
        complete = self.records>0 and self.records==self.full_records
        result = {}
        for family,labels in LABELS.items():
            bins = self.groups.get(family)
            metrics, support = {}, {}
            if bins:
                total = sum(b.counts["n"] for b in bins)
                rows = [b.result(total) for b in bins] if complete else None
                for k in REGISTRY:
                    metric = PREFIX[family]+k
                    metrics[metric] = [row[k] for row in rows] if complete else [None]*len(labels)
                    support[metric] = [b.support(k) for b in bins]
            result[family] = dict(labels=list(labels),metrics=metrics,metric_support=support,records=self.records,
                                  contributing_records=self.full_records,full_records=self.full_records)
        return result
