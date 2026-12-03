"""Aligned candidate minus reference diagnostics, using the SFT FP32 delta and FP64 reductions.

Counts, moments, histograms, extrema, KL and segmented reductions cover all
valid pairs. Quantiles use a uniform sample of finite pairs without replacement.
Histograms of errors use an explicit zero bin and a bin per power of two.
"""

import math

import numpy as np

from .rawstats import iter_flat_chunks


_SIGN_NAMES = ("same_direction_shrink", "same_direction_equal", "same_direction_expand", "zeroed", "sign_flip")
_SIGN_LABELS = ("同向缩小", "同向相等", "同向放大", "非零归零", "符号翻转")
_RANK_EDGES = (0, 10, 30, 50, 70, 100)
_SFT_MAG_EDGES = np.exp2(np.arange(-24, 4.01, 0.25))
_SFT_SIDE = len(_SFT_MAG_EDGES) + 1
_SFT_BINS = _SFT_SIDE * 2 + 1
_SEGMENT_EDGES = np.array([0.1, 0.5, 1.0, 2.0, 4.0, 8.0])
_SEGMENT_NAMES = ("(0,0.1)", "[0.1,0.5)", "[0.5,1)", "[1,2)", "[2,4)", "[4,8)", "[8,+∞)")
# Linear common bins centered on [-8, 8] in units of reference scale, plus
# separate underflow and overflow bins. Boundaries are left-closed.
_HIST_EDGES = np.linspace(-8.0, 8.0, 129)
_HIST_X = (np.arange(130) * 0.125 - 8.0625).tolist()
_HIST_ALPHA = 1e-12
_EXP_BINS = 2098  # exponents after frexp: -1073 through +1024


def _number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _ratio(num, den):
    return _number(num / den) if den else None


def _chart(x, y, xlabel, ylabel, **metadata):
    return {"x": list(x), "y": list(y), "xlabel": xlabel, "ylabel": ylabel, **metadata}


def _pairs(ref, val, size):
    for r, v in zip(iter_flat_chunks(ref, size), iter_flat_chunks(val, size)):
        yield np.asarray(r), np.asarray(v)


class _Covariance:
    """Parallel centered moments for r, v, d and sign(r)."""

    def __init__(self):
        self.n = 0
        self.mean = np.zeros(4)
        self.ss = np.zeros(4)
        self.cross = np.zeros(2)

    def add(self, r, v, d):
        n = r.size
        arrays = (r, v, d, np.sign(r))
        means = np.array([np.mean(a) for a in arrays])
        centered_d = d - means[2]
        cross = np.array([np.sum((arrays[i] - means[i]) * centered_d) for i in (0, 3)])
        ss = np.array([np.sum(np.square(a - m)) for a, m in zip(arrays, means)])
        shifts = means - self.mean
        fraction = n / (self.n + n)
        correction = self.n * fraction
        self.cross += cross + correction * shifts[[0, 3]] * shifts[2]
        self.ss += ss + correction * np.square(shifts)
        self.mean += fraction * shifts
        self.n += n

    def corr(self, index, cross_index):
        norm = math.sqrt(self.ss[index]) * math.sqrt(self.ss[2])
        value = _ratio(self.cross[cross_index], norm)
        return max(-1.0, min(1.0, value)) if value is not None else None


def _ulp_error(r, abs_d):
    # frexp exponent equals floor(log2(|r|)) + 1 for nonzero values.
    # Zero also uses the BF16 subnormal spacing 2**-133.
    exponents = np.frexp(np.abs(r))[1]
    spacing_exp = np.where(r == 0, -133, np.maximum(-133, exponents - 8))
    return np.ldexp(abs_d, -spacing_exp)


class _Octaves:
    def __init__(self, signed=False):
        self.signed = signed
        self.counts = np.zeros(2 * _EXP_BINS + 1 if signed else _EXP_BINS + 1, dtype=np.int64)

    def add(self, a):
        # zero = 0, positive frexp exponents = 1..2098, negative = 2099..4196.
        if not a.size:
            return
        a = a[np.isfinite(a)]
        if not a.size:
            return
        idx = np.frexp(a)[1] + 1074
        idx[a == 0] = 0
        if self.signed:
            idx[a < 0] += _EXP_BINS
        self.counts += np.bincount(idx, minlength=len(self.counts))

    def chart(self, name):
        keys = np.flatnonzero(self.counts)
        x = np.zeros(len(keys))
        pos = keys != 0
        x[pos] = np.ldexp(np.ones(int(pos.sum())), (keys[pos] - 1) % _EXP_BINS - 1074)
        x[keys > _EXP_BINS] *= -1
        order = np.argsort(x)
        return _chart(x[order].tolist(), self.counts[keys[order]].tolist(), name, "元素数",
                      binning="零单列，每个非零 x 为绝对值区间 [|x|, 2|x|) 的下界，保留方向")


def _kl(a, b, alpha=_HIST_ALPHA):
    if not a.sum() or not b.sum():
        return None
    pa = (a + alpha) / (a.sum() + len(a) * alpha)
    pb = (b + alpha) / (b.sum() + len(b) * alpha)
    return max(0.0, float(np.sum(pa * (np.log(pa) - np.log(pb)))))


def _sft_hist(a):
    # Original torch.bucketize(..., right=False) maps an edge to its lower bin.
    mag = np.searchsorted(_SFT_MAG_EDGES, np.abs(a), side="left")
    idx = np.where(a < 0, _SFT_SIDE - 1 - mag, _SFT_SIDE + 1 + mag)
    idx[a == 0] = _SFT_SIDE
    return np.bincount(idx, minlength=_SFT_BINS)


def _sft_delta(r, v):
    with np.errstate(invalid="ignore", over="ignore"):
        return np.subtract(v, r, dtype=np.float32).astype(np.float64)


def _valid_sft_pairs(r, v):
    with np.errstate(over="ignore", invalid="ignore"):
        r, v = r.astype(np.float32, copy=False), v.astype(np.float32, copy=False)
        d = v - r
    valid = np.isfinite(d)
    if not valid.all():
        r, v, d = r[valid], v[valid], d[valid]
    return r.astype(np.float64), v.astype(np.float64), d.astype(np.float64)


def _sample_indices(n, limit, seed):
    if n <= limit:
        return None
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=limit, replace=False, shuffle=False))


def _segment_profile(ref, val, chunk_size, sample_size, seed, count, scale, alpha):
    """Second bounded pass for reference-relative strata and quantiles."""
    selected = _sample_indices(count, sample_size, seed)
    sample_n = min(sample_size, count)
    # Reference and candidate are enough to reconstruct every sampled error.
    sample = np.empty((sample_n, 2))
    hist = np.zeros((2, len(_SEGMENT_NAMES), len(_HIST_X)), dtype=np.int64)
    strata = np.zeros((4, len(_SEGMENT_NAMES)))
    offset = 0
    orth2 = 0.0
    for r, v in _pairs(ref, val, chunk_size):
        r, v, d = _valid_sft_pairs(r, v)
        if alpha is not None:
            orth2 += np.sum(np.square(v - alpha * r))
        end = offset + r.size
        if selected is None:
            sample[offset:end, 0], sample[offset:end, 1] = r, v
        else:
            lo, hi = np.searchsorted(selected, (offset, end))
            local = selected[lo:hi] - offset
            sample[lo:hi, 0], sample[lo:hi, 1] = r[local], v[local]
        offset = end
        good_ref = r != 0
        r, v, d = r[good_ref], v[good_ref], d[good_ref]
        if not r.size:
            continue
        seg = np.searchsorted(_SEGMENT_EDGES, np.abs(r) / scale, side="right")
        for k, values in enumerate((r, v)):
            bins = np.searchsorted(_HIST_EDGES, values / scale, side="right")
            codes = seg * len(_HIST_X) + bins
            hist[k] += np.bincount(codes, minlength=hist[k].size).reshape(hist[k].shape)
        for i, weights in enumerate((d, np.abs(d), d*d, r*r)):
            strata[i] += np.bincount(seg, weights=weights, minlength=len(_SEGMENT_NAMES))
    return sample, hist, strata, orth2


def _quantiles(metrics, sample):
    if sample.size:
        r, v = sample.T
        d = np.abs(_sft_delta(r, v))
        nz = r != 0
        groups = (d, d[nz] / np.abs(r[nz]), _ulp_error(r, d))
    else:
        groups = (np.empty(0),) * 3
    metrics["quantile_sample_n"] = int(sample.shape[0])
    metrics["rel_quantile_sample_n"] = int(groups[1].size)
    for prefix, values in zip(("abs", "rel", "ulp"), groups):
        qs = np.quantile(values, (0.5, 0.9, 0.99, 0.999)) if values.size else (None,) * 4
        metrics.update({prefix + "_" + key: _number(q)
                        for key, q in zip(("p50", "p90", "p99", "p999"), qs)})


def _rank_bands(sample):
    # Stable ordering preserves ascending flattened coordinate for tied magnitudes.
    order = np.argsort(np.abs(sample[:, 0]), kind="stable")
    d = _sft_delta(sample[:, 0], sample[:, 1])[order]
    counts, sums, means = [], [], []
    for a, b in zip(_RANK_EDGES, _RANK_EDGES[1:]):
        block = d[d.size*a//100:d.size*b//100]
        counts.append(int(block.size))
        total = float(block.sum())
        sums.append(total)
        means.append(_ratio(total, block.size))
    return _rank_charts(counts, sums, means)


def _rank_charts(counts, sums, means):
    names = [f"{a}–{b}%" for a,b in zip(_RANK_EDGES,_RANK_EDGES[1:])]
    return {key: _chart(range(len(names)), values, "采样 |参考值| 排名", label, labels=names)
            for key, label, values in (("rank_band_count", "元素数", counts),
                                       ("rank_band_signed_mean", "平均有符号误差", means),
                                       ("rank_band_error_sum", "有符号误差和", sums))}


def _logits_kl(ref, val, chunk_size):
    """KL(softmax(ref)||softmax(val)) over every finite last-axis row.

    For an unusually wide vocabulary, compute running log-sum-exp and a
    centered weighted sum with one row split across bounded-size blocks.
    Each term uses natural logs. All leading dimensions index positions.
    """
    if not len(ref.shape) or not ref.shape[-1]:
        raise ValueError("logits must have a nonempty vocabulary on the last axis")
    vocab = int(ref.shape[-1])
    row_count = math.prod(ref.shape[:-1])
    total, peak, n = 0.0, None, 0
    if vocab <= chunk_size:
        row_chunk = (chunk_size // vocab) * vocab
        for r, v in _pairs(ref, val, row_chunk):
            r = np.asarray(r, dtype=np.float64).reshape(-1, vocab)
            v = np.asarray(v, dtype=np.float64).reshape(-1, vocab)
            valid = np.isfinite(r).all(axis=1) & np.isfinite(v).all(axis=1)
            r, v = r[valid], v[valid]
            if not r.size:
                continue
            r -= np.max(r, axis=1, keepdims=True)
            v -= np.max(v, axis=1, keepdims=True)
            pr = np.exp(r)
            zr, zv = pr.sum(axis=1), np.exp(v).sum(axis=1)
            kl = np.maximum(0.0, np.sum(pr * (r-v), axis=1) / zr + np.log(zv) - np.log(zr))
            total += kl.sum()
            n += kl.size
            peak = max(peak or 0.0, float(kl.max()))
    else:
        pos = 0
        valid = True
        # Keep log-sum-exp states and E_ref[(r-rmax)-(v-vmax)] numerator.
        rmax = vmax = -np.inf
        zr = zv = weighted = 0.0
        for r, v in _pairs(ref, val, chunk_size):
            r, v = np.asarray(r, dtype=np.float64), np.asarray(v, dtype=np.float64)
            start = 0
            while start < r.size:
                span = min(vocab - pos, r.size - start)
                a, b = r[start:start+span], v[start:start+span]
                valid = valid and np.isfinite(a).all() and np.isfinite(b).all()
                if valid:
                    ra, vb = max(rmax, float(a.max())), max(vmax, float(b.max()))
                    if zr:
                        adjust = math.exp(rmax - ra)
                        weighted = adjust * (weighted + zr * ((rmax - ra) - (vmax - vb)))
                        zr *= adjust
                        zv *= math.exp(vmax - vb)
                    pr = np.exp(a - ra)
                    weighted += np.sum(pr * ((a - ra) - (b - vb)))
                    zr += pr.sum()
                    zv += np.exp(b - vb).sum()
                    rmax, vmax = ra, vb
                pos += span
                start += span
                if pos == vocab:
                    if valid:
                        point = max(0.0, weighted / zr + math.log(zv) - math.log(zr))
                        total += point
                        peak = max(peak or 0.0, point)
                        n += 1
                    pos, valid = 0, True
                    rmax = vmax = -np.inf
                    zr = zv = weighted = 0.0
    return {"next_token_kl": _ratio(total, n), "next_token_kl_max": _number(peak),
            "next_token_valid_rows": int(n), "next_token_excluded_rows": int(row_count - n)}


def _pair_stats_sample(ref, val, *, chunk_size, sample_size, seed=42, logits=False):
    """Return JSON-safe scalar metrics and x/y charts for aligned tensors."""
    if tuple(ref.shape) != tuple(val.shape):
        raise ValueError(f"pair shape mismatch: {tuple(ref.shape)} vs {tuple(val.shape)}")
    if chunk_size < 1 or sample_size < 0:
        raise ValueError("chunk_size must be positive and sample_size nonnegative")
    count = math.prod(ref.shape)
    moments = _Covariance()
    maxima = dict.fromkeys(("abs", "rel", "ulp"))
    signed_min = signed_max = None
    abs_sum = rel_sum = ulp_sum = e2 = r2 = dot = error_sum = 0.0
    rel_n = refs_bad = vals_bad = from_zero = 0
    sft_hist = np.zeros((2, _SFT_BINS), dtype=np.int64)
    signs = np.zeros(len(_SIGN_NAMES), dtype=np.int64)
    octaves = [_Octaves(signed=(i == 0)) for i in range(4)]
    for r, v in _pairs(ref, val, chunk_size):
        rf, vf = np.isfinite(r), np.isfinite(v)
        refs_bad += int((~rf).sum())
        vals_bad += int((~vf).sum())
        r, v, d = _valid_sft_pairs(r, v)
        if not r.size:
            continue
        a = np.abs(d)
        nz = r != 0
        vnz = v != 0
        rel = a[nz] / np.abs(r[nz])
        ulp = _ulp_error(r, a)
        moments.add(r, v, d)
        abs_sum += a.sum()
        rel_sum += rel.sum()
        ulp_sum += ulp.sum()
        r2 += np.sum(r*r)
        dot += np.sum(r*v)
        error_sum += d.sum()
        sft_hist[0] += _sft_hist(r)
        sft_hist[1] += _sft_hist(v)
        e2 += np.sum(d*d)
        rel_n += rel.size
        signed_min = float(d.min()) if signed_min is None else min(signed_min, float(d.min()))
        signed_max = float(d.max()) if signed_max is None else max(signed_max, float(d.max()))
        for k, vec in zip(maxima, (a, rel, ulp)):
            if vec.size:
                maxima[k] = max(maxima[k] or 0.0, float(vec.max()))
        for h, vec in zip(octaves, (d, a, rel, ulp)):
            h.add(vec)
        same = nz & vnz & (np.signbit(r) == np.signbit(v))
        ar, av = np.abs(r), np.abs(v)
        from_zero += int(np.count_nonzero(~nz & vnz))
        for j, mask in enumerate((same & (av < ar), same & (av == ar), same & (av > ar),
                                  nz & ~vnz, nz & vnz & ~same)):
            signs[j] += np.count_nonzero(mask)

    def segments(n, scale, alpha):
        return _segment_profile(ref, val, chunk_size, sample_size, seed, n, scale, alpha)

    result, sample = _finish_pair(count, moments, maxima, (signed_min, signed_max),
                                  (abs_sum, rel_sum, ulp_sum, e2, r2, dot, error_sum),
                                  (rel_n, refs_bad, vals_bad, from_zero),
                                  sft_hist, signs, octaves, segments)
    if logits:
        result["metrics"].update(_logits_kl(ref, val, chunk_size))
    return result, sample


def pair_stats(ref, val, *, chunk_size, sample_size, seed=42, logits=False):
    """Return JSON-safe scalar metrics and x/y charts for aligned tensors."""
    result, _ = _pair_stats_sample(ref, val, chunk_size=chunk_size, sample_size=sample_size,
                                   seed=seed, logits=logits)
    return result


def _finish_pair(count, moments, maxima, signed_bounds, sums, counts, sft_hist, signs, octaves, segments,
                 describe_sample=None):
    """Format CPU or device reductions with one common definition of every metric and chart."""
    signed_min, signed_max = signed_bounds
    abs_sum, rel_sum, ulp_sum, e2, r2, dot, error_sum = sums
    rel_n, refs_bad, vals_bad, from_zero = counts
    n = moments.n
    # The all-finite paired reference population defines the unit. Centered
    # variance can vanish for constant references, in which case use RMS then 1.
    ref_std = math.sqrt(moments.ss[0]/n) if n else 0.0
    scale = ref_std or (math.sqrt(r2/n) if n else 0.0) or 1.0
    metrics = {
        "paired_count": int(count), "paired_finite_count": int(n),
        "pair_excluded_count": int(count - n), "ref_nonfinite_count": refs_bad,
        "candidate_nonfinite_count": vals_bad, "rel_valid_count": int(rel_n),
        "signed_mean": _number(moments.mean[2]) if n else None, "signed_min": signed_min,
        "signed_max": signed_max, "signed_std": math.sqrt(moments.ss[2]/n) if n else None,
        "abs_mean": _ratio(abs_sum, n), "abs_max": _number(maxima["abs"]),
        "mse": _ratio(e2, n), "rmse": math.sqrt(e2/n) if n else None,
        "rel_mean": _ratio(rel_sum, rel_n), "rel_max": _number(maxima["rel"]),
        "rel_l2": _ratio(math.sqrt(e2), math.sqrt(r2)),
        "ulp_mean": _ratio(ulp_sum, n), "ulp_max": _number(maxima["ulp"]),
        "var_retention": _ratio(moments.ss[1], moments.ss[0]),
        "corr_ref_delta": moments.corr(0, 0), "corr_sign_ref_delta": moments.corr(3, 1),
        "signed_mean_over_rmse": _ratio(moments.mean[2], math.sqrt(e2/n)) if n else None,
        "segment_reference_scale": scale if n else None,
        "hist_valid_count": int(n), "ref_nonzero_count": int(rel_n), "ref_zero_count": int(n-rel_n),
        "ref_zero_est_nonzero_count": from_zero, "error_sum": _number(error_sum), "alpha": _ratio(dot, r2),
    }
    for key, k in zip(_SIGN_NAMES, signs):
        metrics[key + "_count"] = int(k)
        metrics[key + "_rate"] = _ratio(k, rel_n)
    charts = {key: h.chart(label) for key, h, label in zip(
        ("error_signed_hist", "error_abs_hist", "error_rel_hist", "error_ulp_hist"),
        octaves, ("有符号误差", "绝对误差", "相对误差", "BF16 ULP 误差"))}
    charts["error_sign_counts"] = _chart(range(5), signs.tolist(), "符号类别", "元素数", labels=list(_SIGN_LABELS))
    sample, hist, strata, orth2 = segments(n, scale, metrics["alpha"])
    metrics["orthogonal_relative_l2"] = _ratio(math.sqrt(orth2), math.sqrt(r2))
    if describe_sample is None:
        _quantiles(metrics, sample)
        charts.update(_rank_bands(sample))
    else:
        describe_sample(metrics, charts, sample)
    metrics["hist_kl"] = _kl(sft_hist[0], sft_hist[1], alpha=0.5)
    for j, key in enumerate(("histogram_ref_prob", "histogram_candidate_prob")):
        probs = (sft_hist[j]/n).tolist() if n else [None] * _SFT_BINS
        charts[key] = _chart(range(-_SFT_SIDE, _SFT_SIDE+1), probs, "SFT 有符号分箱编号（0 为零）", "经验概率",
                             binning="正负各 114 箱，以 2^-24 至 2^4 的 1/4 倍频程为右闭边界，零值单列；图示原始频数占比")
    seg_n = hist[0].sum(axis=1)
    seg_values = {
        "segment_count": ("元素数", seg_n.tolist()),
        "segment_signed_mean": ("平均有符号误差", [_ratio(x, k) for x, k in zip(strata[0], seg_n)]),
        "segment_abs_mean": ("平均绝对误差", [_ratio(x, k) for x, k in zip(strata[1], seg_n)]),
        "segment_rel_l2": ("相对 L2", [_ratio(math.sqrt(x), math.sqrt(y)) for x, y in zip(strata[2], strata[3])]),
        "segment_kl": ("直方图 KL（nat）", [_kl(a, b) for a, b in zip(*hist)]),
    }
    for key, (label, values) in seg_values.items():
        charts[key] = _chart(range(len(seg_n)), values, "|参考值| / 参考尺度", label, labels=list(_SEGMENT_NAMES))
    return {"metrics": metrics, "charts": charts}, sample
