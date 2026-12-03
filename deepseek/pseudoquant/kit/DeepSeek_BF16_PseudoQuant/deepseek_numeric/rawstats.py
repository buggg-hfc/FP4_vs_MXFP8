"""Bounded-memory, CPU statistics on the actual decoded values of a tensor.

Population moments, histograms and tail probabilities use every finite value.
Finite BF16-representable populations use a 65,536-entry bit-pattern census
for exact linear quantiles. Other dtypes use a uniform sample without replacement
when the requested sample size is smaller than the finite population.
"""
from __future__ import annotations

import math
import base64
import zlib
import numpy as np


def _storage(tensor):
    """Return a CPU NumPy storage view and its bounded element decoder."""
    if isinstance(tensor, np.ndarray) or np.isscalar(tensor):
        arr = np.asarray(tensor)
        if arr.dtype.kind not in "fibu":
            raise TypeError("raw_stats requires real numeric elements")
        return arr, None
    import torch

    t = tensor.detach()
    if t.device.type != "cpu":
        raise ValueError("Load the dump on CPU before calling raw_stats")
    if t.is_complex() or t.layout != torch.strided:
        raise TypeError("raw_stats requires a real, strided tensor")
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().view(np.uint16), "bf16"
    if str(t.dtype).startswith("torch.float8"):
        # Some CPU operators lack float8 kernels. Decode the 256 codes once.
        codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
        return t.view(torch.uint8).numpy(), codes.view(t.dtype).float().numpy()
    return t.numpy(), None


def _flat_chunks(arr, chunk_size):
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    flat = arr.reshape(-1) if arr.flags.c_contiguous else arr.flat
    for start in range(0, arr.size, chunk_size):
        yield flat[start:start + chunk_size]


def _decoded_chunks(arr, encoding, chunk_size):
    for part in _flat_chunks(arr, chunk_size):
        if isinstance(encoding, str):
            yield (part.astype(np.uint32) << 16).view(np.float32)
        elif encoding is not None:
            yield encoding[part]
        else:
            yield part


def iter_flat_chunks(tensor, chunk_size):
    """Yield equal-sized row-major NumPy chunks except for the final tail.

    Contiguous native arrays use views. Non-contiguous arrays copy at most one
    chunk per slice. BF16/FP8 input is losslessly decoded to float32 per chunk.
    """
    arr, encoding = _storage(tensor)
    yield from _decoded_chunks(arr, encoding, chunk_size)


def _bf16_census(arr, encoding, chunk_size):
    counts = np.zeros(65536, dtype=np.int64)
    if isinstance(encoding, str):
        for bits in _flat_chunks(arr, chunk_size):
            counts += np.bincount(bits, minlength=65536)
    else:
        for part in _decoded_chunks(arr, encoding, chunk_size):
            with np.errstate(over="ignore", invalid="ignore"):
                f = part.astype(np.float32, copy=False)
                if part.dtype.itemsize > 4 and not np.all((f == part) | np.isnan(part)):
                    return None
                words = f.view(np.uint32)
                if np.any(((words & 65535) != 0) & np.isfinite(f)):
                    return None
                if part.dtype.kind in "iu" and np.any(f.astype(np.longdouble) != part.astype(np.longdouble)):
                    return None
            keys = words >> 16
            # A signaling NaN can have its entire payload in the discarded
            # low word. Keep it distinct from infinity in the census.
            keys[np.isnan(f)] = 0x7fc0
            counts += np.bincount(keys, minlength=65536)
    used = np.flatnonzero(counts)
    vals = (used.astype(np.uint32) << 16).view(np.float32)
    return vals, counts[used]


# Four equal-width magnitude bins per octave. Integer bin IDs are shared by
# every tensor. ID zero denotes exactly zero, and opposite signs mirror it.
_FIRST_EXP = -1074
_DIV = 4
_LIMIT = (1024 - _FIRST_EXP) * _DIV
_PCTS = np.array([0., 0.1, 1., 5., 10., 25., 50., 75., 90., 95., 99., 99.9, 99.99, 100.])
_STD_EDGES = np.linspace(-8, 8, 129)
_STD_X = np.r_[-8.0625, (_STD_EDGES[:-1] + _STD_EDGES[1:]) / 2, 8.0625]


def _bincount(ids, n, weights):
    # float64 weights here are exact integer frequencies for practical dump sizes.
    return np.bincount(ids, weights=weights, minlength=n).astype(np.int64, copy=False)


def _ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        x = float(np.float64(a) / b)
    return x if math.isfinite(x) else None


class _Accumulator:
    def __init__(self):
        self.n = self.nan = self.pinf = self.ninf = 0
        self.minimum = self.maximum = self.abs_min = None
        self.scale = self.mean = self.mean_abs = 0.
        self.m2 = self.m3 = self.m4 = 0.
        self.hist = np.zeros(2 * _LIMIT + 1, np.int64)
        self.significand = np.zeros(16, np.int64)

    def update(self, source, weights=None):
        def count(mask):
            return np.count_nonzero(mask) if weights is None else weights[mask].sum()

        self.nan += int(count(np.isnan(source)))
        self.pinf += int(count(np.isposinf(source)))
        self.ninf += int(count(np.isneginf(source)))
        finite = np.isfinite(source)
        if not np.any(finite):
            return
        vals = source[finite].astype(np.float64, copy=False)
        w = None if weights is None else weights[finite]
        nc = vals.size if w is None else int(w.sum())
        minimum, maximum = float(vals.min()), float(vals.max())
        if self.n == 0:
            self.minimum, self.maximum = minimum, maximum
        else:
            self.minimum, self.maximum = min(self.minimum, minimum), max(self.maximum, maximum)
        magnitude = np.abs(vals)
        abs_min = float(magnitude.min())
        self.abs_min = abs_min if self.abs_min is None else min(self.abs_min, abs_min)
        nz = magnitude != 0
        mantissa, exponent = np.frexp(magnitude[nz])
        mantissa = mantissa * 2 - 1
        abs_ids = (exponent.astype(np.int64) - 1 - _FIRST_EXP) * _DIV + (mantissa * _DIV).astype(np.int64) + 1
        nz_weights = None if w is None else w[nz]
        signed = np.where(vals[nz] < 0, -abs_ids, abs_ids)
        self.hist += _bincount(signed + _LIMIT, self.hist.size, nz_weights)
        self.hist[_LIMIT] += np.count_nonzero(~nz) if w is None else w[~nz].sum()
        self.significand += _bincount((mantissa * 16).astype(np.int64), 16, nz_weights)

        # Merge central moments in units of the largest absolute value seen.
        # Scaling keeps fourth moments finite even for very large magnitudes.
        scale = max(self.scale, abs(minimum), abs(maximum))
        v = vals / scale if scale else vals
        mu = float(np.average(v, weights=w))
        d_vals = v - mu
        sq = d_vals * d_vals
        c2 = float(np.average(sq, weights=w))
        c3 = float(np.average(sq * d_vals, weights=w))
        c4 = float(np.average(sq * sq, weights=w))
        mean_abs = float(np.average(np.abs(v), weights=w))
        self.merge_moments(nc, scale, mu, mean_abs, c2, c3, c4)

    def merge_moments(self, nc, scale, mu, mean_abs, c2, c3, c4):
        """Merge normalized population moments expressed in units of `scale`."""
        previous_ratio = self.scale / scale if scale else 1.
        a, b = self.n / (self.n + nc), nc / (self.n + nc)
        m2, m3, m4 = self.m2 * previous_ratio**2, self.m3 * previous_ratio**3, self.m4 * previous_ratio**4
        mu_prev = self.mean * previous_ratio
        d = mu - mu_prev
        self.m4 = (a*m4 + b*c4 + d**4*a*b*(a*a-a*b+b*b)
                   + 6*d*d*a*b*(a*c2+b*m2) + 4*d*a*b*(c3-m3))
        self.m3 = a*m3 + b*c3 + d**3*a*b*(a-b) + 3*d*a*b*(c2-m2)
        self.m2 = a*m2 + b*c2 + d*d*a*b
        self.mean = a*mu_prev + b*mu
        self.mean_abs = a*self.mean_abs*previous_ratio + b*mean_abs
        self.scale = scale
        self.n += nc


class _Sample:
    """Mix old and new samples using the exact hypergeometric allocation."""
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.buffer = np.empty(capacity, dtype=np.float64)
        self.n = 0

    @property
    def values(self):
        return self.buffer[:min(self.n, self.capacity)]

    def update(self, vals):
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return
        total = self.n + len(vals)
        if total <= self.capacity:
            self.buffer[self.n:total] = vals
        else:
            # rng.hypergeometric has a 10**9 population limit in some NumPy
            # versions. Draw uniform positions in the combined population and
            # count how many land in the new chunk for that case.
            if max(self.n, len(vals)) < 10**9:
                n_new = int(self.rng.hypergeometric(len(vals), self.n, self.capacity))
            else:
                n_new = int(np.count_nonzero(self.rng.choice(total, self.capacity, replace=False) >= self.n))
            keep = self.capacity - n_new
            if n_new:
                filled = min(self.n, self.capacity)
                replaced = filled - keep
                new = vals if n_new == len(vals) else vals[self.rng.choice(len(vals), n_new, replace=False)]
                if replaced:
                    positions = self.rng.choice(filled, replaced, replace=False)
                    self.buffer[positions] = new[:replaced]
                self.buffer[filled:self.capacity] = new[replaced:]
        self.n = total


def _percentiles(vals, weights):
    if not vals.size:
        return [None] * len(_PCTS)
    order = np.argsort(vals)
    sorted_vals = vals[order].astype(np.float64)
    cumulative = None if weights is None else np.cumsum(weights[order], dtype=np.int64)
    n = vals.size if cumulative is None else cumulative[-1]
    positions = (_PCTS / 100.) * (n - 1)
    ilo = np.floor(positions).astype(np.int64)
    ihi = np.ceil(positions).astype(np.int64)
    frac = positions - ilo
    if cumulative is not None:
        ilo = np.searchsorted(cumulative, ilo, side="right")
        ihi = np.searchsorted(cumulative, ihi, side="right")
    return (sorted_vals[ilo] * (1 - frac) + sorted_vals[ihi] * frac).tolist()


def _chart(x, y, xlabel, ylabel, **meta):
    return dict(x=np.asarray(x).tolist(), y=np.asarray(y).tolist(), xlabel=xlabel, ylabel=ylabel, **meta)


def _magnitude(ids, mid):
    positive = np.abs(ids) - 1
    significand = 1 + (positive % _DIV + (0.5 if mid else 0.)) / _DIV
    return np.ldexp(significand, positive // _DIV + _FIRST_EXP)


def _spatial_stats(arr, encoding, chunk_size, q999, std, scale, energy, n):
    """Describe last-axis blocks and channels without joining adjacent rows."""
    width = arr.shape[-1] if arr.ndim else 1
    size = 32
    histogram = np.zeros(32, np.int64)
    total = invalid = zero = valid = n_half = 0
    sum_share = outlier_energy = 0.
    counts = np.zeros(3, np.int64)
    # Do not allocate a per-channel accumulator for flattened/scalar snapshots
    # or exceptionally wide axes. Block diagnostics remain available.
    channels = np.zeros(width, np.int64) if arr.ndim >= 2 and width <= 131072 else None
    flat = arr.reshape(-1) if arr.flags.c_contiguous else arr.flat

    def read_slice(start, end):
        part = flat[start:end]
        if isinstance(encoding, str):
            return (part.astype(np.uint32) << 16).view(np.float32)
        if encoding is not None:
            return encoding[part]
        return part

    def add_rows(rows, offset):
        nonlocal outlier_energy
        with np.errstate(invalid="ignore"):
            values = np.abs(rows.astype(np.float64, copy=False))
        finite = np.isfinite(values)
        if std is not None:
            counts[0] += np.count_nonzero(finite & (values > 3 * std))
            counts[1] += np.count_nonzero(finite & (values > 6 * std))
        if q999 is not None:
            mask = finite & (values > q999)
            counts[2] += np.count_nonzero(mask)
            if np.any(mask):
                outlier_energy += float(np.square(values[mask] / scale).sum())
                if channels is not None:
                    channels[offset:offset + rows.shape[1]] += mask.sum(axis=0, dtype=np.int64)
        whole = (rows.shape[1] // size) * size
        if whole:
            add_blocks(values[:, :whole].reshape(-1, size))
        if whole < rows.shape[1]:
            add_blocks(values[:, whole:])

    def add_blocks(blocks):
        nonlocal total, invalid, zero, valid, n_half, sum_share
        peaks = np.max(blocks, axis=1)
        finite_pk = np.isfinite(peaks)
        ok = finite_pk & (peaks > 0)
        total += len(peaks)
        invalid += int(np.count_nonzero(~finite_pk))
        zero += int(np.count_nonzero(peaks == 0))
        valid += int(np.count_nonzero(ok))
        if np.any(ok):
            scaled = blocks[ok] / peaks[ok, None]
            shares = 1. / np.square(scaled).sum(axis=1)
            n_half += int(np.count_nonzero(shares >= .5))
            sum_share += float(shares.sum())
            bins = np.minimum((shares * len(histogram)).astype(np.int64), len(histogram) - 1)
            histogram[:] += np.bincount(bins, minlength=len(histogram))

    if arr.size and width <= chunk_size:
        batch = max(1, chunk_size // width) * width
        for start in range(0, arr.size, batch):
            add_rows(read_slice(start, start + batch).reshape(-1, width), 0)
    elif arr.size:
        # One very long row may exceed the user's chunk target. Internal
        # boundaries are always multiples of 32. The last fragment stays put.
        step = max(size, (chunk_size // size) * size)
        for row in range(0, arr.size, width):
            for offset in range(0, width, step):
                end = min(width, offset + step)
                add_rows(read_slice(row + offset, row + end).reshape(1,-1), offset)

    top = np.array([], dtype=np.int64)
    if channels is not None:
        candidates = np.flatnonzero(channels)
        top = candidates[np.argsort(-channels[candidates], kind='stable')[:16]]
    hottest = int(top[0]) if top.size else None
    top.sort()
    metrics = dict(block32_count=total, block32_nonfinite_count=invalid,
                   block32_zero_count=zero, block32_valid_count=valid,
                   block32_peak_energy_share_mean=_ratio(sum_share, valid),
                   block32_peak_energy_share_ge_half_fraction=_ratio(n_half, valid),
                   abs_gt_3std_fraction=_ratio(counts[0], n), abs_gt_6std_fraction=_ratio(counts[1], n),
                   abs_gt_p99_9_count=int(counts[2]), abs_gt_p99_9_fraction=_ratio(counts[2], n),
                   abs_gt_p99_9_energy_share=_ratio(outlier_energy, energy),
                   top_channel_abs_p99_9=hottest,
                   top_channel_abs_p99_9_hits=int(channels[hottest]) if hottest is not None else None)
    charts = dict(
        block32_peak_energy_hist=_chart((np.arange(32)+.5)/32, histogram/max(1,valid),
            "末轴每 32 个元素中峰值的平方能量占比", "占全有限非零块的比例"),
        outlier_channels=_chart(top, channels[top] if top.size else [], "末轴通道编号（频次前 16）",
            "超过本张量 |x| P99.9 的元素数"))
    return metrics, charts


def raw_stats(tensor, *, chunk_size, sample_size, seed=42, bf16_words=False):
    """Return JSON-safe scalar diagnostics and chart series for one tensor.

    All fractions use finite elements, except significand_hist (finite nonzero
    elements). Quantiles linearly interpolate at p*(n-1). std is population
    std, kurtosis is Pearson and excess_kurtosis subtracts three. Comparisons
    with an undefined denominator and undefined moments are returned as None.
    std_hist uses uncentered x/std and keeps both overflow bins. signed_hist
    stores nonempty common bins and a separate point mass at zero.
    """
    if chunk_size < 1 or sample_size < 1:
        raise ValueError("chunk_size and sample_size must be positive")
    arr, encoding = _storage(tensor)
    if bf16_words:
        if arr.dtype != np.dtype(np.uint16) or encoding is not None:
            raise ValueError("bf16_words requires a uint16 array of BF16 payload words")
        encoding = "bf16"
    census = _bf16_census(arr, encoding, chunk_size)
    accum = _Accumulator()
    if census is not None:
        vals, weights = census
        accum.update(vals, weights)
        finite = np.isfinite(vals)
        population, population_weights = vals[finite], weights[finite]
        method, nq = "exact_bf16_census", accum.n
    else:
        sample = _Sample(sample_size, seed)
        for part in _decoded_chunks(arr, encoding, chunk_size):
            accum.update(part)
            sample.update(part)
        population, population_weights = sample.values, None
        nq = len(population)
        method = "exact_values" if nq == accum.n else "uniform_sample_without_replacement"
    def normalized_hist(std):
        normalized = np.zeros(len(_STD_X), np.int64)
        for part in _decoded_chunks(arr, encoding, chunk_size):
            with np.errstate(over='ignore'):
                z = part[np.isfinite(part)].astype(np.float64) / std
            normalized += _bincount(np.searchsorted(_STD_EDGES, z, side='right'), len(normalized), None)
        return normalized

    def details(q999, std, scale, energy, n, need_std_hist):
        histogram = normalized_hist(std) if need_std_hist else None
        metrics, charts = _spatial_stats(arr, encoding, chunk_size, q999, std, scale, energy, n)
        return metrics, charts, histogram

    return _finish_raw(arr.size, accum, population, population_weights, method, nq, details)


def _finish_raw(numel, accum, population, population_weights, method, nq, details):
    """Assemble the existing report schema from bounded CPU or CUDA reductions."""
    # Every supported value is representable in float64 (input operands here
    # are floating point). Cast before abs for integer NumPy inputs as well.
    signed_q = dict(zip(_PCTS, _percentiles(population, population_weights)))
    abs_q_values = _percentiles(np.abs(population.astype(np.float64)), population_weights)
    abs_q_values[0], abs_q_values[-1] = accum.abs_min, accum.scale if accum.n else None
    abs_q = dict(zip(_PCTS, abs_q_values))
    n = accum.n
    nzero = int(accum.hist[_LIMIT])
    std = accum.scale * math.sqrt(accum.m2) if n else None
    mean = accum.scale * accum.mean if n else None
    skewness = _ratio(_ratio(accum.m3, accum.m2), math.sqrt(accum.m2))
    kurtosis = _ratio(_ratio(accum.m4, accum.m2), accum.m2)
    metrics = dict(numel=int(numel), finite_count=n, nan_count=accum.nan,
                   posinf_count=accum.pinf, neginf_count=accum.ninf,
                   positive_count=int(accum.hist[_LIMIT+1:].sum()),
                   negative_count=int(accum.hist[:_LIMIT].sum()),
                   zero_count=nzero, zero_fraction=_ratio(nzero, n),
                   min=accum.minimum, max=accum.maximum, abs_max=accum.scale if n else None,
                   mean=mean, abs_mean=accum.scale*accum.mean_abs if n else None, std=std,
                   rms=accum.scale*math.sqrt(min(1., accum.m2+accum.mean**2)) if n else None,
                   skewness=skewness, kurtosis=kurtosis,
                   excess_kurtosis=kurtosis-3 if kurtosis is not None else None,
                   abs_max_over_p99_9=_ratio(accum.scale, abs_q[99.9]),
                   max_over_signed_p99_9=_ratio(accum.maximum, signed_q[99.9]),
                   quantile_method=method, quantile_n=nq)
    for p in (50, 90, 95, 99, 99.9, 99.99):
        metrics['abs_p' + str(p).replace('.', '_')] = abs_q[p]
    for p in (0.1, 1, 50, 99, 99.9):
        metrics['signed_p' + str(p).replace('.', '_')] = signed_q[p]

    freq_label = '占有限元素的比例'
    mass = accum.hist / max(1, n)
    ids = np.flatnonzero(accum.hist) - _LIMIT
    signed_x = np.zeros(ids.size, dtype=np.float64)
    nonzero = ids != 0
    signed_x[nonzero] = np.sign(ids[nonzero]) * _magnitude(ids[nonzero], True)
    mag_counts = accum.hist[_LIMIT+1:] + accum.hist[:_LIMIT][::-1]
    active = np.flatnonzero(mag_counts)
    expo = mag_counts.reshape(-1, _DIV).sum(axis=1)
    eidx = np.flatnonzero(expo)
    tail = np.cumsum(mag_counts[active][::-1], dtype=np.int64)[::-1] / max(1, n)
    charts = dict(
        signed_hist=_chart(signed_x, mass[ids + _LIMIT], "原值（共同分箱中心）", freq_label),
        exponent_hist=_chart(eidx + _FIRST_EXP, expo[eidx] / max(1,n),
                             "二进制指数 floor(log₂|x|)", freq_label),
        abs_tail=_chart(_magnitude(active+1, False), tail, "绝对值阈值 t", "P(|x| ≥ t)"),
        abs_quantiles=_chart(_PCTS if n else [], abs_q_values if n else [], "分位点 (%)", "|x|"),
        significand_hist=_chart(1+(np.arange(16)+0.5)/16, accum.significand/max(1,n-nzero),
                                "有效数 |x| / 2ᵉ", "占非零有限元素的比例"))
    if population_weights is not None:
        # Preserve the empirical distribution without retaining tensor order.
        packed = np.empty(len(population), dtype=[("word", "<u2"), ("count", "<u8")])
        packed["word"] = population.view(np.uint32) >> 16
        packed["count"] = population_weights
        charts["signed_hist"]["bf16_population"] = {
            "format": "bf16-u16le-count-u64le-zlib-base64-v1",
            "data": base64.b64encode(zlib.compress(packed.tobytes())).decode("ascii")}
    spatial_metrics, spatial_charts, std_hist = details(
        abs_q[99.9], std, accum.scale, n*(accum.m2+accum.mean**2), n,
        bool(std) and population_weights is None)
    normalized = np.zeros(len(_STD_X), np.int64)
    if std:
        if population_weights is not None:
            with np.errstate(over='ignore'):
                z = population.astype(np.float64) / std
            normalized = _bincount(np.searchsorted(_STD_EDGES, z, side='right'), len(normalized), population_weights)
        else:
            normalized = std_hist
    charts['std_hist'] = _chart(_STD_X if std else [], normalized / max(1,n) if std else [],
                                "x / std（两端含溢出桶）", freq_label)
    metrics.update(spatial_metrics)
    charts.update(spatial_charts)
    return {"metrics": metrics, "charts": charts}
