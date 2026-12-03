"""Chunked raw-value and last-axis block diagnostics on the selected CUDA device."""
from __future__ import annotations

import math

import numpy as np

from deepseek_numeric import rawstats as raw


def _add_counts(hist, labels):
    import torch
    labels = labels.reshape(-1).long()
    hist.scatter_add_(0, labels, torch.ones_like(labels))


def _decoded(part, words):
    import torch
    if words:
        return (part.to(torch.int32) << 16).view(torch.float32)
    return part


def _census(source, words, device, chunk_size):
    import torch
    from pq_gpu_common import iter_chunks

    hist = torch.zeros(65536, dtype=torch.int64, device=device)
    for p in iter_chunks(source, device, chunk_size):
        if words:
            codes = p.int() & 65535
        else:
            f = p.float().contiguous()
            bits = f.view(torch.int32)
            # Ignore NaN payload bits, whose upper word may otherwise look like infinity.
            bad = torch.isfinite(f) & ((bits & 65535) != 0)
            if not p.is_floating_point():
                bad = bad | (f.to(p.dtype) != p)
            elif p.dtype == torch.float64:
                bad = bad | ((p != f.double()) & ~torch.isnan(p))
            if bool(bad.any()):
                return None
            codes = torch.where(torch.isnan(f), 0x7fc0, (bits >> 16) & 65535)
        _add_counts(hist, codes)
    counts = hist.cpu().numpy()
    used = np.flatnonzero(counts)
    return (used.astype(np.uint32) << 16).view(np.float32), counts[used]


def _sample_update(s, finite):
    """Use the CPU oracle's same random draws; transfer only the chosen subset."""
    import torch
    size = finite.numel()
    if not size:
        return
    total = s.n + size
    if total <= s.capacity:
        s.buffer[s.n:total] = finite.cpu().numpy()
    else:
        if max(s.n, size) < 10**9:
            n_new = int(s.rng.hypergeometric(size, s.n, s.capacity))
        else:
            n_new = int(np.count_nonzero(s.rng.choice(total, s.capacity, replace=False) >= s.n))
        if n_new:
            filled = min(s.n, s.capacity)
            replaced = filled - (s.capacity - n_new)
            if n_new != size:
                ix = s.rng.choice(size, n_new, replace=False)
                finite = finite[torch.as_tensor(ix, dtype=torch.int64, device=finite.device)]
            sample = finite.cpu().numpy()
            if replaced:
                s.buffer[s.rng.choice(filled, replaced, replace=False)] = sample[:replaced]
            s.buffer[filled:s.capacity] = sample[replaced:]
    s.n = total


def _general(source, device, chunk_size, sample_size, seed):
    import torch
    from pq_gpu_common import iter_chunks

    acc = raw._Accumulator()
    sample = raw._Sample(sample_size, seed)
    signed = torch.zeros(2 * raw._LIMIT + 1, dtype=torch.int64, device=device)
    mantissa = torch.zeros(16, dtype=torch.int64, device=device)
    invalid = torch.zeros(3, dtype=torch.int64, device=device)
    for p in iter_chunks(source, device, chunk_size):
        invalid += torch.stack((torch.isnan(p).sum(), torch.isposinf(p).sum(), torch.isneginf(p).sum()))
        vals = p[torch.isfinite(p)].double()
        nc = vals.numel()
        if not nc:
            continue
        magnitude = vals.abs()
        nz = magnitude > 0
        frac, exponent = torch.frexp(magnitude)
        significand = frac * 2 - 1
        ids = ((exponent.long() - 1 - raw._FIRST_EXP) * raw._DIV
               + (significand * raw._DIV).long() + 1)
        ids = torch.where(nz, torch.where(vals < 0, -ids, ids), 0)
        _add_counts(signed, ids + raw._LIMIT)
        # A spare bin for zeros avoids a second masked gather.
        mbin = torch.where(nz, (significand * 16).long(), 0)
        _add_counts(mantissa, mbin)
        mantissa[0] -= (~nz).sum()

        lower, upper = torch.aminmax(vals)
        scale = torch.maximum(torch.maximum(lower.abs(), upper.abs()), vals.new_tensor(acc.scale))
        v = vals / torch.where(scale == 0, 1., scale)
        mu = v.mean()
        d = v - mu
        sq = d.square()
        stats = torch.stack((lower, upper, magnitude.min(), scale, mu, v.abs().mean(),
                             sq.mean(), (sq*d).mean(), sq.square().mean())).cpu().tolist()
        lo, hi, smallest, scl, mean, absm, c2, c3, c4 = stats
        acc.minimum = lo if acc.minimum is None else min(lo, acc.minimum)
        acc.maximum = hi if acc.maximum is None else max(hi, acc.maximum)
        acc.abs_min = smallest if acc.abs_min is None else min(smallest, acc.abs_min)
        acc.merge_moments(nc, scl, mean, absm, c2, c3, c4)
        _sample_update(sample, vals)
    acc.nan, acc.pinf, acc.ninf = invalid.cpu().tolist()
    acc.hist = signed.cpu().numpy()
    acc.significand = mantissa.cpu().numpy()
    return acc, sample.values


def _rows(source, shape, device, chunk_size, words):
    from pq_gpu_common import iter_chunks
    width = shape[-1] if shape else 1
    if not math.prod(shape):
        return
    if width <= chunk_size:
        aligned = (chunk_size // width) * width
        for part in iter_chunks(source, device, aligned):
            yield _decoded(part, words).reshape(-1, width), 0
        return
    # For a very long last axis, split a single row at block boundaries.
    step = max(32, (chunk_size // 32) * 32)
    for index in np.ndindex(tuple(shape[:-1])):
        row = source[index] if index else source
        for k, part in enumerate(iter_chunks(row, device, step)):
            yield _decoded(part, words).reshape(1, -1), k*step


def _block_energy(squares):
    """Reduce up to 32 positive terms in the CPU report's NumPy sum order.

    The cutoff at exactly one half is observable for blocks with two identical
    peaks and sub-ULP contributions. A different addition tree can change the
    histogram bin and half-share count even with FP64 terms.
    """
    width = squares.shape[1]
    if width < 8:
        energy = squares[:, 0]
        start = 1
    else:
        start = width // 8 * 8
        lanes = squares[:, :8]
        for j in range(8, start, 8):
            lanes = lanes + squares[:, j:j+8]
        for _ in range(3):
            lanes = lanes[:, ::2] + lanes[:, 1::2]
        energy = lanes[:, 0]
    for j in range(start, width):
        energy = energy + squares[:, j]
    return energy


def _details(source, words, shape, device, chunk_size, q999, std, scale, energy, n, need_std_hist):
    import torch
    width = shape[-1] if shape else 1
    i64 = dict(dtype=torch.int64, device=device)
    f64 = dict(dtype=torch.float64, device=device)
    counts = torch.zeros(3, **i64)
    channels = torch.zeros(width, **i64) if len(shape) >= 2 and width <= 131072 else None
    sums = torch.zeros(2, **f64)
    block_counts = torch.zeros(4, **i64)
    histogram = torch.zeros(33, **i64)
    std_hist = torch.zeros(len(raw._STD_X) + 1, **i64)
    edges = torch.as_tensor(raw._STD_EDGES, **f64) if need_std_hist else None
    total = 0

    def blocks_stats(x):
        nonlocal total
        total += x.shape[0]
        peak = x.amax(dim=1)
        finite = torch.isfinite(peak)
        ok = finite & (peak > 0)
        normalized = x / torch.where(ok, peak, 1.).unsqueeze(1)
        shares = torch.where(ok, _block_energy(normalized.square()).reciprocal(), 0.)
        block_counts.add_(torch.stack(((~finite).sum(), (peak == 0).sum(), ok.sum(), (shares >= .5).sum())))
        sums[0] += shares.sum()
        bucket = torch.where(ok, (shares * 32).long().clamp(0,31), 32)
        _add_counts(histogram, bucket)

    for rows, offset in _rows(source, shape, device, chunk_size, words):
        r = rows.double()
        mag = r.abs()
        finite = torch.isfinite(r)
        if std is not None:
            counts[0] += (finite & (mag > 3 * std)).sum()
            counts[1] += (finite & (mag > 6 * std)).sum()
        if q999 is not None:
            above = finite & (mag > q999)
            count_by_channel = above.sum(dim=0)
            counts[2] += count_by_channel.sum()
            if channels is not None:
                channels[offset:offset+rows.shape[1]] += count_by_channel
            if scale:
                # CUDA floating division by a host scalar may compile to reciprocal-multiply.
                # Keep the arbitrary FP64 scale on-device as in the CPU reference division.
                normalized = torch.where(above, mag, 0.) / mag.new_tensor(scale)
                sums[1] += normalized.square().sum()
        if need_std_hist:
            z = r / r.new_tensor(std)
            ids = torch.bucketize(z.contiguous(), edges, right=True)
            _add_counts(std_hist, torch.where(finite, ids, len(raw._STD_X)))
        whole = (mag.shape[1] // 32) * 32
        if whole:
            blocks_stats(mag[:, :whole].reshape(-1, 32))
        if whole < mag.shape[1]:
            blocks_stats(mag[:, whole:])

    count3, count6, countq = counts.cpu().tolist()
    invalid, zero, valid, half = block_counts.cpu().tolist()
    sum_share, out_energy = sums.cpu().tolist()
    channel_counts = channels.cpu().numpy() if channels is not None else np.empty(0, np.int64)
    candidates = np.flatnonzero(channel_counts)
    top = candidates[np.argsort(-channel_counts[candidates], kind='stable')[:16]]
    hottest = int(top[0]) if top.size else None
    top.sort()
    metrics = dict(block32_count=total, block32_nonfinite_count=invalid,
                   block32_zero_count=zero, block32_valid_count=valid,
                   block32_peak_energy_share_mean=raw._ratio(sum_share, valid),
                   block32_peak_energy_share_ge_half_fraction=raw._ratio(half, valid),
                   abs_gt_3std_fraction=raw._ratio(count3, n), abs_gt_6std_fraction=raw._ratio(count6, n),
                   abs_gt_p99_9_count=countq, abs_gt_p99_9_fraction=raw._ratio(countq, n),
                   abs_gt_p99_9_energy_share=raw._ratio(out_energy, energy),
                   top_channel_abs_p99_9=hottest,
                   top_channel_abs_p99_9_hits=int(channel_counts[hottest]) if hottest is not None else None)
    charts = dict(block32_peak_energy_hist=raw._chart((np.arange(32)+.5)/32, histogram[:32].cpu().numpy()/max(1,valid),
                      "末轴每 32 个元素中峰值的平方能量占比", "占全有限非零块的比例"),
                  outlier_channels=raw._chart(top, channel_counts[top], "末轴通道编号（频次前 16）",
                      "超过本张量 |x| P99.9 的元素数"))
    return metrics, charts, std_hist[:-1].cpu().numpy() if need_std_hist else None


def raw_stats(tensor, *, device, chunk_size, sample_size, seed=42):
    """Produce the raw statistics/report schema using bounded on-device reductions."""
    import torch
    if chunk_size < 1 or sample_size < 1:
        raise ValueError("chunk_size and sample_size must be positive")
    source = tensor.detach() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    shape = tuple(source.shape)
    words = isinstance(source, torch.Tensor) and source.dtype == torch.bfloat16
    if words:
        source = source.view(torch.int16)
    with torch.no_grad():
        census = _census(source, words, device, chunk_size)
        if census is None:
            acc, values = _general(source, device, chunk_size, sample_size, seed)
            weights = None
            nq = len(values)
            method = "exact_values" if nq == acc.n else "uniform_sample_without_replacement"
        else:
            # This histogram has at most 65536 entries, regardless of tensor size.
            # The weighted summary uses the identical CPU aggregation order.
            values, weights = census
            acc = raw._Accumulator()
            acc.update(values, weights)
            finite = np.isfinite(values)
            values, weights = values[finite], weights[finite]
            nq, method = acc.n, "exact_bf16_census"

        def details(q999, std, scale, energy, n, need_std_hist):
            return _details(source, words, shape, device, chunk_size, q999, std, scale, energy, n, need_std_hist)

        return raw._finish_raw(math.prod(shape), acc, values, weights, method, nq, details)
