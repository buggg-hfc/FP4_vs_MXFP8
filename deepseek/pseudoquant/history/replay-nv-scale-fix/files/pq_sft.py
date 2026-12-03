"""Shared-input SFT diagnostics for DeepSeek BF16 pseudoquantized tensors.

DeepSeek pair_stats uses the same FP32 signed difference, reference BF16-ULP
spacing, sign classes, centered variance ratio and signed histogram edges as
OLMoE SFT v2. Means use all finite pairs. The rank profiles use a deterministic
uniform sample; temporal accumulation belongs to the separate tensor reducer.
"""
import math

import numpy as np

from deepseek_numeric.decoder import _bf16_bits
from deepseek_numeric.pairmetrics import (
    _RANK_EDGES, _SIGN_LABELS, _SIGN_NAMES, _chart, _kl, _pairs, _sample_indices,
    _sft_delta, _ulp_error, _valid_sft_pairs, pair_stats,
)
from deepseek_numeric.rawstats import _storage


def applied_bf16(x):
    """Round a raw GEMM output to the BF16 boundary and return an FP32 carrier."""
    if hasattr(x, 'detach'):
        import torch
        return x.detach().to(dtype=torch.bfloat16).float()
    array = np.asarray(x, dtype=np.float32)
    result = np.empty(array.shape, dtype=np.float32)
    # Limit BF16-rounding temporaries for full local dW.
    out_bits = result.view(np.uint32).reshape(-1)
    for start in range(0, result.size, 1 << 18):
        stop = min(start + (1 << 18), result.size)
        out_bits[start:stop] = _bf16_bits(array.flat[start:stop]).astype(np.uint32) << 16
    return result


def _sample_finite(ref, est, count, chunk_size, sample_size, seed):
    n = min(sample_size, count)
    if not n:
        return np.empty((0, 2), dtype=np.float64)
    selected = _sample_indices(count, sample_size, seed)
    if count == math.prod(ref.shape):
        # Read only sampled values. Select logical coordinates even for a
        # transposed matrix, without a materialized contiguous full copy.
        def gather(t):
            storage, encoding = _storage(t)
            a = storage.ravel() if selected is None else storage.flat[selected]
            if isinstance(encoding, str):
                a = (a.astype(np.uint32) << 16).view(np.float32)
            elif encoding is not None:
                a = encoding[a]
            return a.astype(np.float32, copy=False)
        return np.column_stack((gather(ref), gather(est))).astype(np.float64)
    # pair_stats samples uniformly in the order of finite pairs even if some
    # coordinates were masked. Use the same indexing when reconstructing bands.
    sample = np.empty((n, 2), dtype=np.float64)
    offset = 0
    for a, b in _pairs(ref, est, chunk_size):
        r, e, _ = _valid_sft_pairs(a, b)
        end = offset + len(r)
        if selected is None:
            sample[offset:end, 0], sample[offset:end, 1] = r, e
        else:
            lo, hi = np.searchsorted(selected, (offset, end))
            local = selected[lo:hi] - offset
            sample[lo:hi, 0], sample[lo:hi, 1] = r[local], e[local]
        offset = end
    return sample


def _band_metrics(r, e):
    size = r.size
    nz, vnz = r != 0, e != 0
    nref = int(nz.sum())
    same = nz & vnz & (np.signbit(r) == np.signbit(e))
    ar, ae = np.abs(r), np.abs(e)
    masks = (same & (ae < ar), same & (ae == ar), same & (ae > ar), nz & ~vnz, nz & vnz & ~same)
    err = np.abs(_sft_delta(r, e))
    ref_var = np.var(r) if size else 0
    metrics = dict(
        mae=float(err.mean()) if size else None,
        relative_mae=float((err[nz] / ar[nz]).mean()) if nref else None,
        ulp_mean=float(_ulp_error(r, err).mean()) if size else None,
        variance_retention=float(np.var(e) / ref_var) if ref_var else None,
        ref_nonzero_count=nref, ref_zero_count=size - nref,
        ref_zero_est_nonzero_count=int(np.count_nonzero(~nz & vnz)),
    )
    for name, mask in zip(_SIGN_NAMES, masks):
        count = int(np.count_nonzero(mask))
        metrics[name + '_count'] = count
        metrics[name + '_rate'] = count / nref if nref else None
    return metrics


_RANK_LABELS = {'mae': '平均绝对误差', 'relative_mae': '非零参考的平均绝对相对误差',
                'ulp_mean': '平均绝对 BF16 ULP', 'variance_retention': '方差留存率',
                'ref_nonzero_count': '参考非零元素数', 'ref_zero_count': '参考为零元素数',
                'ref_zero_est_nonzero_count': '参考为零、候选非零的元素数'}
for _name, _label in zip(_SIGN_NAMES, _SIGN_LABELS):
    _RANK_LABELS[_name + '_count'] = _label + '元素数'
    _RANK_LABELS[_name + '_rate'] = _label + '占非零参考比例'


def sft_pair_stats(ref, candidate, *, chunk_size, sample_size, seed=42, logits=False):
    """Add SFT-compatible scalar names, reverse histogram KL and rank-band diagnostics.

    For the present W, A, dY, Y, dX and dW operands logits always stays False.
    Histogram KL compares marginal tensor-value histograms, distinct from any
    model next-token KL, and uses 0.5 count smoothing in each of the shared bins.
    """
    result = pair_stats(ref, candidate, chunk_size=chunk_size, sample_size=sample_size,
                        seed=seed, logits=logits)
    metrics, charts = result['metrics'], result['charts']
    n = metrics['paired_finite_count']
    metrics.update(n=n, mae=metrics['abs_mean'], relative_mae=metrics['rel_mean'],
                   variance_retention=metrics['var_retention'], r_perp=metrics['orthogonal_relative_l2'])
    reverse = None
    if n:
        counts = [np.rint(np.asarray(charts['histogram_' + label + '_prob']['y']) * n).astype(np.int64)
                  for label in ('ref','candidate')]
        reverse = _kl(counts[1], counts[0], alpha=0.5)
    metrics['hist_kl_reverse'] = reverse
    metrics['hist_kl_jeffreys'] = metrics['hist_kl'] + reverse if reverse is not None else None

    sample = _sample_finite(ref, candidate, n, chunk_size, sample_size, seed)
    ordered = sample[np.argsort(np.abs(sample[:, 0]), kind='stable')]
    edges = [len(sample) * pct // 100 for pct in _RANK_EDGES]
    bands = [_band_metrics(*ordered[lo:hi].T) for lo, hi in zip(edges, edges[1:])]
    labels = charts['rank_band_count']['labels']
    for key, label in _RANK_LABELS.items():
        charts['rank_band_' + key] = _chart(range(len(bands)), [band[key] for band in bands],
                                             '采样 |参考值| 排名', label, labels=labels)
    return result
