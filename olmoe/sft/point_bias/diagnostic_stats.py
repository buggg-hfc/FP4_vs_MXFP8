"""Compact paired statistics for sampled GEMM outputs before their BF16 output cast.

Only the subtraction is in FP32. ULP scaling, relative errors, reductions and
Chan's pooled moments are FP64. Row 0 covers all selected scalar coordinates.
Rows 1–5 optionally cover disjoint rank bands of |reference| for a single GEMM.
"""
from __future__ import annotations

import hashlib
import math
import random



BAND_EDGES = (0, 10, 30, 50, 70, 100)
SIGN_CLASSES = ("same_direction_shrink", "same_direction_equal", "same_direction_expand",
                "zeroed", "sign_flip")
_COUNT_COLUMNS = ("ref_nonzero_count", "ref_zero_count", "ref_zero_est_nonzero_count",
                  *(f"{name}_count" for name in SIGN_CLASSES))
_SUM_COLUMNS = ("ulp_sum", "abs_relative_sum", "abs_error_sum", "error_sum")
STAT_COLUMNS = ("n", "mean_ref", "m2_ref", "mean_est", "m2_est", *_SUM_COLUMNS,
                *_COUNT_COLUMNS, "nonfinite_count")
_STAT_INDEX = {key: i for i, key in enumerate(STAT_COLUMNS)}


def coordinate_indices(seed, module, direction, shape, limit, device=None):
    """Sorted uniform sample without replacement, independent of training RNG or step.

    random.sample on range uses O(limit) memory, including for large expert weights.
    A result of None requests all elements when they already fit within the cap.
    """
    import torch
    size = math.prod(shape)
    if limit == "all":
        return None
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("coordinate limit must be positive")
    if size <= limit:
        return None
    key = f"{seed}|{module}|{direction}|{','.join(str(d) for d in shape)}".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))
    return torch.tensor(sorted(rng.sample(range(size), limit)), dtype=torch.long, device=device)


def paired_vector(reference, estimate, *, bands=False, with_nonzero=False):
    """Summarize an aligned pair. with_nonzero appends six matching filtered band rows.

    Can be used on GPU without host synchronization. Nonfinite detection is
    deferred until raw_from_vector so all ranks finish the same collectives.
    """
    import torch
    if reference.shape != estimate.shape or reference.device != estimate.device:
        raise ValueError("paired scalar samples must have the same shape and device")
    ref32 = reference.detach().reshape(-1).float()
    est32 = estimate.detach().reshape(-1).float()
    k = len(BAND_EDGES)
    rows = torch.zeros((k * (2 if with_nonzero else 1), len(STAT_COLUMNS)), device=reference.device, dtype=torch.float64)
    size = ref32.numel()
    if not size:
        return rows
    delta32 = est32 - ref32
    finite = torch.isfinite(delta32)
    ref = torch.where(finite, ref32, 0).double()
    est = torch.where(finite, est32, 0).double()
    delta = torch.where(finite, delta32, 0).double()
    r, e, err = ref.abs(), est.abs(), delta.abs()
    nonzero = r != 0
    # 2^-133 is one BF16 ULP throughout its subnormal/zero range.
    ulp = torch.ldexp(torch.ones_like(r), torch.frexp(r).exponent - 8).clamp_min(2.0**-133)
    ulp = torch.where(nonzero, ulp, 2.0**-133)
    same = nonzero & (e != 0) & (torch.signbit(ref) == torch.signbit(est))
    rel = torch.where(nonzero, err / torch.where(nonzero, r, 1.0), 0.0)
    # First two columns are the original values used only for centered moments.
    obs = torch.stack((ref, est, err / ulp, rel, err, delta, nonzero, ~nonzero,
                       ~nonzero & (e != 0), same & (e < r), same & (e == r),
                       same & (e > r), nonzero & (e == 0), nonzero & (e != 0) & ~same,
                       ~finite), dim=-1)

    def reduce_into(row, values):
        n = values.shape[0]
        if n:
            var, mean = torch.var_mean(values[:, :2], dim=0, correction=0)
            row[0] = n
            row[1:5:2] = mean
            row[2:5:2] = var * n
            row[5:] = values[:, 2:].sum(0)

    def summarize(i, values):
        reduce_into(rows[i], values)
        if with_nonzero and values.shape[0]:
            # Keep the original sample and percentile membership. A mask avoids
            # dynamic-size indexing (and the associated CUDA host synchronization).
            mask = values[:, 0].ne(0)
            subset = rows[k+i]
            n = mask.sum(dtype=torch.float64)
            coords = values[:, :2]
            mean = (coords * mask[:, None]).sum(0) / n.clamp_min(1)
            subset[0] = n
            subset[1:5:2] = mean
            subset[2:5:2] = ((coords - mean).square() * mask[:, None]).sum(0)
            subset[5:] = (values[:, 2:] * mask[:, None]).sum(0)

    summarize(0, obs)
    if bands:
        ordered = obs[torch.argsort(r, stable=True)]
        cuts = [size * percent // 100 for percent in BAND_EDGES]
        for i, (start, stop) in enumerate(zip(cuts, cuts[1:]), 1):
            summarize(i, ordered[start:stop])
    return rows


def merge_vectors(a, b):
    """Pool disjoint tensor states of shape [..., len(STAT_COLUMNS)] using Chan moments."""
    if a.shape != b.shape or a.shape[-1] != len(STAT_COLUMNS):
        raise ValueError("incompatible paired statistic vectors")
    out = a + b
    na, nb = a[..., 0:1], b[..., 0:1]
    n = out[..., 0:1].clamp_min(1)
    mean_a, mean_b = a[..., 1:5:2], b[..., 1:5:2]
    diff = mean_b - mean_a
    out[..., 1:5:2] = mean_a + diff * (nb / n)
    out[..., 2:5:2] += diff.square() * (na * (nb / n))
    return out


def raw_from_vector(vector):
    """Materialize one row of sufficient statistics (usually after the single DDP gather)."""
    if vector.ndim != 1 or vector.numel() != len(STAT_COLUMNS):
        raise ValueError("expected a single paired statistic row")
    raw = dict(zip(STAT_COLUMNS, vector.detach().tolist()))
    if raw.pop("nonfinite_count"):
        raise FloatingPointError("nonfinite paired GEMM output or FP32 delta")
    for key in ("n", *_COUNT_COLUMNS):
        raw[key] = int(raw[key])
    return raw


def paired_stats(reference, estimate, *, bands=False):
    rows = paired_vector(reference, estimate, bands=bands).cpu()
    return raw_from_vector(rows[0]), [raw_from_vector(row) for row in rows[1:]] if bands else []


def legacy_nonzero(raw):
    """Recover only sufficient statistics identifiable from an old pooled observation."""
    n, nz = raw["n"], raw["ref_nonzero_count"]
    if n == nz:
        return dict(raw)
    if not nz:
        return {k: 0 for k in raw}
    out = dict(raw, n=nz, ref_zero_count=0, ref_zero_est_nonzero_count=0)
    removed = n - nz
    for name in ("ref", "est"):
        mean = raw[f"mean_{name}"] * (n/nz)
        out[f"mean_{name}"] = mean
        out[f"m2_{name}"] = 0. if nz == 1 else max(0., raw[f"m2_{name}"] - mean**2 * (removed * nz/n))
    if raw["ref_zero_est_nonzero_count"]:
        # The estimates at the excluded coordinates were not retained separately.
        for field in ("mean_est", "m2_est", "ulp_sum", "abs_error_sum", "error_sum"):
            out[field] = None
    return out


def merge_stats(a, b):
    """Pool two JSON-compatible sufficient-statistic rows without averaging their means."""
    if not a or not a.get("n"):
        return dict(b or {})
    if not b or not b.get("n"):
        return dict(a)
    na, nb = a["n"], b["n"]
    n = na + nb
    out = {k: a[k] + b[k] if a[k] is not None and b[k] is not None else None
           for k in (*_SUM_COLUMNS, *_COUNT_COLUMNS)}
    out["n"] = n
    for name in ("ref", "est"):
        mean, m2 = f"mean_{name}", f"m2_{name}"
        if a[mean] is None or b[mean] is None:
            out[mean] = out[m2] = None
            continue
        diff = b[mean] - a[mean]
        out[mean] = a[mean] + diff * (nb / n)
        out[m2] = a[m2] + b[m2] + diff * diff * (na * (nb / n))
    return out


def finish_stats(stats):
    """Compute one step's means/rates. Only error_sum and n carry into cumulative E[Δ]."""
    n = stats.get("n", 0)
    nz = stats.get("ref_nonzero_count", 0)
    out = {"n": n, **{key: stats.get(key, 0) for key in _COUNT_COLUMNS}}
    if n != nz + out["ref_zero_count"] or nz != sum(out[f"{s}_count"] for s in SIGN_CLASSES):
        raise ValueError("inconsistent paired counts")
    out.update(ulp_mean=stats["ulp_sum"] / n if n and stats["ulp_sum"] is not None else None,
               relative_mae=stats["abs_relative_sum"] / nz if nz else None,
               mae=stats["abs_error_sum"] / n if n and stats["abs_error_sum"] is not None else None,
               signed_mean=stats["error_sum"] / n if n and stats["error_sum"] is not None else None,
               variance_retention=stats["m2_est"] / stats["m2_ref"] if stats.get("m2_ref", 0) > 0 and stats.get("m2_est") is not None else None)
    out.update({f"{s}_rate": out[f"{s}_count"] / nz if nz else None for s in SIGN_CLASSES})
    return out
