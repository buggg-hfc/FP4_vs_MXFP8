"""Pool SFT v2 coordinate summaries for GPU-free reports."""
SIGN_CLASSES = ("same_direction_shrink", "same_direction_equal", "same_direction_expand",
                "zeroed", "sign_flip")
_COUNT_COLUMNS = ("ref_nonzero_count", "ref_zero_count", "ref_zero_est_nonzero_count",
                  *(f"{name}_count" for name in SIGN_CLASSES))
_SUM_COLUMNS = ("ulp_sum", "abs_relative_sum", "abs_error_sum", "error_sum")


def merge_stats(a, b):
    """Pool two JSON-compatible sufficient-statistic rows without averaging their means."""
    if not a or not a.get("n"):
        return dict(b or {})
    if not b or not b.get("n"):
        return dict(a)
    na, nb = a["n"], b["n"]
    n = na + nb
    out = {k: a[k] + b[k] for k in (*_SUM_COLUMNS, *_COUNT_COLUMNS)}
    out["n"] = n
    for name in ("ref", "est"):
        mean, m2 = f"mean_{name}", f"m2_{name}"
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
    out.update(ulp_mean=stats["ulp_sum"] / n if n else None,
               relative_mae=stats["abs_relative_sum"] / nz if nz else None,
               mae=stats["abs_error_sum"] / n if n else None,
               signed_mean=stats["error_sum"] / n if n else None,
               variance_retention=stats["m2_est"] / stats["m2_ref"] if stats.get("m2_ref", 0) > 0 else None)
    out.update({f"{s}_rate": out[f"{s}_count"] / nz if nz else None for s in SIGN_CLASSES})
    return out
