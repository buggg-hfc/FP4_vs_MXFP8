"""Pool signed frequencies by element count and compute group-level distribution statistics."""
from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np


COUNTS = ("n_total", "n_finite", "n_positive", "n_negative", "n_zero", "n_nan", "n_posinf", "n_neginf")
QUANTILES = {"p001": (1, 1000), "p01": (1, 100), "p10": (1, 10), "p50": (1, 2),
             "p90": (9, 10), "p99": (99, 100), "p999": (999, 1000), "p9999": (9999, 10000)}
TOP = {"energy_top_1pct": 100, "energy_top_0p1pct": 1000, "energy_top_0p01pct": 10000}
PRESETS = ((), ("role",), ("role", "step"), ("role", "layer"), ("role", "rank"),
           ("role", "step", "layer"))
VERSION = "dsv-distribution-v1"


def select_records(records, *, roles=None, steps=None, ranks=None, layers=None, key=None):
    """Filter records by dimension membership, then regex search on the internal key (root='')."""
    criteria = {}
    for field, values in (("role", roles), ("step", steps), ("rank", ranks), ("layer", layers)):
        if values is not None:
            if isinstance(values, (str, int, np.integer)):
                values = [values]
            criteria[field] = {str(v) for v in values}
    pattern = re.compile(key) if key is not None else None
    return [record for record in records if
            all(str(record["meta"].get(field)) in choices for field, choices in criteria.items())
            and (pattern is None or pattern.search(record["meta"].get("key", "")))]


class _Ledger:
    """Align all supports once, so repeated preset groups sum integer frequencies cheaply."""
    def __init__(self, records):
        self.records = list(records)
        local = []
        for record in self.records:
            profile = record.get("profile")
            if not isinstance(profile, dict) or profile.get("mode") not in {"exact", "approx"}:
                raise ValueError("A signed frequency profile is missing or invalid; rerun the tensor analysis.")
            values = np.asarray(profile["values"], dtype=np.float64)
            counts = np.asarray(profile["counts"])
            if values.ndim != 1 or counts.shape != values.shape:
                raise ValueError("Profile values and counts must be equal-length vectors.")
            if counts.size and (counts.dtype.kind not in "iu" or np.any(counts < 1)):
                raise ValueError("Observed support counts must be positive integers.")
            counts = counts.astype(np.int64, copy=False)
            if not np.isfinite(values).all() or np.any(values[:-1] >= values[1:]):
                raise ValueError("Expected unique, sorted, finite signed support values.")
            if int(counts.sum()) != record["summary"]["n_finite"]:
                raise ValueError("Profile counts do not match the tensor's finite element count.")
            local.append((values, counts))
        self.grid = np.unique(np.concatenate([v for v, _ in local])) if local else np.empty(0, dtype=np.float64)
        self.entries = [(np.searchsorted(self.grid, v), c) for v, c in local]

    def aggregate(self, indices):
        records = [self.records[i] for i in indices]
        mode = ("approx" if any(r["profile"]["mode"] == "approx" and r["summary"]["n_finite"]
                                for r in records) else "exact")
        hist = np.zeros(len(self.grid), dtype=np.int64)
        for ix in indices:
            ids, counts = self.entries[ix]
            # Source profiles have unique ids; indexed addition preserves int64 counts exactly.
            hist[ids] += counts
        keep = hist > 0
        v, n = self.grid[keep], hist[keep]
        return v, n, mode, _summary(records, v, n, mode)


def _nearest(values, counts, numerator, denominator):
    rank = (int(counts[-1]) * numerator + denominator - 1) // denominator
    return float(values[np.searchsorted(counts, rank)])


def _summary(records, vals, counts, mode):
    items = [r["summary"] for r in records]
    s = {key: sum(int(x[key]) for x in items) for key in COUNTS}
    s.update(n_tensors=len(items), profile_mode=mode)
    n = s["n_finite"]
    if s["n_positive"] + s["n_negative"] + s["n_zero"] != n:
        raise ValueError("Positive, negative and zero counts do not sum to the finite count.")
    if n + s["n_nan"] + s["n_posinf"] + s["n_neginf"] != s["n_total"]:
        raise ValueError("Finite and nonfinite counts do not sum to the element count.")
    valid = [x for x in items if x["n_finite"]]
    s.update({k: None for k in ("min", "max", "absmax", "mean", "std", "rms", "absmax_over_rms",
                                 "zero_rate", *QUANTILES, *TOP)})
    s.update({"abs_" + k: None for k in QUANTILES})
    for k in (3, 6, 10):
        s.update({f"hits_gt_{k}rms": 0, f"rate_gt_{k}rms": None, f"energy_gt_{k}rms": None})
    s.update(positive_hits_gt_6rms=0, negative_hits_gt_6rms=0)
    if not valid:
        return s
    s["min"] = min(x["min"] for x in valid)
    s["max"] = max(x["max"] for x in valid)
    scale = max(abs(s["min"]), abs(s["max"]))
    s["absmax"] = scale
    s["zero_rate"] = s["n_zero"] / n
    weights = [x["n_finite"] / n for x in valid]
    # The sum of absolute scaled means is bounded by the largest finite magnitude.
    # fsum retains small residuals across positive/negative cancellation.
    try:
        mean = math.fsum(w * x["mean"] for w, x in zip(weights, valid))
    except OverflowError:   # Rounded weights may sum just above 1 at the float64 endpoint.
        mean = max(-1., min(1., math.fsum(w * (x["mean"] / scale) for w,x in zip(weights,valid)))) * scale
    s["mean"] = min(s["max"], max(s["min"], mean))
    roots = [math.sqrt(w) for w in weights]
    # hypot avoids overflow/underflow while combining within- and between-tensor variances.
    within = [root*x["std"] for root, x in zip(roots, valid)]
    between = []
    for root, x in zip(roots, valid):
        d = x["mean"] - s["mean"]
        between.append(root*d if math.isfinite(d) else (root*x["mean"] - root*s["mean"]))
    s["std"] = min(scale, math.hypot(*within, *between))
    s["rms"] = min(scale, math.hypot(*(root*x["rms"] for root, x in zip(roots, valid))))
    signed_cdf = counts.cumsum()
    mags, inverse = np.unique(np.abs(vals), return_inverse=True)
    mag_counts = np.zeros(len(mags), dtype=np.int64)
    np.add.at(mag_counts, inverse, counts)
    abs_cdf = mag_counts.cumsum()
    for key, (num, den) in QUANTILES.items():
        s[key] = _nearest(vals, signed_cdf, num, den)
        s["abs_" + key] = _nearest(mags, abs_cdf, num, den)
    unit = mags / scale if scale else np.zeros_like(mags)
    # Fractions use the same source/representative distribution in numerator and denominator.
    bin_energy = unit**2 * mag_counts
    energy = float(bin_energy.sum())
    rms_unit = s["rms"] / scale if scale else 0.
    if mode == "exact":
        # Form the test in normalized coordinates to handle subnormals whose physical RMS rounds to zero.
        rms_unit = math.sqrt(energy / n)
        if 0 < scale < np.finfo(np.float64).tiny * 1024:
            # Tiny source means and RMS values may round before group aggregation.
            # The exact support can recover one final rounding in original units.
            normalized = vals / scale
            weights = counts.astype(np.float64) / n
            mean_unit = math.fsum((normalized * weights).tolist())
            variance_unit = math.fsum(((normalized - mean_unit)**2 * weights).tolist())
            s["mean"] = max(-1., min(1., mean_unit)) * scale
            s["rms"] = min(1., rms_unit) * scale
            s["std"] = min(1., math.sqrt(variance_unit)) * scale
    s["absmax_over_rms"] = 1. / rms_unit if rms_unit else None
    for k in (3, 6, 10):
        hits = unit > k * rms_unit
        cnt = int(mag_counts[hits].sum())
        s[f"hits_gt_{k}rms"] = cnt
        s[f"rate_gt_{k}rms"] = cnt / n
        s[f"energy_gt_{k}rms"] = min(1., float(bin_energy[hits].sum()) / energy) if energy else None
        if k == 6:
            pos = int(counts[hits[inverse] & (vals > 0)].sum())
            s["positive_hits_gt_6rms"] = pos
            s["negative_hits_gt_6rms"] = cnt - pos
    if energy:
        for key, d in TOP.items():
            keep = (n + d - 1) // d
            i = int(np.searchsorted(abs_cdf, n - keep + 1))
            tied = int(abs_cdf[i]) - (n - keep)
            top_energy = float(bin_energy[i+1:].sum()) + tied * unit[i]**2
            s[key] = min(1., float(top_energy / energy))
    return s


def pool_records(records):
    """Element-weighted pooled signed support and metrics. Inputs are successful tensor records only."""
    ledger = _Ledger(records)
    values, counts, mode, summary = ledger.aggregate(range(len(ledger.records)))
    return {"format": VERSION, "profile": {"mode": mode, "values": values.tolist(), "counts": counts.tolist()},
            "summary": summary}


def group_rows(records):
    """Yield flat CSV rows for preset groups; groups contain only observed tensor records."""
    ledger = _Ledger(records)
    for fields in PRESETS:
        groups = defaultdict(list)
        for i, record in enumerate(ledger.records):
            groups[tuple(record["meta"][field] for field in fields)].append(i)
        for values, indices in sorted(groups.items()):
            _, _, _, summary = ledger.aggregate(indices)
            yield {"grouping": "_".join(fields) or "all", **dict.fromkeys(("role","step","rank","layer")),
                   **dict(zip(fields, values)), **summary}
