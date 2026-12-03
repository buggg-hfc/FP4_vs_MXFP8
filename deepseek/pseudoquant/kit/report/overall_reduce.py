"""Pool report statistics over disjoint operator-output coordinates, using only the standard library."""
from collections import Counter, defaultdict
import math
from statistics import median

DIRECTIONS = {"Y": "fwd", "dX": "dgrad", "dW": "wgrad"}
SIGNS = ("same_direction_shrink", "same_direction_equal", "same_direction_expand", "zeroed", "sign_flip")
QUANTILES = tuple(f"{measure}_{p}" for measure in ("abs", "rel", "ulp")
                  for p in ("p50", "p90", "p99", "p999"))
DIMS = ("kind", "run", "role", "direction", "boundary", "step")


def raw_key(row, run=None):
    return ((row["run"] if run is None else run),
            *(row.get(k) for k in ("layer", "rank", "component", "expert", "microbatch",
                                    "step", "direction", "role", "boundary")),
            tuple(row.get("shape") or ()))


def operator_row(row):
    """Include one output per operator/direction/boundary, or its complete dW prefix."""
    if (row.get("quant_part") != "output" or row.get("role") not in DIRECTIONS
            or row.get("direction") != DIRECTIONS[row["role"]]):
        return False
    if row.get("kind") == "pair":
        return row.get("boundary") in ("raw_gemm", "applied_bf16")
    if row.get("kind") != "temporal" or row["role"] != "dW" or row.get("boundary") != "raw_gemm":
        return False
    observed = row.get("sampled_steps") or []
    expected = [s for s in row.get("expected_steps", []) if s <= row["step"]]
    return bool(expected and expected[-1] == row["step"] and observed == expected)


def _ratio(value, denominator):
    return value / denominator if denominator else None


class _Moments:
    def __init__(self):
        self.n = 0
        self.mean = self.ss = 0.

    def add(self, n, mean, std):
        self.merge_summary(n, mean, std * std * n)

    def merge_summary(self, n, mean, ss):
        if not n:
            return
        total = self.n + n
        shift = mean - self.mean
        self.ss += ss + shift * shift * (self.n / total) * n
        self.mean += shift * (n / total)
        self.n = total

    def merge(self, other):
        self.merge_summary(other.n, other.mean, other.ss)

    @property
    def std(self):
        return math.sqrt(self.ss / self.n) if self.n else None


class _Correlation:
    """Merge bivariate populations from their within-position population correlation."""
    def __init__(self):
        self.x = _Moments()
        self.y = _Moments()
        self.cross = 0.

    def add(self, n, mx, sx, my, sy, corr):
        if sx and sy and corr is None:
            return
        between = (mx - self.x.mean) * (my - self.y.mean) * (self.x.n / (self.x.n + n)) * n
        self.cross += (corr or 0.) * sx * sy * n + between
        self.x.add(n, mx, sx)
        self.y.add(n, my, sy)

    def result(self, n):
        denom = math.sqrt(self.x.ss) * math.sqrt(self.y.ss)
        if self.x.n == n and denom:
            return max(-1., min(1., self.cross / denom))
        return None

    def merge(self, other):
        n = other.x.n
        if not n:
            return
        between = (other.x.mean - self.x.mean) * (other.y.mean - self.y.mean) * (self.x.n / (self.x.n + n)) * n
        self.cross += other.cross + between
        self.x.merge(other.x)
        self.y.merge(other.y)


class _Histograms:
    def __init__(self):
        self.axis = None
        self.hist = None
        self.n = 0

    def add(self, charts, n):
        if not charts:
            return
        chart_pair = [charts.get(f"histogram_{name}_prob") for name in ("ref", "candidate")]
        if not all(chart_pair):
            return
        axis = chart_pair[0]["x"]
        if not axis or axis != chart_pair[1]["x"] or (self.axis is not None and axis != self.axis):
            raise ValueError("SFT histogram bin coordinates differ across records")
        if self.axis is None:
            self.axis = axis
            self.hist = [[0] * len(axis), [0] * len(axis)]
        for counts, chart in zip(self.hist, chart_pair):
            batch = [round(p * n) for p in chart["y"]]
            if len(batch) != len(axis) or min(batch) < 0 or sum(batch) != n:
                raise ValueError("Unable to reconstruct the integer SFT histogram counts")
            for i, value in enumerate(batch):
                counts[i] += value
        self.n += n

    def kl(self, n):
        if not n or self.n != n:
            return None, None, None
        # Add SFT's 0.5 pseudocount once, to the pooled counts. Both totals agree.
        a, b = self.hist
        normalizer = n + .5 * len(a)
        def divergence(x, y):
            return max(0., math.fsum((u + .5) * math.log((u + .5)/(v + .5))
                                    for u, v in zip(x, y)) / normalizer)
        forward, reverse = divergence(a, b), divergence(b, a)
        return forward, reverse, forward + reverse

    def merge(self, other):
        if other.axis is None:
            return
        if self.axis is None:
            self.axis = other.axis
            self.hist = [counts.copy() for counts in other.hist]
        else:
            if self.axis != other.axis:
                raise ValueError("SFT histogram bin coordinates differ across directions")
            for counts, extra in zip(self.hist, other.hist):
                for i, value in enumerate(extra):
                    counts[i] += value
        self.n += other.n


class _Pair:
    def __init__(self):
        self.counts = Counter()
        self.sums = Counter()
        self.bounds = {}
        self.d = _Moments()
        self.r = _Moments()
        self.v = _Moments()
        self.corr = _Correlation()
        self.sign_corr = _Correlation()
        self.alphas = _Moments()
        self.hists = _Histograms()
        self.quantiles = defaultdict(list)

    def add(self, m, ref, val, charts):
        n = m["paired_finite_count"]
        nz = m["rel_valid_count"]
        for name in ("paired_count", "paired_finite_count", "rel_valid_count", "pair_excluded_count",
                     "ref_nonfinite_count", "candidate_nonfinite_count", "ref_zero_est_nonzero_count",
                     "ref_zero_count", "ref_nonzero_count", *(k+"_count" for k in SIGNS)):
            self.counts[name] += m[name]
        if not n:
            return
        self.d.add(n, m["signed_mean"], m["signed_std"])
        e2 = m["mse"] * n
        self.sums["e2"] += e2
        self.sums["error"] += m["error_sum"]
        self.sums["abs"] += m["abs_mean"] * n
        self.sums["ulp"] += m["ulp_mean"] * n
        if nz:
            self.sums["rel"] += m["rel_mean"] * nz
        for k in ("signed_min", "signed_max", "abs_max", "ulp_max", "rel_max"):
            x = m[k]
            if x is not None:
                self.bounds[k] = (min if k == "signed_min" else max)(self.bounds.get(k, x), x)
        for k in QUANTILES:
            if m.get(k) is not None:
                self.quantiles[k].append(m[k])

        # The paired finite set is a subset of each raw finite set. Equal counts prove that
        # the cohorts match. Never use independent raw moments for a different population.
        r2 = None
        if ref is not None and ref["finite_count"] == n:
            self.r.add(n, ref["mean"], ref["std"])
            r2 = n * ref["rms"]**2
            self.corr.add(n, ref["mean"], ref["std"], m["signed_mean"], m["signed_std"], m["corr_ref_delta"])
            pos, neg = ref["positive_count"], ref["negative_count"]
            smean = (pos-neg)/n
            # Two-pass form for the three-point sign distribution avoids 1 - mean² cancellation.
            sstd = math.sqrt((pos*(1-smean)**2 + neg*(-1-smean)**2 + (n-pos-neg)*smean**2)/n)
            self.sign_corr.add(n, smean, sstd, m["signed_mean"], m["signed_std"], m["corr_sign_ref_delta"])
        elif nz == 0:
            r2 = 0.
        elif e2 and m["rel_l2"]:
            r2 = e2 / m["rel_l2"]**2
        if val is not None and val["finite_count"] == n:
            self.v.add(n, val["mean"], val["std"])
        if r2 is not None:
            self.counts["energy_support"] += n
            self.sums["r2"] += r2
            if r2 and m["alpha"] is not None and m["orthogonal_relative_l2"] is not None:
                # Each tensor's residual is perpendicular to its own reference. Pool that
                # energy and the differences of the local projection coefficients.
                self.alphas.add(r2, m["alpha"], 0.)
                self.sums["orth2"] += r2 * m["orthogonal_relative_l2"]**2
                self.counts["projection_support"] += n
            elif not r2:
                self.sums["orth2"] += e2
                self.counts["projection_support"] += n
        self.hists.add(charts, n)

    def merge(self, other):
        self.counts.update(other.counts)
        self.sums.update(other.sums)
        for key, value in other.bounds.items():
            extreme = min if key == "signed_min" else max
            self.bounds[key] = extreme(self.bounds.get(key, value), value)
        for key, values in other.quantiles.items():
            self.quantiles[key].extend(values)
        self.d.merge(other.d)
        self.r.merge(other.r)
        self.v.merge(other.v)
        self.alphas.merge(other.alphas)
        self.corr.merge(other.corr)
        self.sign_corr.merge(other.sign_corr)
        self.hists.merge(other.hists)

    def result(self):
        n, nz = self.d.n, self.counts["rel_valid_count"]
        s = self.sums
        r2 = s["r2"] if self.counts["energy_support"] == n else 0.
        projection_ok = r2 and self.counts["projection_support"] == n
        kl, reverse, jeff = self.hists.kl(n)
        result = {k:v for k,v in self.counts.items() if not k.endswith("_support")}
        result.update(mae=_ratio(s["abs"], n), rmse=math.sqrt(s["e2"]/n) if n else None,
                      mse=_ratio(s["e2"], n), signed_mean=self.d.mean if n else None, signed_std=self.d.std,
                      signed_mean_over_rmse=self.d.mean/math.sqrt(s["e2"]/n) if n and s["e2"] else None,
                      error_sum=s["error"] if n else None, relative_mae=_ratio(s["rel"], nz),
                      ulp_mean=_ratio(s["ulp"], n), rel_l2=math.sqrt(s["e2"]/r2) if r2 else None,
                      variance_retention=_ratio(self.v.ss, self.r.ss) if self.v.n == self.r.n == n else None,
                      alpha=self.alphas.mean if projection_ok else None,
                      orthogonal_relative_l2=math.sqrt((s["orth2"] + self.alphas.ss)/r2) if projection_ok else None,
                      corr_ref_delta=self.corr.result(n), corr_sign_ref_delta=self.sign_corr.result(n),
                      hist_kl=kl, hist_kl_reverse=reverse, hist_kl_jeffreys=jeff)
        result.update({k:self.bounds.get(k) for k in ("signed_min","signed_max","abs_max","ulp_max","rel_max")})
        result.update({k+"_rate":_ratio(self.counts[k+"_count"], nz) for k in SIGNS})
        for k in QUANTILES:
            vals = self.quantiles[k]
            result["location_median_"+k] = median(vals) if vals else None
        return result


class _Temporal:
    def __init__(self):
        self.total = 0
        self.d = _Moments()
        self.lo = self.hi = None
        self.error_energy = self.ref_energy = self.cross = 0.
        self.known_ref = 0

    def add(self, m, ref, val, charts):
        n = m["temporal_valid_count"]
        self.total += m["temporal_numel"]
        if not n:
            return
        self.d.add(n, m["temporal_sum_mean"], m["temporal_sum_std"])
        low, high = m["temporal_sum_min"], m["temporal_sum_max"]
        self.lo = low if self.lo is None else min(self.lo, low)
        self.hi = high if self.hi is None else max(self.hi, high)
        e2 = n * m["temporal_sum_rms"]**2
        self.error_energy += e2
        # A zero error with a nonzero cumulative reference gives zero rel_l2;
        # the reference energy in that case cannot be recovered from this row.
        rel = m["temporal_relative_l2"]
        if rel is None:
            self.known_ref += n
        elif rel and e2:
            r2 = e2 / rel**2
            self.ref_energy += r2
            self.cross += r2 * m["temporal_signal_alpha"]
            self.known_ref += n

    def result(self):
        n, r2 = self.d.n, self.ref_energy
        return dict(temporal_numel=self.total, temporal_valid_count=n, temporal_excluded_count=self.total-n,
                    temporal_sum_mean=self.d.mean if n else None, temporal_sum_std=self.d.std,
                    temporal_sum_min=self.lo, temporal_sum_max=self.hi,
                    temporal_sum_rms=math.sqrt(self.error_energy/n) if n else None,
                    temporal_relative_l2=math.sqrt(self.error_energy/r2) if r2 and self.known_ref==n else None,
                    temporal_signal_alpha=self.cross/r2 if r2 and self.known_ref==n else None)


class OverallReducer:
    def __init__(self):
        self.groups = {}
        self.counts = Counter()
        self.scopes = defaultdict(set)

    def add(self, row, ref_raw=None, candidate_raw=None, charts=None):
        if not operator_row(row):
            return False
        temporal = row["kind"] == "temporal"
        prefix = tuple(row["sampled_steps"]) if temporal else ()
        key = tuple(row[k] for k in DIMS) + (prefix,)
        if key not in self.groups:
            self.groups[key] = _Temporal() if temporal else _Pair()
        self.groups[key].add(row["metrics"], ref_raw, candidate_raw, charts)
        self.counts[key] += 1
        self.scopes[key].add((row["layer"], row["rank"], row["component"]))
        return True

    def finish(self, include_all_directions=False):
        out = []
        all_outputs = defaultdict(_Pair)
        all_counts = Counter()
        all_scopes = defaultdict(set)
        directions = defaultdict(set)
        for key, reducer in sorted(self.groups.items()):
            result = dict(zip(DIMS, key[:-1]))
            result.update(locations=self.counts[key], scopes=len(self.scopes[key]), **reducer.result())
            if key[-1]:
                result.update(temporal_samples=len(key[-1]), sampled_steps=",".join(map(str,key[-1])))
            out.append(result)
            if include_all_directions and result["kind"] == "pair":
                group = (result["run"], result["boundary"], result["step"])
                all_outputs[group].merge(reducer)
                all_counts[group] += self.counts[key]
                all_scopes[group].update(self.scopes[key])
                directions[group].add(result["direction"])
        for (run,boundary,step), reducer in all_outputs.items():
            group = (run,boundary,step)
            out.append(dict(kind="pair",run=run,role="all_outputs",direction="all",boundary=boundary,step=step,
                            locations=all_counts[group],scopes=len(all_scopes[group]),
                            included_directions=",".join(d for d in DIRECTIONS.values() if d in directions[group]),
                            **reducer.result()))
        return out
