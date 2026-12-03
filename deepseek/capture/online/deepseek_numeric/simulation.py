"""Fit and sample scalar marginals from the analyzer's actual signed distributions."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .decoder import _bf16_bits
from .rawstats import raw_stats

FAMILIES = ("normal", "laplace", "student_t")
METHODS = ("auto", "empirical", *FAMILIES)
CATEGORIES = ("finite_nonzero", "zero", "nan", "posinf", "neginf")
METRICS = ("numel", "finite_count", "zero_count", "zero_fraction", "nan_count", "posinf_count",
           "neginf_count", "mean", "std", "abs_max", "abs_p50", "abs_p99", "abs_p99_9",
           "abs_max_over_p99_9", "excess_kurtosis", "signed_p0_1", "signed_p50", "signed_p99_9")


@dataclass
class Profile:
    x: np.ndarray                  # positive-mass nonzero values/bin representatives, ascending
    counts: np.ndarray
    lo: np.ndarray                 # conditional continuous interpolation endpoints, equal at atoms
    hi: np.ndarray
    categories: tuple
    basis: str
    mean_nonzero: float | None
    std_nonzero: float | None


def load_charts(report, row):
    if isinstance(row.get("charts"), dict):
        return row["charts"]
    if not row.get("chart_js"):
        raise ValueError("Record has no chart_js. Supply the full analysis report with chart files.")
    folder = Path(report).resolve()
    path = (folder / row["chart_js"]).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("Chart path outside the report")
    data = path.read_text(encoding="utf-8").strip()
    # The sidecar contains two JSON values. Decode the payload, never execute JS.
    prefix = "window.DSN_CHARTS["
    if not data.startswith(prefix):
        raise ValueError("Unrecognized chart sidecar")
    key, used = json.JSONDecoder().raw_decode(data[len(prefix):])
    tail = data[len(prefix) + used:]
    if str(key) != str(row["id"]) or not tail.startswith("]=") or not tail.endswith(";"):
        raise ValueError("Chart key or assignment disagrees with record")
    return json.loads(tail[2:-1])


def _bf16_population(packed):
    if packed.get("format") != "bf16-u16le-count-u64le-zlib-base64-v1":
        raise ValueError("Unrecognized BF16 population format")
    encoded = packed["data"]
    if len(encoded) > 900_000:
        raise ValueError("BF16 population exceeds 65536 entries")
    decoder = zlib.decompressobj()
    payload = decoder.decompress(base64.b64decode(encoded, validate=True), 65536 * 10 + 1)
    if not decoder.eof or decoder.unused_data or len(payload) > 65536 * 10 or len(payload) % 10:
        raise ValueError("Invalid BF16 population size")
    encoded = np.frombuffer(payload, dtype=[("word", "<u2"), ("count", "<u8")])
    words = encoded["word"]
    counts = encoded["count"].astype(np.int64)
    vals = (words.astype(np.uint32) << 16).view(np.float32)
    if np.unique(words).size != len(words) or np.any(~np.isfinite(vals)) or np.any(counts <= 0):
        raise ValueError("Invalid BF16 census entries")
    return vals.astype(np.float64), counts


def profile(row, charts):
    m = row["metrics"]
    n, finite, zeros = (int(m[key]) for key in ("numel", "finite_count", "zero_count"))
    categories = (finite - zeros, zeros, *(int(m[k]) for k in ("nan_count", "posinf_count", "neginf_count")))
    if min(categories) < 0 or sum(categories) != n:
        raise ValueError("Nonfinite/zero totals disagree with source numel")
    hist = charts.get("signed_hist")
    if not isinstance(hist, dict):
        raise ValueError("The report lacks raw signed_hist for this row")
    if "bf16_population" in hist:
        x, counts = _bf16_population(hist["bf16_population"])
        lo, hi, basis = x, x, "exact_bf16_pmf"
    else:
        x, probability = (np.asarray(hist[k], np.float64) for k in ("x", "y"))
        if (x.ndim != 1 or x.shape != probability.shape or np.any(~np.isfinite(x))
                or np.any(~np.isfinite(probability)) or np.any(probability < 0)):
            raise ValueError("Invalid signed histogram")
        counts = np.rint(probability * finite).astype(np.int64)
        # The analyzer's four magnitude intervals per octave have width 2**exponent / 4.
        half_bin = np.zeros_like(x)
        nz = x != 0
        half_bin[nz] = np.ldexp(np.ones(np.count_nonzero(nz)), np.frexp(np.abs(x[nz]))[1] - 4)
        lo, hi = x - half_bin, x + half_bin
        if finite:
            lo, hi = np.maximum(lo, m["min"]), np.minimum(hi, m["max"])
            if np.any(lo > hi):
                raise ValueError("Signed histogram bounds disagree with observed extrema")
        basis = "signed_histogram_uniform_within_bin"
    if sum(map(int, counts)) != finite or int(counts[x == 0].sum()) != zeros:
        raise ValueError("Signed distribution counts disagree with the summary")
    keep = np.flatnonzero((x != 0) & (counts > 0))
    idx = keep[np.argsort(x[keep], kind="stable")]
    mean = std = None
    if len(idx):
        # Remove zero mass analytically from the report's full-population
        # moments. Histogram centers are less accurate for off-center Gaussians.
        nonzero_fraction = categories[0] / finite
        mean = float(m["mean"]) / nonzero_fraction
        scale = max(abs(mean), float(m["std"]))
        if scale:
            variance = ((m["std"] / scale)**2 / nonzero_fraction -
                        (1 - nonzero_fraction) * (mean / scale)**2)
            std = math.sqrt(max(0, variance)) * scale
        else:
            std = 0.
    return Profile(lo[idx] * .5 + hi[idx] * .5, counts[idx], lo[idx], hi[idx],
                   categories, basis, mean, std)


@lru_cache(maxsize=24)
def _student_table(df):
    # Substitute z=tan(theta). The transformed density is bounded for df>=1.
    theta = np.linspace(0, np.pi / 2, 8193)
    cosine, sine = np.cos(theta), np.sin(theta)
    half_density = (cosine ** (df - 1) /
                    (cosine * cosine + sine * sine / df) ** ((df + 1) / 2))
    integral = np.r_[0., np.cumsum((half_density[:-1] + half_density[1:]) / 2)]
    cdf = integral * (.5 / integral[-1])
    return theta, cdf, float(np.tan(np.interp(.25, cdf, theta)))


def _cdf(model, values):
    z = (values - model["location"]) / model["scale"]
    if model["family"] == "normal":
        return np.fromiter((.5 * math.erfc(-float(v) / math.sqrt(2)) for v in z), dtype=np.float64, count=z.size)
    if model["family"] == "laplace":
        half_tail = .5 * np.exp(-np.abs(z))
        return np.where(z >= 0, 1 - half_tail, half_tail)
    theta, cdf, _ = _student_table(model["df"])
    return .5 + np.sign(z) * np.interp(np.arctan(np.abs(z)), theta, cdf)


def _weighted_quantile(p, q):
    """Linear order statistics for a weighted discrete sample; interpolate inside continuous bins."""
    cum = p.counts.cumsum()
    if p.basis != "exact_bf16_pmf":
        u = q * cum[-1]
        i = min(np.searchsorted(cum, u), len(cum) - 1)
        return p.lo[i] + (p.hi[i] - p.lo[i]) * (u - cum[i] + p.counts[i]) / p.counts[i]
    pos = q * (int(cum[-1]) - 1)
    a, b = np.searchsorted(cum, [math.floor(pos), math.ceil(pos)], side="right")
    return p.x[a] + (p.x[b] - p.x[a]) * (pos - math.floor(pos))


def fit(p, threshold=.03):
    """Fit conditional finite, nonzero values and measure max absolute CDF discrepancy."""
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("cdf-threshold must be in [0,1]")
    empirical = {"family": "empirical", "basis": p.basis, "cdf_distance": 0. if p.x.size else None}
    candidates = {"empirical": empirical}
    if not p.x.size:
        return candidates, "empirical"
    if p.lo[0] == p.hi[-1]:
        for family in FAMILIES:
            candidates[family] = {"family": family, "constant": float(p.x[0]), "cdf_distance": 0.}
        return candidates, "empirical"
    weights = p.counts.astype(np.float64) / int(p.counts.sum())
    left = (p.counts.cumsum() - p.counts) / int(p.counts.sum())
    right = p.counts.cumsum() / int(p.counts.sum())
    norm = max(abs(p.lo[0]), abs(p.hi[-1]))
    v = p.x / norm
    median = float(_weighted_quantile(p, .5))
    distances = np.abs(v - median / norm)
    inside = (p.lo < median) & (p.hi > median)
    if np.any(inside):
        l, h = p.lo[inside] / norm, p.hi[inside] / norm
        distances[inside] = ((median/norm-l)**2 + (h-median/norm)**2) / (2*(h-l))
    laplace_scale = float(np.dot(weights, distances) * norm)
    iqr = float(_weighted_quantile(p, .75) - _weighted_quantile(p, .25))

    def score(family, location, scale, **kwargs):
        if not math.isfinite(scale) or scale <= 0:
            return
        model = dict(family=family, location=location, scale=scale, **kwargs)
        d = max(np.max(np.abs(_cdf(model, p.lo) - left)), np.max(np.abs(_cdf(model, p.hi) - right)))
        model["cdf_distance"] = float(d)
        if family not in candidates or d < candidates[family]["cdf_distance"]:
            candidates[family] = model

    score("normal", p.mean_nonzero, p.std_nonzero)
    score("laplace", median, laplace_scale)
    if iqr > 0:
        for df in (1., 1.5, 2., 3., 4., 6., 8., 12., 20., 32.):
            score("student_t", median, iqr / (2 * _student_table(df)[2]), df=df)
    best = min((m for k, m in candidates.items() if k != "empirical"),
               key=lambda m: m["cdf_distance"], default=None)
    return candidates, (best["family"] if best and best["cdf_distance"] <= threshold else "empirical")


def sample_nonzero(p, model, rng, n):
    if "constant" in model:
        return np.full(n, model["constant"])
    name = model["family"]
    if name == "empirical":
        index = rng.choice(len(p.x), size=n, p=p.counts / p.counts.sum())
        if p.basis == "exact_bf16_pmf":
            return p.x[index]
        return rng.uniform(p.lo[index], p.hi[index])
    if name == "student_t":
        return model["location"] + model["scale"] * rng.standard_t(model["df"], n)
    return getattr(rng, name)(model["location"], model["scale"], n)


def allocate_counts(p, count, nonfinite):
    if nonfinite not in ("preserve", "exclude") or count < 1:
        raise ValueError("Expected a positive count and a valid nonfinite policy")
    counts = list(map(int, p.categories))
    if nonfinite == "exclude":
        counts[2:] = [0, 0, 0]
    denom = sum(counts)
    if denom == 0:
        raise ValueError("No source elements remain under the chosen nonfinite policy")
    fractions = [divmod(c * count, denom) for c in counts]
    result = [v[0] for v in fractions]
    for i in sorted(range(len(result)), key=lambda i: -fractions[i][1])[:count - sum(result)]:
        result[i] += 1
    return np.asarray(result, dtype=np.int64)


def row_seed(seed, row_id, method):
    data = json.dumps([int(seed), str(row_id), method], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def write_samples(path, p, model, shape, dtype, seed, nonfinite, chunk=262144):
    if not shape or min(shape) < 1 or chunk <= 0 or dtype not in ("float32", "bfloat16"):
        raise ValueError("Invalid shape, output dtype or chunk size")
    total = math.prod(shape)
    allocations = allocate_counts(p, total, nonfinite)
    rng = np.random.default_rng(seed)
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    output = np.lib.format.open_memmap(temporary, mode="w+", dtype="<u2" if dtype == "bfloat16" else "<f4", shape=shape)
    flat = output.reshape(-1)
    remaining = allocations.copy()
    rejected = 0
    # Choose per-chunk category totals without replacement. A uniform sample of
    # positions split at the cumulative remaining counts is multivariate
    # hypergeometric, including populations above NumPy's hypergeometric limit.
    # Only one contiguous output chunk is shuffled in working memory.
    sentinels = (0, 0x7fc0, 0x7f80, 0xff80) if dtype == "bfloat16" else (0., np.nan, np.inf, -np.inf)
    try:
        for start in range(0, total, chunk):
            length = min(chunk, total - start)
            if length == total - start:
                strata = remaining.copy()
            elif np.count_nonzero(remaining) == 1:
                strata = (remaining != 0).astype(np.int64) * length
            else:
                positions = rng.choice(total - start, size=length, replace=False, shuffle=False)
                strata = np.bincount(np.searchsorted(remaining.cumsum(), positions, side="right"),
                                     minlength=len(remaining))
            remaining -= strata
            block = np.empty(length, dtype=output.dtype)
            have, want, empty_batches = 0, int(strata[0]), 0
            while have < want:
                n = want - have
                data = sample_nonzero(p, model, rng, n)
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    data = data.astype(np.float32)
                    if dtype == "bfloat16":
                        data = _bf16_bits(data)
                        valid = ((data & 0x7fff) > 0) & ((data & 0x7f80) != 0x7f80)
                    else:
                        valid = np.isfinite(data) & (data != 0)
                vals = data[valid]
                rejected += n - len(vals)
                empty_batches = 0 if len(vals) else empty_batches + 1
                if empty_batches > 16:
                    raise ValueError("Finite nonzero draws cannot be represented in the requested output dtype")
                block[have:have + len(vals)] = vals
                have += len(vals)
            for value, n in zip(sentinels, strata[1:]):
                block[have:have + n] = value
                have += n
            if np.count_nonzero(strata) > 1:
                rng.shuffle(block)
            flat[start:start+length] = block
        output.flush()
        del flat, output
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"category_counts": dict(zip(CATEGORIES, map(int, allocations))), "rejected_after_cast": rejected}


def generated_stats(path, dtype, seed, chunk):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    # A typed raw storage entry allows raw_stats to decode bounded-size chunks
    # on systems without torch or NumPy's optional bfloat16 dtype.
    return raw_stats(a, chunk_size=chunk, sample_size=65536, seed=seed,
                     bf16_words=dtype == "bfloat16")


def compare_histograms(observed, generated):
    """Compare finite CDFs at shared analyzer histogram bins, with the zero atom."""
    x, y = (np.asarray(observed[k], np.float64) for k in ("x", "y"))
    gx, gy = (np.asarray(generated[k], np.float64) for k in ("x", "y"))
    if not len(x) or not len(gx):
        return None, {}
    coords = np.union1d(x, gx)
    a, b = np.zeros(len(coords)), np.zeros(len(coords))
    a[np.searchsorted(coords, x)] = y
    b[np.searchsorted(coords, gx)] = gy
    ca, cb = np.cumsum(a), np.cumsum(b)
    d, i = np.abs(ca - cb), np.arange(len(coords))
    # Keep CDF knots in both tails and the largest discrepancy in compact previews.
    if len(coords) > 240:
        grid = np.unique(np.r_[np.linspace(0, len(coords)-1, 81).astype(int),
                               np.searchsorted(ca, np.linspace(0,.999,80)),
                               np.searchsorted(cb, np.linspace(0,.999,80)), np.argmax(d)])
        i = np.minimum(grid, len(coords)-1)
    return float(np.max(d)), {"x": coords[i].tolist(), "source": ca[i].tolist(), "synthetic": cb[i].tolist()}
