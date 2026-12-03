"""Streaming statistics on the stored real-valued tensor. Only NumPy is required.

Elements are finite unless explicitly counted otherwise. Quantiles are exact
nearest-rank order statistics on |x|. Top-q energy counts exactly ceil(q*N)
elements (ties contribute the same energy). Squared-energy shares are sums of
x**2 divided by total squared norm, independent of the sign of x.

Rows flatten all non-channel axes in their original C order. Blocks are
nonoverlapping groups of 32 within each row; incomplete tails, nonfinite
groups and all-zero groups are excluded from the peak-share denominator.
"""
import math
import numpy as np

from empirical_profile import EmpiricalProfile


CUTS = np.array([0, .25, .5, 1, 1.5, 2, 3, 4, 6, 8, 10, 16, 32, 64, 128, 256], dtype=np.float64)
QUANTILES = {"abs_p50": (1, 2), "abs_p90": (9, 10), "abs_p99": (99, 100),
             "abs_p999": (999, 1000), "abs_p9999": (9999, 10000)}
TOPS = {"energy_top_1pct": 100, "energy_top_0p1pct": 1000, "energy_top_0p01pct": 10000}


def _ratio(n, d):
    return float(n / d) if d else None


def _top_hit_share(hist, positions, hits):
    """hist[i] positions have i hits. Sum hits in the hottest ceil(1%) positions."""
    if hits == 0:
        return None
    remaining = (positions + 99) // 100
    count = 0
    for value in np.flatnonzero(hist)[::-1]:
        take = min(int(hist[value]), remaining)
        count += int(value) * take
        remaining -= take
        if not remaining:
            break
    return count / hits


def _peak_candidates(block, abs_block, finite, row_start, k):
    if k < 1:
        return []
    flat = np.where(finite, abs_block, -1).reshape(-1)
    if not flat.size:
        return []
    k = min(k, flat.size)
    cutoff = np.partition(flat, flat.size - k)[-k]
    above = np.flatnonzero(flat > cutoff)
    boundary = np.flatnonzero(flat == cutoff)[:k - len(above)]
    ids = np.concatenate((above, boundary))
    cols = block.shape[1]
    return [(float(flat[i]), int(row_start + i // cols), int(i % cols), float(block.flat[i]))
            for i in ids if flat[i] >= 0]


def _codes(values, bits):
    if bits == 32:
        return np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def _value(code, bits):
    if bits == 32:
        return float(np.array(code, dtype=np.uint32).view(np.float32))
    return float(np.array(code, dtype=np.uint64).view(np.float64))


class _Ranks:
    """Radix-select several exact order statistics with bounded histograms.

    One coarse histogram of 16-bit prefixes, followed by 16-bit refinements
    only for prefixes containing requested ranks. For float32 this costs one
    extra pass shared with positional statistics. Float64 needs two more.
    """
    def __init__(self, counts, bits, n):
        self.bits = bits
        ordered = {key: (a * n + b - 1) // b for key, (a, b) in QUANTILES.items()}
        ordered.update({key: n - (n + d - 1) // d + 1 for key, d in TOPS.items()})
        cum = counts.cumsum()
        self.queries = {}
        for key, rank in ordered.items():
            bucket = int(np.searchsorted(cum, rank))
            before = int(cum[bucket - 1]) if bucket else 0
            self.queries[key] = [bucket, rank - before, 0.0, 0]
        self.shift = bits - 32
        self._prepare()

    def _prepare(self):
        self.parents = sorted({q[0] for q in self.queries.values()})
        self.counts = np.zeros((len(self.parents), 65536), dtype=np.int64)
        self.energy = np.zeros_like(self.counts, dtype=np.float64)
        self.lut = None
        if self.shift == self.bits - 32:
            self.lut = np.full(32768, -1, dtype=np.int8)
            self.lut[self.parents] = np.arange(len(self.parents), dtype=np.int8)

    def feed(self, codes, energy):
        prefix = codes >> (self.shift + 16)
        if self.lut is not None:
            loc = self.lut[prefix]
            selected = loc >= 0
        else:
            # Deep float64 prefixes may occupy 48 bits, precluding a dense lookup.
            parents = np.asarray(self.parents, dtype=np.uint64)
            loc = np.searchsorted(parents, prefix)
            loc = np.minimum(loc, len(parents) - 1)
            selected = parents[loc] == prefix
        if not np.any(selected):
            return
        digit = ((codes[selected] >> self.shift) & 65535).astype(np.int64)
        joint = loc[selected].astype(np.int64) * 65536 + digit
        # Restrict temporary allocations when the values occupy few prefixes.
        counts = np.bincount(joint)
        weights = np.bincount(joint, weights=energy[selected])
        self.counts.ravel()[:len(counts)] += counts
        self.energy.ravel()[:len(weights)] += weights

    def advance(self, coarse_energy=None):
        for key, q in self.queries.items():
            prefix, rank, larger, _ = q
            if coarse_energy is not None and key in TOPS:
                larger += coarse_energy[prefix + 1:].sum(dtype=np.float64)
            idx = self.parents.index(prefix)
            cum = self.counts[idx].cumsum()
            digit = int(np.searchsorted(cum, rank))
            if digit >= len(cum):
                raise ValueError("Tensor values changed between passes during radix selection")
            if key in TOPS:
                larger += self.energy[idx, digit + 1:].sum(dtype=np.float64)
            before = int(cum[digit - 1]) if digit else 0
            q[:] = [(prefix << 16) | digit, rank - before, larger, int(self.counts[idx, digit])]
        self.shift -= 16
        if self.shift >= 0:
            self._prepare()

    def results(self, scale, total_energy):
        out = {}
        for key, (code, rank, larger, equal) in self.queries.items():
            val = _value(code, self.bits)
            if key in QUANTILES:
                out[key] = val
            else:
                unit = (val / scale) ** 2 if scale else 0.
                fraction = _ratio(larger + (equal - rank + 1) * unit, total_energy)
                out[key] = min(1., fraction) if fraction is not None else None
        return out


class _ValueHistogram:
    """Raw signed values in equal-width bins; preserve clipped tails as counts."""
    def __init__(self, lo=None, hi=None):
        self.underflow = self.overflow = 0
        if lo is None:
            self.edges = np.empty(0, dtype=np.float64)
        elif lo == hi:
            self.edges = np.array([lo, hi], dtype=np.float64)
        else:
            t = np.linspace(0., 1., 101)
            if lo < 0. < hi:
                # A convex combination avoids overflow in (hi - lo).
                edges = lo * (1. - t) + hi * t
            else:
                edges = lo + (hi - lo) * t
            edges[0], edges[-1] = lo, hi
            # Very close representable endpoints can yield duplicate boundaries.
            self.edges = np.unique(np.clip(edges, lo, hi))
        self.counts = np.zeros(max(0, len(self.edges) - 1), dtype=np.int64)

    def add(self, values):
        if not values.size:
            return
        # Search against raw FP64 edges even for FP16/FP32 input, so values
        # on a bin boundary follow the same rule on every supported platform.
        unit = np.asarray(values, dtype=np.float64)
        lo, hi = self.edges[0], self.edges[-1]
        if lo == hi:
            below, above = np.count_nonzero(unit < lo), np.count_nonzero(unit > hi)
            self.underflow += int(below)
            self.overflow += int(above)
            self.counts[0] += len(unit) - below - above
            return
        # 0=underflow, 1..M=bins, M+1=overflow; the final edge is inclusive.
        ids = np.searchsorted(self.edges, unit, side="right")
        ids[unit == hi] -= 1
        counts = np.bincount(ids, minlength=len(self.counts) + 2)
        self.underflow += int(counts[0])
        self.overflow += int(counts[-1])
        self.counts += counts[1:-1]

    def result(self):
        return dict(edges=self.edges.tolist(), counts=self.counts.tolist(),
                    underflow=self.underflow, overflow=self.overflow)


class _PositionHits:
    """Combine consecutive slot rows without keeping every position in memory."""
    def __init__(self, shape, top_k):
        self.n_positions = shape[0] * shape[1]
        self.width = shape[1]
        self.slots = shape[2]
        self.top_k = top_k
        self.partial = None
        self.hist = {}
        self.top = []

    def add(self, row_start, row_hits, row_finite, row_max):
        if not len(row_hits):
            return
        next_pos = self.slots - row_start % self.slots
        starts = np.r_[np.intp(0), np.arange(next_pos, len(row_hits), self.slots, dtype=np.intp)]
        hits = np.add.reduceat(row_hits, starts)
        valid = np.add.reduceat(row_finite, starts)
        peaks = np.maximum.reduceat(row_max, starts)
        first_id = row_start // self.slots
        if self.partial is not None:
            prev_id, h, n, peak = self.partial
            if prev_id != first_id:
                raise ValueError("Nonconsecutive rows in position aggregation.")
            hits[0] += h
            valid[0] += n
            peaks[0] = max(peaks[0], peak)
            self.partial = None
        stop = len(hits)
        if (row_start + len(row_hits)) % self.slots:
            stop -= 1
            self.partial = (first_id + stop, int(hits[stop]), int(valid[stop]), float(peaks[stop]))
        idx = np.flatnonzero(hits[:stop])
        if not len(idx):
            return
        keys, counts = np.unique(hits[idx], return_counts=True)
        for k, n in zip(keys, counts):
            h = int(k)
            self.hist[h] = self.hist.get(h, 0) + int(n)
        order = np.lexsort((idx, -peaks[idx], -hits[idx]))
        for i in idx[order[:self.top_k]]:
            self.top.append((int(hits[i]), float(peaks[i]), first_id + int(i), int(valid[i])))
        self.top.sort(key=lambda x: (-x[0], -x[1], x[2]))
        del self.top[self.top_k:]

    def result(self, total_hits):
        if self.partial is not None:
            raise ValueError("Incomplete position at end of tensor.")
        records = []
        for h, peak, idx, n in self.top:
            batch, position = divmod(idx, self.width)
            records.append(dict(batch=batch, position=position, hits=h, finite_count=n,
                                rate=_ratio(h, n), share=_ratio(h, total_hits), absmax=peak))
        remain = (self.n_positions + 99) // 100
        selected = 0
        for h in sorted(self.hist, reverse=True):
            take = min(remain, self.hist[h])
            selected += take * h
            remain -= take
            if not remain:
                break
        return records, sum(self.hist.values()), _ratio(selected, total_hits)


def _index(row, channel, shape, axis):
    if not shape:
        return []
    dims = shape[:axis] + shape[axis + 1:]
    loc = [int(x) for x in np.unravel_index(row, dims)] if dims else []
    loc.insert(axis, channel)
    return loc


def analyze(src, *, channel_axis=-1, chunk_elements=1048576, top_k=20):
    """Return summary, channels, rows, peaks and a threshold survival curve.

    All rates are fractions. hits means strictly |x| > 6 times this tensor's
    finite RMS. Channels/rows list only positions with at least one hit.
    Their rate uses local finite count; share uses all hits in this tensor.
    For the nonzero diagnostic, both the RMS baseline and the rate denominator
    condition on finite nonzero elements. signed_hist groups each sign by
    |x|/RMS in (lo, hi], with hi=None for the open upper tail. The zero
    bin counts exact finite zeros separately. Indices are zero-based and
    undefined statistics are None.
    """
    if chunk_elements < 1 or top_k < 1:
        raise ValueError("chunk_elements and top_k must be positive")
    shape = tuple(int(x) for x in src.shape)
    axis = channel_axis if channel_axis >= 0 else len(shape) + channel_axis
    if shape and not 0 <= axis < len(shape):
        raise ValueError(f"Channel axis {channel_axis} outside shape {shape}")
    width = shape[axis] if shape else 1
    nrows = math.prod(shape[:axis] + shape[axis + 1:]) if shape else 1
    # For [batch, position, slot, channel], combine unnamed slots of one position.
    positions = _PositionHits(shape, top_k) if len(shape) == 4 and axis == 3 else None
    def blocks():
        return src.blocks(channel_axis=channel_axis, chunk_elements=chunk_elements)

    summary = dict(n_total=math.prod(shape), n_finite=0, n_nan=0, n_posinf=0,
                   n_neginf=0, n_positive=0, n_negative=0, n_zero=0,
                   channel_axis=axis if shape else None, n_channels=width, n_rows=nrows)
    profile = EmpiricalProfile(getattr(src, "dtype", None))
    coarse = np.zeros(32768, np.int64)
    scale = mean = m2 = norm2 = 0.0
    low, high = math.inf, -math.inf
    peaks = []
    bits = None
    observed = 0
    for row_start, block in blocks():
        block = np.asarray(block)
        if block.ndim != 2 or block.shape[1] != width or block.dtype.kind != 'f':
            raise ValueError(f"Expected floating rows with {width} columns, got {block.shape} {block.dtype}")
        observed += block.size
        finite = np.isfinite(block)
        all_ok = bool(finite.all())
        if not all_ok:
            summary["n_nan"] += int(np.isnan(block).sum())
            summary["n_posinf"] += int(np.isposinf(block).sum())
            summary["n_neginf"] += int(np.isneginf(block).sum())
        v = block.ravel() if all_ok else block[finite]
        if not len(v):
            continue
        profile.add(v)
        batch_bits = 64 if v.dtype.itemsize > 4 else 32
        if bits is not None and bits != batch_bits:
            raise ValueError("Block floating dtype varies within tensor")
        bits = batch_bits
        low = min(low, float(v.min()))
        high = max(high, float(v.max()))
        summary["n_positive"] += int(np.count_nonzero(v > 0))
        summary["n_negative"] += int(np.count_nonzero(v < 0))
        a = np.abs(v)
        codes = _codes(a, bits)
        weights = np.bincount((codes >> (bits - 16)).astype(np.intp), minlength=32768)
        coarse += weights
        peak = float(a.max())
        # Store moments in units of the largest magnitude seen so far; this
        # preserves tiny gradient energies and avoids overflow for finite floats.
        if peak > scale:
            factor = scale / peak
            mean *= factor
            m2 *= factor * factor
            norm2 *= factor * factor
            scale = peak
        scaled = v.astype(np.float64) / scale if scale else np.zeros(len(v), dtype=np.float64)
        count = int(summary["n_finite"])
        new_count = count + len(v)
        batch_mean = float(scaled.mean())
        diff = batch_mean - mean
        norm2 += float(np.einsum('i,i->', scaled, scaled))
        scaled -= batch_mean
        m2 += float(np.einsum('i,i->', scaled, scaled)) + diff * diff * (count * len(v) / new_count)
        mean += diff * (len(v) / new_count)
        summary["n_finite"] = new_count
        peaks.extend(_peak_candidates(block, np.abs(block), finite, row_start, top_k))
        peaks.sort(key=lambda x: (-x[0], x[1], x[2]))
        del peaks[top_k:]
    if observed != summary["n_total"]:
        raise ValueError(f"Shape requires {summary['n_total']} elements, stream returned {observed}")
    n = summary["n_finite"]
    rms_unit = min(1., math.sqrt(norm2 / n)) if n else 0.
    nonzero = summary["n_positive"] + summary["n_negative"]
    rms_nonzero_unit = min(1., math.sqrt(norm2 / nonzero)) if nonzero else 0.
    summary.update(n_zero=n - nonzero, n_nonzero=nonzero,
                   rms_nonzero=scale * rms_nonzero_unit if nonzero else None,
                   min=low if n else None, max=high if n else None, absmax=scale if n else None,
                   mean=scale * max(-1., min(1., mean)) if n else None,
                   std=scale * min(1., math.sqrt(max(0., m2 / n))) if n else None,
                   rms=scale * rms_unit if n else None, absmax_over_rms=_ratio(1., rms_unit),
                   zero_rate=_ratio(n - summary["n_positive"] - summary["n_negative"], n))
    channel_hits = np.zeros(width, np.int64)
    channel_n = np.zeros(width, np.int64)
    channel_max = np.zeros(width, np.float64)
    row_hist = np.zeros(width + 1, np.int64)
    full_hist = _ValueHistogram(low, high) if n else _ValueHistogram()
    if n:
        core_abs = scale * min(1., 3 * rms_unit)
        core_lo, core_hi = max(low, -core_abs), min(high, core_abs)
        core_hist = full_hist if core_lo == low and core_hi == high else _ValueHistogram(core_lo, core_hi)
    else:
        core_hist = full_hist
    cut_counts = np.zeros(len(CUTS) + 1, np.int64)
    cut_energy = np.zeros(len(CUTS) + 1, np.float64)
    cut_positive = np.zeros_like(cut_counts)
    nonzero_tail_count = 0
    nonzero_tail_energy = 0.
    coarse_energy = np.zeros_like(coarse, dtype=np.float64)
    rows = []
    groups = group_zero = group_bad = peak50 = peak90 = pos6 = neg6 = 0
    peak_share_sum = 0.
    group_width = (width // 32) * 32
    ranker = _Ranks(coarse, bits, n) if n else None
    cuts_scaled = CUTS * rms_unit
    if n:
        for row_start, block in blocks():
            finite = np.isfinite(block)
            # Arithmetic and threshold comparisons stay in float64, including BF16-input subnormals.
            unit = np.abs(block).astype(np.float64)
            unit[~finite] = 0.
            raw_max = unit.max(axis=1)
            np.maximum(channel_max, unit.max(axis=0), out=channel_max)
            if scale:
                unit /= scale
            square = np.square(unit)
            if group_width:
                gf = finite[:, :group_width].reshape(-1, 32)
                good = gf.all(axis=1)
                group_bad += int((~good).sum())
                # Normalize each full group by its own max (including very small float64 groups).
                gv = np.abs(block[:, :group_width]).astype(np.float64).reshape(-1, 32)
                gv[~gf] = 0.
                gmax = gv.max(axis=1)
                group_zero += int(np.count_nonzero(good & (gmax == 0)))
                good &= gmax > 0
                if np.any(good):
                    gu = gv[good] / gmax[good, None]
                    peak_frac = 1. / np.einsum('ij,ij->i', gu, gu)
                    groups += len(peak_frac)
                    peak50 += int(np.count_nonzero(peak_frac >= .5))
                    peak90 += int(np.count_nonzero(peak_frac >= .9))
                    peak_share_sum += float(peak_frac.sum())

            hits = unit > (6 * rms_unit)
            pos6 += int(np.count_nonzero(hits & (block > 0)))
            neg6 += int(np.count_nonzero(hits & (block < 0)))
            channel_hits += hits.sum(axis=0)
            channel_n += finite.sum(axis=0)
            rh = hits.sum(axis=1)
            rn = finite.sum(axis=1)
            if positions is not None:
                positions.add(row_start, rh, rn, raw_max)
            hist = np.bincount(rh)
            row_hist[:len(hist)] += hist
            candidates = np.flatnonzero(rh)
            if candidates.size:
                order = np.lexsort((candidates, -raw_max[candidates], -rh[candidates]))
                for i in candidates[order[:top_k]]:
                    rows.append((int(rh[i]), float(raw_max[i]), int(row_start + i), int(rn[i])))
                rows.sort(key=lambda x: (-x[0], -x[1], x[2]))
                del rows[top_k:]
            all_ok = bool(finite.all())
            units = unit.ravel() if all_ok else unit[finite]
            energy = square.ravel() if all_ok else square[finite]
            raw = block.ravel() if all_ok else block[finite]
            codes = _codes(np.abs(raw), bits)
            full_hist.add(raw)
            if core_hist is not full_hist:
                core_hist.add(raw)
            pos = np.searchsorted(cuts_scaled, units, side="left")
            # float64 can span >600 decades. A nonzero raw value may round to
            # zero after normalization, but still belongs in (0, first edge].
            if bits == 64:
                pos[(pos == 0) & (raw != 0)] = 1
            cut_counts += np.bincount(pos, minlength=len(cut_counts))
            cut_positive += np.bincount(pos[raw > 0], minlength=len(cut_counts))
            if nonzero < n and nonzero:
                nz_hits = units > (6 * rms_nonzero_unit)
                nonzero_tail_count += int(np.count_nonzero(nz_hits))
                nonzero_tail_energy += float(np.sum(energy, where=nz_hits, dtype=np.float64))
            cut_energy += np.bincount(pos, weights=energy, minlength=len(cut_energy))
            coarse_energy += np.bincount((codes >> (bits - 16)).astype(np.intp),
                                         weights=energy, minlength=len(coarse))
            ranker.feed(codes, energy)
        ranker.advance(coarse_energy)
        while ranker.shift >= 0:
            for _, block in blocks():
                a = np.abs(block[np.isfinite(block)])
                unit = a.astype(np.float64) / scale if scale else np.zeros(len(a))
                ranker.feed(_codes(a, bits), np.square(unit))
            ranker.advance()
        summary.update(ranker.results(scale, norm2))
    else:
        summary.update(dict.fromkeys((*QUANTILES, *TOPS)))

    total_hits = int(channel_hits.sum())
    top_positions, position_count, position_share = positions.result(total_hits) if positions is not None else ([], None, None)
    summary.update(n_positions_with_hits=position_count, position_top1pct_hit_share=position_share)
    ch_idx = np.flatnonzero(channel_hits)
    ch_order = np.lexsort((ch_idx, -channel_max[ch_idx], -channel_hits[ch_idx]))
    channels = [dict(channel=int(i), hits=int(channel_hits[i]), finite_count=int(channel_n[i]),
                     rate=_ratio(channel_hits[i], channel_n[i]), share=_ratio(channel_hits[i], total_hits),
                     absmax=float(channel_max[i])) for i in ch_idx[ch_order[:top_k]]]
    out_rows = [dict(row=i, hits=h, finite_count=nf, rate=_ratio(h, nf),
                     share=_ratio(h, total_hits), absmax=m) for h, m, i, nf in rows]
    top_channels = (width + 99) // 100
    top_channel_sum = int(np.sort(channel_hits)[-top_channels:].sum()) if top_channels else 0
    summary.update(hits_gt_6rms=total_hits, positive_hits_gt_6rms=pos6, negative_hits_gt_6rms=neg6,
                   n_channels_with_hits=int(ch_idx.size), n_rows_with_hits=int(row_hist[1:].sum()),
                   channel_top1pct_hit_share=_ratio(top_channel_sum, total_hits),
                   row_top1pct_hit_share=_top_hit_share(row_hist, nrows, total_hits),
                   block_full_count=(width // 32) * nrows, block_count=groups,
                   block_zero_count=group_zero, block_nonfinite_count=group_bad if n else (width // 32) * nrows,
                   block_tail_values=(width % 32) * nrows,
                   block_peak50_rate=_ratio(peak50, groups), block_peak90_rate=_ratio(peak90, groups),
                   block_peak_energy_mean=_ratio(peak_share_sum, groups))
    # Accumulate right tails directly; 1 - CDF loses precision for rare outliers.
    tail_counts = cut_counts[::-1].cumsum()[::-1][1:]
    tail_energy = cut_energy[::-1].cumsum()[::-1][1:]
    ccdf = []
    for idx, t in enumerate(CUTS):
        rate = _ratio(tail_counts[idx], n)
        energy = _ratio(tail_energy[idx], norm2)
        if energy is not None:
            energy = min(1., energy)
        ccdf.append(dict(threshold=float(t), rate=rate, energy=energy))
        if t in (3., 6., 10.):
            summary[f"rate_gt_{int(t)}rms"] = rate
            summary[f"energy_gt_{int(t)}rms"] = energy
    if nonzero == n:
        summary["rate_gt_6rms_nonzero"] = summary["rate_gt_6rms"]
        summary["energy_gt_6rms_nonzero"] = summary["energy_gt_6rms"]
    else:
        summary["rate_gt_6rms_nonzero"] = _ratio(nonzero_tail_count, nonzero)
        nz_energy_share = _ratio(nonzero_tail_energy, norm2)
        summary["energy_gt_6rms_nonzero"] = min(1., nz_energy_share) if nz_energy_share is not None else None

    positive_bins, negative_bins = [], []
    edges = (0., .25, 1., 3., 6., 10., None)
    for lo, hi in zip(edges[:-1], edges[1:]):
        begin = int(np.searchsorted(CUTS, lo)) + 1
        end = len(cut_counts) if hi is None else int(np.searchsorted(CUTS, hi)) + 1
        total = int(cut_counts[begin:end].sum())
        positive = int(cut_positive[begin:end].sum())
        positive_bins.append(dict(side="positive", lo=lo, hi=hi, count=positive, rate=_ratio(positive, n)))
        negative_bins.append(dict(side="negative", lo=lo, hi=hi, count=total - positive, rate=_ratio(total - positive, n)))
    zeros = dict(side="zero", lo=0., hi=0., count=n - nonzero, rate=_ratio(n - nonzero, n))
    signed_hist = negative_bins[::-1] + [zeros] + positive_bins
    peak_rows = [dict(row=r, channel=c, value=v, index=_index(r, c, shape, axis))
                 for _, r, c, v in peaks]
    histograms = dict(full=full_hist.result(), core=core_hist.result())
    return dict(summary=summary, profile=profile.result(), channels=channels, rows=out_rows, positions=top_positions, histograms=histograms,
                peaks=peak_rows, ccdf=ccdf, signed_hist=signed_hist)
