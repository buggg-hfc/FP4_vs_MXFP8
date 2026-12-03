"""Bounded SFT operator-error sufficient statistics for both existing band definitions.

The scale bands include every nonzero reference with finite FP32 difference.
Rank bands include the legacy deterministic finite-pair sample, zeros included.
Two scans of an already computed operator output suffice; no GEMMs or disk I/O.
Device reductions use FP64, integer histograms and the original FP32 subtraction.
"""
import math
from contextlib import nullcontext

import numpy as np

from deepseek_numeric import pairmetrics as pm


_HIST_WIDTHS = {
    'hist_sft_ref': pm._SFT_BINS, 'hist_sft_val': pm._SFT_BINS,
    'hist_norm_ref': len(pm._HIST_X), 'hist_norm_val': len(pm._HIST_X),
    'qhist_abs': 5121, 'qhist_rel': 5121, 'qhist_ulp': 5121,
}
_SUMS = ('sum_abs', 'sum_rel', 'sum_ulp', 'sum_delta', 'ref2', 'val2', 'delta2', 'ref_val')
_COUNTS = ('nz', 'ref_zero_est_nonzero_count', *(s + '_count' for s in pm._SIGN_NAMES))
_MAXIMA = ('signed_min', 'signed_max', 'abs_max', 'rel_max', 'ulp_max')
_QPROBS = (('p50', .5), ('p90', .9), ('p99', .99), ('p999', .999))


class _Backend:
    """Shared numeric recipe with NumPy or chunk-local torch storage."""
    def __init__(self, device, capacity):
        self.gpu = str(device).startswith('cuda')
        if not self.gpu and str(device) != 'cpu':
            raise ValueError('device must be cpu or cuda')
        self.device = device
        if self.gpu:
            import torch
            self.xp = torch
            self.stripes = 16 if capacity >= 65536 else 1
            self.lanes = torch.arange(capacity, device=device).remainder_(self.stripes)
            self.ones = torch.ones_like(self.lanes)
        else:
            self.xp = np
            self.stripes = 1
        self.sft_edges = self.array(pm._SFT_MAG_EDGES)
        self.norm_edges = self.array(pm._HIST_EDGES)
        self.seg_edges = self.array(pm._SEGMENT_EDGES)

    def array(self, data):
        if self.gpu:
            return self.xp.as_tensor(data, device=self.device)
        return np.asarray(data)

    def zeros(self, size, integer=False):
        dtype = self.xp.int64 if integer else self.xp.float64
        if self.gpu:
            return self.xp.zeros(size, dtype=dtype, device=self.device)
        return np.zeros(size, dtype=dtype)

    def empty_sample(self, n):
        if self.gpu:
            return self.xp.empty((n, 2), dtype=self.xp.float32, device=self.device)
        return np.empty((n, 2), dtype=np.float32)

    def host(self, x):
        return x.cpu().numpy() if self.gpu else np.asarray(x)

    def bins(self, edges, x, right=True):
        if self.gpu:
            return self.xp.searchsorted(edges, x.contiguous(), right=right)
        return np.searchsorted(edges, x, side='right' if right else 'left')

    def ulp(self, ref, abs_delta):
        if self.gpu:
            from pq_gpu_pair import _bf16_ulp_error
            return _bf16_ulp_error(ref, abs_delta)
        return pm._ulp_error(ref, abs_delta)

    def hist_add(self, hist, codes, width):
        if self.gpu:
            n = len(codes)
            keys = codes + self.lanes[:n] * width
            hist.scatter_add_(0, keys, self.ones[:n])
        else:
            hist += np.bincount(codes, minlength=width)

    def normalized_scale(self, size):
        # Keep tensor/tensor division on CUDA, including at equality boundaries.
        return self.array(np.float64(size))

    def chunks(self, ref, val, chunk_size):
        if self.gpu:
            from pq_gpu_common import iter_numeric_chunks
            from pq_gpu_pair import _masked_pairs
            # Identical shapes are validated at entry. Each iterator yields the
            # same number of logical C-order values, including on strided views.
            for r, v in zip(iter_numeric_chunks(ref, self.device, chunk_size),
                            iter_numeric_chunks(val, self.device, chunk_size)):
                yield _masked_pairs(r, v)
        else:
            for r, v in pm._pairs(ref, val, chunk_size):
                r, v, d = pm._valid_sft_pairs(r, v)
                yield r, v, d, None


def _qcodes(x, b):
    # Nonnegative errors from finite FP32 pairs fit inside 2**[-320,320).
    # Leading three fraction bits subdivide each octave into eight linear bins.
    bits = x.view(b.xp.int64)
    return b.xp.where(x == 0, 0, 1 + (bits >> 49) - (1023 - 320) * 8)


def _sft_codes(x, b):
    level = b.bins(b.sft_edges, abs(x), right=False)
    level = b.xp.where(x < 0, pm._SFT_SIDE - 1 - level, pm._SFT_SIDE + 1 + level)
    return b.xp.where(x == 0, pm._SFT_SIDE, level)


def _errors(r, v, d, b, nz_only):
    ad = abs(d)
    if nz_only:
        rel = ad / abs(r)
    else:
        nz = r != 0
        rel = ad[nz] / abs(r[nz])
    return ad, rel, b.ulp(r, ad)


def _quantiles(r, v, b, nz_only):
    # Reconstruct delta from the FP32 sample before promotion, just as in capture.
    if b.gpu:
        d = (v-r).double()
        r, v = r.double(), v.double()
    else:
        d = pm._sft_delta(r, v)
        r, v = r.astype(np.float64), v.astype(np.float64)
    result = {}
    abs_errors, rel, ulp = _errors(r, v, d, b, nz_only)
    for name, x in zip(('abs', 'rel', 'ulp'), (abs_errors, rel, ulp)):
        if not len(x):
            values = [None] * len(_QPROBS)
        elif b.gpu:
            # Avoid the input-size limit of torch.quantile on large requested samples.
            sorted_x = b.xp.sort(x).values
            positions = [pct * (len(x)-1) for _, pct in _QPROBS]
            lo = [math.floor(p) for p in positions]
            hi = [math.ceil(p) for p in positions]
            weights = b.array(np.asarray(positions) - lo)
            lower, upper = sorted_x[lo], sorted_x[hi]
            differences = upper - lower
            interpolated = b.xp.where(weights < .5, lower + weights*differences,
                                      upper - (1.-weights)*differences)
            values = b.host(interpolated).tolist()
        else:
            values = np.quantile(x, [p for _, p in _QPROBS]).tolist()
        result.update({name+'_'+key: value for (key, _), value in zip(_QPROBS, values)})
    return {'qn': len(r), 'rel_qn': len(rel), 'quantiles': result}


class _Bin:
    def __init__(self, b):
        self.b = b
        self.n = 0
        self.mean = b.zeros(4)
        self.m2 = b.zeros(4)
        self.m3 = b.zeros(())
        self.m4 = b.zeros(())
        self.cross = b.zeros(2)
        self.sums = b.zeros(len(_SUMS))
        self.counts = b.zeros(len(_COUNTS), integer=True)
        self.extremes = None
        self.alpha = b.zeros(())
        self.orth2 = b.zeros(())
        self.hist = {key: b.zeros(width*b.stripes, integer=True) for key, width in _HIST_WIDTHS.items()}

    def add(self, r, v, d, scale, nz_only=False):
        n = len(r)
        if n == 0:
            return
        b, xp = self.b, self.b.xp
        ad, rel, ulp = _errors(r, v, d, b, nz_only)
        nz, vnz = r != 0, v != 0
        ar, av = abs(r), abs(v)
        same = nz & vnz & ((r < 0) == (v < 0))
        self.counts += xp.stack([mask.sum() for mask in
            (nz, ~nz & vnz, same & (av < ar), same & (av == ar), same & (av > ar), nz & ~vnz, nz & vnz & ~same)])
        # Empty rel populations have a zero placeholder in the maxima vector only.
        rel_max = rel.max() if len(rel) else self.b.zeros(())
        extrema = xp.stack((-d.min(), d.max(), ad.max(), rel_max, ulp.max()))
        self.extremes = extrema if self.extremes is None else xp.maximum(self.extremes, extrema)
        r2, v2, dot = (r*r).sum(), (v*v).sum(), (r*v).sum()
        # Per-chunk direct residuals plus the between-projection correction avoid
        # subtracting almost equal signal energies for nearly perfect predictions.
        safe_r2 = xp.where(r2 > 0, r2, 1.)
        local_alpha = dot / safe_r2
        residual = v - local_alpha*r
        previous_r2 = self.sums[4]
        total_r2 = previous_r2 + r2
        weight = r2 / xp.where(total_r2 > 0, total_r2, 1.)
        shift = local_alpha - self.alpha
        self.orth2 += (residual*residual).sum() + previous_r2*weight*shift*shift
        self.alpha += weight*shift
        self.sums += xp.stack((ad.sum(), rel.sum(), ulp.sum(), d.sum(), r2, v2, (d*d).sum(), dot))

        arrays = (r, v, d, xp.sign(r))
        means = xp.stack([x.mean() for x in arrays])
        centered = [x - mean for x, mean in zip(arrays, means)]
        c2 = [x*x for x in centered]
        local2 = xp.stack([x.sum() for x in c2])
        local3 = (c2[2]*centered[2]).sum()
        local4 = (c2[2]*c2[2]).sum()
        local_cross = xp.stack(((centered[0]*centered[2]).sum(), (centered[3]*centered[2]).sum()))
        total_n = self.n + n
        fraction = n / total_n
        previous_fraction = self.n / total_n
        shift = means - self.mean
        z = shift[2]
        correction = self.n * fraction
        # Parallel central moments (Pébay), using old M2/M3 in both updates.
        self.m4 += (local4 + z**4 * correction*(1 - 3*previous_fraction*fraction)
                    + 6*z*z*(fraction**2*self.m2[2] + previous_fraction**2*local2[2])
                    + 4*z*(previous_fraction*local3 - fraction*self.m3))
        self.m3 += (local3 + z**3*correction*(previous_fraction - fraction)
                    + 3*z*(previous_fraction*local2[2] - fraction*self.m2[2]))
        self.cross += local_cross + correction*shift[[0, 3]]*z
        self.m2 += local2 + correction*shift*shift
        self.mean += fraction*shift
        self.n = total_n

        for name, x in (('ref', r), ('val', v)):
            for prefix, codes in (('hist_sft_', _sft_codes(x, b)),
                                  ('hist_norm_', b.bins(b.norm_edges, x / scale))):
                key = prefix + name
                b.hist_add(self.hist[key], codes, _HIST_WIDTHS[key])
        for name, x in (('abs', ad), ('rel', rel), ('ulp', ulp)):
            key = 'qhist_' + name
            b.hist_add(self.hist[key], _qcodes(x, b), _HIST_WIDTHS[key])

    def export(self):
        b = self.b
        result = {'n': self.n}
        result.update(zip(_COUNTS, b.host(self.counts).tolist()))
        result.update(zip(_SUMS, b.host(self.sums).tolist()))
        extrema = [None]*5 if self.extremes is None else b.host(self.extremes).tolist()
        if self.n:
            extrema[0] = -extrema[0]
        if not result['nz']:
            extrema[3] = None
        result.update(zip(_MAXIMA, extrema))
        result.update(mean=b.host(self.mean).tolist(), m2=b.host(self.m2).tolist(),
                      cross=b.host(self.cross).tolist(), signed_delta_m3=float(b.host(self.m3)),
                      signed_delta_m4=float(b.host(self.m4)), orth2=float(b.host(self.orth2)),
                      proj_alpha=float(b.host(self.alpha)) if result['ref2'] else None)
        for key, hist in self.hist.items():
            values = b.host(hist.reshape(b.stripes, -1).sum(0))
            used = np.flatnonzero(values)
            result[key] = np.column_stack((used, values[used])).tolist()
        return result


def _reference_scale(ref, val, b, chunk):
    """Compute the scale and whole-pair checks against the original replay row."""
    if b.gpu:
        xp = b.xp
        total = b.zeros((), integer=True)
        mean, ss, energy = b.zeros(()), b.zeros(()), b.zeros(())
        nz = b.zeros((), integer=True)
        abs_sum, error2, abs_max = b.zeros(()), b.zeros(()), b.zeros(())
        sizes = []
        for r, _, d, keep in b.chunks(ref, val, chunk):
            n = keep.sum()
            sizes.append(n)
            local = r.sum() / n.clamp_min(1).double()
            residual = xp.where(keep, r-local, 0.)
            fraction = n.double() / (total+n).clamp_min(1).double()
            shift = local-mean
            ss += (residual*residual).sum() + (total.double()*fraction)*shift.square()
            energy += (r*r).sum()
            # Invalid elements already have r=d=0 from the GPU validity mask.
            ad = abs(d)
            nz += (r != 0).sum()
            abs_sum += ad.sum()
            error2 += d.square().sum()
            abs_max = xp.maximum(abs_max, ad.max())
            mean += fraction*shift
            total += n
        sizes = b.host(xp.stack(sizes)).tolist() if sizes else []
        ss, energy, abs_sum, error2, abs_max = b.host(xp.stack((ss, energy, abs_sum, error2, abs_max))).tolist()
        nz = int(b.host(nz))
    else:
        total, mean, ss, energy = 0, 0., 0., 0.
        nz, abs_sum, error2, abs_max = 0, 0., 0., 0.
        sizes = []
        for r, _, d, _ in b.chunks(ref, val, chunk):
            n = len(r)
            sizes.append(n)
            if n:
                local = r.mean()
                fraction = n / (total+n)
                shift = local-mean
                ss += ((r-local)**2).sum() + (total*fraction)*np.square(shift)
                energy += (r*r).sum()
                ad = np.abs(d)
                nz += np.count_nonzero(r)
                abs_sum += ad.sum()
                error2 += (d*d).sum()
                abs_max = max(abs_max, ad.max())
                mean += fraction*shift
                total += n
    n = sum(sizes)
    ref_rms = math.sqrt(energy/n) if n else None
    scale = (math.sqrt(ss/n) or ref_rms or 1.) if n else 1.
    source_metrics = dict(paired_finite_count=n, ref_nonzero_count=int(nz), ref_rms=ref_rms,
                          mae=float(abs_sum/n) if n else None, rmse=math.sqrt(error2/n) if n else None,
                          abs_max=float(abs_max) if n else None)
    return scale, sizes, source_metrics


def _scale_groups(r, scale, b):
    """C-order coordinate lists for the seven nonzero reference strata."""
    codes = b.bins(b.seg_edges, abs(r) / scale)
    if not b.gpu:
        return [np.flatnonzero((codes == k) & (r != 0)) for k in range(7)]
    # One device-to-host read of the seven cut coordinates for all gathers.
    codes = b.xp.where(r != 0, codes, 7)
    order = b.xp.argsort(codes, stable=True)
    stops = b.bins(codes[order], b.xp.arange(1, 8, device=b.device), right=False)
    cuts = [0, *b.host(stops).tolist()]
    return [order[lo:hi] for lo, hi in zip(cuts, cuts[1:])]


def _capture_sample(sample, selected, device_selected, offset, valid_n, r, v, keep, b):
    end = offset + valid_n
    if selected is None:
        lo, hi = offset, end
    else:
        lo, hi = np.searchsorted(selected, (offset, end)).tolist()
    if hi <= lo:
        return
    if selected is None and valid_n == len(r):
        sample[lo:hi, 0], sample[lo:hi, 1] = r, v
    else:
        local = (b.xp.arange(valid_n, device=b.device) if selected is None
                 else device_selected[lo:hi] - offset)
        if b.gpu and valid_n != len(r):
            local = b.xp.searchsorted(keep.cumsum(0, dtype=b.xp.int64), local+1)
        sample[lo:hi, 0], sample[lo:hi, 1] = r[local], v[local]


def _run(ref, val, b, chunk_size, sample_size, seed):
    scale_value, sizes, source_metrics = _reference_scale(ref, val, b, chunk_size)
    n = sum(sizes)
    scale = b.normalized_scale(scale_value)
    selected = pm._sample_indices(n, sample_size, seed)
    device_selected = b.array(selected) if selected is not None else None
    sample = b.empty_sample(min(n, sample_size))
    bins = [_Bin(b) for _ in pm._SEGMENT_NAMES]
    offset = 0
    for (r, v, d, keep), valid_n in zip(b.chunks(ref, val, chunk_size), sizes):
        if valid_n:
            _capture_sample(sample, selected, device_selected, offset, valid_n, r, v, keep, b)
            for group, state in zip(_scale_groups(r, scale, b), bins):
                state.add(r[group], v[group], d[group], scale, nz_only=True)
        offset += valid_n

    # The sampled reference must be promoted before exact scale-boundary comparisons.
    sr, sv = sample[:, 0], sample[:, 1]
    sref = sr.double() if b.gpu else sr.astype(np.float64)
    scale_rows = []
    for group, state in zip(_scale_groups(sref, scale, b), bins):
        row = state.export()
        row.update(_quantiles(sr[group], sv[group], b, nz_only=True))
        scale_rows.append(row)

    order = b.xp.argsort(abs(sr), stable=True) if b.gpu else np.argsort(abs(sr), kind='stable')
    cuts = [len(sample)*pct//100 for pct in pm._RANK_EDGES]
    rank_rows = []
    for lo, hi in zip(cuts, cuts[1:]):
        group = order[lo:hi]
        r, v = sr[group], sv[group]
        state = _Bin(b)
        # A user-supplied large quantile sample may exceed the workspace tile cap.
        for start in range(0, len(group), chunk_size):
            a, c = r[start:start+chunk_size], v[start:start+chunk_size]
            if b.gpu:
                state.add(a.double(), c.double(), (c-a).double(), scale)
            else:
                state.add(a.astype(np.float64), c.astype(np.float64), pm._sft_delta(a, c), scale)
        row = state.export()
        row.update(_quantiles(r, v, b, nz_only=False))
        rank_rows.append(row)
    return {'schema': 'pq.bands.v1', 'valid_n': n, 'sample_n': len(sample),
            'scale_value': scale_value, 'source_metrics': source_metrics, 'scale': scale_rows, 'rank': rank_rows}


def full_band_stats(ref, candidate, *, device='cpu', chunk_size=262144, sample_size=131072, seed=42):
    """Return JSON-ready sufficient statistics for an already computed operator pair.

    scale/rank use the original chart ordering. In each bin (mean, m2) have
    [reference, candidate, FP32 delta, sign(reference)] ordering, and cross has
    [reference:delta, sign(reference):delta]. M2, M3, M4 are unnormalized central
    sums. Orth2 is direct projection residual energy including zero-reference rows.
    Histograms are sparse [code,count] lists. The two reference/candidate histogram
    pairs use the SFT global and reference-scale grids, respectively. Error histograms
    put zero in code 0. Positive code c has lower edge
    2**((c-1)//8-320) * (1+((c-1)%8)/8), and upper edge given by c+1.
    Per-record linear quantiles use qn sample pairs (rel_qn eligible nonzeros).
    They cover the whole bin when qn==n or, for relative error, rel_qn==nz.
    """
    if tuple(ref.shape) != tuple(candidate.shape):
        raise ValueError(f'pair shape mismatch: {tuple(ref.shape)} vs {tuple(candidate.shape)}')
    if chunk_size < 1 or sample_size < 0:
        raise ValueError('chunk_size must be positive and sample_size nonnegative')
    b = _Backend(device, min(chunk_size, math.prod(ref.shape)))
    with (b.xp.no_grad() if b.gpu else nullcontext()):
        return _run(ref, candidate, b, chunk_size, sample_size, seed)
