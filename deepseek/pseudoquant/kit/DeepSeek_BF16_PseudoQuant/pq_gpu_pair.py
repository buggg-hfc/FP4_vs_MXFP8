"""Bounded-device paired SFT diagnostics.

Two full scans run on the chosen device. CPU finalization sees only moments,
small fixed histograms and the same finite-coordinate sample as the CPU recipe.
"""
import math

import numpy as np

from deepseek_numeric import pairmetrics as pm
from pq_sft import _add_rank_charts, _finish_sft, _rank_diagnostics


class _Histogram:
    """Fixed-width striped bins avoid host size queries and reduce hot-bin contention."""

    def __init__(self, bins, stripes, dtype, device):
        import torch
        self.bins = bins
        self.values = torch.zeros((stripes, bins+1), dtype=dtype, device=device)

    def add(self, indices, include, lane, weight):
        import torch
        # The extra bin receives excluded elements and is discarded on export.
        keys = torch.where(include, indices, self.bins) + lane*(self.bins+1)
        self.values.view(-1).scatter_add_(0, keys, weight)

    def finish(self):
        return self.values[:, :self.bins].sum(dim=0).cpu().numpy()


def _pairs(ref, val, device, chunk_size):
    from pq_gpu_common import iter_numeric_chunks
    return zip(iter_numeric_chunks(ref, device, chunk_size), iter_numeric_chunks(val, device, chunk_size), strict=True)


def _masked_pairs(r, v):
    import torch
    f, g = r.float(), v.float()
    delta = g-f
    keep = torch.isfinite(delta)
    # No per-chunk nonzero/gather or scalar synchronization for sparse masks.
    return (torch.where(keep, f, 0.).double(), torch.where(keep, g, 0.).double(),
            torch.where(keep, delta, 0.).double(), keep)


def _exponent_field(x):
    """Biased IEEE binary64 exponent; sign and fraction are discarded."""
    import torch
    return (x.view(torch.int64) >> 52) & 0x7ff


def _bf16_ulp_error(ref, abs_delta):
    """Scale the FP32 absolute error by the exact reciprocal BF16 spacing."""
    import torch
    # The arguments are FP32 values promoted exactly to FP64. Even FP32
    # subnormals have a normal binary64 encoding; zero uses spacing 2**-133.
    spacing = (_exponent_field(ref) - 1023 - 7).clamp_min(-133)
    inverse_spacing = ((1023 - spacing) << 52).view(torch.float64)
    return abs_delta * inverse_spacing


def _octave_codes(x, signed):
    import torch
    # Values originate in finite FP32 pairs. Nonzero absolute/relative/ULP
    # errors lie in the normal FP64 range. floor(log2(abs(x))) + 1075 is
    # exactly the CPU histogram index (zero has its own bin).
    codes = torch.where(x == 0, 0, _exponent_field(x) + (1075 - 1023))
    if signed:
        codes = codes + (x < 0).long()*pm._EXP_BINS
    return codes


def _sft_codes(x, edges):
    import torch
    level = torch.searchsorted(edges, x.abs(), right=False)
    codes = torch.where(x < 0, pm._SFT_SIDE-1-level, pm._SFT_SIDE+1+level)
    return torch.where(x == 0, pm._SFT_SIDE, codes)


def _first_pass(ref, val, device, chunk_size, stripes, lane, ones):
    import torch
    from torch import float64, int64

    octaves = [pm._Octaves(signed=(i == 0)) for i in range(4)]
    octave_hist = [_Histogram(len(h.counts), stripes, int64, device) for h in octaves]
    sft_hist = [_Histogram(pm._SFT_BINS, stripes, int64, device) for _ in range(2)]
    sft_edges = torch.as_tensor(pm._SFT_MAG_EDGES, device=device)
    count = torch.zeros((), dtype=int64, device=device)
    sums = torch.zeros(7, dtype=float64, device=device)
    counts = torch.zeros(9, dtype=int64, device=device)
    mean = torch.zeros(4, dtype=float64, device=device)
    ss = torch.zeros_like(mean)
    cross = torch.zeros(2, dtype=float64, device=device)
    # Minima below are stored as maxima of the negated value.
    maxima = torch.full((5,), -float('inf'), dtype=float64, device=device)
    chunk_counts = []
    for src_r, src_v in _pairs(ref, val, device, chunk_size):
        size = src_r.numel()
        r, v, d, keep = _masked_pairs(src_r, src_v)
        n = keep.sum()
        chunk_counts.append(n)

        z, nz = r == 0, r != 0
        ar, av, ad = r.abs(), v.abs(), d.abs()
        rel = ad / torch.where(nz, ar, 1.)
        rel = torch.where(nz, rel, 0.)
        ulp = _bf16_ulp_error(r, ad)
        sums += torch.stack((ad.sum(), rel.sum(), ulp.sum(), (d*d).sum(),
                             (r*r).sum(), (r*v).sum(), d.sum()))
        same = nz & (v != 0) & (r.signbit() == v.signbit())
        counts += torch.stack((nz.sum(), (~torch.isfinite(src_r)).sum(), (~torch.isfinite(src_v)).sum(),
                               (z & (v != 0)).sum(), (same & (av < ar)).sum(),
                               (same & (av == ar)).sum(), (same & (av > ar)).sum(),
                               (nz & (v == 0)).sum(), (nz & (v != 0) & ~same).sum()))
        extrema = torch.stack((ad.max(), rel.max(), ulp.max(), -torch.where(keep,d,float('inf')).min(),
                               torch.where(keep,d,-float('inf')).max()))
        maxima = torch.maximum(maxima, extrema)

        # Merge centered FP64 moments to retain small variance near a large offset.
        values = (r,v,d,torch.sign(r))
        means = torch.stack([v.sum() for v in values]) / n.clamp_min(1).double()
        centered = [torch.where(keep, v-m, 0.) for v,m in zip(values, means.unbind())]
        shifts = means-mean
        fraction = n.double()/(count+n).clamp_min(1).double()
        correction = count.double()*fraction
        cross += torch.stack(((centered[0]*centered[2]).sum(), (centered[3]*centered[2]).sum()))
        cross += torch.stack((shifts[0],shifts[3]))*(correction*shifts[2])
        ss += torch.stack([v.square().sum() for v in centered]) + correction*shifts.square()
        mean += fraction*shifts
        count += n

        idx, weights = lane[:size], ones[:size]
        for j, value in enumerate((d,ad,rel,ulp)):
            octave_hist[j].add(_octave_codes(value, j == 0), nz if j == 2 else keep, idx, weights)
        for j, value in enumerate((r,v)):
            sft_hist[j].add(_sft_codes(value,sft_edges), keep, idx, weights)

    valid_sizes = torch.stack(chunk_counts).cpu().tolist() if chunk_counts else []
    moments = pm._Covariance()
    moments.n = sum(valid_sizes)
    moments.mean, moments.ss, moments.cross = (v.cpu().numpy() for v in (mean, ss, cross))
    counted = counts.cpu().tolist()
    hi = maxima.cpu().tolist()
    n = moments.n
    maxima = dict(abs=hi[0] if n else None, rel=hi[1] if counted[0] else None, ulp=hi[2] if n else None)
    signed = (-hi[3], hi[4]) if n else (None,None)
    for h, device_hist in zip(octaves, octave_hist):
        h.counts = device_hist.finish()
    first = (moments, maxima, signed, tuple(sums.cpu().tolist()), tuple(counted[:4]),
             np.stack([h.finish() for h in sft_hist]), np.asarray(counted[4:],dtype=np.int64), octaves)
    return first, valid_sizes


def _second_pass(ref, val, device, chunk_size, sample_size, seed, n, scale, alpha,
                 valid_sizes, stripes, lane, ones):
    import torch

    selected = pm._sample_indices(n, sample_size, seed)
    gpu_selected = torch.as_tensor(selected, device=device) if selected is not None else None
    sample = torch.empty((min(n,sample_size),2), dtype=torch.float32, device=device)
    seg_edges = torch.as_tensor(pm._SEGMENT_EDGES, device=device)
    hist_edges = torch.as_tensor(pm._HIST_EDGES, device=device)
    # CUDA tensor/tensor division preserves the CPU divide at absolute bin boundaries.
    scale = torch.tensor(scale, dtype=torch.float64, device=device)
    width = len(pm._HIST_X)
    segments = len(pm._SEGMENT_NAMES)
    hist = [_Histogram(segments*width, stripes, torch.int64, device) for _ in range(2)]
    strata = [_Histogram(segments, stripes, torch.float64, device) for _ in range(4)]
    orth2 = torch.zeros((), dtype=torch.float64, device=device)
    offset = 0
    for (src_r, src_v), valid_n in zip(_pairs(ref,val,device,chunk_size), valid_sizes, strict=True):
        if valid_n == 0:
            continue
        r,v,d,keep = _masked_pairs(src_r, src_v)
        end = offset+valid_n
        if selected is None:
            lo, hi = offset, end
        else:
            lo, hi = np.searchsorted(selected,(offset,end)).tolist()
        if hi > lo:
            if selected is None and valid_n == r.numel():
                sample[lo:hi,0], sample[lo:hi,1] = r, v
            else:
                local = (torch.arange(valid_n, device=device) if selected is None
                         else gpu_selected[lo:hi]-offset)
                if valid_n != r.numel():
                    local = torch.searchsorted(keep.cumsum(0,dtype=torch.int64), local+1, right=False)
                sample[lo:hi,0], sample[lo:hi,1] = r[local],v[local]
        offset = end
        if alpha is not None:
            orth2 += (v - alpha*r).square().sum()
        nz = r != 0
        rn, vn = r/scale, v/scale
        seg = torch.searchsorted(seg_edges,rn.abs(),right=True)
        ix, weights = lane[:r.numel()], ones[:r.numel()]
        for h, value in zip(hist, (rn,vn)):
            bins = torch.searchsorted(hist_edges,value,right=True)
            h.add(seg*width+bins,nz,ix,weights)
        for h, value in zip(strata,(d,d.abs(),d*d,r*r)):
            h.add(seg,nz,ix,value)
    return (sample, np.stack([h.finish().reshape(segments,width) for h in hist]),
            np.stack([h.finish() for h in strata]), float(orth2.item()))


def _describe_sample(metrics, charts, sample):
    """Sort the finite sample on device and copy only its final 5 rank-band summaries."""
    import torch
    n = len(sample)
    if n < 256:
        # Tiny samples (including empty bands) finish in fewer host operations.
        arr = sample.cpu().numpy().astype(np.float64)
        pm._quantiles(metrics,arr)
        charts.update(pm._rank_bands(arr))
        _rank_diagnostics(charts,arr)
        return

    r, v = sample[:,0].double(), sample[:,1].double()
    delta = (sample[:,1]-sample[:,0]).double()
    ad, ar, nz = delta.abs(), r.abs(), r != 0
    rel = ad / torch.where(nz, ar, 1.)
    ulp = _bf16_ulp_error(r,ad)

    ordered = torch.stack((ad,torch.where(nz,rel,float('inf')),ulp)).sort(dim=1).values
    # Relative quantiles exclude zero references; place their placeholders last when sorting.
    nonzero = nz.sum()
    last = torch.stack((torch.full_like(nonzero,n),nonzero,torch.full_like(nonzero,n))).sub_(1).clamp_min_(0)
    quantiles = torch.tensor([.5,.9,.99,.999],dtype=torch.float64,device=r.device)
    positions = last[:,None]*quantiles
    lo, hi = positions.floor().long(), positions.ceil().long()
    lower, upper = ordered.gather(1,lo),ordered.gather(1,hi)
    frac = positions-lo
    span = upper-lower
    percentiles = torch.where(frac < .5, lower+span*frac, upper-span*(1-frac)).cpu().tolist()

    order = torch.argsort(ar,stable=True)
    r,v,delta,ad,rel,ulp = (a[order] for a in (r,v,delta,ad,rel,ulp))
    edges = [n*k//100 for k in pm._RANK_EDGES]
    band_sizes = [end-start for start,end in zip(edges,edges[1:])]
    reductions = []
    for start, end in zip(edges,edges[1:]):
        x, y = r[start:end], v[start:end]
        xn,yn = x != 0, y != 0
        same = xn & yn & (x.signbit()==y.signbit())
        ax,ay = x.abs(), y.abs()
        sign_counts = [(same & (ay < ax)).sum(), (same & (ay == ax)).sum(), (same & (ay > ax)).sum(),
                       (xn & ~yn).sum(), (xn & yn & ~same).sum()]
        reductions.append(torch.stack((delta[start:end].sum(), ad[start:end].sum(),
                                       torch.where(xn,rel[start:end],0.).sum(), ulp[start:end].sum(),
                                       (x-x.mean()).square().sum(),(y-y.mean()).square().sum(),
                                       xn.sum(), (~xn & yn).sum(), *sign_counts)))
    rows = torch.stack(reductions).cpu().tolist()
    nrel = sum(int(row[6]) for row in rows)
    metrics['quantile_sample_n'] = n
    metrics['rel_quantile_sample_n'] = nrel
    for prefix, values in zip(('abs','rel','ulp'),percentiles):
        for suffix,value in zip(('p50','p90','p99','p999'),values):
            metrics[prefix+'_'+suffix] = pm._number(value) if prefix!='rel' or nrel else None

    signed_sums = [row[0] for row in rows]
    charts.update(pm._rank_charts(band_sizes,signed_sums,[total/k for total,k in zip(signed_sums,band_sizes)]))
    bands = []
    for k,row in zip(band_sizes,rows):
        _,sum_abs,sum_rel,sum_ulp,ref_ss,cand_ss,nz,from_zero,*sign_counts = row
        nz = int(nz)
        band = dict(mae=sum_abs/k, relative_mae=pm._ratio(sum_rel,nz), ulp_mean=sum_ulp/k,
                    variance_retention=pm._ratio(cand_ss,ref_ss), ref_nonzero_count=nz,
                    ref_zero_count=k-nz, ref_zero_est_nonzero_count=int(from_zero))
        for name,count in zip(pm._SIGN_NAMES,sign_counts):
            band[name+'_count'] = int(count)
            band[name+'_rate'] = pm._ratio(count,nz)
        bands.append(band)
    _add_rank_charts(charts,bands)


def sft_pair_stats(ref, candidate, *, device, chunk_size, sample_size, seed=42, logits=False):
    """Evaluate the full SFT operator diagnostics on a bounded device workspace."""
    import torch
    if tuple(ref.shape) != tuple(candidate.shape):
        raise ValueError(f'pair shape mismatch: {tuple(ref.shape)} vs {tuple(candidate.shape)}')
    if chunk_size < 1 or sample_size < 0:
        raise ValueError('chunk_size must be positive and sample_size nonnegative')
    if logits:
        # Local operator replay has no logits. Preserve the general-purpose CPU API.
        from pq_sft import sft_pair_stats as host_stats
        def host(x):
            return x.detach().cpu() if isinstance(x,torch.Tensor) else x
        return host_stats(host(ref), host(candidate), chunk_size=chunk_size,
                          sample_size=sample_size, seed=seed, logits=True)
    device = torch.device(device)
    count = math.prod(ref.shape)
    stripes = 32 if device.type == 'cuda' and count >= 65536 else 1
    lanes = torch.arange(min(chunk_size,count), dtype=torch.int64, device=device).remainder_(stripes)
    ones = torch.ones_like(lanes)
    with torch.no_grad():
        first, valid_sizes = _first_pass(ref,candidate,device,chunk_size,stripes,lanes,ones)
        def segments(n,scale,alpha):
            return _second_pass(ref,candidate,device,chunk_size,sample_size,seed,n,scale,alpha,
                                valid_sizes,stripes,lanes,ones)
        result,_ = pm._finish_pair(count,*first,segments,describe_sample=_describe_sample)
    return _finish_sft(result,None)
