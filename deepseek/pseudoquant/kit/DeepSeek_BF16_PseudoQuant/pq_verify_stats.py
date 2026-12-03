"""CPU-oracle admission checks for the accelerated report and temporal reducers."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

# Relative tolerance applies to FP64 reductions, which can associate differently.
_RTOL = 2e-10
_EPS = np.finfo(np.float64).eps
_RAW_HISTS = {"signed_hist", "exponent_hist", "abs_tail", "significand_hist",
              "std_hist", "block32_peak_energy_hist", "outlier_channels"}
_PAIR_HISTS = {"histogram_ref_prob", "histogram_candidate_prob", "error_sign_counts"}


def compare_report(expected, actual, label):
    """Compare every field, including chart bins and encoded BF16 populations."""
    if expected.keys() != actual.keys():
        raise AssertionError(f"{label}: top-level report fields differ")
    metrics = expected["metrics"]
    checked = exact = 0
    worst_ratio = 0.0

    def visit(want, got, path, force_exact=False):
        nonlocal checked, exact, worst_ratio
        if isinstance(want, dict):
            if not isinstance(got, dict) or want.keys() != got.keys():
                raise AssertionError(f"{label}/{'.'.join(path)}: different fields")
            for k in want:
                visit(want[k], got[k], path + [k], force_exact)
            return
        if isinstance(want, (list, tuple)):
            if not isinstance(got, (list, tuple)) or len(want) != len(got):
                raise AssertionError(f"{label}/{'.'.join(path)}: different series length")
            for i,(v,w) in enumerate(zip(want,got)):
                visit(v, w, path+[str(i)], force_exact)
            return
        checked += 1
        field = path[1]
        if path[0] == "charts":
            force_exact |= (path[2] != "y" or field in _RAW_HISTS | _PAIR_HISTS or
                            field.endswith(("_count", "_counts", "_hist", "_rate")))
        elif field.endswith(("_count", "_fraction", "_rate")) or field in (
                "max", "min", "abs_max", "signed_min", "signed_max"):
            force_exact = True
        if isinstance(want, (int, np.integer, str, bool)) or want is None or force_exact:
            if want != got:
                raise AssertionError(f"{label}/{'.'.join(path)}: expected {want!r}, got {got!r}")
            exact += 1
            return
        if got is None or not (math.isfinite(want) and math.isfinite(got)):
            raise AssertionError(f"{label}/{'.'.join(path)}: invalid numeric value {want} vs {got}")
        scale = abs(want)
        if field in ("mean", "signed_mean", "segment_signed_mean", "rank_band_signed_mean"):
            scale = max(scale, metrics.get("abs_max") or 0.)
        elif field in ("error_sum", "rank_band_error_sum"):
            scale = max(scale, (metrics.get("abs_max") or 0.) * (metrics.get("paired_finite_count") or 1))
        elif field in ("corr_ref_delta", "corr_sign_ref_delta", "skewness", "excess_kurtosis",
                       "signed_mean_over_rmse", "temporal_signal_alpha"):
            scale = max(scale, 1.)
        elif field.startswith(("temporal_sum_", "temporal_mean_")):
            scale = max(scale, abs(metrics.get("temporal_sum_max") or 0.), abs(metrics.get("temporal_sum_min") or 0.))
        bound = _RTOL * abs(want) + 128 * _EPS * scale
        diff = abs(got-want)
        if diff > bound:
            raise AssertionError(f"{label}/{'.'.join(path)}: CPU={want} device={got} difference={diff:g}, limit={bound:g}")
        if bound:
            worst_ratio = max(worst_ratio, diff/bound)
    visit(expected, actual, [])
    return dict(label=label, fields_checked=checked, fields_exact=exact,
                fp64_rtol=_RTOL, largest_fraction_of_fp64_limit=worst_ratio)


def _check_raw(x, device, label, config):
    from deepseek_numeric.rawstats import raw_stats as cpu
    from pq_gpu_raw import raw_stats as fast
    return compare_report(cpu(x.cpu(), **config), fast(x,device=device,**config), label)


def _ulp_histogram_details(expected, actual, ref, val, host_ref, host_val, device, chunk_size):
    """Describe at most four affected bins and source coordinates from the failed probe."""
    from deepseek_numeric import pairmetrics as pm
    from pq_gpu_pair import _bf16_ulp_error, _masked_pairs, _octave_codes, _pairs

    def counts(record):
        chart = record["charts"]["error_ulp_hist"]
        return dict(zip(chart["x"], chart["y"]))

    want, got = counts(expected), counts(actual)
    bins = [{"lower": edge, "cpu_count": want.get(edge,0), "device_count": got.get(edge,0)}
            for edge in sorted(want.keys() | got.keys()) if want.get(edge,0) != got.get(edge,0)][:4]
    samples = []
    offset = 0
    cpu_chunks = pm._pairs(host_ref,host_val,chunk_size)
    device_chunks = _pairs(ref,val,device,chunk_size)
    for (a,b),(src_r,src_v) in zip(cpu_chunks,device_chunks,strict=True):
        a, b = a.astype(np.float32,copy=False), b.astype(np.float32,copy=False)
        delta = pm._sft_delta(a,b)
        valid = np.isfinite(delta)
        cpu_ulp = np.zeros_like(delta)
        cpu_ulp[valid] = pm._ulp_error(a[valid].astype(np.float64), np.abs(delta[valid]))
        cpu_codes = np.where(valid, np.where(cpu_ulp == 0, 0, np.frexp(cpu_ulp)[1] + 1074), -1)
        r, _, d, keep = _masked_pairs(src_r,src_v)
        gpu_ulp = _bf16_ulp_error(r,d.abs())
        gpu_codes = _octave_codes(gpu_ulp,False).masked_fill(~keep,-1).cpu().numpy()
        for i in np.flatnonzero(cpu_codes != gpu_codes)[:4-len(samples)]:
            samples.append(dict(index=offset+int(i), ref_fp32_bits=f"0x{int(a[i].view(np.uint32)):08x}",
                                candidate_fp32_bits=f"0x{int(b[i].view(np.uint32)):08x}",
                                cpu_ulp=float(cpu_ulp[i]) if valid[i] else None,
                                device_ulp=float(gpu_ulp[i]) if gpu_codes[i]>=0 else None,
                                cpu_bin=int(cpu_codes[i]), device_bin=int(gpu_codes[i])))
        if len(samples) >= 4:
            break
        offset += len(a)
    return dict(shape=list(ref.shape), differing_bins=bins, examples=samples)


def _check_pair(ref, val, device, label, config):
    from pq_sft import sft_pair_stats as cpu
    from pq_gpu_pair import sft_pair_stats as fast
    ref, val = ref.to(device), val.to(device)
    host_ref, host_val = ref.cpu(), val.cpu()
    expected = cpu(host_ref,host_val,**config)
    actual = fast(ref,val,device=device,**config)
    try:
        return compare_report(expected,actual,label)
    except AssertionError as error:
        if '/charts.error_ulp_hist' not in str(error):
            raise
        try:
            details = _ulp_histogram_details(expected,actual,ref,val,host_ref,host_val,
                                             device,config['chunk_size'])
            message = json.dumps(details,allow_nan=False)
        except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as diagnostic_error:
            raise AssertionError(f"{error}; ULP probe detail unavailable ({diagnostic_error})") from error
        raise AssertionError(f"{error}; ULP probe: {message}") from error


def _ulp_boundary_pairs():
    """FP32 dW-like input pairs whose normalized BF16 errors sit on both sides of an octave."""
    import torch
    # For a normal r=1.25*2**e, one native FP32 increment is 2**-16 BF16 ULP.
    # Offsets 16 and 32 lie exactly on 2**-12 and 2**-11 independently of e.
    exponents = np.arange(-95,96,dtype=np.int32)
    values = np.ldexp(np.full(len(exponents),1.25,dtype=np.float32),exponents)
    offsets = np.array([8,9,15,16,17,31,32,33],dtype=np.uint32)
    candidate = (values.view(np.uint32)[:,None] + offsets).view(np.float32)
    reference = np.broadcast_to(values[:,None],candidate.shape).copy()
    return torch.from_numpy(reference), torch.from_numpy(candidate)


def _check_temporal(steps, device, label, config, resident):
    """Check every summed coordinate and every published metric at each prefix."""
    from deepseek_numeric.temporal import _update
    from pq_gpu_temporal import GpuTemporalStorage
    import torch

    shape = tuple(steps[0][0].shape)
    n = math.prod(shape)
    ref_sum = np.zeros(shape,dtype=np.float64)
    delta_sum = np.zeros_like(ref_sum)
    chunk = config['chunk_size']
    store = GpuTemporalStorage(device, 32*n if resident else 0, chunk)
    checks = []
    shm = '/dev/shm' if os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK) else None
    with tempfile.TemporaryDirectory(dir=shm) as folder, ExitStack() as stack:
        sref, sd = store.allocate(stack,Path(folder)/"acc",shape)
        if resident != isinstance(sd,torch.Tensor):
            raise AssertionError(f"{label}: wrong accumulator storage for validation fixture")
        for i,(ref,val) in enumerate(steps,1):
            expected = _update(ref.cpu(),val.cpu(),ref_sum.reshape(-1),delta_sum.reshape(-1),chunk)
            actual = store.update(ref.to(device),val.to(device),sref,sd)
            for x, a in ((ref_sum,sref),(delta_sum,sd)):
                out = a.detach().cpu().numpy() if isinstance(a,torch.Tensor) else a
                if not np.array_equal(x,out,equal_nan=True):
                    raise AssertionError(f"{label}/prefix{i}: FP64 coordinate sums differ")
            row = compare_report(dict(metrics=expected.metrics(n,i)),dict(metrics=actual.metrics(n,i)),
                                 f"{label}/prefix{i}")
            row.update(coordinates_checked=n, accumulator="resident" if resident else "host")
            checks.append(row)
    return checks


def fixed_checks(device):
    """Raw values, SFT pairs and both temporal storage paths on the requested device."""
    import torch
    rng = np.random.default_rng(38391)
    x = rng.normal(size=(37,17)).astype('float32')
    y = (x + rng.normal(size=x.shape)*.02).astype('float32')
    # A noncontiguous view with partial GS32 rows, short sample reservoir and
    # all five SFT sign classes. Invalid coordinates persist across prefixes.
    x[0,:7] = [0.,-0.,1.,-1.,2.,2.,2.]
    y[0,:7] = [-0.,1.,1.,0.,-2.,1.,3.]
    x[1,:3] = [np.nan,np.inf,-np.inf]
    y[2,3] = np.nan
    config = dict(chunk_size=113,sample_size=359,seed=42)
    a = torch.from_numpy(x.T)
    b = torch.from_numpy(y.T)
    checks = [_check_raw(a.to(torch.bfloat16),device,"stats/raw/BF16-population",config),
              _check_raw(a.to(device),device,"stats/raw/FP32-sampled",config),
              _check_pair(a,b,device,"stats/pair/nonfinite-sampled",config)]
    # A population over 65,536 exercises striped CUDA histogram reductions. The
    # narrow alphabet forces reference-magnitude ties across rank-band borders.
    vals = torch.from_numpy(rng.integers(-11,12,size=(257,257)).astype('float32')) * .125
    cand = vals + torch.from_numpy(rng.normal(size=(257,257)).astype('float32')) * .125
    checks.append(_check_pair(vals,cand,device,"stats/pair/large-tied-striped",
                              dict(chunk_size=8192,sample_size=1025,seed=43)))
    checks.append(_check_pair(*_ulp_boundary_pairs(),device,"stats/pair/exact-BF16-ULP-octaves",
                              dict(chunk_size=257,sample_size=389,seed=42)))
    steps = [(a,b),(a,2*a-b),(a,b)]
    for resident in (True,False):
        checks.extend(_check_temporal(steps,device,"stats/temporal/"+("resident" if resident else "host"),
                                       config,resident))
    return checks


def capture_checks(operands, dws, device):
    """Profile identical real input/output values on both statistic backends.

    GEMM output differences have their own check. These comparisons isolate
    the reducers from backend-specific floating-point GEMM addition order.
    """
    config = dict(chunk_size=1024,sample_size=257,seed=42)
    steps = sorted(dws)
    checks = [_check_raw(operands,device,"capture/stats/raw-BF16",config)]
    for scheme in dws[steps[0]]["schemes"]:
        pairs = [(dws[s]["reference"],dws[s]["schemes"][scheme]) for s in steps]
        ref, val = pairs[0]
        checks.append(_check_pair(ref,val,device,f"capture/stats/{scheme}/pair",config))
        checks.extend(_check_temporal(pairs,device,f"capture/stats/{scheme}/temporal",config,True))
    return checks
