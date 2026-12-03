"""Decode explicitly identified block-scaled operands with a bounded working set."""
from __future__ import annotations

import math

import numpy as np


def dtype_name(a):
    return str(a.dtype).removeprefix("torch.")


def _array(a):
    """Expose CPU tensor storage while preserving the underlying FP8 bit patterns."""
    if isinstance(a, np.ndarray):
        return a
    name = dtype_name(a)
    import torch
    a = a.detach().cpu()
    if name.startswith("float8_"):
        return a.view(torch.uint8).numpy()
    if name == "bfloat16":
        return a.float().numpy()
    return a.numpy()


def _element_table(fmt):
    code = np.arange(256, dtype=np.int32)
    if fmt == "e4m3fn":
        exp, frac = (code >> 3) & 15, code & 7
        x = np.where(exp == 0, np.ldexp(frac.astype(float), -9),
                     np.ldexp(1 + frac / 8, exp - 7))
        x[(code & 127) == 127] = np.nan
    elif fmt == "e5m2":
        exp, frac = (code >> 2) & 31, code & 3
        x = np.where(exp == 0, np.ldexp(frac.astype(float), -16),
                     np.ldexp(1 + frac / 4, exp - 15))
        x[exp == 31] = np.where(frac[exp == 31] == 0, np.inf, np.nan)
    else:
        raise ValueError(f"Unsupported FP8 element encoding {fmt!r}")
    return np.where(code < 128, x, -x).astype(np.float32)


def _scale_array(src, dtype, encoding):
    if encoding == "e8m0":
        if dtype not in {"uint8", "float8_e8m0fnu"}:
            raise ValueError("E8M0 requires uint8 or float8_e8m0fnu storage")
        exp = np.arange(-127, 129, dtype=np.int32)
        exp[-1] = 0
        table = np.exp2(exp.astype(np.float64)).astype(np.float32)
        table[-1] = np.nan
        return table[src]
    if encoding == "exponent":
        if src.dtype.kind != "i":
            raise ValueError("Unbiased scale exponents require signed integer storage")
        # Logical slots are validated below; arbitrary CANN padding is ignored.
        return np.exp2(np.clip(src,-127,127).astype(np.float64)).astype(np.float32)
    if encoding == "numeric":
        if dtype not in {"bfloat16","float16","float32","float64"}:
            raise ValueError("Numeric dequant scale requires a floating-point multiplier")
        return src
    raise ValueError(f"Unsupported scale_encoding {encoding!r}")


def _frequency(x, counts, label):
    total=int(counts.sum())
    return {"x":x.tolist(), "y":(counts/max(1,total)).tolist(), "counts":counts.tolist(),
            "xlabel":label,"ylabel":"占比","count":total}


def _scale_diagnostics(stored, multipliers, compact, layout, axis, encoding, chunk):
    logical_count = math.prod(compact)
    hist = np.zeros(256,np.int64) if encoding=="e8m0" else None
    # IEEE binary64 finite positive exponents span [−1074,1023].
    exponents = np.zeros(2098,np.int64)
    zero = nan = inf = 0
    for start in range(0,logical_count,chunk):
        end=min(start+chunk,logical_count)
        if layout == "compact":
            raw = stored.flat[start:end]
            real = multipliers.flat[start:end]
        else:
            coords=list(np.unravel_index(np.arange(start,end),compact))
            group=coords[axis]
            coords[axis]=group//2
            coords.append(group%2)
            raw=stored[tuple(coords)]
            real=multipliers[tuple(coords)]
        if encoding=="exponent" and (np.any(raw < -127) or np.any(raw > 127)):
            raise ValueError("Unbiased logical scale exponents must be in [-127,127]")
        if encoding=="numeric" and np.any(real<0):
            raise ValueError("Logical scale contains a negative multiplier")
        if hist is not None:
            hist += np.bincount(raw,minlength=256)
        zero += int(np.count_nonzero(real==0))
        nan += int(np.count_nonzero(np.isnan(real)))
        inf += int(np.count_nonzero(np.isinf(real)))
        positive = real[np.isfinite(real)&(real>0)]
        indices = np.frexp(positive)[1].astype(np.int32)-1+1074
        exponents += np.bincount(indices,minlength=len(exponents))
    metrics = {"mx_scale_logical_groups":logical_count,
               "mx_scale_physical_slots":int(stored.size),
               "mx_scale_padding_slots":int(stored.size)-logical_count,
               "mx_scale_zero_count":zero,"mx_scale_nan_count":nan,"mx_scale_inf_count":inf,
               "mx_scale_positive_finite_count":int(exponents.sum())}
    used=np.flatnonzero(exponents)
    span=slice(int(used[0]),int(used[-1])+1) if len(used) else slice(0,0)
    charts={"mx_scale_exponent_hist":_frequency(np.arange(-1074,1024)[span],exponents[span],
                                                "floor(log2(正有限块尺度))")}
    if hist is not None:
        metrics["mx_scale_code255_count"]=int(hist[255])
        charts["mx_scale_code_hist"]=_frequency(np.arange(256),hist,"E8M0 原始码字（无符号字节）")
    return {"metrics":metrics,"charts":charts}


def _code_diagnostics(result, counts, fmt):
    table=_element_table(fmt)
    n=int(counts.sum())
    metric=result["metrics"]
    metric["mx_code_count"]=n
    largest=np.max(np.abs(table[np.isfinite(table)]))
    for label,mask in (("zero",table==0),("nan",np.isnan(table)),("inf",np.isinf(table)),
                       ("maxfinite",np.abs(table)==largest)):
        num=int(counts[mask].sum())
        metric["mx_code_"+label+"_count"]=num
        metric["mx_code_"+label+"_fraction"]=num/n if n else None
    result["charts"]["mx_element_code_hist"]=_frequency(np.arange(256),counts,
                                                         f"{fmt.upper()} 原始码字（含符号位）")


def _bf16_bits(values):
    # Round binary32 to BF16, ties to even. Keep NaNs as quiet NaNs even if
    # every payload bit would otherwise be truncated away.
    x = np.asarray(values, dtype=np.float32)
    u = x.view(np.uint32)
    rounded = ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = np.isnan(x)
    rounded[nan] = (u[nan] >> 16).astype(np.uint16) | np.uint16(0x40)
    return rounded


def decode_mx(payload, scale, config, *, chunk=262144):
    """Decode compact or CANN paired scales along a verified quantization axis.

    Returns BF16 in PyTorch, or exact BF16 values carried by a NumPy FP32
    array when PyTorch is unavailable. code 255 in E8M0 denotes NaN.
    """
    opts = dict(config)
    fmt = str(opts.get("element_format","")).lower().removeprefix("torch.").removeprefix("float8_")
    fmt = {"e4m3":"e4m3fn"}.get(fmt,fmt)
    encoding = str(opts.get("scale_encoding", opts.get("scale_format",""))).lower()
    encoding = {"ue8m0":"e8m0","float8_e8m0fnu":"e8m0","unbiased_exponent":"exponent",
                "multiplier":"numeric"}.get(encoding,encoding)
    shape = tuple(payload.shape)
    axis = opts.get("axis", opts.get("quant_axis"))
    if type(axis) != int or not -len(shape) <= axis < len(shape):
        raise ValueError(f"Explicit integer quantization axis required for payload shape {shape}")
    axis %= len(shape)
    bs = opts.get("block_size")
    if bs != 32:
        raise ValueError("Expected explicit MXFP8 block_size=32")
    if type(chunk) != int or chunk < 1:
        raise ValueError("Decode chunk size must be positive")
    dtype = dtype_name(payload)
    numeric = fmt == "numeric"
    if numeric:
        if dtype not in {"float16","bfloat16","float32","float64"}:
            raise ValueError("Unscaled numeric elements need floating storage")
    elif dtype not in {"uint8", f"float8_{fmt}"}:
        raise ValueError(f"{dtype} cannot be decoded as {fmt!r}")
    codes = _array(payload)
    table = None if numeric else _element_table(fmt)
    groups = (shape[axis]+bs-1)//bs
    compact = list(shape)
    compact[axis] = groups
    paired = list(compact)
    paired[axis] = (groups+1)//2
    paired.append(2)
    layout = opts.get("scale_layout","auto")
    if layout in {"auto","compact"} and tuple(scale.shape) == tuple(compact):
        layout = "compact"
    elif layout in {"auto","cann-paired"} and tuple(scale.shape) == tuple(paired):
        layout = "cann-paired"
    else:
        raise ValueError(f"Scale shape {tuple(scale.shape)} incompatible with {layout}: "
                         f"expected compact {tuple(compact)} or CANN paired {tuple(paired)}")
    stored_scales = _array(scale)
    multipliers = _scale_array(stored_scales, dtype_name(scale), encoding)
    format_stats = _scale_diagnostics(stored_scales, multipliers, compact, layout, axis, encoding, chunk)
    code_counts = None if numeric else np.zeros(256,np.int64)
    bits = np.empty(shape, dtype=np.uint16)
    for start in range(0, bits.size, chunk):
        stop = min(start+chunk,bits.size)
        coords = list(np.unravel_index(np.arange(start, stop), shape))
        grp = coords[axis]//bs
        coords[axis] = grp if layout == "compact" else grp//2
        if layout == "cann-paired":
            coords.append(grp%2)
        values = codes.flat[start:stop]
        if not numeric:
            code_counts += np.bincount(values,minlength=256)
            values = table[values]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            bits.reshape(-1)[start:stop] = _bf16_bits(values * multipliers[tuple(coords)])
    try:
        import torch
    except ImportError:
        decoded = (bits.astype(np.uint32) << 16).view(np.float32)
    else:
        decoded = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16)
    if code_counts is not None:
        _code_diagnostics(format_stats,code_counts,fmt)
    info = dict(_format_stats=format_stats,element_format=fmt, scale_encoding=encoding, scale_layout=layout,
                quant_axis=axis, block_size=bs, source_dtype=dtype, scale_dtype=dtype_name(scale),
                scale_shape=list(scale.shape), dtype="bfloat16", representation="decoded_mxfp8_bf16")
    return decoded, info
