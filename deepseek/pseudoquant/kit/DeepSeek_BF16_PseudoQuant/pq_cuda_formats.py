"""FP32-storage pseudoquantization on CUDA, including devices without native BF16.

MX uses the original FP32 quantizer. NV uses the reference grids and device-side
FP32 divisors for group and tensor scales. HiF4 and BF16 residual boundaries
emulate the BF16 grid in FP32 storage. Integer operations
are used only for bit patterns, exponents, masks and lookups. A native BF16 or FP8
PyTorch tensor is never needed on the device.
"""
from __future__ import annotations

from functools import lru_cache

from pq_formats import PROFILES, SCHEMES

_NV_QMAX = {"nvint4_dy_ts_ue5m3_3mm": 7.0, "nvfp4_dy_ts_ue5m3_3mm": 6.0}
_UE5M3_MAX = 114688.0


@lru_cache(maxsize=64)
def _fp32_divisor(device, value):
    # A Python/host scalar dispatches to reciprocal-multiply on CUDA. A scalar
    # tensor on the same CUDA device dispatches to division, as in the CPU oracle.
    import torch
    return torch.tensor(value, dtype=torch.float32, device=device)


def _require_float32(x):
    import torch
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
        raise TypeError("The emulation input must be a torch.float32 tensor")


def round_bf16(x):
    """FP32 -> nearest-even BF16 grid -> FP32; preserve signed zeros and infinities.

    Use a canonical quiet NaN for NaN inputs. Hardware and PyTorch CPU/GPU
    conversion paths can use different NaN payloads.
    """
    import torch
    _require_float32(x)
    # Reinterpret as equal-width integers, including for transposed/strided views.
    # Signed int32 arithmetic uses the same low 32 bits as unsigned addition.
    bits = x.view(torch.int32)
    tie = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + tie) & -65536
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounded = torch.where(is_nan, 0x7FC00000, rounded)
    return rounded.view(torch.float32)


def nv_scale(x, scheme, profile="sft-v2"):
    """Derive FP32 NV dY scale from the full logical dY or its scalar absmax.

    A row/column-tiled caller obtains this scale once and supplies the same
    scalar to every tile, and to the residual of that dY.
    """
    _require_float32(x)
    if scheme not in SCHEMES[2:] or profile not in PROFILES:
        raise ValueError(f"Expected an NV scheme with a known profile: {scheme}/{profile}")
    return _scale_from_rounded(round_bf16(x), scheme)


def _scale_from_rounded(source, scheme):
    import torch
    if not source.numel():
        return source.new_ones(())
    maximum = source.abs().amax()
    divisor = _fp32_divisor(source.device, _NV_QMAX[scheme] * _UE5M3_MAX)
    scale = (maximum / divisor).clamp(min=2.0**-149)
    return torch.where(maximum == 0, torch.ones_like(maximum), scale)


def _nv(x, scheme, axis, profile, tensor_scale):
    import torch
    from pq_vendor.h20._vendor.ctlab_numeric import blocks
    from pq_vendor.h20.nv_ue5m3 import ue5m3_levels
    from pq_vendor.sft.quant_formats import _round_magnitude

    groups = blocks.Grouped(x, axis, 16)
    data = groups.data
    qmax = _NV_QMAX[scheme]
    divisor = _fp32_divisor(x.device, qmax)
    fp4 = scheme == "nvfp4_dy_ts_ue5m3_3mm"

    if profile == "sft-v2":
        if tensor_scale is not None:
            data = data / tensor_scale
        ideal = data.abs().amax(dim=-1, keepdim=True) / divisor
        scale = _round_magnitude(ideal, 3, -17, _UE5M3_MAX)
        norm = data / torch.where(scale == 0, 1.0, scale)
        if fp4:
            codes = torch.copysign(_round_magnitude(norm.abs(), 1, -1, qmax), norm)
        else:
            codes = torch.round(norm).clamp(-7, 7)
        result = codes * scale
        if tensor_scale is not None:
            result = result * tensor_scale
        return torch.where(torch.isfinite(x), groups.restore(result), x)

    # H20 R2 fits the scale after taking the group maximum, then rounds the
    # product of group scale and tensor scale before normalizing the payload.
    whole = tensor_scale if tensor_scale is not None else x.new_ones(())
    ideal = (data.abs().amax(dim=-1, keepdim=True) / divisor) / whole
    scale = blocks.nearest(ideal, ue5m3_levels(x.device)) * whole
    norm = data / torch.where(scale == 0, torch.ones_like(scale), scale)
    norm = torch.where(scale == 0, torch.zeros_like(data), norm)
    if fp4:
        codes = torch.copysign(blocks.nearest(norm.abs(), blocks.levels("e2m1", x.device)), norm)
    else:
        codes = norm.round().clamp(-7, 7)
        codes = torch.where(codes == 0, torch.zeros_like(codes), codes)
    return groups.restore(codes * scale)


def _hif4(x, axis, profile):
    """GS64, 8- and 4-element subgroups, with software BF16 base and reciprocal."""
    import torch
    from torch.nn.functional import pad

    moved = x.movedim(axis, -1)
    width = moved.shape[-1]
    padded = pad(moved, (0, (-width) % 64)) if width % 64 else moved
    groups = padded.unflatten(-1, (-1, 8, 2, 4))
    max4 = groups.abs().amax(dim=-1, keepdim=True)
    max8 = max4.amax(dim=-2, keepdim=True)
    max64 = max8.amax(dim=-3, keepdim=True)
    base = round_bf16((max64 * 0.142578125).clamp(2.0**-48, 49152.0))
    exponent = torch.frexp(base)[1] - 1
    if profile == "sft-v2":
        unit = torch.exp2(exponent.float())
        base = torch.round(base / unit * 4.0) * 0.25 * unit
        inverse = round_bf16(base.reciprocal())
    else:
        unit = torch.ldexp(torch.ones_like(base), exponent)
        base = torch.round(base / unit * 4.0) / 4.0 * unit
        inverse = round_bf16(torch.ones_like(base) / base)
    scale8 = torch.where(max8 * inverse >= 3.75, 2.0, 1.0)
    scale4 = torch.where(max4 / scale8 * inverse >= 1.875, 2.0, 1.0)
    micro = scale8 * scale4
    magnitude = groups.abs() / micro * inverse
    codes = torch.floor(magnitude * 4.0 + 0.5).clamp(max=7.0)
    if profile == "sft-v2":
        values = torch.copysign((codes * 0.25) * micro * base, groups)
        restored = values.reshape(padded.shape)[..., :width].movedim(-1, axis)
        return torch.where(torch.isfinite(x), restored, x)
    values = torch.copysign(torch.ones_like(groups), groups) * micro * (codes / 4.0) * base
    restored = values.reshape(padded.shape)[..., :width].movedim(-1, axis)
    return restored.contiguous() if x.is_contiguous() else restored


def _quant(x, scheme, axis, profile, scale):
    import torch
    if not x.numel():
        return x
    if profile == "h20-r2" and not torch.isfinite(x).all():
        raise FloatingPointError("H20-R2 quantizer input contains NaN/Inf")
    if scheme == "hif4_thr_3mm":
        return _hif4(x, axis, profile)
    if scheme in _NV_QMAX:
        return _nv(x, scheme, axis, profile, scale)
    if profile == "sft-v2":
        from pq_vendor.sft.quant_formats import quantize
        return quantize(x, scheme, axis=axis)
    from pq_vendor.h20._vendor.ctlab_numeric.blocks import quantize_mxfp8_train
    return quantize_mxfp8_train(x, axis)


def parts(x, scheme, axis, *, is_dy=False, profile="sft-v2", tensor_scale=None):
    """Return (main, residual or None) reconstructed in FP32 along the K axis."""
    _require_float32(x)
    if x.ndim != 2 or axis not in (-2, -1, 0, 1):
        raise ValueError("Expected a two-dimensional source and a valid K axis")
    if profile not in PROFILES or scheme not in ("bf16", *SCHEMES):
        raise ValueError(f"Unknown numerical profile or scheme: {profile}/{scheme}")
    scaled = is_dy and scheme in SCHEMES[2:]
    if tensor_scale is not None:
        if not scaled:
            raise ValueError("An explicit tensor scale applies only to an NV backward dY")
        _require_float32(tensor_scale)
        if tensor_scale.ndim != 0 or tensor_scale.device != x.device:
            raise ValueError("Expected an FP32 scalar tensor scale on the operand's device")
    source = round_bf16(x.detach())
    if scheme == "bf16":
        return source, None
    if scaled and tensor_scale is None:
        tensor_scale = _scale_from_rounded(source, scheme)
    main = _quant(source, scheme, axis, profile, tensor_scale)
    if scheme == "mxfp8_train":
        return main, None
    difference = round_bf16(source - round_bf16(main))
    residual = _quant(difference, scheme, axis, profile, tensor_scale)
    return main, residual
