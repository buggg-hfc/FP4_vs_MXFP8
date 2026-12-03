"""FP32 GEMMs of BF16 inputs or of their reconstructed low-precision components."""
from __future__ import annotations

from contextlib import contextmanager
import threading

import torch

from .nv_ue5m3 import main_tensor_scale, quantize_nv_ue5m3
from ._vendor.ctlab_numeric.blocks import quantize_mxfp8_train
from .schemes import DIRECTIONS, scheme_parts

_LOCK = threading.RLock()


@contextmanager
def carrier_context(device):
    """Keep matrix products FP32 even inside the training model's BF16 autocast."""
    with _LOCK, torch.autocast(device_type=device.type, enabled=False):
        if torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32:
            yield
            return
        precision = torch.get_float32_matmul_precision()
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            torch.set_float32_matmul_precision(precision)


@torch.no_grad()
def quantize_tensor(x, scheme, *, axis, fused=False, tensor_scale=None):
    """Quantize one BF16 operand and reconstruct FP32 values. Axis is the reduction axis."""
    name, has_ts, _ = scheme_parts(scheme)
    if x.ndim != 2 or not x.is_floating_point() or axis not in (0, 1, -1, -2):
        raise ValueError("Expected a floating-point matrix and a valid quantization axis")
    if tensor_scale is not None and not has_ts:
        raise ValueError("An explicit tensor scale is only supported for NV dY")
    x = x.to(torch.bfloat16).float()
    if not x.numel() or name == "bf16":
        return x
    if not torch.isfinite(x).all():
        raise FloatingPointError("Quantizer input contains NaN/Inf")
    config = {"format": name, "axis": axis}
    if fused and x.is_cuda and name in ("hif4_thr", "mxfp8_train"):
        from .fused import fused_quantize
        try:
            return fused_quantize(x, config)
        except NotImplementedError:
            pass  # The reference quantizer handles partial and irregular groups.
    if has_ts:
        return quantize_nv_ue5m3(x, name, axis, tensor_scale=tensor_scale)
    if name == "hif4_thr":
        from .hif4_thr import quantize_hif4_thr
        return quantize_hif4_thr(x, config)
    return quantize_mxfp8_train(x, axis)


@torch.no_grad()
def parts(x, scheme, axis, *, fused=False, is_dy=False):
    """Fit the dY tensor scale once, then independently fit each set of group scales."""
    name, has_ts, residual = scheme_parts(scheme)
    x_bf16 = x.to(torch.bfloat16)
    scale = main_tensor_scale(x_bf16, name) if is_dy and has_ts else None
    main = quantize_tensor(x_bf16, scheme, axis=axis, fused=fused, tensor_scale=scale)
    if not residual:
        return main, None
    difference = x_bf16 - main.to(torch.bfloat16)
    correction = quantize_tensor(difference, scheme, axis=axis, fused=fused, tensor_scale=scale)
    return main, correction


@torch.no_grad()
def quantized_gemm(lhs, rhs, scheme, *, carrier="fp32", row_tile=0, fused=False,
                   stats=None, direction="fwd", rhs_parts=None):
    """Round inputs to BF16; group along K. Return the FP32 result before boundary rounding."""
    _, _, residual = scheme_parts(scheme)
    if carrier != "fp32" or direction not in DIRECTIONS:
        raise ValueError("Expected FP32 GEMM and fwd/dgrad/wgrad region")
    if (lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[1] != rhs.shape[0] or lhs.device != rhs.device
            or not lhs.is_floating_point() or not rhs.is_floating_point()):
        raise ValueError("Expected compatible floating-point matrices on one device")
    if type(row_tile) is not int or row_tile < 0:
        raise ValueError("row_tile must be nonnegative")
    if not lhs.numel() or not rhs.numel():
        return lhs.new_zeros((lhs.shape[0], rhs.shape[1]), dtype=torch.float32)
    with carrier_context(lhs.device):
        l0, l1 = parts(lhs, scheme, 1, fused=fused, is_dy=direction in ("dgrad", "wgrad"))
        if rhs_parts is None:
            r0, r1 = parts(rhs, scheme, 0, fused=fused)
        else:
            r0, r1 = rhs_parts
            if (r0.dtype != torch.float32 or r0.device != rhs.device or r0.shape != rhs.shape
                    or (r1 is None) == residual
                    or (r1 is not None and (r1.shape != rhs.shape or r1.device != rhs.device or r1.dtype != torch.float32))):
                raise ValueError("Incompatible FP32 weight cache")
        rows = row_tile or lhs.shape[0]
        result = lhs.new_empty((lhs.shape[0], rhs.shape[1]), dtype=torch.float32)
        for start in range(0, lhs.shape[0], rows):
            tile = slice(start, start + rows)
            total = l0[tile] @ r0
            if residual:
                # The specified order matters even with FP32 products and additions.
                total.add_(l0[tile] @ r1)
                total.add_(l1[tile] @ r0)
            result[tile] = total
        if not torch.isfinite(result).all():
            raise FloatingPointError("GEMM produced nonfinite values")
    if stats is not None:
        event = stats[direction]
        event["calls"] += 1
        event["carrier_matmuls"] += (3 if residual else 1) * ((lhs.shape[0] + rows - 1) // rows)
        event["quantizations"] += (2 if residual else 1) * (1 + int(rhs_parts is None))
    return result
