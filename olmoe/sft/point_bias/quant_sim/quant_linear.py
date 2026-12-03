"""Native BF16 and Volta FP32-carrier linear GEMMs, with custom FWD/dX/dW.

This installs hooks on the *existing* modules before DeepSpeed adds its hooks.
The original Parameter objects and HF checkpoint names are preserved.
"""
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn

from .quant_formats import bf16_residual, compute_nv_tensor_scale, quantize

SIMULATION_SCHEMES = ("bf16", "mxfp8_train", "hif4_thr_3mm",
                      "nvfp4_dy_ts_ue5m3_3mm", "nvint4_dy_ts_ue5m3_3mm")
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
NV_SCHEMES = set(SIMULATION_SCHEMES[-2:])
GEMM_BACKENDS = ("fp32_sim", "native_bf16")

# A torchrun rank executes one training microbatch at a time. The autograd
# engine may invoke Python callbacks on another thread during checkpoint replay.
_active_probe = None


@contextmanager
def observe_linear_gemms(probe):
    global _active_probe
    if _active_probe is not None:
        raise RuntimeError("Linear GEMM probes cannot overlap on the same rank")
    _active_probe = probe
    try:
        yield
    finally:
        _active_probe = None


def _observe(ctx, operation, lhs, rhs, out):
    if ctx.probe is not None and ctx.probe is _active_probe:
        ctx.probe.observe(ctx.name_for_probe, operation, lhs, rhs, out, ctx.scheme, ctx.backend)


def _bf16_value(x, backend):
    rounded = x.to(torch.bfloat16)
    return rounded if backend == "native_bf16" else rounded.float()


def gemm(lhs, rhs, scheme, *, lhs_is_dy=False, backend="fp32_sim", observe_operand=None):
    """Return FP32 partial sums. Both inputs already lie on the BF16 grid."""
    if backend not in GEMM_BACKENDS:
        raise ValueError(f"Unknown GEMM backend {backend!r}")
    native = backend == "native_bf16"
    # out_dtype is CUDA-only (PyTorch >=2.8). Quantization scales/thresholds
    # still use the original FP32 implementation. Cast each reconstructed
    # operand once to the physical GEMM dtype, then reuse its main term.
    dtype = torch.bfloat16 if native else torch.float32
    mm_kwargs = {"out_dtype": torch.float32} if native else {}
    with torch.autocast(device_type=lhs.device.type, enabled=False):
        if scheme == "bf16" or not lhs.numel() or not rhs.numel():
            return torch.mm(lhs.to(dtype), rhs.to(dtype), **mm_kwargs)
        scale = compute_nv_tensor_scale(lhs, scheme) if lhs_is_dy and scheme in NV_SCHEMES else False
        a0 = quantize(lhs, scheme, axis=1, tensor_scale=scale).to(dtype)
        b0 = quantize(rhs, scheme, axis=0).to(dtype)
        out = torch.mm(a0, b0, **mm_kwargs)
        if scheme != "mxfp8_train":
            b1 = quantize(bf16_residual(rhs, b0), scheme, axis=0).to(dtype)
            out.add_(torch.mm(a0, b1, **mm_kwargs))
            if observe_operand is not None:
                observe_operand("rhs", b0, b1)
            del b1
            a1 = quantize(bf16_residual(lhs, a0), scheme, axis=1, tensor_scale=scale).to(dtype)
            out.add_(torch.mm(a1, b0, **mm_kwargs))
            if observe_operand is not None:
                observe_operand("lhs", a0, a1)
        elif observe_operand is not None:
            observe_operand("lhs", a0, None)
            observe_operand("rhs", b0, None)
        return out


class _SimulatedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scheme, backend="fp32_sim", name=None):
        ctx.save_for_backward(x, weight)
        ctx.scheme, ctx.backend = scheme, backend
        ctx.name_for_probe = name
        ctx.probe = _active_probe if name is not None else None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        inputs = _bf16_value(x.reshape(-1, weight.shape[1]), backend)
        rhs = _bf16_value(weight, backend).T
        y = gemm(inputs, rhs, scheme, backend=backend)
        _observe(ctx, "fwd", inputs, rhs, y)
        if bias is not None:
            y.add_(_bf16_value(bias, backend))
        return _bf16_value(y, backend).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        backend = ctx.backend
        dy = _bf16_value(grad_output.reshape(-1, weight.shape[0]), backend)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            rhs = _bf16_value(weight, backend)
            dx = gemm(dy, rhs, ctx.scheme, lhs_is_dy=True, backend=backend)
            _observe(ctx, "dgrad", dy, rhs, dx)
            del rhs
            dx = _bf16_value(dx, backend).reshape_as(x).to(x.dtype)
        if ctx.needs_input_grad[1]:
            inputs = _bf16_value(x.reshape(-1, weight.shape[1]), backend)
            dw = gemm(dy.T, inputs, ctx.scheme, lhs_is_dy=True, backend=backend)
            _observe(ctx, "wgrad", dy.T, inputs, dw)
            dw = _bf16_value(dw, backend).to(weight.dtype)
        if ctx.needs_input_grad[2]:
            db = _bf16_value(dy.sum(0, dtype=torch.float32), backend).to(ctx.bias_dtype)
        # Four-argument calls are the original FP32-carrier interface.
        return (dx, dw, db, None, None, None)[:len(ctx.needs_input_grad)]


def _simulated_forward(layer, x):
    return _SimulatedLinear.apply(x, layer.weight, layer.bias, layer._simulation_scheme,
                                  layer._simulation_backend, layer._simulation_name)


def install_quantization(model, scheme, *, backend="fp32_sim"):
    if scheme not in SIMULATION_SCHEMES:
        raise ValueError(f"Unknown simulation scheme {scheme!r}")
    if backend not in GEMM_BACKENDS:
        raise ValueError(f"Unknown GEMM backend {backend!r}")
    if backend == "native_bf16":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for name, layer in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(layer, nn.Linear) and (leaf in PROJECTIONS or leaf in {"gate", "lm_head"}):
            if not hasattr(layer, "_simulation_scheme"):
                layer.forward = MethodType(_simulated_forward, layer)
            layer._simulation_scheme = scheme if leaf in PROJECTIONS else "bf16"
            layer._simulation_backend = backend
            layer._simulation_name = name
    return model
