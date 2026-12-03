"""BF16 boundary values and training-time floating-point simulation on Volta.

This installs hooks on the *existing* modules before DeepSpeed adds its hooks.
The original Parameter objects and HF checkpoint names are preserved.
"""
from types import MethodType

import torch
from torch import nn

from .quant_formats import bf16_residual, compute_nv_tensor_scale, quantize

SIMULATION_SCHEMES = ("bf16", "mxfp8_train", "hif4_thr_3mm",
                      "nvfp4_dy_ts_ue5m3_3mm", "nvint4_dy_ts_ue5m3_3mm")
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
NV_SCHEMES = set(SIMULATION_SCHEMES[-2:])


def _bf16_value(x):
    return x.to(torch.bfloat16).float()


def gemm(lhs, rhs, scheme, *, lhs_is_dy=False):
    """Both inputs have already been rounded to BF16; group along logical K."""
    with torch.autocast(device_type=lhs.device.type, enabled=False):
        if scheme == "bf16" or not lhs.numel() or not rhs.numel():
            return lhs @ rhs
        scale = compute_nv_tensor_scale(lhs, scheme) if lhs_is_dy and scheme in NV_SCHEMES else False
        a0 = quantize(lhs, scheme, axis=1, tensor_scale=scale)
        b0 = quantize(rhs, scheme, axis=0)
        out = a0 @ b0
        if scheme != "mxfp8_train":
            b1 = quantize(bf16_residual(rhs, b0), scheme, axis=0)
            out.add_(a0 @ b1)
            del b1
            a1 = quantize(bf16_residual(lhs, a0), scheme, axis=1, tensor_scale=scale)
            out.add_(a1 @ b0)
        return out


class _SimulatedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, scheme):
        ctx.save_for_backward(x, weight)
        ctx.scheme = scheme
        ctx.bias_dtype = bias.dtype if bias is not None else None
        inputs = _bf16_value(x.reshape(-1, weight.shape[1]))
        y = gemm(inputs, _bf16_value(weight).T, scheme)
        if bias is not None:
            y.add_(_bf16_value(bias))
        return _bf16_value(y).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        dy = _bf16_value(grad_output.reshape(-1, weight.shape[0]))
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = gemm(dy, _bf16_value(weight), ctx.scheme, lhs_is_dy=True)
            dx = _bf16_value(dx).reshape_as(x).to(x.dtype)
        if ctx.needs_input_grad[1]:
            inputs = _bf16_value(x.reshape(-1, weight.shape[1]))
            dw = gemm(dy.T, inputs, ctx.scheme, lhs_is_dy=True)
            dw = _bf16_value(dw).to(weight.dtype)
        if ctx.needs_input_grad[2]:
            db = _bf16_value(dy.sum(0)).to(ctx.bias_dtype)
        return dx, dw, db, None


def _simulated_forward(layer, x):
    return _SimulatedLinear.apply(x, layer.weight, layer.bias, layer._simulation_scheme)


def install_quantization(model, scheme):
    if scheme not in SIMULATION_SCHEMES:
        raise ValueError(f"Unknown simulation scheme {scheme!r}")
    for name, layer in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(layer, nn.Linear) and (leaf in PROJECTIONS or leaf in {"gate", "lm_head"}):
            if not hasattr(layer, "_simulation_scheme"):
                layer.forward = MethodType(_simulated_forward, layer)
            layer._simulation_scheme = scheme if leaf in PROJECTIONS else "bf16"
    return model
