"""NV GS16 reconstruction using UE5M3 block scales and an optional fixed FP32 tensor scale."""
from __future__ import annotations

import math

import torch

from ._vendor.ctlab_numeric import blocks

GROUP = 16
SCALE_MAX = 114688.0          # UE5M3 top normal, 1.75*2**16 (e4m3 analogue: 448)
CHUNK_ELEMENTS = 1 << 20      # mirrors gpu_quant.quantization.CHUNK_ELEMENTS

_GRIDS: dict = {}


def ue5m3_levels(device) -> torch.Tensor:
    key = str(device)
    grid = _GRIDS.get(key)
    if grid is None:
        values = [m * 2.0 ** -17 for m in range(8)] + [
            (1 + m / 8) * 2.0 ** (e - 15) for e in range(1, 32) for m in range(8)
            if not (e == 31 and m == 7)]
        grid = torch.tensor(values, dtype=torch.float32, device=device)
        _GRIDS[key] = grid
    return grid


def _qmax(name):
    if name == "nvint4":
        return 7.0
    if name == "nvfp4":
        return 6.0
    raise ValueError(f"Unknown NV quantizer {name!r}")


def main_tensor_scale(x, name):
    """Compute one FP32 tensor scale for the entire logical dY (in either orientation)."""
    data = x.detach().float()
    if not data.numel():
        return data.new_ones(())
    largest = data.abs().amax()
    return torch.where(largest == 0, torch.ones_like(largest),
                       (largest / (_qmax(name) * SCALE_MAX)).clamp(min=2.0 ** -149))


def _quantize_block(x, name, axis, tensor):
    qmax = _qmax(name)
    g = blocks.Grouped(x, axis, GROUP)
    maximum = g.data.abs().amax(dim=-1, keepdim=True)
    wanted = (maximum / qmax) / tensor
    scale = blocks.nearest(wanted, ue5m3_levels(x.device)) * tensor
    denominator = torch.where(scale == 0, torch.ones_like(scale), scale)
    normalized = torch.where(scale == 0, torch.zeros_like(g.data), g.data / denominator)
    if name == "nvint4":
        value = normalized.round().clamp(-7, 7)
        values = torch.where(value == 0, torch.zeros_like(value), value) * scale
    else:
        table = blocks.levels("e2m1", x.device)
        values = torch.copysign(blocks.nearest(normalized.abs(), table), normalized) * scale
    return g.restore(values)


def quantize_nv_ue5m3(x: torch.Tensor, name: str, axis: int, *, tensor_scale: torch.Tensor | None = None) -> torch.Tensor:
    """Recompute local group scales using the supplied FP32 scalar, or unity."""
    data = x.detach()
    if data.dtype != torch.float32:
        data = data.to(torch.float32)
    if not data.numel():
        return data.clone()
    tensor = tensor_scale if tensor_scale is not None else data.new_ones(())
    if tensor.ndim != 0 or tensor.device != data.device or tensor.dtype != torch.float32:
        raise ValueError("Expected a scalar FP32 tensor scale on the operand's device")
    if data.numel() <= CHUNK_ELEMENTS or data.ndim < 2:
        return _quantize_block(data, name, axis, tensor)
    moved = data.movedim(axis, -1)
    length, rows = moved.shape[-1], math.prod(moved.shape[:-1])
    matrix = moved.reshape(rows, length)
    result = torch.empty_like(matrix)
    chunk_rows = max(1, CHUNK_ELEMENTS // max(length, 1))
    for start in range(0, rows, chunk_rows):
        result[start:start + chunk_rows] = _quantize_block(
            matrix[start:start + chunk_rows], name, -1, tensor)
    return result.reshape(moved.shape).movedim(-1, axis)
