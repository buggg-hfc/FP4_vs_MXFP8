"""HiF4 threshold variant with 64-element groups and BF16 scale rounding."""
from __future__ import annotations

import torch

GROUP = 64


def _bf16_round(t: torch.Tensor) -> torch.Tensor:
    # vendored common.bf16_round 为整数位运算 RNE；bf16 投射同为 RNE，
    # parity 测试以位级比较验证一致性。
    return t.to(torch.bfloat16).to(t.dtype)


def quantize_hif4_thr(x: torch.Tensor, config: dict) -> torch.Tensor:
    axis = int(config["axis"])
    data = x.detach()
    if data.dtype != torch.float32:
        data = data.to(torch.float32)

    g = torch.movedim(data, axis, -1)
    length = g.shape[-1]
    pad = (-length) % GROUP
    if pad:
        g = torch.nn.functional.pad(g, (0, pad))
    shape = g.shape[:-1] + (g.shape[-1] // GROUP, GROUP)
    gd = g.reshape(shape)

    max4 = gd.reshape(shape[:-1] + (16, 4)).abs().amax(dim=-1)
    max8 = max4.reshape(shape[:-1] + (8, 2)).amax(dim=-1)
    max64 = max8.amax(dim=-1, keepdim=True)

    inv7 = _bf16_round(g.new_tensor(1.0 / 7.0))
    base = _bf16_round((max64 * inv7).clamp(2.0 ** -48, 49152.0))

    exponent = torch.frexp(base)[1] - 1
    power = torch.ldexp(torch.ones_like(base), exponent)
    base = (base / power * 4.0).round() / 4.0 * power
    reciprocal = _bf16_round(torch.ones_like(base) / base)
    lv8 = torch.where(max8 * reciprocal >= 3.75, 2.0, 1.0)
    repeated = lv8.repeat_interleave(2, dim=-1)
    lv4 = torch.where(max4 / repeated * reciprocal >= 1.875, 2.0, 1.0)
    micro = (repeated * lv4).repeat_interleave(4, dim=-1)

    normalized = gd.abs() / micro * reciprocal
    mag = (normalized * 4.0 + 0.5).floor().clamp(max=7.0)
    values = torch.copysign(torch.ones_like(gd), gd) * micro * (mag / 4.0) * base

    out = values.reshape(g.shape)[..., :length]
    return torch.movedim(out, -1, axis).contiguous() if data.is_contiguous() else torch.movedim(out, -1, axis)
