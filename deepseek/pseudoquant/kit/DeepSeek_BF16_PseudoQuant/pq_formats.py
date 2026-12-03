"""Shared-input four-format operator replay using the SFT-v2 and H20-R2 quantizers.

The public GEMM shapes are the actual left/right matrix shapes. For dW the caller
passes dY.T as lhs and A as rhs, then transposes the result into capture layout.
Results are computed before bias and before model-boundary BF16 rounding.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMES = ("mxfp8_train", "hif4_thr_3mm", "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
PROFILES = ("sft-v2", "h20-r2")
CARRIERS = ("fp32", "bf16-round-fp32")
_CURRENT = ("sft-v2", "fp32")


def set_profile(name, carrier="fp32"):
    """Configure this worker before its first quantization or GEMM."""
    if name not in PROFILES or carrier not in CARRIERS:
        raise ValueError(f"Unknown numerical profile or operand carrier: {name}/{carrier}")
    if name == "h20-r2" and carrier != "fp32":
        raise ValueError("The H20-R2 reference uses the fp32 carrier.")
    global _CURRENT
    _CURRENT = (name, carrier)


def numeric_manifest():
    """Describe the active recipe and identify every included upstream numerical source."""
    root = Path(__file__).resolve().parent
    profile, carrier = _CURRENT
    profile_dir = "sft" if profile == "sft-v2" else "h20"
    pin = json.loads((root / "pq_vendor" / "SOURCE.json").read_text(encoding="utf8"))
    source = pin[profile_dir]
    for name, want in source["files"].items():
        content = (root / "pq_vendor" / profile_dir / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != want:
            raise RuntimeError(f"Vendored numerical source hash mismatch: {name}")
    return {
        "profile": profile, "carrier": carrier, "sources": source,
        "input": "BF16", "output": "FP32 before model boundary",
        "group_sizes": dict(zip(SCHEMES, (32, 64, 16, 16))),
        "lhs_axis": 1, "rhs_axis": 0,
        "residual": "subtract after BF16-rounding both operands, round the difference to BF16",
        "residual_group_scales": "refit",
        "nv_tensor_scale": "one FP32 scale per backward dY matrix of the local dense/expert GEMM; reused for residual",
        "terms_fp32_sum_order": {"mxfp8_train": ["00"], "4bit": ["00", "01", "10"]},
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _as_matrix(value):
    import torch
    x = torch.as_tensor(value)
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError("Expected a two-dimensional floating-point operand")
    return x.detach()


def parts(x, scheme, axis, *, is_dy=False):
    """Reconstruct main/residual operands along K, as used in the actual GEMM.

    Pass a full active expert matrix to keep its dY tensor-scale global. The return
    value is (main, residual or None) with FP32 storage; the optional SFT carrier
    performs the native boundary cast on each reconstructed operand first.
    """
    import torch
    if scheme not in ("bf16", *SCHEMES) or axis not in (0, 1, -1, -2):
        raise ValueError(f"Unknown format or reduction axis: {scheme}/{axis}")
    x = _as_matrix(x)
    profile, carrier = _CURRENT
    if scheme == "bf16":
        return x.to(torch.bfloat16).float(), None
    if profile == "h20-r2":
        from pq_vendor.h20.gemm import parts as h20_parts
        return h20_parts(x, scheme, axis, is_dy=is_dy)
    from pq_vendor.sft.quant_formats import bf16_residual, compute_nv_tensor_scale, quantize
    source = x.to(torch.bfloat16).float()
    scale = compute_nv_tensor_scale(source, scheme) if is_dy and scheme in SCHEMES[2:] else False
    main = quantize(source, scheme, axis=axis, tensor_scale=scale)
    if carrier == "bf16-round-fp32":
        main = main.to(torch.bfloat16).float()
    if scheme == "mxfp8_train":
        return main, None
    delta = bf16_residual(source, main)
    residual = quantize(delta, scheme, axis=axis, tensor_scale=scale)
    if carrier == "bf16-round-fp32":
        residual = residual.to(torch.bfloat16).float()
    return main, residual


def matmul_parts(lhs_parts, rhs_parts):
    """FP32 raw operator output. The 3MM addition order matches both source profiles."""
    import torch
    from pq_vendor.h20.gemm import carrier_context
    a0, a1 = lhs_parts
    b0, b1 = rhs_parts
    if (a1 is None) != (b1 is None):
        raise ValueError("The left and right operands must use the same 1MM/3MM recipe")
    with torch.no_grad(), carrier_context(a0.device):
        result = torch.mm(a0, b0)
        if a1 is not None:
            result.add_(torch.mm(a0, b1))
            result.add_(torch.mm(a1, b0))
        if _CURRENT[0] == "h20-r2" and not torch.isfinite(result).all():
            raise FloatingPointError("H20-R2 GEMM produced nonfinite values")
        return result


def reference_gemm(lhs, rhs):
    """BF16 inputs multiplied and accumulated in FP32 on the active device."""
    return matmul_parts(parts(lhs, "bf16", 1), parts(rhs, "bf16", 0))


def gemm(lhs, rhs, scheme, direction="fwd"):
    """Raw common-input replay of FWD, Dgrad or Wgrad."""
    if direction not in ("fwd", "dgrad", "wgrad"):
        raise ValueError(f"Unknown GEMM direction {direction}")
    return matmul_parts(parts(lhs, scheme, 1, is_dy=direction != "fwd"),
                        parts(rhs, scheme, 0))


def applied_output(raw, bias=None):
    """BF16 model-boundary output promoted to FP32 for per-step comparison."""
    import torch
    if bias is not None:
        raw = raw + torch.as_tensor(bias, device=raw.device).to(torch.bfloat16).float()
    return raw.to(torch.bfloat16).float()
