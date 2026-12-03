"""Supported benchmark formats and the fixed FP32 product/sum recipe."""
from __future__ import annotations

import hashlib
import json


DEFAULT_SCHEMES = ("mxfp8_train", "hif4_thr_3mm",
                   "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
EXPERIMENT_SCHEMES = DEFAULT_SCHEMES
SCHEMES = ("bf16", *DEFAULT_SCHEMES)
ALLOWED_TRAIN_SCHEMES = SCHEMES
DIRECTIONS = ("fwd", "dgrad", "wgrad")
NUMERIC_REVISION = "bf16_operands_shared_dy_ts_fp32_00_01_10_v1"

# (quantizer kernel, has a dY tensor scale, has residual components)
_RECIPES = {
    "bf16": ("bf16", False, False),
    "mxfp8_train": ("mxfp8_train", False, False),
    "hif4_thr_3mm": ("hif4_thr", False, True),
    "nvint4_dy_ts_ue5m3_3mm": ("nvint4", True, True),
    "nvfp4_dy_ts_ue5m3_3mm": ("nvfp4", True, True),
}


def scheme_parts(scheme):
    try:
        return _RECIPES[scheme]
    except KeyError:
        raise ValueError(f"Unknown numeric scheme {scheme!r}; expected one of {SCHEMES}") from None


def resolve_config(config):
    extra = set(config) - {"scheme", "carrier", "directions", "row_tile", "fused"}
    if extra:
        raise ValueError(f"Unknown quantization options: {sorted(extra)}")
    scheme = config.get("scheme", "bf16")
    scheme_parts(scheme)
    if config.get("carrier", "fp32") != "fp32":
        raise ValueError("All benchmark GEMMs require FP32 carrier and accumulation")
    directions = dict.fromkeys(DIRECTIONS, True)
    if config.get("directions", directions) != directions:
        raise ValueError("All three GEMM regions must use the requested scheme")
    tile = config.get("row_tile", 0)
    if type(tile) is not int or tile < 0:
        raise ValueError("row_tile must be a nonnegative integer")
    fused = config.get("fused", False)
    if type(fused) is not bool:
        raise ValueError("fused must be boolean")
    return {"scheme": scheme, "carrier": "fp32", "directions": directions, "row_tile": tile, "fused": fused}


def numeric_manifest(config):
    from .provenance import numerical_source_manifest
    config = resolve_config(config)
    fmt, has_ts, residual = scheme_parts(config["scheme"])
    group = {"bf16": None, "mxfp8_train": 32, "hif4_thr": 64, "nvfp4": 16, "nvint4": 16}[fmt]
    result = {
        "version": NUMERIC_REVISION, "config": config, "format": fmt,
        "baseline": "bf16", "input_dtype": "bf16", "raw_output_dtype": "fp32",
        "model_boundary_rounding": "bf16", "quantizer_reconstruction": "fp32",
        "carrier": "fp32", "sum_dtype": "fp32", "tf32": False, "rht": False,
        "terms": ["00", "01", "10"] if residual else ["00"],
        "residual_dtype": "bf16" if residual else None,
        "residual_group_scales": "refit" if residual else None,
        "tensor_scale_scope": "dy_backward_only" if has_ts else "none",
        "residual_tensor_scale": "reuse_main" if has_ts else None,
        "tensor_scale_dtype": "fp32" if has_ts else None, "group_size": group,
        "axes": {"lhs": 1, "rhs": 0}, "k_tiled": False,
        "source": numerical_source_manifest(),
    }
    if has_ts:
        result.update(group_scale_format="UE5M3", tensor_scale_formula="amax/(qmax*114688)")
    result["fingerprint"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result
