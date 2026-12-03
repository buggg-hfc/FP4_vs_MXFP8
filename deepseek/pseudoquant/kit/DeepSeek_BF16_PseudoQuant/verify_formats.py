"""CPU parity check against the original four-format SFT-v2 and H20-R2 GEMMs."""
from __future__ import annotations

import argparse

from pq_formats import SCHEMES, applied_output, gemm, numeric_manifest, parts, set_profile
from pq_vendor.sft.quant_formats import bf16_residual, compute_nv_tensor_scale, quantize


def sft_native_operand_oracle(lhs, rhs, scheme, is_dy):
    """Evaluate SFT native operand casts with CPU FP32 mm and FP32 sum."""
    import torch
    scale = compute_nv_tensor_scale(lhs, scheme) if is_dy and scheme in SCHEMES[2:] else False
    a0 = quantize(lhs, scheme, axis=1, tensor_scale=scale).bfloat16()
    b0 = quantize(rhs, scheme, axis=0).bfloat16()
    out = torch.mm(a0.float(), b0.float())
    if scheme != "mxfp8_train":
        b1 = quantize(bf16_residual(rhs, b0), scheme, axis=0).bfloat16()
        a1 = quantize(bf16_residual(lhs, a0), scheme, axis=1, tensor_scale=scale).bfloat16()
        out.add_(torch.mm(a0.float(), b1.float()))
        out.add_(torch.mm(a1.float(), b0.float()))
    return out


def main():
    import torch
    from pq_vendor.h20.gemm import quantized_gemm as h20_gemm
    from pq_vendor.sft.quant_linear import gemm as sft_gemm

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=324)
    args = cli.parse_args()
    generator = torch.Generator().manual_seed(args.seed)
    # Irregular reductions exercise tail groups; the outlier exercises the NV dY tensor scale.
    a = torch.randn((67, 75), generator=generator).bfloat16().float()
    w = (torch.randn((75, 35), generator=generator) * 0.023).bfloat16().float()
    dy = (torch.randn((67, 35), generator=generator) * 0.00077).bfloat16().float()
    dy[5, 2] = 0.125
    products = {"fwd": (a, w), "dgrad": (dy, w.T), "wgrad": (dy.T, a)}
    checks = 0
    for profile, carrier in (("sft-v2", "fp32"), ("h20-r2", "fp32"), ("sft-v2", "bf16-round-fp32")):
        set_profile(profile, carrier)
        numeric_manifest()
        for direction, (lhs, rhs) in products.items():
            is_dy = direction != "fwd"
            for scheme in SCHEMES:
                if profile == "h20-r2":
                    expected = h20_gemm(lhs, rhs, scheme, direction=direction)
                elif carrier == "fp32":
                    expected = sft_gemm(lhs, rhs, scheme, lhs_is_dy=is_dy, backend="fp32_sim")
                else:
                    expected = sft_native_operand_oracle(lhs, rhs, scheme, is_dy)
                got = gemm(lhs, rhs, scheme, direction=direction)
                torch.testing.assert_close(got, expected, rtol=0, atol=0)
                torch.testing.assert_close(applied_output(got), expected.bfloat16().float(), rtol=0, atol=0)
                for x, axis, role in ((lhs, 1, is_dy), (rhs, 0, False)):
                    main, residual = parts(x, scheme, axis, is_dy=role)
                    if main.dtype != torch.float32 or ((residual is None) != (scheme == "mxfp8_train")):
                        raise AssertionError(f"Invalid reconstructed terms for {scheme}")
                checks += 1
    print(f"{checks} scheme/profile/carrier/direction combinations passed CPU reference checks.")


if __name__ == "__main__":
    main()
