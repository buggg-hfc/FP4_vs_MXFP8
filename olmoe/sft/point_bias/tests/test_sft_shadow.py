from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diagnostic_store import read_steps
from diagnostic_stats import BAND_EDGES
from quant_sim.quant_formats import bf16_residual, compute_nv_tensor_scale, quantize
from quant_sim.quant_linear import NV_SCHEMES, gemm, install_quantization
from sft_shadow import CANDIDATES, SFTProbe, prune_shadow, write_shadow


class CommonTrajectoryTest(TestCase):
    def test_common_operands_directional_scales_no_training_change_and_restart(self):
        torch.manual_seed(37)
        model = nn.Module()
        model.layers = nn.ModuleList([nn.Module()])
        attn = model.layers[0].self_attn = nn.Module()
        attn.k_proj = nn.Linear(21, 17, bias=False)
        install_quantization(model, "bf16")
        x = torch.randn(9, 21, requires_grad=True)
        dy = torch.randn(9, 17) * 1e-5
        weight = attn.k_proj.weight
        attn.k_proj(x).backward(dy)
        dx_ref, dw_ref = x.grad.clone(), weight.grad.clone()
        x.grad = weight.grad = None
        state = torch.get_rng_state()
        probe = SFTProbe(trajectory="bf16", device="cpu", step=20, max_elements=1000)
        with probe.capture():
            checkpoint(attn.k_proj, x, use_reentrant=True).backward(dy)
        own, shadows = probe.finish()
        self.assertTrue(torch.equal(x.grad, dx_ref) and torch.equal(weight.grad, dw_ref))
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertEqual(own, [])
        self.assertEqual(set(shadows), set(CANDIDATES))
        a, w, g = (t.detach().bfloat16().float() for t in (x, weight, dy))
        for fmt, rows in shadows.items():
            for direction, lhs, rhs in (("fwd", a, w.T), ("dgrad", g, w), ("wgrad", g.T, a)):
                ref = gemm(lhs, rhs, "bf16")
                err = gemm(lhs, rhs, fmt, lhs_is_dy=direction != "fwd") - ref
                record, = (r for r in rows if r["module"] == "k_proj" and r["operation"] == direction and r["band"] == "all")
                point, = record["tensor_points"]
                self.assertEqual((point["layer"], point["expert"]), (0, None))
                for side, (original, axis) in enumerate(((lhs, 1), (rhs, 0))):
                    ts = (compute_nv_tensor_scale(original, fmt) if side == 0 and direction != "fwd"
                          and fmt in NV_SCHEMES else False)
                    main = quantize(original, fmt, axis=axis, tensor_scale=ts)
                    quant = main if fmt == "mxfp8_train" else main + quantize(
                        bf16_residual(original, main), fmt, axis=axis, tensor_scale=ts)
                    self.check_moments(original, quant-original, point["moments"][side])
                self.check_moments(ref, err, point["moments"][2])
                if direction == "wgrad":
                    by_band = {r["band"]: r for r in rows if r["module"] == "k_proj" and r["operation"] == direction}
                    order = ref.reshape(-1).abs().argsort(stable=True)
                    for l, h in zip(BAND_EDGES, BAND_EDGES[1:]):
                        idx = order[len(order)*l//100:len(order)*h//100]
                        for field, keep in (("raw",idx), ("nonzero_raw",idx[ref.flatten()[idx]!=0])):
                            self.assertEqual(by_band[f"{l}-{h}"][field]["n"], len(keep))
                            self.assertAlmostEqual(by_band[f"{l}-{h}"][field]["error_sum"],
                                                   err.flatten()[keep].double().sum().item())
                self.assertEqual(record["calls"], 1)
                self.assertAlmostEqual(record["raw"]["error_sum"], err.double().sum().item())
        with TemporaryDirectory() as directory:
            write_shadow(directory, 20, shadows)
            write_shadow(directory, 40, shadows)
            prune_shadow(directory, 20)
            for fmt in CANDIDATES:
                self.assertEqual([r["step"] for r in read_steps(Path(directory)/"shadow"/fmt)], [20])

    def check_moments(self, original, delta, pair):
        for nz, observed in enumerate(pair):
            r, d = original.reshape(-1).double(), delta.reshape(-1).double()
            if nz:
                mask = r.ne(0)
                r, d = r[mask], d[mask]
            want = (r.numel(), d.sum().item(), r.square().sum().item(),
                    (r*d).sum().item(), d.square().sum().item())
            torch.testing.assert_close(torch.tensor(observed, dtype=torch.float64),
                                       torch.tensor(want, dtype=torch.float64), rtol=1e-10, atol=1e-16)

    def test_own_trajectory_has_no_shadow(self):
        for scheme, enabled in (("bf16", False), ("hif4_thr_3mm", True)):
            p = SFTProbe(trajectory=scheme, shadow=enabled, device="cpu", step=1)
            self.assertEqual(p.finish()[1], {})
