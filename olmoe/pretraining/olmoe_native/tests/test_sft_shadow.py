from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diagnostic_store import read_steps
from quant_sim.quant_linear import gemm, install_quantization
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
        self.assertTrue(all(r["raw"]["abs_error_sum"] == 0.0 for r in own))
        self.assertEqual(set(shadows), set(CANDIDATES))
        a, w, g = (t.detach().bfloat16().float() for t in (x, weight, dy))
        for fmt, rows in shadows.items():
            for direction, lhs, rhs in (("fwd", a, w.T), ("dgrad", g, w), ("wgrad", g.T, a)):
                err = gemm(lhs, rhs, fmt, lhs_is_dy=direction != "fwd") - gemm(lhs, rhs, "bf16")
                record, = (r for r in rows if r["module"] == "k_proj" and r["operation"] == direction and r["band"] == "all")
                self.assertEqual(record["calls"], 1)
                self.assertAlmostEqual(record["raw"]["error_sum"], err.double().sum().item())
        with TemporaryDirectory() as directory:
            write_shadow(directory, 20, shadows)
            write_shadow(directory, 40, shadows)
            prune_shadow(directory, 20)
            for fmt in CANDIDATES:
                self.assertEqual([r["step"] for r in read_steps(Path(directory)/"shadow"/fmt)], [20])

    def test_own_trajectory_has_no_shadow(self):
        for scheme, enabled in (("bf16", False), ("hif4_thr_3mm", True)):
            p = SFTProbe(trajectory=scheme, shadow=enabled, device="cpu", step=1)
            self.assertEqual(p.finish()[1], {})
