from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diagnostic_probe import OperatorProbe
from quant_sim.quant_linear import gemm, install_quantization


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module() for _ in range(2)])
        for layer in self.layers:
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(17, 11)
            layer.mlp = nn.Module()
            layer.mlp.experts = nn.ModuleList([nn.Module(), nn.Module()])
            for expert in layer.mlp.experts:
                expert.down_proj = nn.Linear(17, 11)
        self.lm_head = nn.Linear(17, 11)


class ProbeTests(TestCase):
    def test_repeated_shape_uses_fixed_coordinates_across_updates(self):
        model = install_quantization(Model(), "mxfp8_train")
        x = torch.randn(9, 17)
        observations = []
        for step in (1, 20):
            probe = OperatorProbe(device="cpu", step=step, sample_seed=19, max_elements=11)
            with probe.capture():
                model.layers[1].self_attn.q_proj(x)
            observations.append(probe.finish())
        self.assertEqual(observations[0], observations[1])

    def test_true_fwd_dx_dw_before_rounding_and_no_training_change(self):
        torch.manual_seed(38)
        model = Model()
        install_quantization(model, "hif4_thr_3mm")
        linear = model.layers[0].self_attn.q_proj
        x = torch.randn(9, 17, requires_grad=True)
        dy = torch.randn(9, 11)
        w = linear.weight.detach().bfloat16().float()
        a = x.detach().bfloat16().float()
        gradient = dy.bfloat16().float()
        operands = {"fwd": (a, w.T), "dgrad": (gradient, w), "wgrad": (gradient.T, a)}
        errors = {
            op: (gemm(left, right, "hif4_thr_3mm", lhs_is_dy=(op != "fwd"))
                 - gemm(left, right, "bf16")).double().sum().item()
            for op, (left, right) in operands.items()
        }
        baseline = linear(x)
        baseline.backward(dy)
        grads = [p.grad.detach().clone() for p in (linear.weight, linear.bias, x)]
        for p in (linear.weight, linear.bias, x):
            p.grad = None
        before_rng = torch.get_rng_state()
        probe = OperatorProbe(device="cpu", step=2, max_elements=4096)
        with probe.capture():
            y = checkpoint(linear, x, use_reentrant=True)
            y.backward(dy)
        records = probe.finish()
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(y, baseline))
        self.assertTrue(all(torch.equal(p.grad, expected)
                            for p, expected in zip((linear.weight, linear.bias, x), grads)))
        rows = {v["operation"]: v for v in records if v["module"] == "q_proj" and v["band"] == "all"}
        for op, (left, right) in operands.items():
            self.assertEqual(rows[op]["raw"]["error_sum"], errors[op])
            self.assertEqual(rows[op]["calls"], 1)
            self.assertEqual(rows[op]["population"], left.shape[0] * right.shape[1])
            self.assertEqual(rows[op]["raw"]["n"], rows[op]["population"])
        self.assertTrue(all(row["band"] == "all" for row in records if row["operation"] == "wgrad"))

    def test_layer_expert_filter_cap_and_idle_expert(self):
        model = install_quantization(Model(), "mxfp8_train")
        x = torch.ones(4, 17, requires_grad=True)
        probe = OperatorProbe(device="cpu", layers=[1], experts=[0, 1], step=3, max_elements=7)
        with probe.capture():
            (model.layers[0].self_attn.q_proj(x).sum()
             + model.layers[1].mlp.experts[0].down_proj(x).sum()
             + model.layers[1].mlp.experts[1].down_proj(x[:0]).sum()
             + model.lm_head(x).sum()).backward()
        rows = [r for r in probe.finish() if r["band"] == "all" and r["calls"]]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["module"] == "down_proj" and r["calls"] == 1 and r["raw"]["n"] == 7 for r in rows))
        with self.assertRaisesRegex(RuntimeError, "finished"):
            probe.finish()

    def test_native_bf16_identity_and_rank_with_no_tokens(self):
        model = install_quantization(Model().bfloat16(), "bf16", backend="native_bf16")
        x = torch.randn((3, 17), dtype=torch.bfloat16, requires_grad=True)
        probe = OperatorProbe(device="cpu", step=1, max_elements=17)
        mm = torch.mm
        def native_mock(a, b, *, out_dtype):
            self.assertEqual((a.dtype, b.dtype, out_dtype), (torch.bfloat16, torch.bfloat16, torch.float32))
            return mm(a.float(), b.float())
        with probe.capture(), patch("quant_sim.quant_linear.torch.mm", side_effect=native_mock):
            model.layers[0].self_attn.q_proj(x).sum().backward()
        def gather(result, local):
            result.copy_(torch.cat((local, torch.zeros_like(local))))
        with patch("diagnostic_probe.dist.is_initialized", return_value=True), \
                patch("diagnostic_probe.dist.get_world_size", return_value=2), \
                patch("diagnostic_probe.dist.all_gather_into_tensor", side_effect=gather) as coll:
            rows = probe.finish()
        coll.assert_called_once()
        valid_rows = [r for r in rows if r["raw"]["n"] and r["band"] == "all"]
        self.assertEqual(len(valid_rows), 3)
        self.assertTrue(all(r["calls"] == 1 and r["raw"]["n"] == 17 and r["raw"]["abs_error_sum"] == 0
                            for r in valid_rows))
