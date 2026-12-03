"""Offline structural and numerical checks against the pinned HF OLMoE implementation."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import OlmoeForCausalLM

from modeling import (build_model, make_config, restore_native_rope, router_regularization,
                      set_precision, validate_coverage)


class ModelChecks(unittest.TestCase):
    @staticmethod
    def small_config():
        config = make_config("tiny")
        # Real tiny runners retain the original tokenizer and vocabulary.
        config.vocab_size = 128
        config.eos_token_id = 127
        return config

    def test_official_shape_without_materializing_weights(self):
        config = make_config()
        self.assertEqual((config.num_experts, config.num_experts_per_tok,
                          config.intermediate_size, config.hidden_size), (64, 8, 1024, 2048))
        self.assertEqual((config.pad_token_id, config.eos_token_id, config.vocab_size),
                         (1, 50279, 50304))
        self.assertEqual(config.vocab_size, make_config("tiny").vocab_size)
        with torch.device("meta"):
            model = build_model(config, "bf16")
        self.assertEqual(sum(p.numel() for p in model.parameters()), 6_919_161_856)
        self.assertEqual(validate_coverage(model, "bf16")["expert_projections"], 3072)

    def test_auxiliary_loss_and_five_policies(self):
        cfg = self.small_config()
        torch.manual_seed(17)
        model = build_model(cfg, "bf16", gradient_checkpointing=True).train()
        tokens = torch.tensor([[3, 9, 24, 15, 3, 8, 4], [9, 3, 6, 18, 4, 12, 126]])
        for scheme in ("bf16", "mxfp8_train", "hif4_thr_3mm",
                       "nvfp4_dy_ts_ue5m3_3mm", "nvint4_dy_ts_ue5m3_3mm"):
            with self.subTest(scheme=scheme):
                set_precision(model, scheme)
                self.assertEqual(validate_coverage(model, scheme)["expert_projections"], 24)
                model.zero_grad(set_to_none=True)
                out = model(input_ids=tokens, labels=tokens)
                x = out.logits[:, :-1].reshape(-1, cfg.vocab_size)
                ce = F.cross_entropy(x.float(), tokens[:, 1:].reshape(-1))
                torch.testing.assert_close(out.loss, ce + cfg.router_aux_loss_coef * out.aux_loss)
                out.loss.backward()
                for name, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertTrue(model.model.layers[0].mlp.gate.weight.grad.abs().max() > 0)

    def test_attention_matches_native_eager_with_explicit_gemm_rounding(self):
        """Replace only native HF matmul calls in the oracle, then compare both layer outputs."""
        cfg = self.small_config()
        torch.manual_seed(21)
        ours = build_model(cfg, "bf16").eval()
        oracle = OlmoeForCausalLM(cfg).eval()
        set_precision(oracle, "bf16")
        oracle.load_state_dict(ours.state_dict(), strict=True)
        for layer in oracle.model.layers:
            attention = layer.self_attn
            attention.forward = type(attention).forward.__get__(attention)
        tokens = torch.tensor([[3, 8, 7, 9, 18]])
        qk_pv_calls = []

        def reference_matmul(a, b):
            qk_pv_calls.append(tuple(a.shape))
            y = a.bfloat16().float() @ b.bfloat16().float()
            return y.bfloat16().float()

        with torch.no_grad():
            actual = ours(input_ids=tokens, output_attentions=True)
            with patch("torch.matmul", side_effect=reference_matmul):
                expected = oracle(input_ids=tokens, output_attentions=True)
        self.assertEqual(len(qk_pv_calls), 2 * cfg.num_hidden_layers)
        torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
        for a, b in zip(actual.attentions, expected.attentions):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        for a, b in zip(actual.router_logits, expected.router_logits):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_coverage_rejects_unexpected_linear(self):
        model = build_model(self.small_config(), "bf16")
        model.extra = torch.nn.Linear(4, 4, bias=False)
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            validate_coverage(model, "bf16")

    def test_native_sdpa_initialization_and_causal_forward(self):
        cfg = self.small_config()
        torch.manual_seed(21)
        model = build_model(cfg, "bf16", precision_backend="native_bf16").eval()
        self.assertEqual(model.config._attn_implementation, "sdpa")
        self.assertEqual(model.model.rotary_emb.inv_freq.dtype, torch.float32)
        expected_rope = model.model.rotary_emb.inv_freq.clone()
        model.bfloat16()  # Applied inside DeepSpeed.initialize even for existing BF16 weights.
        restore_native_rope(model)
        torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected_rope, rtol=0, atol=0)
        self.assertIs(model.model.rotary_emb.inv_freq, model.model.rotary_emb.original_inv_freq)
        bound = float(torch.tensor(3 * cfg.initializer_range, dtype=torch.bfloat16))
        for name, p in model.named_parameters():
            self.assertEqual(p.dtype, torch.bfloat16, name)
            if p.ndim == 1:
                self.assertTrue(torch.all(p == 1), name)
            else:
                self.assertGreater(p.detach().float().std().item(), .01, name)
                self.assertLessEqual(p.detach().abs().max().item(), bound, name)
        set_precision(model, "hif4_thr_3mm")
        set_precision(model, "bf16")
        self.assertEqual(model.model.layers[0].self_attn.q_proj._simulation_backend, "native_bf16")
        with self.assertRaisesRegex(ValueError, "rebuilding"):
            set_precision(model, "bf16", precision_backend="fp32_sim")

        tokens = torch.tensor([[3, 8, 7, 9, 18], [3, 8, 7, 21, 113]])
        mm = torch.mm
        def cpu_mm(left, right, **kwargs):
            # On CPU only, stand in for CUDA's BF16 operands + FP32-output mm.
            if "out_dtype" in kwargs:
                self.assertEqual((left.dtype, right.dtype), (torch.bfloat16, torch.bfloat16))
                self.assertEqual(kwargs["out_dtype"], torch.float32)
                return mm(left.float(), right.float())
            return mm(left, right, **kwargs)

        with patch("torch.mm", side_effect=cpu_mm), patch.object(
            F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as sdpa:
            out = model(input_ids=tokens, packed_router_logits=True, return_dict=True,
                        use_cache=False, output_router_logits=True)
            self.assertEqual(sdpa.call_count, cfg.num_hidden_layers)
            self.assertEqual(out.logits.dtype, torch.bfloat16)
            torch.testing.assert_close(out.logits[0, :3], out.logits[1, :3], atol=0, rtol=0)
            load, z = router_regularization(out.router_logits, cfg.num_experts_per_tok)
            (out.logits.float().mean() + .01 * load + .001 * z).backward()
            self.assertGreater(model.model.layers[0].mlp.gate.weight.grad.abs().max(), 0)

    def test_official_packed_router_regularization(self):
        left = torch.tensor([[2., 1., -1.], [3., 1., 0.]], requires_grad=True)
        right = left.detach().flip(-1).requires_grad_()
        load, z = router_regularization((left, right), top_k=2)
        distributions = [torch.tensor([.5, .5, 0.]), torch.tensor([0., .5, .5])]
        expected = sum(3 * (x.softmax(-1).mean(0) * f).sum()
                       for x, f in zip((left, right), distributions)) / 2
        torch.testing.assert_close(load, expected)
        torch.testing.assert_close(z, torch.cat([left, right]).logsumexp(-1).square().mean() / 2)
        (load + z).backward()
        self.assertTrue(torch.isfinite(left.grad).all() and torch.isfinite(right.grad).all())


if __name__ == "__main__":
    unittest.main()
