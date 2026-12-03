"""Offline structural and numerical checks against the pinned HF OLMoE implementation."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import OlmoeForCausalLM

from modeling import build_model, make_config, set_precision, validate_coverage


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


if __name__ == "__main__":
    unittest.main()
