import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file
from transformers import OlmoeForCausalLM

from modeling import make_config, validate_coverage
from sft_model import build_sft_engine, load_config, model_identity


class LocalSFTBaseModelTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.path = Path(self.work.name)
        self.addCleanup(self.work.cleanup)

    def _base(self, tied=False, sharded=False):
        config = make_config("tiny")
        config.vocab_size, config.eos_token_id = 128, 127
        config.tie_word_embeddings = tied
        config._attn_implementation = "sdpa"
        model = OlmoeForCausalLM(config).bfloat16()
        model.save_pretrained(self.path, safe_serialization=True, max_shard_size="64KB" if sharded else "4GB")
        return model

    def _load(self, model_dir=None, scheme="hif4_thr_3mm"):
        path = self.path if model_dir is None else model_dir
        args = SimpleNamespace(backend="plain", precision_backend="native_bf16", tiny=False, model_dir=path,
                               gradient_checkpointing=True, scheme=scheme, lr=1e-5, weight_decay=.01)
        return build_sft_engine(args, load_config(path), torch.device("cpu"), 1)

    def test_pretrained_partitioned_files_keep_weights_and_parameter_coverage(self):
        original = self._base(sharded=True)
        identity = model_identity(self.path)
        self.assertEqual(identity["kind"], "local_pretrained_safetensors")
        self.assertIn("model.safetensors.index.json", identity["files"])
        engine, model, optimizer, _ = self._load()
        self.assertIs(engine, model)
        self.assertTrue(model.training)
        self.assertTrue(model.is_gradient_checkpointing)
        self.assertFalse(model.config.use_cache)
        self.assertEqual(optimizer.param_groups[0]["betas"], (.9, .999))
        self.assertEqual(validate_coverage(model, "hif4_thr_3mm")["expert_projections"], 24)
        self.assertIsNot(model.model.embed_tokens.weight, model.lm_head.weight)
        for name, param in original.state_dict().items():
            torch.testing.assert_close(param, model.state_dict()[name], atol=0, rtol=0)
        # Relocation or HF cache symlinks must not change the input identity.
        alias = self.path / "copy"
        alias.mkdir()
        for path in self.path.glob("*"):
            if path.is_file():
                os.symlink(path, alias / path.name)
        self.assertEqual(identity, model_identity(alias))

    def test_tied_source_stays_tied_and_missing_parameters_are_fatal(self):
        self._base(tied=True)
        _, model, _, _ = self._load()
        self.assertIs(model.model.embed_tokens.weight, model.lm_head.weight)
        checkpoint = self.path / "model.safetensors"
        weights = load_file(str(checkpoint))
        weights.pop("model.layers.0.mlp.experts.0.up_proj.weight")
        temp = self.path / "incomplete.safetensors"
        save_file(weights, str(temp), metadata={"format": "pt"})
        temp.replace(checkpoint)
        with self.assertRaisesRegex(RuntimeError, "missing_keys"):
            self._load()

    def test_different_weights_change_identity_and_broken_index_detected(self):
        self._base(sharded=True)
        before = model_identity(self.path)
        index = self.path / "model.safetensors.index.json"
        encoded = json.loads(index.read_text())
        name, shard = next(iter(encoded["weight_map"].items()))
        file = self.path / shard
        weights = load_file(str(file))
        weights[name] = weights[name] + 1
        temp = self.path / "one.safetensors"
        save_file(weights, str(temp), metadata={"format": "pt"})
        temp.replace(file)
        self.assertNotEqual(before["sha256"], model_identity(self.path)["sha256"])
        encoded["weight_map"]["invented.weight"] = shard
        index.write_text(json.dumps(encoded))
        with self.assertRaisesRegex(ValueError, "header disagree"):
            model_identity(self.path)

    def test_explicit_smoke_without_local_weights_and_reject_wrong_type(self):
        self.assertEqual(model_identity(self.path, tiny=True)["kind"], "tiny_random_smoke")
        self.assertEqual(load_config(self.path, tiny=True).num_hidden_layers, 2)
        (self.path / "config.json").write_text('{"model_type":"llama"}')
        with self.assertRaisesRegex(ValueError, "not an OLMoE"):
            load_config(self.path)
        with self.assertRaises(FileNotFoundError):
            model_identity(self.path)


if __name__ == "__main__":
    unittest.main()
