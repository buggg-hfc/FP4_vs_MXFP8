"""Regression tests for fixed input order, snapshot selection and rollback of logs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


class StateTests(unittest.TestCase):
    def test_native_precision_and_token_schedule(self):
        args = train.arguments(["--output", ".", "--data", ".", "--precision-backend", "native_bf16",
                                "--schedule", "official_tokens"])
        self.assertEqual(args.eval_mode, "same")
        self.assertIsNone(args.warmup_steps)
        settings = train.zero_config(args, 2)
        self.assertTrue(settings["bf16"]["enabled"])
        self.assertEqual(settings["data_types"]["grad_accum_dtype"], "fp32")
        self.assertNotIn("offload_optimizer", settings["zero_optimization"])
        for tokens, fraction in [(0, .1), (train.OFFICIAL_WARMUP_TOKENS, 1.),
                                 (train.OFFICIAL_COSINE_TOKENS, .1), (train.OFFICIAL_COSINE_TOKENS+1, .1)]:
            self.assertAlmostEqual(train.learning_rate(tokens, train.OFFICIAL_COSINE_TOKENS,
                                                       train.OFFICIAL_WARMUP_TOKENS, 4e-4, native=True),
                                   fraction * 4e-4)

    def test_corpus_selector_checks_pinned_mix_and_cannot_confuse_dclm_component_with_full_mix(self):
        from prepare_data import CORPUS, DCLM, DCLM_REV, EOS, MIX_REV

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = train.arguments(["--output", tmp, "--data", tmp, "--corpus", "olmoe-mix-0924",
                                    "--steps", "1", "--seq-len", "1", "--eval-batches", "1"])
            manifest = dict(format_version=1, dtype="<u2", max_token_id=1, eos_token_id=EOS)
            for split in ("train", "valid"):
                path = output / f"{split}.bin"
                path.write_bytes(b"\0\0\1\0")
                manifest[f"{split}_sha256"] = train.sha256(path)
                manifest[f"{split}_tokens"] = 2
                manifest[f"{split}_predictions"] = 1
            def check_source(source):
                manifest["recipe"] = {"source": source}
                train.json_file(output / "manifest.json", manifest)
                return train.checked_manifest(args, 1, 50304)
            source = dict(repo=CORPUS, revision=MIX_REV, subset="official-seven-component-mix", kind="local-mix")
            self.assertEqual(check_source(source), manifest)
            for wrong in (dict(source, subset="DCLM component only"), dict(source, revision="wrong"),
                          dict(kind="hf", repo=DCLM, revision=DCLM_REV)):
                with self.assertRaisesRegex(ValueError, "provenance"):
                    check_source(wrong)
            args.corpus = "dclm-baseline"
            self.assertEqual(check_source(dict(kind="local", declared_corpus=DCLM)), manifest)
            self.assertEqual(check_source(dict(kind="hf", repo=DCLM, revision=DCLM_REV)), manifest)

    def test_selects_prior_committed_generation_when_latest_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = train.arguments(["--output", tmp, "--data", tmp])
            identity = {"recipe": 1}
            self.assertEqual(train.choose_resume(args, identity), (0, None))
            root = output / "checkpoints"
            for step in (1, 2):
                name = f"step-{step:08d}-abcdef123456"
                path = root / name
                path.mkdir()
                (path / "shard").write_bytes(b"abc")
                train.json_file(path / "committed.json", dict(version=1, run_hash=train.fingerprint(identity),
                                                              step=step, files={"shard": 3}))
            (path / "shard").write_bytes(b"x")
            (root / "latest").write_text(name)
            (root / ".saving-ignored").mkdir()
            self.assertEqual(train.choose_resume(args, identity), (1, "step-00000001-abcdef123456"))
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                train.choose_resume(args, {"recipe": 2})

    def test_logs_replay_from_checkpoint_and_discard_partial_trailer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluation.jsonl"
            lines = [json.dumps({"step": i, "eval_scheme": scheme}) + "\n"
                     for i in (1, 2) for scheme in ("bf16", "mxfp8_train")]
            path.write_text("".join(lines) + '{"step":')
            train.trim_log(path, 2)
            self.assertEqual(path.read_text(), "".join(lines))
            train.trim_log(path, 1)
            self.assertEqual(path.read_text(), "".join(lines[:2]))

    def test_global_pack_includes_cross_sequence_prediction_once(self):
        import numpy as np
        import torch
        ids = np.arange(25, dtype="<u2")
        seen = []
        for micro in range(2):
            for rank in range(2):
                x, y = train.packed_batch(ids, (micro * 2 + rank) * 2, 2, 3, torch.device("cpu"))
                self.assertTrue(torch.equal(y, x+1))
                seen.extend(y.flatten().tolist())
        self.assertEqual(seen, list(range(1, 25)))


if __name__ == "__main__":
    unittest.main()
