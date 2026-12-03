"""Regression tests for fixed input order, snapshot selection and rollback of logs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


class StateTests(unittest.TestCase):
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
