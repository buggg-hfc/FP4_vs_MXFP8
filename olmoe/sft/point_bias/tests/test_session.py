"""Wall-clock stops, checkpointed validation replay, and native same-format reports."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report
import train


class SessionTests(unittest.TestCase):
    def test_allocation_clock_save_trigger_and_prior_save_cost(self):
        args = SimpleNamespace(save_minutes=15, walltime_hours=6, exit_margin_minutes=20)
        with patch.dict(os.environ, {"OLMOE_SESSION_DEADLINE": "11800"}), \
                patch.object(train.time, "time", return_value=1000), \
                patch.object(train.time, "monotonic", return_value=100) as mono:
            clock = train.SessionClock(args)
            self.assertEqual(clock.deadline, 10900)  # parent allocation expires in three hours
            mono.return_value = 1000
            self.assertTrue(clock.time_to_save())
            clock.committed(0)
            self.assertEqual(clock.margin, 1500)
            self.assertFalse(clock.time_to_save())
            mono.return_value = 9350
            self.assertFalse(clock.time_to_stop())
            self.assertTrue(clock.time_to_stop(next_unit_seconds=50))

    def test_complete_requires_committed_final_weights_and_all_requested_validation_formats(self):
        spec = dict(steps=2, scheme="mxfp8_train", world=2, seq_len=4, micro_batch=1,
                    eval_batches=3, eval_mode="both", valid_sha256="fixed")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            train.json_file(out / "run.json", spec)
            ckpt = out / "checkpoints" / "step-00000002-abcdef123456"
            ckpt.mkdir(parents=True)
            (ckpt / "rng").write_bytes(b"abc")
            train.json_file(ckpt / "committed.json", dict(version=1, step=2, run_hash=train.fingerprint(spec),
                                                        files={"rng": 3}))
            self.assertFalse(train.run_finished(out))
            path = out / "evaluation.jsonl"
            row = dict(step=2, train_scheme=spec["scheme"], mean_ce=2.0, ppl=7.39, valid_tokens=24,
                       valid_sha256="fixed")
            train.append(path, dict(row, eval_scheme="bf16"))
            self.assertFalse(train.run_finished(out))
            train.append(path, dict(row, eval_scheme="mxfp8_train", valid_tokens=16))
            self.assertFalse(train.run_finished(out))
            train.append(path, dict(row, eval_scheme="mxfp8_train"))
            self.assertTrue(train.run_finished(out))
            (ckpt / "rng").write_bytes(b"x")
            self.assertFalse(train.run_finished(out))

    def test_same_format_report_matches_corresponding_forward_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for scheme, ce in (("bf16", 4.2), ("mxfp8_train", 4.3), ("hif4_thr_3mm", 4.24)):
                folder = out / scheme
                folder.mkdir()
                spec = dict(seed=42, steps=4, world=2, micro_batch=1, accum=1, seq_len=16,
                            train_sha256="tr", valid_sha256="val", preset="tiny", model_config={},
                            scheme=scheme, eval_mode="same")
                (folder / "run.json").write_text(json.dumps(spec))
                row = dict(step=4, train_scheme=scheme, eval_scheme=scheme, mean_ce=ce,
                           ppl=math.exp(ce), valid_tokens=32, valid_sha256="val")
                (folder / "evaluation.jsonl").write_text(json.dumps(row) + "\n")
            fp = next(r for r in report.summarize(out) if r["train_scheme"] == "hif4_thr_3mm")
            self.assertAlmostEqual(fp["own_eval_delta_ce_vs_mxfp8"], -.06)
            self.assertAlmostEqual(fp["own_eval_delta_ce_vs_bf16"], .04)
            self.assertNotIn("delta_ce_vs_mxfp8", fp)
            self.assertEqual(fp["comparison"], "未请求")


if __name__ == "__main__":
    unittest.main()
