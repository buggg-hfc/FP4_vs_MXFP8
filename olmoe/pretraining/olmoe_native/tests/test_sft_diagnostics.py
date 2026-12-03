import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from diagnostic_kl import compare_probes, save_probe
from report import summarize
from sft_diagnostics import AnswerValidationKL
from train import fingerprint


class SFTDiagnosticsTests(unittest.TestCase):
    def test_only_answer_and_eos_logits_enter_kl(self):
        labels = torch.tensor([[-100, 3, 1, -100], [-100, -100, 2, 1], [-100]*4])
        logits = torch.arange(3*4*5, dtype=torch.float32).view(3, 4, 5).cos()
        logits[labels == -100] = torch.nan
        probe = AnswerValidationKL(4, 3)
        # A late rank can have no real examples on the final validation batch.
        probe.observe(logits[2:], labels[2:], 4)
        probe.observe(logits[1:2], labels[1:2], 2)
        probe.observe(logits[:1], labels[:1], 0)
        model = torch.nn.Linear(2, 2)
        payload = probe.collect(model, "cpu", 8)
        selected = logits[labels.ne(-100)][probe.indices]
        np.testing.assert_allclose(payload["log_probs"], selected.log_softmax(-1).numpy(), rtol=1e-6)
        self.assertEqual(payload["valid_tokens"], 4)
        probe.observe(logits, labels, 0)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            probe.collect(model, "cpu", 8)

    def test_sft_protocol_and_actual_supervised_tokens(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            model = torch.nn.Linear(2, 2)
            probe = AnswerValidationKL(2, 1)
            probe.observe(torch.zeros(1, 3, 4), torch.tensor([[-100, 2, 1]]), 0)
            payload = probe.collect(model, "cpu", 8)
            paths = []
            for folder, scheme, base in [("bf16", "bf16", "weights-a"), ("same", "mxfp8_train", "weights-a"),
                                         ("different", "hif4_thr_3mm", "weights-b")]:
                run = root / folder
                run.mkdir()
                spec = dict(task="sft", scheme=scheme, seed=42, seq_len=512, world=2, micro_batch=1, accum=8,
                            preset="official", eval_mode="same", model_config={"vocab_size": 4},
                            pretrained=base, train_sha256="train", valid_sha256="valid")
                (run / "run.json").write_text(json.dumps(spec))
                ckpt = run / "checkpoints" / "step-00000001-0123456789ab"
                ckpt.mkdir(parents=True)
                (ckpt / "shard.pt").write_bytes(b"x")
                (ckpt / "committed.json").write_text(json.dumps(
                    dict(version=1, run_hash=fingerprint(spec), step=1, files={"shard.pt": 1})))
                rows = [dict(step=i, eval_scheme=scheme, train_scheme=scheme, valid_sha256="valid",
                             valid_tokens=2, mean_ce=0., ppl=1., train_tokens=i*37) for i in (1, 2)]
                (run / "evaluation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                paths.append(save_probe(run, 1, spec, payload))
            self.assertEqual(compare_probes(paths[0], paths[1])[0]["next_token_kl"], 0.)
            with self.assertRaisesRegex(ValueError, "protocol"):
                compare_probes(paths[0], paths[2])
            rows = {r["run"]: r for r in summarize(root)}
            self.assertTrue(all(r["step"] == 1 and r["train_tokens"] == 37 for r in rows.values()))
            self.assertEqual(rows["same"]["own_comparison_vs_bf16"], "已匹配")
            self.assertNotIn("own_eval_delta_ce_vs_bf16", rows["different"])


if __name__ == "__main__":
    unittest.main()
