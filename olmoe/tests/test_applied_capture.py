"""The applied capture commits with the model and restores only the selected checkpoint."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from olmoe.applied.capture import Capture, bind_identity
from unified_metrics.records import iter_records


class AppliedTrainingCheckpoints(unittest.TestCase):
    def test_binding_rejects_a_different_training_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "applied_bf16"
            saved = bind_identity(root, "olmoe_pretrain", "original", 0)
            self.assertEqual(saved, bind_identity(root, "olmoe_pretrain", "original", 20))
            with self.assertRaisesRegex(ValueError, "身份"):
                bind_identity(root, "olmoe_pretrain", "other", 0)

    def test_recover_commit_and_drop_replayed_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            mark = output / "checkpoints" / "step-00000001-abc" / "committed.json"
            mark.parent.mkdir(parents=True)
            mark.write_text("{}")
            capture = Capture("olmoe_sft", 42, 0)
            bind_identity(output / "applied_bf16", "olmoe_sft", "run-hash", 0)
            capture.restore(output, 0, "run-hash")
            def observe(obs, step, value):
                obs.pair("layers.0.self_attn.q_proj", "wgrad", (0, None, "q_proj"), "mxfp8_train",
                         "shared_bf16", step, np.array([[1.0, 1.0]], dtype=np.float32),
                         np.array([[value, 1.001]], dtype=np.float32))

            observe(capture, 1, 1.5)
            capture.finish_step(1)
            self.assertEqual(list(iter_records(capture.root)), [])
            capture.prepare_checkpoint(1)
            # Emulate a process exit after the model's commit, before sidecar publication.
            capture.reconcile(1, "run-hash")
            recovered = Capture("olmoe_sft", 42, 0)
            recovered.restore(output, 1, "run-hash")
            self.assertEqual(len(list(iter_records(recovered.root))), 6)
            observe(recovered, 2, 1.25)
            recovered.finish_step(2)
            recovered.prepare_checkpoint(2)
            mark2 = output / "checkpoints" / "step-00000002-def" / "committed.json"
            mark2.parent.mkdir()
            mark2.write_text("{}")
            recovered.publish_checkpoint(output, 2)
            by_time = [r for r in iter_records(recovered.root) if r["kind"] == "temporal"]
            self.assertEqual([r["step"] for r in by_time], [1, 2])
            self.assertEqual(by_time[1]["summary"]["sampled_steps"], [1, 2])
            self.assertEqual(by_time[1]["summary"]["max"], .75)
            self.assertEqual(by_time[1]["summary"]["min"], 0.0)
            # Roll back to the model's first generation, then compute a different step 2.
            recovered.reconcile(1, "run-hash")
            recovered.restore(output, 1, "run-hash")
            self.assertEqual({r["step"] for r in iter_records(recovered.root)}, {1})
            observe(recovered, 2, 2.0)
            self.assertEqual(recovered.rows[-1]["summary"]["max"], 1.5)


if __name__ == "__main__":
    unittest.main()
