import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from unified_metrics.__main__ import aggregate
from unified_metrics.records import pair_records, temporal_record, write_records
from unified_metrics.temporal import DWAccumulator


class AggregateTest(unittest.TestCase):
    def test_pooled_coordinates_across_dormant_and_late_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for component, updates, count in (("q_proj", {1: -1, 3: 1}, 20), ("k_proj", {2: 2}, 30)):
                acc = DWAccumulator()
                for step, delta in updates.items():
                    meta = dict(experiment="e",trajectory="t",seed=42,scheme="mxfp8_train",
                                group="dW",step=step,component=component,rank=0,expert=None,layer=0,microbatch=0)
                    r = np.ones(count, dtype=np.float32)
                    q = r + delta
                    rows.extend(pair_records(meta,r,q))
                    rows.append(temporal_record(meta,acc.update(step,r,q)))
            write_records(root/"records"/"one.jsonl.gz",rows)
            ops, bands, times, ctx = aggregate([root],{"step":{"3"}})
            self.assertTrue(all(t["step"] == 3 for t in times))
            temporal = next(row for row in times if row["component"] == "all")
            self.assertEqual((temporal["n"], temporal["min"], temporal["max"]), (50, 0, 2))
            self.assertAlmostEqual(temporal["mean"], 1.2)
            self.assertAlmostEqual(temporal["rms"], np.sqrt(2.4))
            self.assertAlmostEqual(temporal["std"], np.sqrt(.96))
            _, _, history, _ = aggregate([root], {})
            pooled_history = [(r["step"], r["n"]) for r in history if r["component"] == "all"]
            self.assertEqual(pooled_history, [(1, 20), (2, 50), (3, 50)])
            pooled = next(r for r in ops if r["component"]=="all" and r["group"]=="overall")
            self.assertEqual((pooled["mae"],pooled["paired_finite_count"]), (1,20))
            self.assertEqual(sum(r["paired_finite_count"] for r in bands if r["component"]=="all"),20)
            self.assertFalse(ctx["identical_scope_coverage"])
            with self.assertRaisesRegex(ValueError,"重复"):
                aggregate([root,root],{})

    def test_missing_summary_is_not_a_dormant_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.jsonl.gz"
            rows = []
            r = np.ones(20, dtype=np.float32)
            for expert, steps in ((0, (1, 2, 3)), (1, (1, 2, 3))):
                acc = DWAccumulator()
                for step in steps:
                    summary = acc.update(step, r, r + 1)
                    if expert == 0 and step == 2:
                        continue
                    meta = dict(experiment="e", trajectory="t", seed=42, scheme="mxfp8_train",
                                group="dW", step=step, component="down_proj", rank=0, expert=expert,
                                layer=0, microbatch=0)
                    rows.extend(pair_records(meta, r, r + 1))
                    rows.append(temporal_record(meta, summary))
            write_records(path, rows)
            _, _, history, context = aggregate([path], {}, by_component=False)
            self.assertEqual([row["step"] for row in history], [1, 3])
            self.assertEqual(context["dw_missing_summaries"], [
                {"component": "all", "scheme": "mxfp8_train", "step": 2},
            ])

    def test_old_boundary_and_uncommitted_deepseek_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_records(root/"records"/"example.jsonl.gz",[dict(schema=1,boundary="raw_gemm")])
            with self.assertRaisesRegex(ValueError,"writeback boundary"):
                aggregate([root],{})
            (root/"applied_configuration.json").write_text(json.dumps({"source_signature":"capture"}))
            with self.assertRaisesRegex(ValueError,"没有写回后的配对记录"):
                aggregate([root],{})


if __name__ == "__main__":
    unittest.main()
