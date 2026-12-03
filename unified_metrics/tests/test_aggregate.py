import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from unified_metrics.__main__ import aggregate
from unified_metrics.records import pair_records, temporal_record, write_records
from unified_metrics.temporal import DWAccumulator


class AggregateTest(unittest.TestCase):
    def test_pooled_coordinates_filters_and_different_temporal_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for component, steps, base in (("q_proj", (1, 3), 1), ("k_proj", (3,), 2)):
                acc = DWAccumulator()
                for step in steps:
                    meta = dict(experiment="e",trajectory="t",seed=42,scheme="mxfp8_train",
                                group="dW",step=step,component=component,rank=0,expert=None,layer=0,microbatch=0)
                    r = np.full(20, base, dtype=np.float32)
                    q = r + (0.001 if step == 1 else 1.0)
                    rows.extend(pair_records(meta,r,q))
                    rows.append(temporal_record(meta,acc.update(step,r,q)))
            write_records(root/"records"/"one.jsonl.gz",rows)
            ops, bands, times, ctx = aggregate([root],{"step":{"3"}})
            self.assertEqual({tuple(t["sampled_steps"]) for t in times}, {(1,3),(3,)})
            pooled = next(r for r in ops if r["component"]=="all" and r["group"]=="overall")
            self.assertEqual((pooled["mae"],pooled["paired_finite_count"]), (1,40))
            self.assertEqual(sum(r["paired_finite_count"] for r in bands if r["component"]=="all"),40)
            self.assertFalse(ctx["identical_scope_coverage"])
            with self.assertRaisesRegex(ValueError,"重复"):
                aggregate([root,root],{})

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
