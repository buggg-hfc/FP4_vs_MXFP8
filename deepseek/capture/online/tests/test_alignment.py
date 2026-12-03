from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from deepseek_numeric import pipeline


class AlignmentTests(unittest.TestCase):
    def test_logits_and_routes_require_the_right_identifiers(self):
        options = SimpleNamespace(aligned_rows=False, require_ids=False)

        def row(role, evidence, component="attn"):
            return dict(role=role, component=component, shape=[2, 3], identity_evidence=evidence)

        for evidence in ({"sample_ids": "s"}, {"token_positions": "p"}, {"route_indices": "r"}):
            v = row("logits", evidence)
            self.assertFalse(pipeline.alignment(v, v, options)[0])
        v = row("logits", {"token_ids_sha256": "tokens"})
        self.assertTrue(pipeline.alignment(v, v, options)[0])
        for e, ok in (({"sample_ids": "s"}, False), ({"route_indices": "r"}, False),
                      ({"sample_ids": "s", "route_indices": "r"}, True)):
            v = row("A", e, "ffn.experts")
            self.assertEqual(pipeline.alignment(v, v, options)[0], ok)
        a, b = row("A", {"sample_id": "a"}), row("A", {"sample_id": "b"})
        options.aligned_rows = True
        self.assertFalse(pipeline.alignment(a, b, options)[0])

    def _capture(self, folder, failing_run=None, duplicate=False):
        root, out, work = (folder / key for key in ("capture", "out", "work"))
        for d in (out, work):
            d.mkdir()
        for run in ("bf16", "mxfp8"):
            d = root / run / "step_1" / "rank_0" / "layer_1"
            d.mkdir(parents=True)
            np.save(d / "weight.npy", np.arange(8, dtype=np.float32))
        opts = SimpleNamespace(**dict.fromkeys(("steps","ranks","layers","components","roles",
                                                "experts","microbatches","runs")),
                               raw_only=False, temporal_cache_gib=.01, cache_gib=.01, seed=42, chunk_size=32, sample_size=32,
                               path_glob="*", aligned_rows=False, require_ids=False,
                               expected=[1], temporal=False, keep_latest=False, progress_every=1)
        original = pipeline.iter_tensors

        def inject(path, source, **kwargs):
            for meta, arr in original(path, source, **kwargs):
                yield meta, arr
                if meta["run"] == failing_run:
                    raise ValueError("later member leaf failed")
                if duplicate and meta["run"] == "mxfp8":
                    yield meta.copy(), arr

        with redirect_stdout(io.StringIO()), patch.object(pipeline, "iter_tensors", inject):
            idx = pipeline.inventory(root, out, work)
            pipeline.process(opts, idx, root, out, work, [])
        return [json.loads(line) for line in (out/"report/records.jsonl").read_text().splitlines()]

    def test_partial_before_or_after_mate_is_excluded(self):
        for run in ("bf16", "mxfp8"):
            with self.subTest(run=run), tempfile.TemporaryDirectory() as folder:
                rows = self._capture(Path(folder), failing_run=run)
                self.assertEqual(sorted(r["kind"] for r in rows), ["raw","raw"])
                flagged = [r for r in rows if r.get("member_status") == "partial"]
                self.assertEqual([r["run"] for r in flagged], [run])

    def test_late_duplicate_retracts_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = self._capture(Path(folder), duplicate=True)
            self.assertEqual(sorted(r["kind"] for r in rows), ["raw"]*3)
            self.assertEqual(len({r["id"] for r in rows}), 3)


if __name__ == "__main__":
    unittest.main()
