import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report import summarize, write_csv


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.spec = dict(seed=42, train_sha256="train", valid_sha256="valid", world=8,
                         micro_batch=1, accum=4, seq_len=512, preset="olmoe",
                         model_config={"hidden_size": 2048})

    def put(self, name, scheme, evaluations, **updates):
        spec = copy.deepcopy(self.spec)
        spec.update(updates, scheme=scheme)
        folder = self.root / name
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps(spec))
        with (folder / "evaluation.jsonl").open("w") as f:
            for step, fmt, ce, ppl, count in evaluations:
                row = dict(step=step, eval_scheme=fmt, mean_ce=ce, ppl=ppl, valid_tokens=count,
                           valid_sha256=spec["valid_sha256"], train_scheme=scheme)
                f.write(json.dumps(row) + "\n")
        return folder

    def test_common_bf16_and_own(self):
        mx = "mxfp8_train"
        fp = "hif4_thr_3mm"
        self.put("mx", mx, [(4, "bf16", 2.1, 10., 4096), (4, mx, 3., 20., 4096)])
        self.put("fp", fp, [(4, "bf16", 2., 9., 4096), (4, fp, 4., 50., 4096)])
        self.put("bf", "bf16", [(4, "bf16", 2.3, 12., 4096)])
        rows = summarize(self.root)
        output = self.root / "summary.csv"
        write_csv(rows, output)
        with output.open(encoding="utf-8-sig") as f:
            result = {r["run"]: r for r in csv.DictReader(f)}
        self.assertAlmostEqual(float(result["fp"]["delta_ce_vs_mxfp8"]), -0.1)
        self.assertEqual(float(result["fp"]["delta_ppl_vs_mxfp8"]), -1.)
        self.assertAlmostEqual(float(result["fp"]["delta_ce_vs_bf16"]), -0.3)
        self.assertEqual(float(result["fp"]["delta_ppl_vs_bf16"]), -3.)
        self.assertEqual(float(result["bf"]["delta_ce_vs_bf16"]), 0.)
        self.assertEqual(float(result["fp"]["own_eval_ppl"]), 50.)
        self.assertEqual(result["bf"]["bf16_eval_ce"], result["bf"]["own_eval_ce"])
        self.assertEqual(int(result["fp"]["train_tokens"]), 65536)

    def test_incomparable(self):
        fp = "hif4_thr_3mm"
        self.put("mx", "mxfp8_train", [(1, "bf16", 2., 9., 100)])
        for i, diff in enumerate([{"seed": 0}, {"train_sha256": "b"}, {"valid_sha256": "b"},
                                  {"accum": 5}, {"seq_len": 256}]):
            self.put(str(i), fp, [(1, "bf16", 2., 9., 100)], **diff)
        self.put("later", fp, [(2, "bf16", 2., 9., 100)])
        self.put("short", fp, [(1, "bf16", 2., 9., 90)])
        self.put("own_only", fp, [(1, fp, 2., 9., 100)])
        self.put("pending", fp, [])
        rows = summarize(self.root)
        self.assertEqual(len(rows), 9)
        self.assertEqual([r["run"] for r in rows if "delta_ce_vs_mxfp8" in r], ["mx"])
        self.assertFalse(any("delta_ce_vs_bf16" in r for r in rows))

    def test_independent_bf16_reference_without_mx(self):
        scheme = "nvfp4_dy_ts_ue5m3_3mm"
        self.put("bf", "bf16", [(2, "bf16", 4., 12., 400)])
        self.put("nv", scheme, [(2, "bf16", 4.5, 14., 400)])
        self.put("other-seed", scheme, [(2, "bf16", 5., 15., 400)], seed=43)
        rows = {r["run"]: r for r in summarize(self.root)}
        self.assertEqual(rows["nv"]["delta_ce_vs_bf16"], 0.5)
        self.assertNotIn("delta_ce_vs_mxfp8", rows["nv"])
        self.assertNotIn("delta_ce_vs_bf16", rows["other-seed"])
        self.put("bf-copy", "bf16", [(2, "bf16", 4., 12., 400)])
        self.assertFalse(any("delta_ce_vs_bf16" in r for r in summarize(self.root)))

    def test_damaged_and_ambiguous(self):
        fp = "hif4_thr_3mm"
        for folder in ["mx1", "mx2"]:
            self.put(folder, "mxfp8_train", [(1, "bf16", 2., 9., 100)])
        folder = self.put("other", fp, [(1, "bf16", 2., 9., 100)])
        with (folder / "evaluation.jsonl").open("a") as f:
            f.write('{"step"')
        self.assertFalse(any("delta_ce_vs_mxfp8" in r for r in summarize(self.root)))
        with (folder / "evaluation.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaises(ValueError):
            summarize(self.root)


if __name__ == "__main__":
    unittest.main()
