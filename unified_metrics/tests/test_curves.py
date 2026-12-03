import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from olmoe.pretraining.B200_OLMoE_Metrics_v2.bf16_history import fingerprint
from olmoe.pretraining.olmoe_native import diagnostic_kl as kl
from unified_metrics.curves import load_curves


class ModelCurves(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)

    def read(self, path):
        return list(load_curves(path, experiment="my_sft"))

    def test_published_workbook_skips_unmatched_and_keeps_inference_formats(self):
        book = Workbook()
        train = book.active
        train.title = "训练_逐步_2"
        common = ["运行", "种子", "训练格式", "更新步"]
        identity = ["mxfp8_train", 42, "mxfp8_train", 15]
        train.append(common + ["训练CE", "训练总损失", "训练PPL"])
        train.append(identity + [1., 1.25, 2.718])
        valid = book.create_sheet("验证_逐步")
        valid.append(common + ["推理格式", "验证CE", "验证PPL"])
        valid.append(identity + ["mxfp8_train", 1.1, 3.0])
        valid.append(identity + ["bf16", 1.2, 3.32])
        sheet = book.create_sheet("KL_逐步")
        sheet.append(common + ["层级或权重族", "权重直方图KL", "下一个token KL", "状态"])
        sheet.append(identity + ["总体", 0.012, 0., "已匹配"])
        sheet.append(identity + ["q_proj", 0.021, None, "已匹配"])
        sheet.append(identity + ["missing", None, None, "缺少同一步已提交 BF16 探针"])
        path = self.path / "diagnostics.xlsx"
        book.save(path)
        data = {(r["scope"], r["metric"]): r["value"] for r in self.read(self.path)}
        self.assertEqual(data["总体", "train_loss"], 1.25)
        self.assertEqual(data["总体", "train_ce"], 1.0)
        self.assertEqual(data["总体", "next_token_kl"], 0.)
        self.assertEqual(data["q_proj", "weight_hist_kl"], .021)
        self.assertEqual(data["同格式推理", "validation_ppl"], 3.0)
        self.assertEqual(data["bf16", "validation_ppl"], 3.32)
        self.assertNotIn(("q_proj", "next_token_kl"), data)
        self.assertEqual(len(data), 10)

    def test_summary_csv_retains_only_observed_measurements(self):
        path = self.path / "summary.csv"
        columns = ["run", "train_scheme", "seed", "step", "eval_mode", "bf16_eval_ce", "bf16_eval_ppl",
                   "own_eval_ce", "own_eval_ppl"]
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns)
            w.writerow(["bf16", "bf16", 42, 20, "same", 1.5, 4.48, 1.5, 4.48])
            w.writerow(["mxfp8_train", "mxfp8_train", 42, 20, "same", "", "", 1.6, 4.95])
        rows = self.read(self.path)
        self.assertEqual(len(rows), 4)
        self.assertEqual({(r["scope"], r["trajectory"], r["seed"]) for r in rows}, {("同格式推理", "own", 42)})
        self.assertEqual({r["metric"] for r in rows}, {"validation_ce", "validation_ppl"})

    def test_deepseek_captured_logits_and_weights_only(self):
        path = self.path / "records.jsonl"
        pair = dict(kind="pair", run="paired", rank=0, layer=1, step=30, estimate_id="a", ref_id="b")
        rows = [
            dict(pair, role="W", metrics=dict(hist_kl=.25)),
            dict(pair, role="logits", metrics=dict(next_token_kl=.3, hist_kl=.04)),
            dict(pair, role="Y", metrics=dict(hist_kl=.8)),
            dict(pair, run="mxfp8_train", role="W", quant_part="effective", metrics=dict(hist_kl=9.)),
            dict(kind="observed", role="reported", run="bf16", step=30, phase="train", metrics=dict(loss=2.1)),
            dict(kind="observed", role="reported", run="mxfp8", step=30, phase="eval", metrics=dict(ppl=5.0)),
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows))
        data = {r["metric"]: r["value"] for r in self.read(path)}
        self.assertEqual(data, dict(weight_hist_kl=.25, next_token_kl=.3, train_loss=2.1, validation_ppl=5.0))
        accuracy = self.path / "accuracy_result.json"
        accuracy.write_text(json.dumps(dict(per_step_relative_error_pct=[3.0, 0.1], steps=2)))
        self.assertEqual(self.read(accuracy), [])

    def test_raw_committed_logs_and_matched_kl(self):
        for scheme in ("bf16", "mxfp8_train"):
            run = self.path / scheme
            spec = dict(scheme=scheme, seed=8, steps=5, seq_len=1, model_config={}, valid_sha256="v", train_sha256="t")
            tag = "step-00000001-aaaaaaaaaaaa"
            cp = run / "checkpoints" / tag
            cp.mkdir(parents=True)
            (run / "run.json").write_text(json.dumps(spec))
            (cp / "shard").write_bytes(b"1")
            (cp / "committed.json").write_text(json.dumps(dict(
                version=1, run_hash=fingerprint(spec), files={"shard": 1}, step=1)))
            (cp.parent / "latest").write_text(tag)
            logs = [dict(step=step, train_scheme=scheme, mean_ce=.5, loss=1.) for step in (1, 2)]
            (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, logs)))
            n = kl.BINS
            hist = np.zeros((1,n),dtype=np.int64)
            hist[0, n//2 + int(scheme != "bf16")] = 1
            payload = dict(positions=np.array([0]), log_probs=np.log([[.5,.5]]).astype("float32"),
                           hist=hist, totals=np.array([1]), families=["attn"], layout="same", valid_tokens=1,
                           weight_samples=1)
            kl.save_probe(run, 1, spec, payload)
        rows = self.read(self.path)
        self.assertEqual({r["step"] for r in rows}, {1})
        values = {(r["scheme"], r["metric"], r["scope"]): r["value"] for r in rows}
        self.assertGreater(values["mxfp8_train", "weight_hist_kl", "总体"], 0.)
        self.assertAlmostEqual(values["mxfp8_train", "next_token_kl", "总体"], 0.)
        self.assertEqual(values["bf16", "weight_hist_kl", "总体"], 0.)
        self.assertEqual(values["mxfp8_train", "train_loss", "总体"], 1.)


if __name__ == "__main__":
    unittest.main()
