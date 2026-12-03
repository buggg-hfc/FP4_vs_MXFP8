import unittest

from deepseek_numeric.runmetrics import is_report_name, report_records


class ReportTests(unittest.TestCase):
    def test_nested_runs_and_provenance(self):
        payload = {"results": {"gsm8k": {"bf16": {"acc,none": .8}, "mxfp8": {"acc,none": .75}}},
                   "config": {"accuracy": 1.0}, "metrics": {"tokens": 999}}
        rows = report_records("BF16_MXFP8/accuracy_result.json", payload)
        self.assertEqual(len(rows), 2)
        r = rows[0]
        self.assertEqual((r["run"], r["task"], r["kind"]), ("bf16", "gsm8k", "observed"))
        self.assertEqual(r["metric_sources"]["acc,none"], "#/results/gsm8k/bf16/acc,none")
        self.assertEqual(report_records("BF16_MXFP8/accuracy_result.json", payload)[0]["id"], r["id"])
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])

    def test_trainer_and_jsonl(self):
        rows = report_records("bf16/trainer_state.json",
                              {"log_history": [{"loss": 2.0, "global_step": 1, "tokens": 100}]})
        self.assertEqual(rows[0]["run"], "bf16")
        self.assertEqual(rows[0]["metrics"], {"loss": 2.0, "tokens": 100})
        self.assertEqual(rows[0]["step"], 1)
        self.assertTrue(is_report_name("train_metrics.jsonl#L3"))
        r = report_records("training_metrics.jsonl#L3", {"train_scheme": "mxfp8", "eval_scheme": "bf16",
                                                         "mean_ce": 0.6})[0]
        self.assertEqual((r["run"], r["eval_scheme"], r["source_pointer"]), ("mxfp8", "bf16", "#"))

    def test_no_config_booleans_nan_or_ambiguous_run(self):
        for name in ("meta.json", "rank_x.json", "weights.pt"):
            self.assertEqual(report_records(name, {"accuracy": 1}), [])
        payload = {"expected": {"loss": 1}, "flags": {"accuracy": True}, "summary": {"loss": float('nan')}}
        self.assertEqual(report_records("FINAL_REPORT.json", payload), [])
        rows = report_records("BF16_MXFP8/FINAL_REPORT.json", {"loss": 0.4})
        self.assertEqual(rows[0]["run"], "unknown")

    def test_scoped_metric_keys(self):
        rows = report_records("FINAL_REPORT.json",
                              {"bf16_loss": 1., "loss_mxfp8": 2., "accuracy_pct": {"bf16": 75.}})
        got = [(r["run"], r["metrics"]) for r in rows]
        self.assertEqual(got, [("bf16", {"loss": 1.}), ("mxfp8", {"loss": 2.}),
                              ("bf16", {"accuracy_pct": 75.})])


if __name__ == "__main__":
    unittest.main()
