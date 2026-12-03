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

    def test_capture_loss_summary_and_step_series(self):
        report = {"steps": 2, "threshold_pct": .5,
                  "mean_absolute_relative_loss_error_pct": 1.0,
                  "per_step_relative_error_pct": [.4, 1.6], "status": "FAIL"}
        direct = report_records("dump/accuracy_result.json", report)
        nested = report_records("./dump/FINAL_REPORT.json", {"accuracy": report})
        self.assertEqual([r["id"] for r in direct], [r["id"] for r in nested])
        self.assertEqual([r["step"] for r in direct], [1, 2, None])
        self.assertEqual(direct[1]["metrics"], {"per_step_relative_error_pct": 1.6})
        self.assertEqual(nested[1]["source_pointer"], "#/accuracy/per_step_relative_error_pct/1")
        self.assertEqual(direct[2]["metrics"], {"threshold_pct": .5, "mean_absolute_relative_loss_error_pct": 1.0})
        self.assertEqual(direct[2]["acceptance_status"], "FAIL")
        self.assertEqual(nested[2]["metric_sources"]["threshold_pct"], "#/accuracy/threshold_pct")
        self.assertEqual(direct[2]["run"], "bf16_vs_mxfp8")
        variants = [(dict(report, status="PASS"), "dump/accuracy_result.json"),
                    (report, "different/accuracy_result.json")]
        for obj, name in variants:
            self.assertNotEqual(direct[0]["id"], report_records(name, obj)[0]["id"])

    def test_capture_loss_requires_known_shape_and_finite_values(self):
        report = {"steps": 1, "threshold_pct": .5, "per_step_relative_error_pct": [.4]}
        for obj in (dict(report, steps=2), dict(report, steps=True),
                    dict(report, per_step_relative_error_pct=[float("nan")])):
            self.assertEqual(report_records("accuracy_result.json", obj), [])
        self.assertEqual(report_records("other_metrics.json", report), [])

    def test_scoped_metric_keys(self):
        rows = report_records("FINAL_REPORT.json",
                              {"bf16_loss": 1., "loss_mxfp8": 2., "accuracy_pct": {"bf16": 75.}})
        got = [(r["run"], r["metrics"]) for r in rows]
        self.assertEqual(got, [("bf16", {"loss": 1.}), ("mxfp8", {"loss": 2.}),
                              ("bf16", {"accuracy_pct": 75.})])


if __name__ == "__main__":
    unittest.main()
