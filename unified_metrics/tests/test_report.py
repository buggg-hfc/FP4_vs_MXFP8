import csv
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from openpyxl import load_workbook

from unified_metrics import report


class WritebackReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name) / "report"

    def test_two_sheets_exact_values_bands_and_missing(self):
        common = dict(scheme="mxfp8_train", paired_finite_count=9, ref_nonzero_count=8,
                      ulp_positive_count=3, total_count=9, mae=0.0,
                      same_direction_equal_rate=0.75, ulp_geomean=1.5)
        operators = [dict(common, group=g, band="all") for g in ("overall", "Y", "dW", "dA")]
        bands = [dict(common, group="dW", band=band) for band in report.BAND_LABELS]
        report.build_report(operators, bands, [], [], self.dest, context={"experiment": "OLMoE"})
        with (self.dest / "operator_metrics.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(16, len(rows))
        self.assertEqual("0.0", rows[0]["mae"])
        self.assertEqual("0.75", rows[0]["same_direction_equal_rate"])
        self.assertEqual("", rows[1]["same_direction_equal_rate"])
        self.assertEqual("无记录", rows[1]["status"])
        with (self.dest / "dw_bands.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(set(report.BAND_LABELS), {r["band"] for r in csv.DictReader(stream)})
        workbook = load_workbook(self.dest / "operator_metrics.xlsx", read_only=True)
        try:
            self.assertEqual(["算子数值误差", "dW幅值分段"], workbook.sheetnames)
            headers, first, second, *_ = workbook.worksheets[0].values
            rate = headers.index("同号相等率")
            self.assertEqual(0.75, first[rate])
            self.assertIsNone(second[rate])
        finally:
            workbook.close()
        files = list(self.dest.rglob("*.svg"))
        self.assertEqual(8 * 11, len(files))
        svg = (self.dest / "figures/operator-001/same_direction_equal_rate.svg").read_text()
        self.assertIn("75%", svg)
        self.assertIn("—", svg)
        ElementTree.fromstring(svg)
        self.assertIn("dW 30%-70%", (self.dest / "index.html").read_text())

    def test_sparse_prefixes_and_separate_model_trajectories(self):
        temporal = [dict(scheme="mxfp8_train", step=prefix[-1], sampled_steps=prefix,
                         n=2, mean=1, max=1, min=1, rms=1, std=0)
                    for prefix in ([1], [15], [1, 30], [15, 30])]
        curves = [dict(experiment="test", trajectory=t, seed=42, scheme="mxfp8_train", step=1,
                       metric="train_loss", scope="总体", value=v)
                  for t, v in (("a", 2.1), ("b", 1.9))]
        report.build_report([], [], temporal, curves, self.dest)
        self.assertEqual(12, len(list(self.dest.rglob("*.svg"))))
        html = (self.dest / "index.html").read_text()
        self.assertNotIn('href="operator_metrics.xlsx"', html)
        self.assertIn("采样前缀 1, 30", html)
        self.assertIn("采样前缀 15, 30", html)
        self.assertIn("a · seed 42", html)

    def test_atomic_failure_preserves_previous_files(self):
        curve = dict(experiment="run", trajectory="own", seed=42, scheme="bf16", step=1,
                     scope="总体", metric="train_loss", value=3.0)
        with self.assertRaisesRegex(ValueError, "重复"):
            report.build_report([], [], [], [curve, curve], self.dest)
        self.assertFalse(self.dest.exists())
        report.build_report([], [], [], [curve], self.dest)
        before = (self.dest / "index.html").read_bytes()
        with self.assertRaisesRegex(ValueError, "新目录或空目录"):
            report.build_report([], [], [], [curve], self.dest)
        self.assertEqual(before, (self.dest / "index.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
