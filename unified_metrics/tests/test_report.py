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

    def test_one_set_of_temporal_curves_and_separate_model_trajectories(self):
        temporal = [dict(scheme="mxfp8_train", step=step,
                         n=2, mean=1, max=1, min=1, rms=1, std=0)
                    for step in (1, 15, 30)]
        curves = [dict(experiment="test", trajectory=t, seed=42, scheme="mxfp8_train", step=1,
                       metric="train_loss", scope="总体", value=v)
                  for t, v in (("a", 2.1), ("b", 1.9))]
        report.build_report([], [], temporal, curves, self.dest)
        self.assertEqual(7, len(list(self.dest.rglob("*.svg"))))
        html = (self.dest / "index.html").read_text()
        self.assertNotIn('href="operator_metrics.xlsx"', html)
        self.assertEqual(5, html.count('data-key0="dW 时间和" data-key1="全部组件"'))
        self.assertIn("3 个采样点 · 第 1–30 步", html)
        self.assertIn("a · seed 42", html)

    def test_operator_reference_values_and_zoom(self):
        ideals = {
            "variance_retention": 1, "alpha": 1, "same_direction_equal_rate": 1,
            "relative_mae": 0, "mae": 0, "orthogonal_relative_l2": 0, "sign_flip_rate": 0,
            "zeroed_rate": 0, "same_direction_expand_rate": 0, "same_direction_shrink_rate": 0,
            "ulp_geomean": None,
        }
        path = Path(self.temp.name) / "bar.svg"
        for metric, ideal in ideals.items():
            with self.subTest(metric=metric):
                rows = {s: {metric: v} for s, v in zip(report.SCHEMES, (.80001, .80002, .80003, .80004))}
                report._bars(path, metric, "", rows, metric)
                svg = ElementTree.parse(path)
                refs = svg.findall('.//{*}g[@data-baseline]')
                if ideal is None:
                    self.assertEqual(refs, [])
                    continue
                self.assertEqual([r.get("data-baseline") for r in refs], [str(ideal)])
                self.assertEqual(refs[0].get("data-placement"), "break")
                self.assertIsNotNone(refs[0].find('.//*[@stroke-dasharray]'))
                label = f"{100 * ideal}%" if metric in report.PERCENT else str(ideal)
                self.assertIn(label, "".join(refs[0].itertext()))

        for values in ((.9, .99, 1.01, 1.1), (1., 1., 1., 1.)):
            with self.subTest(variance_retention=values):
                rows = {s: {"variance_retention": v} for s, v in zip(report.SCHEMES, values)}
                report._bars(path, "方差留存率", "", rows, "variance_retention")
                ref = ElementTree.parse(path).find('.//{*}g[@data-baseline="1"]')
                self.assertIsNotNone(ref)
                self.assertEqual(ref.get("data-placement"), "axis")
                self.assertIsNotNone(ref.find('.//*[@stroke-dasharray]'))
                self.assertIn("100%", "".join(ref.itertext()))

    def test_temporal_and_kl_curves_mark_zero_and_raw_loss_has_no_fixed_ideal(self):
        temporal = [dict(scheme="mxfp8_train", step=1, sampled_steps=[1], n=8,
                         mean=.2, max=.3, min=.1, rms=.22, std=.09)]
        curves = [dict(experiment="run", trajectory="own", scheme="mxfp8_train", seed=42,
                       step=1, scope="总体", metric=metric, value=.4)
                  for metric in ("weight_hist_kl", "next_token_kl", "train_loss")]
        report.build_report([], [], temporal, curves, self.dest)
        figures = {svg.findtext("{*}title"): svg
                   for svg in (ElementTree.parse(path) for path in self.dest.rglob("*.svg"))}
        expected = {"权重直方图 KL", "下一 token 预测 KL", *(
            f"dW 逐坐标误差时间和 · {metric}" for metric in ("均值", "最大值", "最小值", "RMS", "标准差"))}
        self.assertEqual(set(figures), expected | {"训练 Loss"})
        for title in expected:
            with self.subTest(title=title):
                refs = figures[title].findall('.//{*}g[@data-baseline="0"]')
                self.assertEqual(len(refs), 1)
                self.assertIsNotNone(refs[0].find('.//*[@stroke-dasharray]'))
                self.assertIn("0", "".join(refs[0].itertext()))
        self.assertIsNone(figures["训练 Loss"].find('.//{*}g[@data-baseline]'))

    def test_bar_axes_cover_values_and_keep_bars_inside_plot(self):
        cases = [
            ("same_direction_equal_rate", (.997001, .997002, None, .997004)),
            ("same_direction_equal_rate", (.9998, .9999, 1.0, None)),
            ("alpha", (-1.0003, -1.0002, -1.0001, -1.0)),
            ("alpha", (-0.5, 0.0, 0.5, None)),
            ("mae", (0.0, 0.0, 0.0, 0.0)),
            ("alpha", (1.0, 1.0, 1.0, 1.0)),
        ]
        for metric, values in cases:
            with self.subTest(metric=metric, values=values):
                path = Path(self.temp.name) / "bars.svg"
                rows = {s: {metric: v} for s, v in zip(report.SCHEMES, values)}
                report._bars(path, metric, "", rows, metric)
                svg = ElementTree.parse(path)
                ticks = svg.findall('./{*}text[@text-anchor="middle"]')
                scale = 100 if metric in report.PERCENT else 1
                labels = [float(t.text.rstrip("%")) / scale for t in ticks]
                self.assertGreaterEqual(len(labels), 2)
                self.assertEqual(labels, sorted(set(labels)))
                observed = [v for v in values if v is not None]
                self.assertLessEqual(labels[0], min(observed) + 1e-12)
                self.assertGreaterEqual(labels[-1], max(observed) - 1e-12)
                if metric.endswith("_rate"):
                    self.assertLessEqual(labels[-1], 1.0)
                if len(set(observed)) > 1 and min(observed) * max(observed) > 0:
                    self.assertLess(labels[-1] - labels[0], 5 * (max(observed) - min(observed)))
                    self.assertIn("柱形起点", "".join(svg.getroot().itertext()))
                    value_labels = [node.text for node in svg.findall('./{*}text[@text-anchor="end"]')
                                    if node.text != "—"]
                    self.assertEqual(len(set(value_labels)), len(set(observed)))
                left, right = float(ticks[0].get("x")), float(ticks[-1].get("x"))
                for (_, color), value in zip(report.SCHEMES.values(), values):
                    marks = [mark for tag in ("rect", "circle")
                             for mark in svg.findall(f'.//{{*}}{tag}[@fill="{color}"]')]
                    self.assertEqual(len(marks), int(value is not None))
                    for mark in marks:
                        start = float(mark.get("x", mark.get("cx")))
                        end = start + float(mark.get("width", 0))
                        self.assertLessEqual(left - .02, start)
                        self.assertLessEqual(start, end)
                        self.assertLessEqual(end, right + .02)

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
