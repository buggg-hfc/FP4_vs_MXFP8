import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import simulate
from deepseek_numeric.decoder import _bf16_bits
from deepseek_numeric.rawstats import raw_stats
from deepseek_numeric.simulation import (allocate_counts, fit, generated_stats, load_charts, profile,
                                         write_samples, _student_table)


def source(a, identity="w1", **meta):
    s = raw_stats(a, chunk_size=2048, sample_size=65536, seed=12)
    row = dict(id=identity, kind="raw", shape=list(a.shape), run="bf16", layer=4, role="A", metrics=s["metrics"], **meta)
    return row, s["charts"]


def add_record(report, row, charts):
    rel = "charts/" + row["id"] + ".js"
    (report/"charts").mkdir(exist_ok=True)
    data = dict(row, chart_js=rel)
    with (report / "records.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")
    (report / rel).write_text('window.DSN_CHARTS['+json.dumps(row['id'])+']='+json.dumps(charts)+';')
    return data


class Simulation(unittest.TestCase):
    def test_empirical_bf16_full_distribution_and_nonfinite(self):
        a = np.array([-2., 2., 1., 1., 0., -0., np.inf, -np.inf, np.nan], dtype=np.float32)
        row, charts = source(a)
        p = profile(row, charts)
        self.assertEqual(p.basis, "exact_bf16_pmf")
        np.testing.assert_array_equal(p.x, [-2., 1., 2.])
        np.testing.assert_array_equal(p.counts, [1,2,1])
        self.assertEqual(p.categories, (4,2,1,1,1))
        np.testing.assert_array_equal(allocate_counts(p, 900, "preserve"), [400,200,100,100,100])
        np.testing.assert_array_equal(allocate_counts(p, 600, "exclude"), [400,200,0,0,0])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.npy"
            write_samples(path, p, fit(p)[0]["empirical"], (90,10), "bfloat16", 32, "preserve", 97)
            bits = np.load(path)
            self.assertEqual(bits.shape, (90,10))
            self.assertEqual(bits.dtype, np.dtype("uint16"))
            x = (bits.astype(np.uint32) << 16).view(np.float32)
            self.assertEqual(set(np.unique(x[np.isfinite(x)])), {-2.,1.,2.,0.})
            m = generated_stats(path, "bfloat16", 0, 513)["metrics"]
            self.assertEqual((m["zero_count"],m["nan_count"],m["neginf_count"]), (200,100,100))

    def test_parametric_auto_and_fat_tails(self):
        rng = np.random.default_rng(15)
        for name, a in [("normal", rng.normal(1.2, .7, 100000)), ("laplace", rng.laplace(0., 2., 100000)),
                        ("student_t", rng.standard_t(3., 100000))]:
            row, charts = source(a.astype(np.float32))
            p = profile(row, charts)
            self.assertEqual(p.basis, "signed_histogram_uniform_within_bin")
            fits, selected = fit(p)
            self.assertEqual(selected, name, (name, selected, fits))
            self.assertLess(fits[name]["cdf_distance"], .03)
        self.assertAlmostEqual(_student_table(1.)[2], 1, places=6)
        self.assertAlmostEqual(_student_table(3.)[2], .7648923, places=5)
        row, charts = source(np.repeat(np.array([-10,10],np.float32), 100))
        self.assertEqual(fit(profile(row, charts))[1], "empirical")

    def test_signed_histogram_sampling_bounds_and_mass(self):
        row, charts = source(np.array([-1.01,-1.028,0.,.678,.687,3.43],np.float32))
        p = profile(row, charts)
        self.assertEqual(p.basis, "signed_histogram_uniform_within_bin")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"a.npy"
            write_samples(path, p, fit(p)[0]["empirical"], (6000,), "float32", 9, "preserve", 100)
            x = np.load(path)
            self.assertEqual(np.count_nonzero(x == 0), 1000)
            self.assertGreaterEqual(x.min(), row["metrics"]["min"])
            self.assertLessEqual(x.max(), row["metrics"]["max"])
            self.assertTrue(np.all((x<0) | (x==0) | ((x>=.625)&(x<=.75)) | ((x>=3)&(x<=3.5))))

    def test_degenerate_and_malformed_cases(self):
        row, charts = source(np.array([4,4,4],np.float32))
        fits, auto = fit(profile(row,charts))
        self.assertEqual(auto,"empirical")
        self.assertEqual(fits["normal"]["constant"],4.)
        row, charts = source(np.array([np.inf,np.nan],np.float32))
        p = profile(row,charts)
        self.assertEqual(fit(p)[1],"empirical")
        with self.assertRaises(ValueError):
            allocate_counts(p, 50, "exclude")
        with self.assertRaises(ValueError):
            profile(dict(row, metrics={**row["metrics"], "zero_count":10}), charts)
        with self.assertRaises(ValueError):
            profile(row, {"signed_hist":{"bf16_population":{"format":"unknown"}}})

    def test_cli_filters_reproducible_sidecar_and_distinct_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, c = source(np.arange(-100.,100.,dtype=np.float32), identity="a", phase="forward", consumer_role="forward")
            b, d = source(np.arange(200.,400.,dtype=np.float32), identity="b", phase="forward", consumer_role="forward")
            b["run"]="mxfp8"
            add_record(root,a,c)
            row = add_record(root,b,d)
            def call(out, args):
                options = ["--report",str(root),"--out",str(out),"--shape","10,12","--seed","28",
                           "--method","auto,empirical","--dtype","bf16","--consumer-roles","forward", *args]
                self.assertEqual(simulate.run(simulate.cli().parse_args(options)), 0)
                m = json.loads((out/"manifest.json").read_text())
                self.assertTrue((out/"fit_report.html").is_file())
                self.assertTrue((out/"fit_summary.csv").is_file())
                return m["outputs"]
            files1 = call(root/"both",["--runs","bf16,mxfp8","--layers","4,20"])
            files2 = call(root/"one",["--ids","b"])
            self.assertEqual(len(files1),4)
            self.assertEqual(len(files2),2)
            for r in files2:
                self.assertTrue((root/"both"/r["path"]).read_bytes() == (root/"one"/r["path"]).read_bytes())
                self.assertEqual(r["source"]["id"],"b")
                self.assertEqual(r["generated_metrics"]["numel"],120)
                self.assertIn("normal",r["fit_candidates"])
                self.assertIsNotNone(r["generated_binned_cdf_distance"])
            (root/row["chart_js"]).write_text('window.DSN_CHARTS["other"]={};')
            with self.assertRaises(ValueError):
                load_charts(root,row)

if __name__ == "__main__":
    unittest.main()
