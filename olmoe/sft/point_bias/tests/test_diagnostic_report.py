import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from openpyxl import load_workbook

from diagnostic_kl import BINS, save_probe
from diagnostic_report import publish
from diagnostic_store import write_step
from train import fingerprint


SCHEME = "hif4_thr_3mm"


class DiagnosticReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_run(self, name, scheme, bound=2, migrated=False):
        folder = self.root / name
        folder.mkdir()
        plan = {"operator_interval": 1, "layers": [0], "experts": [2], "max_elements_per_gemm": 16}
        spec = dict(scheme=scheme, seed=42, train_sha256="train", valid_sha256="valid", model_config={
                    "router_aux_loss_coef": .01}, seq_len=8, router_z_loss_coef=.001, code_sha256="code")
        if migrated:
            spec["code_sha256"] = "previous"
        else:
            spec["diagnostics"] = plan
        (folder / "run.json").write_text(json.dumps(spec))
        if migrated:
            side = {"diagnostics": plan, "code_sha256": "code", "run_hash": fingerprint(spec),
                    "first_eligible_operator_update": 2, "upgraded_from_native_v0": True}
            (folder / "diagnostic_config.json").write_text(json.dumps(side))
        generation = folder / "checkpoints" / f"step-{bound:08d}-0123456789ab"
        generation.mkdir(parents=True)
        (generation / "shard.pt").write_bytes(b"x")
        (generation / "committed.json").write_text(json.dumps({
            "version": 1, "run_hash": fingerprint(spec), "step": bound, "files": {"shard.pt": 1}}))
        with (folder / "metrics.jsonl").open("w") as stream:
            for i in range(1, bound + 2):
                stream.write(json.dumps(dict(step=i, train_scheme=scheme, mean_ce=2., router_aux_loss=3.,
                                             router_z_loss=2., tokens=8, total_tokens=8*i, lr=.001)) + "\n")
        (folder / "evaluation.jsonl").write_text(json.dumps(dict(step=bound, train_scheme=scheme,
            eval_scheme=scheme, valid_tokens=16, valid_sha256="valid", mean_ce=2.1, ppl=math.exp(2.1))) + "\n")
        return folder, spec

    @staticmethod
    def row(module, op, ref, cand, band="all"):
        import torch
        from diagnostic_stats import paired_stats
        raw, _ = paired_stats(torch.tensor(ref, dtype=torch.float32), torch.tensor(cand, dtype=torch.float32))
        return dict(module=module, operation=op, band=band, raw=raw, calls=1, population=100)

    def probe(self, run, spec, step, reverse):
        hist = np.zeros((1, BINS), dtype=np.float64)
        hist[0, :2] = [1, 3] if reverse else [3, 1]
        probs = np.log([[.2, .8] if reverse else [.6, .4]])
        payload = dict(layout="layout", families=["q_proj"], valid_tokens=16, weight_samples=4,
                       log_probs=probs, positions=np.array([2]), totals=np.array([10]), hist=hist)
        return save_probe(run, step, spec, payload)

    def test_weighted_report_commit_bound_migration_and_kl(self):
        baseline, bf = self.make_run("基线", "bf16", migrated=True)
        cand, cfg = self.make_run("候选", SCHEME)
        self.probe(baseline, bf, 2, False)
        self.probe(cand, cfg, 2, True)
        step1 = [self.row("q_proj", "fwd", [1]*2, [1]*2),
                 self.row("down_proj", "wgrad", [1]*6, [2]*6),
                 self.row("q_proj", "fwd", [1], [1], "0-10")]
        write_step(cand, 1, step1)
        write_step(cand, 2, [self.row("down_proj", "wgrad", [4, 4], [2, 2])])
        write_step(cand, 3, [self.row("down_proj", "wgrad", [0], [100])])
        out, page = publish(self.root, csv_dir=self.root)
        book = load_workbook(out, read_only=True)
        self.addCleanup(book.close)

        def rows(sheet):
            entries = book[sheet].values
            header = next(entries)
            return [dict(zip(header, row)) for row in entries]

        overall = [r for r in rows("误差_逐步") if r["样本范围"] == "全部坐标" and r["汇总层级"] == "总体"]
        self.assertEqual([r["更新步"] for r in overall], [1, 2])
        self.assertAlmostEqual(overall[0]["逐步E[Δ]"], .75)
        self.assertEqual(overall[0]["采样坐标"], 8)
        cumul = [r for r in rows("偏差_累积") if r["汇总层级"] == "总体" and r["幅值百分位"] == "全部"]
        self.assertEqual(cumul[-1]["累计采样步数"], 2)
        self.assertEqual(cumul[-1]["累计坐标数"], 10)
        self.assertAlmostEqual(cumul[-1]["累计E[Δ]"], .2)
        signs = [r for r in rows("符号_逐步") if r["汇总层级"] == "总体"]
        self.assertEqual(signs[0]["同号放大率"], .75)
        self.assertFalse(any(r["GEMM"] == "反向dW" for r in rows("小值分段_逐步")))
        train = rows("训练_逐步")
        self.assertEqual(len(train), 4)
        self.assertAlmostEqual(train[0]["训练总损失"], 2.032)
        self.assertAlmostEqual(train[0]["训练PPL"], math.exp(2))
        comparable = [r for r in rows("KL_逐步") if r["运行"] == "候选" and r["层级或权重族"] == "总体"]
        self.assertEqual(comparable[0]["完整词表预测位置数"], 1)
        self.assertGreater(comparable[0]["权重直方图KL"], 0)
        self.assertAlmostEqual(comparable[0]["下一个token KL"], .6*math.log(3)+.4*math.log(.5))
        coverage = {r["运行"]: r for r in rows("运行覆盖")}
        self.assertEqual(coverage["基线"]["最早可观测算子步"], 2)
        self.assertIn("未观测", coverage["基线"]["旧前缀未观测"])
        self.assertIn("3", coverage["候选"]["实时进度"])
        self.assertIn("diagnostics.xlsx", page.read_text(encoding="utf-8"))
        with (self.root / "diagnostics_overall.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)

    def test_missing_bf16_does_not_generate_zero_kl(self):
        cand, spec = self.make_run("候选", SCHEME)
        self.probe(cand, spec, 1, True)
        out, _ = publish(self.root)
        with out.open("rb") as stream:
            book = load_workbook(stream, read_only=True)
            try:
                rows = book["KL_逐步"].values
                hdr = next(rows)
                record = dict(zip(hdr, next(rows)))
                self.assertEqual(record["状态"], "缺少同条件 BF16 运行")
                self.assertIsNone(record["下一个token KL"])
            finally:
                book.close()


if __name__ == "__main__":
    unittest.main()
