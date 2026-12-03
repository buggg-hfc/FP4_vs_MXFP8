import math
import json
from train import fingerprint
from concurrent.futures import ThreadPoolExecutor
import unittest
import xml.etree.ElementTree as ET

import torch
import torch.distributed as dist
from openpyxl import load_workbook, Workbook

from diagnostic_probe import OperatorProbe
from diagnostic_report import append_point_bias, publish as report
from diagnostic_store import write_step
from plot_sft import axis_ticks, collect, LOCAL, publish as plot
from sft_shadow import SFTProbe
from tests import test_diagnostic_report as fixtures


def down_row(parts):
    values = [v for layer, expert, delta in parts for v in delta]
    row = fixtures.DiagnosticReportTests.row("down_proj", "wgrad", [0.] * len(values), values)
    row["point_bias"] = [dict(layer=l, expert=e, n=len(v), error_sum=math.fsum(v)) for l, e, v in parts]
    return row


def distributed_probe(rank, store):
    from torch.testing._internal.distributed.multi_threaded_pg import ProcessLocalGroup
    dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
    try:
        for configured in (True, False):
            probe = OperatorProbe(device="cpu", step=1, track_points=True,
                                  layers=[0, 7] if configured else None,
                                  experts=[0, 2] if configured else None)
            a = torch.tensor([[1., 2.]])
            b = torch.tensor([[1.], [1.]])
            for expert in ([0, 2] if rank == 0 else [2]):
                name = f"model.layers.7.mlp.experts.{expert}.up_proj"
                probe.observe(name, "wgrad", a, b, a@b + rank + 1, "mxfp8_train", "fp32_sim")
            rows = probe.finish()
            if rank == 0:
                raw = next(r for r in rows if r["module"]=="up_proj" and r["operation"]=="wgrad")
                assert raw["point_bias"] == [
                    dict(layer=7, expert=0, n=1, error_sum=1.),
                    dict(layer=7, expert=2, n=2, error_sum=3.)]
            else:
                assert rows == []
    except BaseException as exc:
        ProcessLocalGroup.exception_handle(exc)
        raise
    finally:
        dist.destroy_process_group()


class PointBiasTests(unittest.TestCase):
    def test_sparse_two_rank_reduction(self):
        from torch.testing._internal.distributed.multi_threaded_pg import (
            _install_threaded_pg, _uninstall_threaded_pg, ProcessLocalGroup)
        torch._C._distributed_c10d._set_thread_isolation_mode(True)
        _install_threaded_pg()
        try:
            store = dist.HashStore()
            with ThreadPoolExecutor(max_workers=2) as pool:
                workers = [pool.submit(distributed_probe, rank, store) for rank in range(2)]
                for worker in workers:
                    worker.result(timeout=30)
        finally:
            ProcessLocalGroup.reset()
            _uninstall_threaded_pg()
            torch._C._distributed_c10d._set_thread_isolation_mode(False)

    def test_shadow_is_separate_and_identified(self):
        p = SFTProbe(device="cpu", step=20, trajectory="bf16", layers=[7], experts=[2])
        a = torch.linspace(.01, 2, 12).reshape(2,6)
        b = torch.linspace(-.3, .8, 18).reshape(6,3)
        p.observe("model.layers.7.mlp.experts.2.gate_proj", "fwd", a, b, a@b, "bf16", "fp32_sim")
        own, shadows = p.finish()
        self.assertEqual(own, [])
        for rows in shadows.values():
            row = next(r for r in rows if r["module"]=="gate_proj" and r["operation"]=="fwd" and r["band"]=="all")
            pt, = row["point_bias"]
            self.assertEqual((pt["layer"],pt["expert"],pt["n"]),(7,2,6))
            self.assertEqual(pt["error_sum"], row["raw"]["error_sum"])
            self.assertEqual(row["nonzero_raw"]["n"], row["raw"]["ref_nonzero_count"])
            self.assertEqual(sum(x["n"] for x in row["nonzero_point_bias"]), row["nonzero_raw"]["n"])

    def test_journal_to_exact_workbook_and_svg(self):
        fixture = fixtures.DiagnosticReportTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        run, spec = fixture.make_run("bf16", "bf16", bound=4)
        spec["task"] = "sft"
        (run/"run.json").write_text(json.dumps(spec))
        marker, = (run/"checkpoints").glob("*/committed.json")
        marker.write_text(json.dumps({**json.loads(marker.read_text()), "run_hash":fingerprint(spec)}))
        write_step(run, 1, [down_row([(0,0,[1.e4])])])  # Legacy own rows must stay out of the report.
        folder = run / "shadow" / fixtures.SCHEME
        write_step(folder, 1, [down_row([(0, 0, [-2.]), (7, 0, [1., 3.]), (7, 2, [5.])])])
        write_step(folder, 2, [down_row([(0, 0, [-3.])])])
        write_step(folder, 4, [down_row([(7, 0, [-1.]), (7, 2, [3., 3., 3.])])])
        write_step(folder, 5, [down_row([(7, 0, [100.])])])
        path, _ = report(fixture.root)
        with path.open("rb") as stream:
            wb = load_workbook(stream, read_only=True, data_only=True)
            rr = iter(wb["定点偏差_跨步"].values)
            hdr = next(rr)
            items = [dict(zip(hdr, r)) for r in rr]
            wb.close()
        self.assertTrue(items and all("/shadow/" in r["运行"] for r in items))
        subset = [r for r in items if r["样本范围"] == "全部坐标" and r["统计粒度"] == "单层" and r["层号"] == 7]
        self.assertEqual([r["更新步"] for r in subset], [1,2,4])
        self.assertNotIn("Σ逐步E[Δ]", hdr)
        self.assertIsNone(subset[1]["本步E[Δ]"])
        self.assertEqual(subset[-1]["本步E[Δ]"], 2.)
        self.assertAlmostEqual(subset[-1]["样本加权累计E[Δ]"], 17/7)
        self.assertEqual(subset[-1]["有效采样步数"], 2)
        expert = next(r for r in items if r["层号"] == 7 and r["专家号"] == 0 and r["更新步"] == 4)
        self.assertEqual(expert["本步E[Δ]"], -1.)
        self.assertEqual(expert["样本加权累计E[Δ]"], 1.)
        out = fixture.root / "figures"
        plot(fixture.root, out, True, point_experts=True)
        index = (out/"index.html").read_text()
        self.assertIn("层 7 · down_proj · 专家 0", index)
        for svg in out.glob("*.svg"):
            ET.parse(svg)

    def test_ce_pair_uses_protocol_without_kl(self):
        wb = Workbook()
        sheet = wb.active
        sheet.title = "运行覆盖"
        sheet.append(["种子", "运行", "验证集SHA256", "对照协议SHA256"])
        valid = wb.create_sheet("验证_逐步")
        valid.append(["种子", "运行", "训练格式", "推理格式", "更新步", "验证token", "验证CE", "验证PPL"])
        for name, fmt, condition, ce in [("base", "bf16", "matched", 1.), ("a", fixtures.SCHEME, "matched", 1.1),
                                        ("b", "mxfp8_train", "different", 1.2)]:
            sheet.append([42, name, "same_data", condition])
            valid.append([42, name, fmt, fmt, 20, 12, ce, math.exp(ce)])
        groups = collect(wb, False)
        diffs = groups[42, LOCAL, "总体", "", "", "delta"]["Δ验证CE"]
        self.assertEqual(set(diffs), {(fixtures.SCHEME,"a")})
        self.assertAlmostEqual(diffs[fixtures.SCHEME,"a"][20], .1)
        wb.close()

    def test_tick_labels_for_small_and_near_constant_metrics(self):
        for lo, hi in ((-.00000002,.00000004), (.99999998,1.00000002), (1.07,1.09)):
            ticks, caption = axis_ticks(lo, hi)
            labels = [label for _,label in ticks]
            self.assertTrue(2 <= len(labels) <= 6)
            self.assertEqual(len(labels), len(set(labels)))
            if lo < 0:
                self.assertIn("×10", caption)
            if lo > .99 and hi < 1.01:
                self.assertIn("基数", caption)

    def test_old_workbook_recovers_only_cross_layer(self):
        wb = Workbook()
        sh = wb.active
        sh.title = "GEMM分类_逐步"
        sh.append(["运行","种子","训练格式","更新步","汇总层级","模块族","GEMM","采样坐标","逐步E[Δ]",
                   "ULP均值","相对绝对误差均值","绝对误差均值","方差留存率","同号缩小率","同号相等率",
                   "同号放大率","清零率","翻号率"])
        for step, n, mean in ((1,2,1.),(20,4,-3.)):
            sh.append(["a",42,fixtures.SCHEME,step,"模块族×方向","gate_proj","反向dW",n,mean]+[None]*9)
            sh.append(["bf16/shadow/"+fixtures.SCHEME,42,"bf16",step,"模块族×方向","gate_proj","反向dW",n,mean]+[None]*9)
        groups = collect(wb, True)
        entries = [(k,v) for k,v in groups.items() if k[-1]=="point"]
        self.assertEqual(len(entries),1)
        key, panels = entries[0]
        self.assertEqual(key[2], "跨层 · gate_proj")
        self.assertNotIn("Σ逐步E[Δ]", panels)
        self.assertEqual(next(iter(panels["本步E[Δ]"].values()))[20], -3.)
        self.assertAlmostEqual(next(iter(panels["样本加权累计E[Δ]"].values()))[20],-5/3)
        wb.close()


if __name__ == "__main__":
    unittest.main()
