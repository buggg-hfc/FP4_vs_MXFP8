from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnostic_report import ALL_PAIRS, NONZERO, OP, TABLES, record_operators
from diagnostic_stats import BAND_EDGES, finish_stats
from diagnostic_store import write_step
try:
    from tests.test_nonzero_report import reference_stats, row
except ImportError:
    from test_nonzero_report import reference_stats, row


class ComponentTests(unittest.TestCase):
    def test_historical_dw_only_contributes_to_observed_bands(self):
        pairs = [(1, 2)] * 10
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for step in (1, 2):
                rows = [row(pairs, direction=op) for op in OP]
                for op in OP:
                    if op == "wgrad" and step == 1:
                        continue
                    for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:]):
                        part = pairs[len(pairs)*lo//100:len(pairs)*hi//100]
                        rows.append(row(part, band=f"{lo}-{hi}", direction=op))
                write_step(path, step, rows, metadata={"band_directions": list(OP)} if step == 2 else {})
            selected = {}
            def add(tab, step, cells):
                if tab == "小值分段_累积" and cells[-1] == ALL_PAIRS:
                    scope, _, op, band, _, count, *_ = cells
                    if scope in ("总体", "方向"):
                        selected[step, op, band] = count
            record_operators(path, {"scheme": "mxfp8_train"}, 2, add, cumulative_bands_only=True)
            self.assertNotIn((1, "反向dW", "0-10%"), selected)
            self.assertEqual(selected[1, "前向+dX", "0-10%"], 2)
            self.assertEqual(selected[2, "前向+dX（部分步含dW）", "0-10%"], 5)
            self.assertEqual(selected[2, "反向dW", "0-10%"], 1)
            self.assertEqual(selected[2, "反向dW", "全部"], 20)

    def test_incomplete_declared_dw_bands_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_step(path, 1, [row([(1, 2)])], metadata={"band_directions": list(OP)})
            with self.assertRaisesRegex(ValueError, "分段坐标数"):
                record_operators(path, {"scheme": "mxfp8_train"}, 1, lambda *_: None,
                                 cumulative_bands_only=True)

    def test_mixed_components_steps_directions_and_populations(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            pairs_by_step = []
            for step in (1, 2):
                rows, seen = [], []
                for module, count in (("up_proj",20),("down_proj",30)):
                    for j, op in enumerate(OP):
                        pairs = [(i % 4, i % 4 + step * (j + 1) - i % 2)
                                 for i in range(count * step)]
                        seen.extend((module, op, *pair) for pair in pairs)
                        ordered = sorted(pairs, key=lambda pair: abs(pair[0]))
                        records = [row(pairs, direction=op)]
                        for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:]):
                            part = ordered[len(ordered)*lo//100:len(ordered)*hi//100]
                            records.append(row(part, band=f"{lo}-{hi}", direction=op))
                        rows.extend(dict(rec, module=module) for rec in records)
                pairs_by_step.extend(seen)
                write_step(path, step, rows, metadata={"band_directions":list(OP)})
            captured = []
            def add(tab, step, cells):
                captured.append((tab, step, dict(zip(TABLES[tab][4:],cells,strict=True))))
            record_operators(path, {"scheme":"hif4_thr_3mm"}, 2, add, cumulative_bands_only=True)
            summaries = [r for tab,s,r in captured if tab=="组件整体"]
            self.assertEqual(len(summaries), 3*4*2)
            for rec in summaries:
                pairs = [(x,y) for mod,op,x,y in pairs_by_step
                         if rec["模块族"] in ("全部",mod) and rec["GEMM"] in ("全部", OP[op])
                         and (rec["样本范围"]==ALL_PAIRS or x!=0)]
                want = finish_stats(reference_stats(pairs))
                self.assertEqual(rec["累计坐标数"], len(pairs))
                self.assertEqual(rec["有效采样步数"], 2)
                for key,col in (("mae","绝对误差均值"),("ulp_mean","ULP均值"),
                                ("relative_mae","相对绝对误差均值"),("signed_mean","加权E[Δ]"),
                                ("variance_retention","方差留存率"),("sign_flip_rate","翻号率")):
                    self.assertTrue(isclose(rec[col],want[key],rel_tol=1e-12,abs_tol=1e-12),(rec,col))
            for pop in (ALL_PAIRS, NONZERO):
                bands = [r for tab,step,r in captured if tab=="小值分段_累积" and step==2
                         and r["样本范围"]==pop and r["模块族"]=="up_proj" and r["GEMM"]=="反向dW"]
                full, = (r for r in bands if r["幅值百分位"]=="全部")
                part = [r for r in bands if r is not full]
                self.assertEqual(len(part),5)
                self.assertEqual(full["累计坐标数"], sum(r["累计坐标数"] for r in part))
                self.assertEqual(full["累计误差和"], sum(r["累计误差和"] for r in part))
                self.assertAlmostEqual(full["累计E[Δ]"], full["累计误差和"]/full["累计坐标数"])
            self.assertTrue(any(r["GEMM"]=="前向+dX+dW" and r["幅值百分位"]!="全部" for tab,_,r in captured
                                if tab=="小值分段_累积"))
            from openpyxl import Workbook
            from plot_sft import collect
            wb = Workbook()
            sheet = wb.active
            sheet.title = "偏差_累积"
            sheet.append(TABLES[sheet.title])
            for tab, step, columns in captured:
                if tab == sheet.title:
                    header = ("bf16/shadow/hif4_thr_3mm", 42, "bf16", step)
                    sheet.append(header + tuple(columns.values()))
            charts = collect(wb)
            wb.close()
            expected = {"累计E[Δ] · 整体（全幅值）"} | {
                f"累计E[Δ] · {lo}-{hi}%" for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:])
            }
            for mod in ("总体", "up_proj", "down_proj"):
                for op in ("反向dW", "前向+dX+dW"):
                    for pop in (ALL_PAIRS, NONZERO):
                        panels, = (g for k,g in charts.items() if k[2:] == (mod,op,pop,"band"))
                        self.assertEqual(set(panels), expected)
