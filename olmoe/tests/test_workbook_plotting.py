"""Cross-project checks for workbook compatibility in the standalone plotters."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from openpyxl import Workbook


OLMOE = Path(__file__).resolve().parents[1]
SFT = OLMOE / "sft/plotting/plot_olmoe_sft_v2.py"
B200 = OLMOE / "pretraining/B200_OLMoE_Metrics_v2/plot_pretrain.py"
TEMPORAL = OLMOE / "pretraining/olmoe_native_temporal/plot_pretrain.py"
RUN = "bf16/shadow/hif4_thr_3mm"


def workbook(path, bias_sheet, signed_column):
    book = Workbook()
    train = book.active
    train.title = "训练_逐步"
    base = ["运行", "种子", "训练格式", "更新步"]
    train.append(base + ["学习率"])
    train.append(["bf16", 42, "bf16", 2, 0.001])
    bias = book.create_sheet(bias_sheet)
    bias.append(base + ["模块族", "汇总层级", "GEMM", "幅值百分位", signed_column])
    bias.append([RUN, 42, "bf16", 2, "q_proj", "总体", "反向dW", "全部", -0.25])
    book.save(path)


def generate(script, cwd, *arguments):
    subprocess.run(
        [sys.executable, str(script), *arguments, "--out", "gallery"],
        cwd=cwd, capture_output=True, text=True, check=True,
    )
    html = (cwd / "gallery/index.html").read_text(encoding="utf-8")
    model = re.search(r'<script type="application/json" id="metrics-data">(.+?)</script>', html)
    return {chart["key"]: chart for chart in json.loads(model.group(1))["charts"]}


class WorkbookPlotters(unittest.TestCase):
    def test_temporal_accepts_both_coordinate_column_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "diagnostics.xlsx"
            for sheet, column in (("偏差_累积", "累计E[Δ]"), ("SFT坐标偏差_累积", "跨步采样坐标平均Δ")):
                with self.subTest(sheet=sheet):
                    workbook(path, sheet, column)
                    chart = generate(TEMPORAL, root, str(path))["bias_prefix_overall"]
                    self.assertEqual(chart["kind"], "SFT 跨步采样坐标平均Δ")
                    self.assertEqual(chart["panels"]["反向dW"][RUN], {"2": -0.25})

    def test_sft_default_workbook_and_pretraining_schedule(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workbook(root / "diagnostics.xlsx", "偏差_累积", "累计E[Δ]")
            for script, args, schedule in ((SFT, [], "监督"), (B200, ["diagnostics.xlsx"], "训练")):
                with self.subTest(script=script):
                    charts = generate(script, root, *args)
                    self.assertEqual(charts["train_schedule"]["title"], f"整模型 · 学习率与{schedule} token")
                    self.assertEqual(charts["bias_prefix_overall"]["kind"], "累计 E[Δ]")
            missing = subprocess.run([sys.executable, str(B200)], cwd=root, capture_output=True)
            self.assertEqual(missing.returncode, 2)


if __name__ == "__main__":
    unittest.main()
