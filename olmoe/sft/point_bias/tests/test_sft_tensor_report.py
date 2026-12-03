import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree as ET

from openpyxl import load_workbook
from diagnostic_report import publish
from diagnostic_store import write_step
from plot_sft import collect, drawing, read_rows, publish as plot
from sft_tensor_report import Prefix, ROLES
from train import fingerprint
try:
    from tests.test_nonzero_report import row
except ImportError:
    from test_nonzero_report import row


def moments(pairs):
    def vector(selected):
        d = [v-r for r, v in selected]
        return [len(d), sum(d), sum(r*r for r,_ in selected),
                sum(r*e for (r,_),e in zip(selected,d)), sum(e*e for e in d)]
    return [vector(pairs), vector([p for p in pairs if p[0]])]


def fixture(root):
    run = root / "bf16"
    spec = dict(scheme="bf16", task="sft", steps=4, seed=42, seq_len=8, model_config={},
                train_sha256="train", valid_sha256="valid")
    marker = run / "checkpoints" / "step-00000004-0123456789ab"
    marker.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(spec))
    (marker / "shard.pt").write_bytes(b"x")
    (marker / "committed.json").write_text(json.dumps(dict(version=1, run_hash=fingerprint(spec),
                                                           step=4, files={"shard.pt": 1})))
    replay = run / "shadow" / "mxfp8_train"
    write_step(replay, 1, [row([(1,4)])])  # No new tensor moments in this historical step.
    for step, pairs in [(2, [(1, 0), (0, 2)]), (4, [(3, 6), (0, 0)])]:
        rows = []
        for mod in ("q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"):
            is_expert = mod in ("up_proj","gate_proj","down_proj")
            for direction in ROLES:
                points = []
                for layer in (0, 7):
                    pts = [(x, x if layer==0 else y) for x,y in pairs]
                    points.append(dict(layer=layer, expert=2 if is_expert else None,
                                       moments=[moments([(2, 1)]), moments([(4, 4)]), moments(pts)]))
                combined = [(x,x) for x,_ in pairs] + pairs
                base = row(combined, direction=direction)
                base["module"] = mod
                base["tensor_points"] = points
                for col,pop in (("point_bias",0),("nonzero_point_bias",1)):
                    base[col] = [dict(layer=p["layer"],expert=p["expert"],
                                      n=p["moments"][2][pop][0], error_sum=p["moments"][2][pop][1])
                                 for p in points]
                rows.append(base)
        write_step(replay, step, rows, metadata={"tensor_moments_version":1})
    return publish(root)[0]


class TensorReportTests(TestCase):
    def test_workbook_and_gallery(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            src = fixture(path)
            book = load_workbook(src, read_only=True, data_only=True)
            try:
                final = list(read_rows(book, "张量指标_汇总"))
                self.assertEqual({r["张量组件"] for r in final}, {"A","W","Y","dY","dA/dX","dW"})
                self.assertEqual({r["模块族"] for r in final}, {"全部","q_proj","k_proj","v_proj",
                                                              "o_proj","up_proj","gate_proj","down_proj"})
                def pick(pop):
                    return next(r for r in final if r["层号"]==7 and r["专家号"] is None
                                and r["模块族"]=="up_proj" and r["张量组件"]=="dW" and r["样本范围"]==pop)
                r = pick("全部坐标")
                self.assertEqual((r["首次覆盖步"],r["负值步数"],r["有效步数"],r["累计坐标数"]),(2,1,2,4))
                self.assertEqual(r["样本加权累计E[Δ]"], 1)
                self.assertAlmostEqual(r["累计β"], .8)
                self.assertAlmostEqual(r["累计正交误差"], .4)
                self.assertAlmostEqual(r["累计总误差"], 1.4)
                self.assertEqual(pick("BF16参考值非零")["累计正交误差"], 0)
                self.assertEqual(pick("BF16参考值非零")["累计坐标数"], 2)
                cross = next(r for r in final if r["层号"]==7 and r["专家号"]==2 and r["模块族"]=="up_proj"
                             and r["张量组件"]=="A" and r["GEMM"]=="跨用途合并" and r["样本范围"]=="全部坐标")
                self.assertEqual(cross["累计坐标数"], 4)
                panels = collect(book)[42,"BF16 共同输入回放","层 7 · up_proj · 张量 dW","反向dW","全部坐标","tensor"]
                svg = ET.fromstring(drawing("test","seed 42","test",panels,"tensor"))
                groups = svg.findall('.//{*}g[@class="panel"]')
                self.assertEqual(len(groups),4)
                self.assertTrue(all(g.find('.//{*}polyline[@stroke-opacity="0"]') is not None for g in groups))
                self.assertEqual(groups[1].attrib["data-ref"],"0")
            finally:
                book.close()
            plot(path, path/"gallery", components=False)
            page = (path/"gallery"/"index.html").read_text()
            for literal in ('id="tensor-overview"', 'name="role"', 'data-role="dA/dX"', '累计正交误差'):
                self.assertIn(literal, page)

    def test_zero_energy_and_sign_cancellation(self):
        state = Prefix()
        self.assertEqual(state.update(1, (1,2.,0.,0.,4.))[2:], (2.,None,None,None))
        state.update(2, (1,-1.,1.,-1.,1.))
        state.update(3, (1,1.,1.,1.,1.))
        # Zero-energy step still contributes to E[delta]. Both valid steps are purely parallel.
        self.assertEqual(state.final(), (1,3,3,2/3,0.,1,2,.5,0.,1.))
        with self.assertRaises(ValueError):
            Prefix().update(1, (1,0.,1.,5.,1.))

