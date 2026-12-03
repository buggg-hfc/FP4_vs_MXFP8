import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from openpyxl import Workbook, load_workbook
from diagnostic_report import ALL_PAIRS, NONZERO, publish
from diagnostic_stats import SIGN_CLASSES, finish_stats, legacy_nonzero, merge_stats
from diagnostic_store import write_step
from plot_sft import collect, publish as plot, POINT_METRICS
from train import fingerprint


def reference_stats(pairs):
    """Independent sufficient statistics for the exactly representable fixtures below."""
    r = [x for x, _ in pairs]
    y = [x for _, x in pairs]
    delta = [b-a for a,b in pairs]
    n = len(pairs)
    raw = dict(n=n, error_sum=sum(delta), abs_error_sum=sum(map(abs,delta)),
               abs_relative_sum=sum(abs((b-a)/a) for a,b in pairs if a),
               ulp_sum=sum(abs(b-a)/max(2.**-133, 2.**(math.frexp(a)[1]-8) if a else 0.) for a,b in pairs),
               ref_nonzero_count=sum(x!=0 for x in r), ref_zero_count=r.count(0),
               ref_zero_est_nonzero_count=sum(a==0 and b!=0 for a,b in pairs))
    for name, values in (("ref",r),("est",y)):
        mean = sum(values)/n if n else 0.
        raw["mean_"+name] = mean
        raw["m2_"+name] = sum((x-mean)**2 for x in values)
    counts=dict.fromkeys(SIGN_CLASSES,0)
    for a,b in pairs:
        if a:
            if not b: tag="zeroed"
            elif a*b<0: tag="sign_flip"
            elif abs(b)<abs(a): tag="same_direction_shrink"
            elif abs(b)>abs(a): tag="same_direction_expand"
            else: tag="same_direction_equal"
            counts[tag]+=1
    raw.update({k+"_count":v for k,v in counts.items()})
    return raw


def row(pairs, modern=True, band="all", direction="wgrad"):
    base = reference_stats(pairs)
    keep = reference_stats([(r,e) for r,e in pairs if r!=0])
    def points(raw):
        return [dict(layer=7,expert=2,n=raw["n"],error_sum=raw["error_sum"])] if raw["n"] else []
    result = dict(module="up_proj",operation=direction,band=band,population=len(pairs),calls=1,raw=base)
    if band=="all":
        result["point_bias"]=points(base)
    if modern:
        result["nonzero_raw"]=keep
        if band=="all":
            result["nonzero_point_bias"]=points(keep)
    return result


class NonzeroReportTests(unittest.TestCase):
    def test_legacy_known_and_unknown(self):
        pairs=[(-2.,0.), (0.,0.), (2.,-1.), (1.,1.)]
        raw=legacy_nonzero(reference_stats(pairs))
        expected=reference_stats([p for p in pairs if p[0]])
        for k,v in expected.items():
            self.assertAlmostEqual(raw[k],v)
        bad=legacy_nonzero(reference_stats([(0.,9.),(1.,0.)]))
        pooled=finish_stats(merge_stats(raw,bad))
        self.assertEqual(pooled["n"],4)
        self.assertIsNone(pooled["signed_mean"])
        self.assertIsNone(pooled["variance_retention"])
        self.assertIsNone(pooled["ulp_mean"])
        self.assertIsNone(pooled["mae"])
        self.assertAlmostEqual(pooled["relative_mae"],(expected["abs_relative_sum"]+1)/4)
        self.assertEqual(legacy_nonzero(reference_stats([(0.,3.)]))["n"],0)

    def test_old_workbooks_keep_two_metrics(self):
        wb=Workbook()
        sheet=wb.active
        sheet.title="定点偏差_跨步"
        sheet.append(["运行","训练格式","种子","更新步","统计粒度","模块族","GEMM","本步E[Δ]",
                      "Σ逐步E[Δ]","样本加权累计E[Δ]"])
        sheet.append(["bf16/shadow/hif4_thr_3mm","bf16",42,1,"跨层模块族","up_proj","反向dW",2,99,2])
        groups=collect(wb,True)
        key,=groups.keys()
        self.assertEqual(key[-2],ALL_PAIRS)
        self.assertEqual(set(groups[key]),set(POINT_METRICS))
        wb.close()

    def test_old_workbook_reads_existing_band_prefix(self):
        wb = Workbook()
        sheet = wb.active
        sheet.title = "偏差_累积"
        columns = ["运行","种子","训练格式","更新步","汇总层级","模块族","GEMM","幅值百分位","累计E[Δ]"]
        sheet.append(columns)
        name = "bf16/shadow/hif4_thr_3mm"
        for step, value in ((1,-2), (20,0.25), (40,None)):
            sheet.append([name,42,"bf16",step,"总体","全部","前向+dX","0-10%",value])
            sheet.append([name,42,"bf16",step,"总体","全部","全部","全部",11])
        old = wb.create_sheet("小值分段_逐步")
        old.append(columns[:-1]+["逐步E[Δ]", "绝对误差均值"])
        old.append([name,42,"bf16",20,"总体","全部","前向+dX","0-10%",999,999])
        groups = collect(wb, False)
        keys = [key for key in groups if key[-1]=="band"]
        self.assertEqual({k[3] for k in keys}, {"前向+dX", "前向+dX+dW"})
        panels = groups[next(k for k in keys if k[3]=="前向+dX")]
        self.assertEqual(set(groups[next(k for k in keys if k[3]=="前向+dX+dW")]), {"累计E[Δ] · 整体（全幅值）"})
        self.assertEqual(set(panels), {"累计E[Δ] · 0-10%"})
        curve, = panels["累计E[Δ] · 0-10%"].values()
        self.assertEqual(curve, {1:-2, 20:0.25, 40:None})
        wb.close()

    def test_journal_workbook_and_gallery(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/"bf16"
            spec=dict(scheme="bf16",task="sft",steps=3,seed=42,seq_len=8,model_config={},
                      train_sha256="train",valid_sha256="valid")
            marker=run/"checkpoints"/"step-00000003-0123456789ab"
            marker.mkdir(parents=True)
            (run/"run.json").write_text(json.dumps(spec))
            (marker/"shard.pt").write_bytes(b"x")
            (marker/"committed.json").write_text(json.dumps(dict(version=1,run_hash=fingerprint(spec),
                                                                  step=3,files={"shard.pt":1})))
            replay=run/"shadow"/"hif4_thr_3mm"
            first=[(-0.,8.),(1.,0.),(2.,3.)]
            for step,pairs in enumerate((first, [(0.,2.)], [(1.,4.)]),1):
                write_step(replay,step,[row(pairs),row(pairs,direction="fwd"),
                                        row(pairs[:1],band="0-10",direction="fwd"),
                                        row(pairs,band="10-30",direction="dgrad")])
            other=run/"shadow"/"mxfp8_train"
            write_step(other,1,[row(first,modern=False)])
            write_step(other,3,[row([(1.,4.)])])
            xlsx,_=publish(root)
            book=load_workbook(xlsx,read_only=True,data_only=True)
            try:
                def records(name):
                    it=iter(book[name].values)
                    heads=next(it)
                    return [dict(zip(heads,values)) for values in it]
                data=records("定点偏差_跨步")
                filtered=[r for r in data if r["运行"].endswith("hif4_thr_3mm") and r["样本范围"]==NONZERO and
                          r["统计粒度"]=="单层单专家" and r["GEMM"]=="反向dW"]
                self.assertEqual([r["本步E[Δ]"] for r in filtered], [0.,None,3.])
                self.assertEqual([r["样本加权累计E[Δ]"] for r in filtered], [0.,None,1.])
                self.assertEqual(filtered[-1]["累计采样数"],3)
                old=next(r for r in data if r["运行"].endswith("mxfp8_train") and r["更新步"]==3 and
                         r["统计粒度"]=="单层单专家" and r["样本范围"]==NONZERO)
                self.assertEqual(old["本步E[Δ]"],3.)
                self.assertIsNone(old["样本加权累计E[Δ]"])
                assert "Σ逐步E[Δ]" not in filtered[-1]
                summary=[r for r in records("GEMM分类_逐步") if r["汇总层级"]=="模块族×方向" and
                         r["GEMM"]=="反向dW" and r["更新步"]==1 and r["运行"].endswith("hif4_thr_3mm")]
                self.assertEqual({r["样本范围"] for r in summary},{ALL_PAIRS,NONZERO})
                nz=next(r for r in summary if r["样本范围"]==NONZERO)
                self.assertEqual((nz["采样坐标"],nz["绝对误差均值"],nz["方差留存率"],nz["清零数"]),(2,1.,9.,1))
                self.assertNotIn("小值分段_逐步", book.sheetnames)
                bands = [r for r in records("小值分段_累积") if r["汇总层级"] == "总体"]
                def band_row(step, percentile, population):
                    return next(r for r in bands if r["更新步"] == step and r["幅值百分位"] == percentile
                                and r["样本范围"] == population)
                empty = band_row(1, "0-10%", NONZERO)
                self.assertIsNone(empty["累计E[Δ]"])
                self.assertEqual(empty["累计坐标数"], 0)
                self.assertNotIn("逐步E[Δ]", empty)
                self.assertNotIn("绝对误差均值", empty)
                self.assertAlmostEqual(band_row(3, "10-30%", ALL_PAIRS)["累计E[Δ]"], 13/5)
                self.assertEqual(band_row(3, "10-30%", NONZERO)["累计E[Δ]"], 1.)
                groups=collect(book,True,True)
                for key,panels in groups.items():
                    if key[-1]=="point":
                        self.assertEqual(set(panels),set(POINT_METRICS))
                    elif key[-1]=="band":
                        self.assertTrue(all(name.startswith("累计E[Δ] · ") for name in panels))
                for pop, value in ((ALL_PAIRS, 13/5), (NONZERO, 1.)):
                    key = (42, "BF16 共同输入回放", "up_proj", "反向dX", pop, "band")
                    curve, = groups[key]["累计E[Δ] · 10-30%"].values()
                    self.assertAlmostEqual(curve[3], value)
            finally:
                book.close()
            gallery=root/"gallery"
            plot(root,gallery,True,True)
            html=(gallery/"index.html").read_text()
            self.assertIn('name="population"',html)
            self.assertIn('id="overview"',html)
            self.assertIn('data-scheme="HiF4 3MM"',html)
            self.assertIn('data-population="BF16参考值非零"',html)
            self.assertNotIn("Σ逐步",html)
            for svg in gallery.glob("*.svg"):
                ET.parse(svg)
