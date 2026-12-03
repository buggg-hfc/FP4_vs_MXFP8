"""Stream committed native OLMoE diagnostics into Chinese Excel and HTML reports."""
import argparse
import csv
from collections import defaultdict, deque
from contextlib import ExitStack
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile

from report import records
from train import complete_checkpoints, fingerprint


IDENTITY = ("运行", "种子", "训练格式", "更新步")
DIMS = ("汇总层级", "模块族", "GEMM")
COVERAGE = ("调用数", "采样坐标", "调用输出坐标总数")
ERRORS = ("ULP均值", "相对绝对误差均值", "绝对误差均值", "方差留存率", "本步采样坐标平均Δ")
SIGNS = ("同号缩小", "同号相等", "同号放大", "清零", "翻号")
SIGN_FIELDS = ("BF16非零数", "BF16零值数", "零变非零数") + tuple(
    v for name in SIGNS for v in (name + "数", name + "率"))
ERROR_KEYS = ("ulp_mean", "relative_mae", "mae", "variance_retention", "signed_mean")
OP = {"fwd": "前向", "dgrad": "反向dX", "wgrad": "反向dW"}
SCOPE = {"overall": "总体", "module": "模块族", "operation": "方向", "module_operation": "模块族×方向"}
DETAIL_DIMS = ("层编号", "专家编号", "投影位置", "GEMM")
TABLES = {
    "口径": ("项目", "说明"),
    "运行覆盖": ("运行", "种子", "训练格式", "已提交更新步", "训练日志步数", "算子采样步数", "KL探针步数",
                   "成功配对KL步数", "最近验证步", "最早可观测算子步", "实际算子首步", "实际算子末步",
                   "旧前缀未观测", "实时进度", "采样层编号", "采样专家编号", "每调用坐标数上限",
                   "训练集SHA256", "验证集SHA256", "诊断配置", "新增详细指标"),
    "训练_逐步": IDENTITY + ("本步token", "累计训练token", "训练CE", "训练PPL", "训练总损失", "路由辅助损失",
                              "路由Z损失", "学习率", "token每秒"),
    "验证_逐步": IDENTITY + ("推理格式", "验证token", "验证CE", "验证PPL"),
    "误差_逐步": IDENTITY + DIMS + COVERAGE + ERRORS,
    "符号_逐步": IDENTITY + DIMS + COVERAGE + SIGN_FIELDS,
    "GEMM分类_逐步": IDENTITY + DIMS + COVERAGE + ERRORS + SIGN_FIELDS,
    "小值分段_逐步": IDENTITY + DIMS + ("幅值百分位",) + COVERAGE + ERRORS + SIGN_FIELDS,
    "SFT坐标偏差_累积": IDENTITY + DIMS + ("幅值百分位", "累计采样步数", "累计坐标数", "累计误差和", "跨步采样坐标平均Δ"),
    "dW分段_逐步": IDENTITY + DETAIL_DIMS + ("幅值百分位", "调用数", "采样坐标", "调用输出坐标总数",
                                                   "有符号误差和", "有符号误差均值"),
    "dW分段_累计": IDENTITY + DETAIL_DIMS + ("幅值百分位", "累计有效采样步数", "累计采样坐标",
                                                   "累计有符号误差和", "累计有符号误差均值"),
    "张量指标_逐步": IDENTITY + DETAIL_DIMS + ("rank", "microbatch", "完整输出shape", "完整输出元素数",
                                                     "信号保留系数alpha", "正交相对L2误差", "状态"),
    "张量指标_累计": IDENTITY + DETAIL_DIMS + ("累计有效采样步数", "累计有效张量数",
                                                     "按步平均alpha", "按步平均正交相对L2误差"),
    "KL_逐步": IDENTITY + ("基线运行", "层级或权重族", "权重直方图KL", "下一个token KL", "采样权重数",
                            "该组权重总数", "完整词表预测位置数", "状态"),
}
NOTES = {
    "步和覆盖": "一个更新步对应一次优化器更新。本报告截到各运行最新完整 checkpoint。覆盖表标明上限，保存在其后的实时日志待提交后才纳入。",
    "逐步训练": "训练 CE 是所有 rank 与累积 microbatch 的预测 token 加权交叉熵，PPL=exp(CE)。总损失另计训练配置中的加权 router aux 与 Z 损失。验证 CE/PPL 来自单独的固定验证 token。",
    "算子基线": "每个格式沿自身权重、输入和路由训练。在采样更新的第一个 microbatch，各 rank 对同一局部 BF16 操作数比较候选与 BF16 GEMM 的输出（最终 BF16 输出取整前）。Δ=候选−BF16，反向在梯度通信、裁剪、AdamW 前。",
    "算子覆盖": "q/k/v/o 与专家 up/gate/down 依模块族汇总，层和专家在各模块族内合并。调用数含各 rank 的实际采样调用。坐标均值按入样元素计权；同一 rank、模块、方向和输出形状使用固定入样坐标。覆盖表给出监测的层、专家和每调用坐标上限。",
    "误差": "ULP 以 BF16 参考值的间距为单位；相对绝对误差仅在参考非零时取 |Δ|/|参考|。方差留存率为合并坐标后的候选与 BF16 方差之比。分母为零时相应单元格留空。",
    "符号": "五类互斥，百分比以 BF16 非零坐标为分母，0.01 表示 1%。BF16 零值和零变非零另外列计数。",
    "小值": "每次 GEMM 的入样坐标先按 |BF16参考| 排序，再划分互斥百分位。按坐标合并前向和 dX；该表和累计表的分段均仅涵盖前向、dX。分段表的调用输出坐标总数为分段前的母体大小。",
    "dW 主指标 · 逐坐标时间和": "S_t[i,j]=Σ_s(dW_候选,s[i,j]−dW_BF16,s[i,j])。每个 rank、格式、层、专家和投影独立保存完整 dW 误差和矩阵，直接计算该 S_t 的空间均值、最小值、最大值、RMS 和总体标准差。运行 temporal_report.py 可查看这些矩阵的统计或导出矩阵。",
    "逐坐标时间均值": "M_t=S_t/N_t 单独提供，N_t 为每个坐标有效观测次数。前向和 dX 同样保留逐坐标 S、N。BF16 自比误差处处为零，记录各次输出的覆盖和形状，四个 shadow 与独立低精度运行保存实际累计阵列。",
    "SFT坐标偏差": "坐标偏差、dW 分段与参考分段列沿用 SFT v2 的采样空间统计。跨步采样坐标平均Δ 等于所有入样误差之和除以所有入样坐标数。逐坐标时间累计使用独立张量文件。",
    "影子轨迹": "bf16/shadow/<格式> 表示在同一 BF16 局部操作数上回放该候选的 GEMM。模型级 CE、PPL、权重直方图和 next-token KL 归属于各自独立训练轨迹。",
    "详细分组": "新增四张详细表按层编号、专家编号、投影位置与计算方向保留明细。注意力投影专家编号记为非专家。自身轨迹与 bf16/shadow/<候选> 共同输入回放独立统计。旧版本记录未采集这些明细，不能事后补算。",
    "dW分段": "SFT v2 的 dW 分段表展示入样坐标的有符号偏差。每个局部 GEMM 的入样参考绝对值按稳定排序划分 0–10%、10–30%、30–50%、50–70%、70–100% 的互斥元素数量百分位，另列全部。跨 rank 合并各段误差和与样本数，跨步继续累计，累计均值=误差总和/样本总数。零均值仍可能正负抵消。",
    "完整张量": "alpha=<候选,参考>/||参考||²，正交相对L2=||候选-alpha*参考||/||参考||。范数为不减均值的 Frobenius 范数，选中 GEMM 的所有输出元素参与，不受每调用采样坐标上限限制。完整输出在设备上分块 FP64 归约，原始张量不落盘。",
    "张量累计": "每个 rank 的每次完整 GEMM 输出独立计算。分组当步先对有效张量的 alpha 和已开方的正交相对L2取等权平均，再跨有效采样步等权平均。不会把不同张量拼接后重算。未观测与参考能量为零分别标注，均不计入有效平均。",
    "KL基线": "同 seed、训练配置、数据和更新步的 BF16 训练+推理模型与候选模型（各用自身格式推理）配对，方向 KL(BF16 || 候选)。这项比较同时包含不同权重和推理格式的影响。",
    "两种KL": "W 使用共用的有符号对数直方图箱、独立零箱及 0.5 加性平滑，按覆盖的实际参数规模汇总。下一个 token 的 KL 对固定验证位置比较完整词表分布，按位置平均。表内分别列实际样本量。",
}


def dimensions(module, operation):
    scope = ("module_operation" if module and operation else "module" if module else
             "operation" if operation else "overall")
    return SCOPE[scope], module or "全部", OP.get(operation, "全部")


def groups_for(rows):
    from diagnostic_reduce import merge_stats
    groups = {}
    for row in rows:
        module, operation, band = row["module"], row["operation"], row["band"]
        if operation not in OP or (operation == "wgrad" and band != "all"):
            raise ValueError(f"未知或不支持的 GEMM 分段 {operation}/{band}")
        for m, op in ((None, None), (module, None), (None, operation), (module, operation)):
            key = (m, op, band)
            raw, calls, population = groups.get(key, (None, 0, 0))
            groups[key] = (merge_stats(raw, row["raw"]), calls + row["calls"], population + row["population"])
    return groups


def record_operators(run, spec, bound, add):
    from diagnostic_reduce import finish_stats, SIGN_CLASSES
    from diagnostic_store import CumulativeBias, read_steps
    from diagnostic_detail import DetailCumulative, tensor_metrics
    prefix = CumulativeBias()
    detail_prefix = DetailCumulative()
    band_prefix = defaultdict(CumulativeBias)
    sampled_steps, first, last = 0, None, None
    for entry in read_steps(run, through_step=bound):
        step, rows = entry["step"], entry["rows"]
        if not rows:
            continue
        meta = entry["metadata"]
        if meta.get("scheme", spec["scheme"]) != spec["scheme"] or meta.get("microbatch", 0) != 0:
            raise ValueError(f"{run} 第 {step} 步诊断元数据与运行不符")
        first, last = first or step, step
        sampled_steps += 1
        dw_rows, tensor_rows = entry.get("dw_rows", []), entry.get("tensor_rows", [])
        if dw_rows or tensor_rows:
            detail_prefix.update(step, dw_rows, tensor_rows)
            def detail_dims(row):
                return row["layer"], "非专家" if row["expert"] is None else row["expert"], row["module"], OP[row["operation"]]
            for row in dw_rows:
                n = row["n"]
                band = "全部" if row["band"] == "all" else row["band"] + "%"
                add("dW分段_逐步", step, detail_dims(row) + (band, row["calls"], n, row["population"],
                                                            row["error_sum"], row["error_sum"] / n if n else None))
            statuses = {"ok": "已采集", "not_observed": "未观测", "zero_reference_energy": "参考能量为零"}
            for row in tensor_rows:
                alpha, orth, status = tensor_metrics(row["raw"])
                shape = "×".join(map(str, row["shape"])) if row["shape"] else None
                add("张量指标_逐步", step, detail_dims(row) + (row["rank"], row["microbatch"], shape,
                                                            row["raw"]["n"], alpha, orth, statuses[status]))
            for row in detail_prefix.dw_rows():
                band = "全部" if row["band"] == "all" else row["band"] + "%"
                add("dW分段_累计", step, detail_dims(row) + (band, row["sampled_steps"], row["n"],
                                                            row["error_sum"], row["signed_mean"]))
            for row in detail_prefix.tensor_rows():
                add("张量指标_累计", step, detail_dims(row) + (row["valid_steps"], row["valid_tensors"],
                                                            row["alpha_mean"], row["orthogonal_relative_l2_mean"]))
        prefix.update(step, rows)
        for (m, op, band), (raw, calls, population) in groups_for(rows).items():
            result = finish_stats(raw)
            dims = dimensions(m, op)
            c = (calls, result["n"], population)
            err = tuple(result[k] for k in ERROR_KEYS)
            sign = (result["ref_nonzero_count"], result["ref_zero_count"], result["ref_zero_est_nonzero_count"])
            sign += tuple(result[f"{key}_{suffix}"] for key in SIGN_CLASSES for suffix in ("count", "rate"))
            if band == "all":
                if op is None:
                    add("误差_逐步", step, dims + c + err)
                    add("符号_逐步", step, dims + c + sign)
                else:
                    add("GEMM分类_逐步", step, dims + c + err + sign)
            else:
                if op is None:
                    dims = dims[:2] + ("前向+dX",)
                add("小值分段_逐步", step, dims + (band + "%",) + c + err + sign)
        bands = defaultdict(list)
        for row in rows:
            if row["band"] != "all":
                bands[row["band"]].append({**row, "band": "all"})
        def emit_cumulative(record, band):
            dims = dimensions(record["module"], record["operation"])
            if band != "全部" and record["operation"] is None:
                dims = dims[:2] + ("前向+dX",)
            add("SFT坐标偏差_累积", step, dims + (band, record["sampled_steps"], record["n"],
                                        record["error_sum"], record["mean_bias"]))
        for band, band_rows in bands.items():
            band_prefix[band].update(step, band_rows)
            for row in band_prefix[band].rows():
                emit_cumulative(row, band + "%")
        for row in prefix.rows():
            emit_cumulative(row, "全部")
    return sampled_steps, first, last


def record_losses(run, spec, bound, add):
    count, last, deferred = 0, 0, None
    for row in records(run / "metrics.jsonl"):
        step = row["step"]
        if step > bound:
            deferred = step
            break
        if step <= last or row["train_scheme"] != spec["scheme"]:
            raise ValueError(f"{run}/metrics.jsonl 更新步重复、乱序或训练格式有误")
        ce, aux, z = row["mean_ce"], row.get("router_aux_loss"), row.get("router_z_loss")
        if not math.isfinite(ce):
            raise ValueError(f"{run} 非有限训练 CE，步 {step}")
        aux_coef = spec["model_config"].get("router_aux_loss_coef")
        z_coef = spec.get("router_z_loss_coef", 0.)
        total = row.get("loss")
        if total is None and aux_coef is not None and aux is not None and (not z_coef or z is not None):
            total = ce + aux_coef * aux + z_coef * (z or 0.)
        add("训练_逐步", step, (row.get("tokens"), row.get("total_tokens"), ce, math.exp(ce) if ce < 709.78 else None,
                               total, aux, z, row.get("lr"), row.get("tokens_per_second")))
        count += 1
        last = step
    last_eval, seen = 0, {}
    for row in records(run / "evaluation.jsonl"):
        step, fmt = row["step"], row["eval_scheme"]
        if step > bound:
            break
        if row["train_scheme"] != spec["scheme"] or row["valid_sha256"] != spec["valid_sha256"]:
            raise ValueError(f"{run}/evaluation.jsonl 验证集或模型不符")
        if step < last_eval:
            raise ValueError(f"{run}/evaluation.jsonl 更新步乱序")
        if step != last_eval:
            seen = {}
        values = (fmt, row["valid_tokens"], row["mean_ce"], row["ppl"])
        if fmt not in seen:
            add("验证_逐步", step, values)
        elif values != seen[fmt]:
            raise ValueError(f"{run}/evaluation.jsonl 同步同格式验证记录不一致")
        seen[fmt] = values
        last_eval = step
    return count, last_eval, deferred


def record_kl(run, spec, bound, baselines, add):
    from diagnostic_kl import compare_probes, probe_path, valid_probe
    seen = matched = 0
    for probe in sorted((run / "diagnostic_kl").glob("step-*.npz")):
        match = re.fullmatch(r"step-(\d{8,})\.npz", probe.name)
        if not match:
            continue
        step = int(match[1])
        if step > bound:
            continue
        if not valid_probe(run, step, spec):
            raise ValueError(f"KL 探针损坏或与运行配置不符 {probe}")
        seen += 1
        reason = ""
        if not baselines:
            reason = "缺少同条件 BF16 运行"
        elif len(baselines) > 1:
            reason = "同条件 BF16 运行有多个"
        else:
            ref, ref_bound = baselines[0]
            path = probe_path(ref, step)
            if step > ref_bound or not path.is_file():
                reason = "缺少同一步已提交 BF16 探针"
            else:
                for row in compare_probes(path, probe):
                    if row["train_scheme"] != spec["scheme"] or row["step"] != step:
                        raise ValueError(f"{probe} KL 探针与运行身份不符")
                    scope = "总体" if row["scope"] == "overall" else row["scope"]
                    add("KL_逐步", step, (ref.name, scope, row["weight_hist_kl"], row["next_token_kl"],
                                         row["sampled_weights"], row["total_weights"], row["positions"], "已匹配"))
                matched += 1
        if reason:
            refname = baselines[0][0].name if len(baselines) == 1 else None
            add("KL_逐步", step, (refname, "总体", None, None, None, None, None, reason))
    return seen, matched


class Tables:
    def __init__(self, csv_stream):
        from openpyxl import Workbook
        self.book = Workbook(write_only=True)
        self.sheets = {}
        self.counts = defaultdict(int)
        self.preview = defaultdict(lambda: defaultdict(lambda: deque(maxlen=12)))
        self.details = defaultdict(dict)
        self.csv = csv.writer(csv_stream) if csv_stream else None
        if self.csv:
            self.csv.writerow(TABLES["误差_逐步"])
        for tab in TABLES:
            self.new_sheet(tab, 1)

    def new_sheet(self, name, number):
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
        sheet = self.book.create_sheet(name if number == 1 else f"{name}_{number}")
        sheet.freeze_panes = "A2" if name == "口径" else "E2"
        header = []
        for i, label in enumerate(TABLES[name], 1):
            size = (90 if label == "说明" else 30 if label in ("运行", "训练格式", "基线运行") else max(13, 2*len(label)+2))
            sheet.column_dimensions[get_column_letter(i)].width = size
            cell = WriteOnlyCell(sheet, value=label)
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill(patternType="solid", fgColor="24516B")
            header.append(cell)
        sheet.append(header)
        self.sheets[name] = sheet

    def append(self, name, row):
        from openpyxl.cell import WriteOnlyCell
        if len(TABLES[name]) != len(row):
            raise ValueError(f"{name} 行宽不符")
        n = self.counts[name]
        if n and n % 1_048_575 == 0:
            self.new_sheet(name, n // 1_048_575 + 1)
        sheet = self.sheets[name]
        # User-controlled names must render as text even if they start with '='.
        cells = []
        for x in row:
            if isinstance(x, str) and x.startswith("="):
                cell = WriteOnlyCell(sheet, value=x)
                cell.data_type = "s"
                cells.append(cell)
            else:
                cells.append(x)
        sheet.append(cells)
        self.counts[name] += 1
        if name == "误差_逐步" and row[4] == "总体" and self.csv:
            self.csv.writerow(row)
        # The HTML shows recent per-run observations; Excel keeps all sampled groups.
        summary = True
        if name in ("误差_逐步", "符号_逐步"):
            summary = row[4] == "总体"
        elif name == "SFT坐标偏差_累积":
            summary = row[4] == "总体" and row[7] == "全部"
        elif name == "GEMM分类_逐步":
            summary = row[4] == "方向"
        elif name == "小值分段_逐步":
            summary = row[4] == "总体"
        elif name == "KL_逐步":
            summary = row[5] == "总体"
        elif name in ("dW分段_逐步", "dW分段_累计", "张量指标_逐步", "张量指标_累计"):
            summary = False
        if summary:
            self.preview[name][row[0]].append(row)
        else:
            step, values = self.details[name].get(row[0], (None, None))
            if step != row[3]:
                values = []
                self.details[name][row[0]] = row[3], values
            values.append(row)

    def write_html(self, path):
        def fmt(v):
            if v is None:
                return "—"
            if isinstance(v, float):
                return f"{v:.8g}"
            return html.escape(str(v))
        with path.open("w", encoding="utf-8") as out:
            out.write('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                      '<meta name="viewport" content="width=device-width,initial-scale=1">'
                      '<title>OLMoE 训练诊断</title><style>body{font:15px system-ui,sans-serif;color:#152d37;'
                      'margin:2rem}section{overflow:auto}table{border-collapse:collapse;font-variant-numeric:'
                      'tabular-nums;font-size:.9rem}th,td{padding:.4rem .6rem;border-bottom:1px solid #d2dce0;'
                      'text-align:left;white-space:nowrap}th{background:#e9f1f3}a{color:#1f6175}nav a{'
                      'display:inline-block;margin-right:1rem}h2{margin-top:2rem}#s0 td{white-space:normal}</style>'
                      '<h1>OLMoE 训练诊断</h1><p>每次运行展示最多 12 行近期汇总，可展开最后一个采样步的模块与分段明细。'
                      '<a href="diagnostics.xlsx">下载完整 Excel</a></p><nav>')
            for i, name in enumerate(TABLES):
                out.write(f'<a href="#s{i}">{name}</a>')
            out.write('</nav>')
            for i, (name, cols) in enumerate(TABLES.items()):
                out.write(f'<section id="s{i}"><h2>{name}</h2>')
                if not self.counts[name]:
                    out.write('<p>尚无已提交观测。</p></section>')
                    continue
                out.write('<table><thead><tr>' + ''.join(f'<th>{fmt(x)}</th>' for x in cols) + '</tr></thead><tbody>')
                for rows in self.preview[name].values():
                    for row in rows:
                        out.write('<tr>' + ''.join(f'<td>{fmt(x)}</td>' for x in row) + '</tr>')
                out.write('</tbody></table>')
                if self.details[name]:
                    out.write('<details><summary>展开各运行最近采样步明细</summary><table><thead><tr>')
                    out.write(''.join(f'<th>{fmt(x)}</th>' for x in cols) + '</tr></thead><tbody>')
                    for _, detail in self.details[name].values():
                        for row in detail:
                            out.write('<tr>' + ''.join(f'<td>{fmt(x)}</td>' for x in row) + '</tr>')
                    out.write('</tbody></table></details>')
                out.write('</section>')
            out.write('</html>\n')


def report_shadow(run, spec, bound, tables):
    from train import SCHEMES
    for scheme in SCHEMES:
        if scheme == "bf16":
            continue
        folder = run / "shadow" / scheme
        if not folder.is_dir():
            continue
        label = f"{run.name}/shadow/{scheme}"
        def add(sheet, step, rest):
            tables.append(sheet, (label, spec["seed"], "bf16", step) + rest)
        record_operators(folder, {"scheme": scheme}, bound, add)


def publish(root, *, csv_dir=None):
    """Write diagnostics.xlsx/html and optionally diagnostics_overall.csv; no GPU is required."""
    from diagnostic_kl import protocol_signature
    root = Path(root)
    runs = []
    baselines = defaultdict(list)
    for folder in sorted(root.iterdir()):
        if not (folder / "run.json").is_file():
            continue
        spec = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        checkpoints = complete_checkpoints(folder / "checkpoints", fingerprint(spec))
        bound = checkpoints[0][0] if checkpoints else 0
        condition = protocol_signature(folder, spec)
        runs.append((folder, spec, bound, condition))
        if spec["scheme"] == "bf16":
            baselines[condition].append((folder, bound))
    with tempfile.TemporaryDirectory(prefix=".diagnostics-", dir=root) as tmp, ExitStack() as stack:
        tmp = Path(tmp)
        csv_file = None
        if csv_dir is not None:
            csv_dir = Path(csv_dir)
            csv_dir.mkdir(parents=True, exist_ok=True)
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".diagnostics-", dir=csv_dir)))
            csv_file = stack.enter_context((scratch / "diagnostics_overall.csv").open("w", encoding="utf-8-sig", newline=""))
        tables = Tables(csv_file)
        try:
            for k, v in NOTES.items():
                tables.append("口径", (k, v))
            if any(spec.get("task") == "sft" for _, spec, _, _ in runs):
                tables.append("口径", ("SFT监督范围", "SFT 的训练和验证 token 数、CE、PPL 均只覆盖回答和 EOS。"
                                     "本 SFT 配置用回答 CE 更新参数，总损失等于 CE。"
                                     "下一个 token KL 也只在固定的回答或 EOS 预测位置比较完整词表分布。"
                                     "算子前向诊断覆盖所选模块实际处理的输入，包含提示词；反向信号由监督损失产生。"))
                tables.append("口径", ("SFT共用BF16输入", "运行名 bf16/shadow/<候选格式> 表示在 BF16 训练轨迹上，"
                                     "对同一组局部操作数用该候选格式回放 GEMM。此行的训练格式为 BF16。"
                                     "以候选格式命名的独立训练运行，则给出该候选轨迹上的局部误差。"))
            for run, spec, bound, condition in runs:
                ident = run.name, spec["seed"], spec["scheme"]
                def add(tab, step, rest):
                    tables.append(tab, ident + (step,) + rest)
                count, last_eval, deferred = record_losses(run, spec, bound, add)
                samples, first, last = record_operators(run, spec, bound, add)
                if spec["scheme"] == "bf16" and (run / "shadow").is_dir():
                    report_shadow(run, spec, bound, tables)
                kl_n, kl_ok = record_kl(run, spec, bound, baselines[condition], add)
                sidefile = run / "diagnostic_config.json"
                side = json.loads(sidefile.read_text(encoding="utf-8")) if sidefile.is_file() else {}
                plan = side.get("diagnostics") or spec.get("diagnostics") or {}
                eligible = side.get("first_eligible_operator_update", 1 if plan.get("operator_interval") else None)
                old = f"1–{eligible-1}（未观测）" if eligible and eligible > 1 else None
                progress = f"从步 {deferred} 有日志待提交" if deferred else "仅显示已提交记录"
                tables.append("运行覆盖", ident + (bound, count, samples, kl_n, kl_ok, last_eval or None, eligible,
                              first, last, old, progress, ",".join(map(str, plan.get("layers", []))) or None,
                              ",".join(map(str, plan.get("experts", []))) or None, plan.get("max_elements_per_gemm"),
                              spec.get("train_sha256"), spec.get("valid_sha256"), json.dumps(plan, ensure_ascii=False),
                              "完整张量与dW分段" if plan.get("detail_groups") else "未采集（旧版或未启用）"))
            tables.book.save(tmp / "diagnostics.xlsx")
            tables.write_html(tmp / "diagnostics.html")
            if csv_file is not None:
                csv_file.close()
                os.replace(scratch / "diagnostics_overall.csv", csv_dir / "diagnostics_overall.csv")
            for name in ("diagnostics.xlsx", "diagnostics.html"):
                os.replace(tmp / name, root / name)
        finally:
            for sheet in tables.book.worksheets:
                if not sheet.closed:
                    sheet.close()
            tables.book.close()
    print(f"训练诊断报告已写入 {root / 'diagnostics.xlsx'} 和 {root / 'diagnostics.html'}")
    return root / "diagnostics.xlsx", root / "diagnostics.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--csv", action="store_true", help="同时导出总体逐步算子误差 CSV")
    args = parser.parse_args()
    publish(args.root, csv_dir=args.root if args.csv else None)
