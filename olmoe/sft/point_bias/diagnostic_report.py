"""Stream committed native OLMoE diagnostics into Chinese Excel and HTML reports."""
import argparse
import csv
from collections import defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass
import html
import json
import math
import os
from pathlib import Path
import re
import tempfile

import sft_tensor_report as tensor_report
from report import records
from train import complete_checkpoints, fingerprint


IDENTITY = ("运行", "种子", "训练格式", "更新步")
DIMS = ("汇总层级", "模块族", "GEMM")
COVERAGE = ("调用数", "采样坐标", "调用输出坐标总数")
ERRORS = ("ULP均值", "相对绝对误差均值", "绝对误差均值", "方差留存率", "逐步E[Δ]")
SIGNS = ("同号缩小", "同号相等", "同号放大", "清零", "翻号")
SIGN_FIELDS = ("BF16非零数", "BF16零值数", "零变非零数") + tuple(
    v for name in SIGNS for v in (name + "数", name + "率"))
ERROR_KEYS = ("ulp_mean", "relative_mae", "mae", "variance_retention", "signed_mean")
OP = {"fwd": "前向", "dgrad": "反向dX", "wgrad": "反向dW"}
SCOPE = {"overall": "总体", "module": "模块族", "operation": "方向", "module_operation": "模块族×方向"}
TABLES = {
    "口径": ("项目", "说明"),
    "运行覆盖": ("运行", "种子", "训练格式", "已提交更新步", "训练日志步数", "算子采样步数", "KL探针步数",
                   "成功配对KL步数", "最近验证步", "最早可观测算子步", "实际算子首步", "实际算子末步",
                   "旧前缀未观测", "实时进度", "采样层编号", "采样专家编号", "每调用坐标数上限",
                   "训练集SHA256", "验证集SHA256", "诊断配置", "对照协议SHA256"),
    "训练_逐步": IDENTITY + ("本步token", "累计训练token", "训练CE", "训练PPL", "训练总损失", "路由辅助损失",
                              "路由Z损失", "学习率", "token每秒"),
    "验证_逐步": IDENTITY + ("推理格式", "验证token", "验证CE", "验证PPL"),
    "误差_逐步": IDENTITY + DIMS + COVERAGE + ERRORS,
    "符号_逐步": IDENTITY + DIMS + COVERAGE + SIGN_FIELDS,
    "GEMM分类_逐步": IDENTITY + DIMS + COVERAGE + ERRORS + SIGN_FIELDS,
    "小值分段_逐步": IDENTITY + DIMS + ("幅值百分位",) + COVERAGE + ERRORS + SIGN_FIELDS,
    "偏差_累积": IDENTITY + DIMS + ("幅值百分位", "累计采样步数", "累计坐标数", "累计误差和", "累计E[Δ]"),
    "组件整体": IDENTITY + DIMS + ("有效采样步数", "累计坐标数") + ERRORS[:-1] + ("加权E[Δ]",) + SIGN_FIELDS + ("样本范围",),
    "定点偏差_跨步": IDENTITY + ("统计粒度", "层号", "专家号", "模块族", "GEMM", "本步采样数",
                               "本步E[Δ]", "样本加权累计E[Δ]", "有效采样步数", "累计采样数", "首次采样步"),
    "KL_逐步": IDENTITY + ("基线运行", "层级或权重族", "权重直方图KL", "下一个token KL", "采样权重数",
                            "该组权重总数", "完整词表预测位置数", "状态"),
}
TABLES["张量指标_逐步"] = IDENTITY + tensor_report.DIMS + tensor_report.STEP + tensor_report.FINAL
TABLES["张量指标_汇总"] = IDENTITY + tensor_report.DIMS + tensor_report.FINAL
TABLES["小值分段_累积"] = TABLES["偏差_累积"]
ALL_PAIRS = "全部坐标"
NONZERO = "BF16参考值非零"
for sheet in ("误差_逐步", "符号_逐步", "GEMM分类_逐步", "小值分段_逐步", "小值分段_累积", "偏差_累积", "定点偏差_跨步"):
    TABLES[sheet] += ("样本范围",)

NOTES = {
    "步和覆盖": "一个更新步对应一次优化器更新。本报告截到各运行最新完整 checkpoint。覆盖表标明上限，保存在其后的实时日志待提交后才纳入。",
    "逐步训练": "训练 CE 是所有 rank 与累积 microbatch 的预测 token 加权交叉熵，PPL=exp(CE)。总损失另计训练配置中的加权 router aux 与 Z 损失。验证 CE/PPL 来自单独的固定验证 token。",
    "算子基线": "每个格式沿自身权重、输入和路由训练。在采样更新的第一个 microbatch，各 rank 对同一局部 BF16 操作数比较候选与 BF16 GEMM 的输出（最终 BF16 输出取整前）。Δ=候选−BF16，反向在梯度通信、裁剪、AdamW 前。",
    "算子覆盖": "q/k/v/o 与专家 up/gate/down 依模块族汇总，层和专家在各模块族内合并。调用数含各 rank 的实际采样调用。坐标均值按入样元素计权；同一 rank、模块、方向和输出形状使用固定入样坐标。覆盖表给出监测的层、专家和每调用坐标上限。",
    "误差": "ULP 以 BF16 参考值的间距为单位；相对绝对误差仅在参考非零时取 |Δ|/|参考|。方差留存率为合并坐标后的候选与 BF16 方差之比。分母为零时相应单元格留空。",
    "符号": "五类互斥，百分比以 BF16 非零坐标为分母，0.01 表示 1%。BF16 零值和零变非零另外列计数。",
    "小值": "每次 GEMM 的入样坐标先按 |BF16参考| 排序，再划分互斥百分位。新版 SFT 回放按前向、dX、dW 分别分段。合并行的 GEMM 列标明实际采集的方向。SFT 小值分段仅展示该段截至当前步的累计误差和、累计坐标数及其比值。",
    "跨步": "E[Δ] 曲线按采样步累计。同一坐标观测在对应分组累计一次；空档步不插值。累计误差和 / 累计采样坐标数给出累计 E[Δ]。",
    "定点加权": "同一算子在第 t 步报告本步 E[Δ] 和截至 t 步的样本加权 E[Δ]。分子是各步有符号误差和，分母是各步符合样本范围的坐标数。无样本的定点留空。",
    "样本范围": "全部坐标与 BF16 参考值非零分别统计。先按原始 |参考值| 划分幅值段，再在段内排除正零与负零；候选为零的坐标保留。旧日志缺少可分离的误差和或方差时留空。调用数与母体大小沿用原始采样覆盖。",
    "定点采样范围": "层内合并专家只覆盖本步实际观测到的采样专家；专家行只覆盖指定专家。旧日志仅保留跨层模块族，层号留空。无采样的步跳过。定点表示同一算子，采样的是各步自己的输出坐标。",
    "KL基线": "同 seed、训练配置、数据和更新步的 BF16 训练+推理模型与候选模型（各用自身格式推理）配对，方向 KL(BF16 || 候选)。这项比较同时包含不同权重和推理格式的影响。",
    "两种KL": "W 使用共用的有符号对数直方图箱、独立零箱及 0.5 加性平滑，按覆盖的实际参数规模汇总。下一个 token 的 KL 对固定验证位置比较完整词表分布，按位置平均。表内分别列实际样本量。",
}


def dimensions(module, operation):
    scope = ("module_operation" if module and operation else "module" if module else
             "operation" if operation else "overall")
    return SCOPE[scope], module or "全部", OP.get(operation, "全部")


def groups_for(rows):
    from diagnostic_stats import merge_stats
    groups = {}
    for row in rows:
        module, operation, band = row["module"], row["operation"], row["band"]
        if operation not in OP:
            raise ValueError(f"未知或不支持的 GEMM 分段 {operation}/{band}")
        for m, op in ((None, None), (module, None), (None, operation), (module, operation)):
            key = (m, op, band)
            raw, calls, population = groups.get(key, (None, 0, 0))
            groups[key] = (merge_stats(raw, row["raw"]), calls + row["calls"], population + row["population"])
    return groups


@dataclass
class PointPrefix:
    first: int
    steps: int = 0
    count: int = 0
    complete: bool = True
    error_sum: float = 0.


def append_point_bias(rows, step, prefix, add):
    # One call per sampled update of one trajectory. A shadow trajectory has its own prefix.
    observations = {}
    unknown_history = set()
    missing_details = set()
    for row in rows:
        if row["band"] != "all":
            continue
        module, operation = row["module"], row["operation"]
        n, total = row["raw"]["n"], row["raw"]["error_sum"]
        observations["跨层模块族", None, None, module, operation] = n, total
        if row.get("unknown_point_history"):
            unknown_history.add((module, operation))
        if "point_bias" not in row:
            missing_details.add((module, operation))
            continue
        by_layer = defaultdict(list)
        point_count = 0
        seen = set()
        for point in row["point_bias"]:
            layer, expert = point["layer"], point["expert"]
            pn, ps = point["n"], point["error_sum"]
            is_ffn = module in ("up_proj", "gate_proj", "down_proj")
            if (type(layer) is not int or layer < 0 or (expert is not None and
                    (type(expert) is not int or expert < 0)) or (expert is not None) != is_ffn or
                    (layer, expert) in seen or type(pn) is not int or pn < 1 or not math.isfinite(ps)):
                raise ValueError(f"定点记录无效 step={step} {module}/{operation} {point}")
            seen.add((layer, expert))
            by_layer[layer].append((pn, ps))
            point_count += pn
            if expert is not None:
                observations["单层单专家", layer, expert, module, operation] = pn, ps
        if point_count != n:
            raise ValueError(f"定点记录与模块采样数不一致 step={step} {module}/{operation}")
        for layer, pairs in by_layer.items():
            observations["单层", layer, None, module, operation] = (
                sum(pn for pn, _ in pairs), math.fsum(ps for _, ps in pairs))
    # Write an empty observation for an already known point that is idle at this sample.
    # This breaks its plotted line without introducing a zero into the prefix.
    for key in dict.fromkeys((*prefix, *observations)):
        scope, layer, expert, module, operation = key
        detailed = scope != "跨层模块族"
        if detailed and (module, operation) in missing_details:
            # The historical log gives no count for this layer/expert in this update.
            add("定点偏差_跨步", step, (scope, layer, expert, module, OP[operation], *(None,) * 6))
            continue
        n, total = observations.get(key, (0, 0.))
        state = prefix.get(key)
        mean = None
        if n:
            mean = total / n if total is not None else None
            if state is None:
                state = prefix[key] = PointPrefix(step)
            state.steps += 1
            state.count += n
            if total is None:
                state.complete = False
            else:
                state.error_sum += total
        if state is None:
            continue
        known = not detailed or (module, operation) not in unknown_history
        add("定点偏差_跨步", step, (scope, layer, expert, module, OP[operation], n, mean,
            state.error_sum / state.count if n and state.complete and known else None,
            state.steps if known else None, state.count if known else None, state.first if known else None))


def nonzero_rows(rows, unidentified):
    from diagnostic_stats import legacy_nonzero
    selected = []
    for row in rows:
        raw = row["raw"]
        subset = row.get("nonzero_raw")
        if subset is None:
            subset = legacy_nonzero(raw)
        if subset["n"] != raw["ref_nonzero_count"] or subset["ref_zero_count"]:
            raise ValueError("BF16 非零子集计数与全部坐标不符")
        result = {**row, "raw": subset}
        result.pop("point_bias", None)
        if row["band"] == "all":
            group = row["module"], row["operation"]
            points = row.get("nonzero_point_bias")
            if points is None:
                if not subset["n"]:
                    points = []
                elif subset["n"] == raw["n"]:
                    points = row.get("point_bias")
            if points is None:
                unidentified.add(group)
            else:
                result["point_bias"] = points
            result["unknown_point_history"] = group in unidentified
        selected.append(result)
    return selected


def report_population(rows, step, state, add, cumulative_bands_only=False, *, band_coverage="前向+dX", period=None):
    from diagnostic_stats import finish_stats, merge_stats, SIGN_CLASSES
    prefix, point_prefix, band_prefix = state
    append_point_bias(rows, step, point_prefix, add)
    prefix.update(step, rows)
    step_rows = (r for r in rows if r["band"] == "all") if cumulative_bands_only else rows
    for (m, op, band), (raw, calls, population) in groups_for(step_rows).items():
        result = finish_stats(raw)
        dims = dimensions(m, op)
        c = (calls, result["n"], population)
        err = tuple(result[k] for k in ERROR_KEYS)
        sign = (result["ref_nonzero_count"], result["ref_zero_count"], result["ref_zero_est_nonzero_count"])
        sign += tuple(result[f"{key}_{suffix}"] for key in SIGN_CLASSES for suffix in ("count", "rate"))
        if band == "all":
            if period is not None:
                previous, observed = period.get((m, op), (None, 0))
                period[m, op] = merge_stats(previous, raw), observed + int(raw["n"] > 0)
            if op is None:
                add("误差_逐步", step, dims + c + err)
                add("符号_逐步", step, dims + c + sign)
            else:
                add("GEMM分类_逐步", step, dims + c + err + sign)
        else:
            if op is None:
                dims = dims[:2] + (band_coverage,)
            add("小值分段_逐步", step, dims + (band + "%",) + c + err + sign)
    bands = defaultdict(list)
    for row in rows:
        if row["band"] != "all":
            bands[row["band"]].append({**row, "band": "all"})
    def emit_cumulative(record, band):
        dims = dimensions(record["module"], record["operation"])
        if band != "全部" and record["operation"] is None:
            dims = dims[:2] + (band_coverage,)
        cells = dims + (band, record["sampled_steps"], record["n"], record["error_sum"], record["mean_bias"])
        add("偏差_累积", step, cells)
        if cumulative_bands_only:
            if band == "全部" and record["operation"] is None:
                cells = cells[:2] + ("前向+dX+dW",) + cells[3:]
            add("小值分段_累积", step, cells)
    for band, band_rows in bands.items():
        band_prefix[band].update(step, band_rows)
        for row in band_prefix[band].rows():
            emit_cumulative(row, band + "%")
    for row in prefix.rows():
        emit_cumulative(row, "全部")


def record_operators(run, spec, bound, add, *, cumulative_bands_only=False):
    from diagnostic_store import CumulativeBias, read_steps
    states = {label: (CumulativeBias(), {}, defaultdict(CumulativeBias)) for label in (ALL_PAIRS, NONZERO)}
    unidentified_points = set()
    periods = {label: {} for label in states}
    band_protocols = set()
    tensor_prefixes = {}
    sampled_steps, first, last = 0, None, None
    for entry in read_steps(run, through_step=bound):
        step, rows = entry["step"], entry["rows"]
        if not rows:
            continue
        meta = entry["metadata"]
        if meta.get("scheme", spec["scheme"]) != spec["scheme"] or meta.get("microbatch", 0) != 0:
            raise ValueError(f"{run} 第 {step} 步诊断元数据与运行不符")
        version = meta.get("tensor_moments_version")
        if cumulative_bands_only and version is not None:
            if version != 1:
                raise ValueError(f"{run} 第 {step} 步的张量采样版本未知: {version}")
            tensor_report.add_tensor_step(rows, step, tensor_prefixes, add)
        declared = meta.get("band_directions")
        has_dw_band = any(r["operation"] == "wgrad" and r["band"] != "all" for r in rows)
        if declared is not None and (set(declared) not in ({"fwd", "dgrad"}, set(OP)) or
                                     (has_dw_band and "wgrad" not in declared)):
            raise ValueError(f"{run} 第 {step} 步分段方向元数据与观测不符")
        if declared is not None:
            totals, parts = {}, defaultdict(int)
            for row in rows:
                group = row["module"], row["operation"]
                if group[1] in declared:
                    if row["band"] == "all":
                        totals[group] = row["raw"]["n"]
                    else:
                        parts[group] += row["raw"]["n"]
            if any(totals.get(k) != parts[k] for k in totals.keys() | parts.keys()):
                raise ValueError(f"{run} 第 {step} 步的分段坐标数与全幅值坐标数不一致")
        band_protocols.add(("wgrad" in declared) if declared is not None else has_dw_band)
        band_coverage = ("前向+dX（部分步含dW）" if len(band_protocols) > 1 else
                         "前向+dX+dW" if True in band_protocols else "前向+dX")
        first, last = first or step, step
        sampled_steps += 1
        for label, items in ((ALL_PAIRS, rows), (NONZERO, nonzero_rows(rows, unidentified_points))):
            def emit(sheet, current, cells):
                add(sheet, current, cells + (label,))
            report_population(items, step, states[label], emit, cumulative_bands_only, band_coverage=band_coverage,
                              period=periods[label] if cumulative_bands_only else None)
    if cumulative_bands_only:
        tensor_report.finish_tensors(tensor_prefixes, last, add)
        from diagnostic_stats import finish_stats, SIGN_CLASSES
        for label, period in periods.items():
            means = {(r["module"], r["operation"]): r["mean_bias"] for r in states[label][0].rows()}
            for (module, op), (raw, observed) in period.items():
                result = finish_stats(raw)
                result["signed_mean"] = means[module, op]
                dims = dimensions(module, op)
                signs = (result["ref_nonzero_count"], result["ref_zero_count"], result["ref_zero_est_nonzero_count"])
                signs += tuple(result[f"{key}_{suffix}"] for key in SIGN_CLASSES for suffix in ("count", "rate"))
                add("组件整体", last, dims + (observed, result["n"]) +
                    tuple(result[k] for k in ERROR_KEYS) + signs + (label,))
    return sampled_steps, first, last


def report_shadow(run, spec, bound, tables):
    coverage = {}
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
        coverage[label] = record_operators(folder, {"scheme": scheme}, bound, add, cumulative_bands_only=True)
    return coverage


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
    def __init__(self, csv_stream, band_sheets=("小值分段_逐步", "小值分段_累积")):
        from openpyxl import Workbook
        self.book = Workbook(write_only=True)
        self.sheets = {}
        self.counts = defaultdict(int)
        self.preview = defaultdict(lambda: defaultdict(lambda: deque(maxlen=12)))
        self.details = defaultdict(dict)
        self.csv = csv.writer(csv_stream) if csv_stream else None
        if self.csv:
            self.csv.writerow(TABLES["误差_逐步"])
        self.columns = {tab: cols for tab, cols in TABLES.items()
                        if (not tab.startswith("小值分段_") or tab in band_sheets)
                        and (tab not in ("组件整体", "张量指标_逐步", "张量指标_汇总") or "小值分段_累积" in band_sheets)}
        for tab in self.columns:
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
        if name.startswith("张量指标_"):
            summary = row[4] is None and row[6] == "全部" and row[8] == "dW"
        elif name == "组件整体":
            summary = row[4] == "总体"
        elif name in ("误差_逐步", "符号_逐步"):
            summary = row[4] == "总体"
        elif name == "偏差_累积":
            summary = row[4] == "总体" and row[7] == "全部"
        elif name == "定点偏差_跨步":
            summary = row[4] == "跨层模块族"
        elif name == "GEMM分类_逐步":
            summary = row[4] == "方向"
        elif name in ("小值分段_逐步", "小值分段_累积"):
            summary = row[4] == "总体"
        elif name == "KL_逐步":
            summary = row[5] == "总体"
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
            for i, name in enumerate(self.columns):
                out.write(f'<a href="#s{i}">{name}</a>')
            out.write('</nav>')
            for i, (name, cols) in enumerate(self.columns.items()):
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
        band_sheets = {"小值分段_累积" if spec.get("task") == "sft" else "小值分段_逐步"
                       for _, spec, _, _ in runs}
        tables = Tables(csv_file, band_sheets)
        try:
            only_sft = bool(runs) and all(spec.get("task") == "sft" for _, spec, _, _ in runs)
            for k, v in NOTES.items():
                if only_sft and k in ("算子基线", "KL基线", "两种KL"):
                    continue
                tables.append("口径", (k, v))
            if any(spec.get("task") == "sft" for _, spec, _, _ in runs):
                tables.append("口径", ("组件整体", "按候选格式和种子分别汇总已提交的全部采样步。"
                                    "总体覆盖所有采到的投影，模块族覆盖该投影采到的层和专家。"
                                    "可查看单个方向和三方向合并。误差均值、符号比例和方差留存率均从合并后的统计量计算。"))
                tables.append("口径", ("SFT监督范围", "SFT 的训练和验证 token 数、CE、PPL 均只覆盖回答和 EOS。"
                                     "本 SFT 配置用回答 CE 更新参数，总损失等于 CE。"
                                     "算子前向诊断覆盖所选模块实际处理的输入，包含提示词；反向信号由监督损失产生。"))
                tables.append("口径", ("张量组件", "A 为输入激活，W 为权重，Y 为前向输出，dY 为流入梯度，dA/dX 为输入梯度，dW 为权重梯度。"
                                     "操作数对比其在该 GEMM 内的反量化重建与 BF16 输入。3MM 重建量为主项加残差项，输出采用实际三次乘积之和。"
                                     "跨用途合并按每次使用计数。层号空表示跨层，专家号空表示合并采样专家或注意力投影。"))
                tables.append("口径", ("张量偏差", "Δ=候选−参考。设 S=Σ参考²，C=Σ参考·Δ，D=ΣΔ²。逐步 β=C/S，R=D/S，正交误差=R−β²。"
                                     "E[Δ] 按坐标数加权。β、正交误差和总误差分别按参考能量加权。负值步占比分母为 S>0 的采样步数。"
                                     "S=0 时三个比值留空。首次覆盖步标出新版观测的起点。旧日志的输出 E[Δ] 见定点偏差_跨步。"))
                tables.append("口径", ("SFT共用BF16输入", "运行名 bf16/shadow/<候选格式> 表示在 BF16 训练轨迹上，"
                                     "对同一组局部操作数用该候选格式回放 GEMM。此行的训练格式为 BF16。"
                                     "各格式自身轨迹记录训练与验证 CE、PPL、学习率及吞吐。"))
            for run, spec, bound, condition in runs:
                ident = run.name, spec["seed"], spec["scheme"]
                def add(tab, step, rest):
                    tables.append(tab, ident + (step,) + rest)
                count, last_eval, deferred = record_losses(run, spec, bound, add)
                is_sft = spec.get("task") == "sft"
                shadows = {}
                if is_sft:
                    samples, first, last, kl_n, kl_ok = 0, None, None, 0, 0
                    if spec["scheme"] == "bf16" and (run / "shadow").is_dir():
                        shadows = report_shadow(run, spec, bound, tables)
                else:
                    samples, first, last = record_operators(run, spec, bound, add)
                    kl_n, kl_ok = record_kl(run, spec, bound, baselines[condition], add)
                sidefile = run / "diagnostic_config.json"
                side = json.loads(sidefile.read_text(encoding="utf-8")) if sidefile.is_file() else {}
                plan = side.get("diagnostics") or spec.get("diagnostics") or {}
                eligible = side.get("first_eligible_operator_update", 1 if plan.get("operator_interval") else None)
                old = f"1–{eligible-1}（未观测）" if eligible and eligible > 1 else None
                progress = f"从步 {deferred} 有日志待提交" if deferred else "仅显示已提交记录"
                def coverage(identity, n, low, high, train_count, val_step, kl_count, kl_matched, observed):
                    tables.append("运行覆盖", identity + (bound, train_count, n, kl_count, kl_matched, val_step or None,
                                  eligible if observed else None, low, high, old if observed else None, progress,
                                  ",".join(map(str, plan.get("layers", []))) or None if observed else None,
                                  ",".join(map(str, plan.get("experts", []))) or None if observed else None,
                                  plan.get("max_elements_per_gemm") if observed else None, spec.get("train_sha256"),
                                  spec.get("valid_sha256"), json.dumps(plan, ensure_ascii=False), condition))
                coverage(ident, samples, first, last, count, last_eval, kl_n, kl_ok, not is_sft)
                for label, (n, low, high) in shadows.items():
                    coverage((label, spec["seed"], "bf16"), n, low, high, 0, None, 0, 0, True)
            from openpyxl.utils import get_column_letter
            for sheet in tables.book.worksheets:
                base, _, page = sheet.title.rpartition("_")
                base, index = (base, int(page)) if page.isdigit() else (sheet.title, 1)
                if base in ("张量指标_逐步", "张量指标_汇总"):
                    count = min(1_048_575, tables.counts[base] - (index-1)*1_048_575)
                    sheet.auto_filter.ref = f"A1:{get_column_letter(len(TABLES[base]))}{count+1}"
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
