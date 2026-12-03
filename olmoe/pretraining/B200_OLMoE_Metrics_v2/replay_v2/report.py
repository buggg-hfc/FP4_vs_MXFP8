"""SFT v2 sheet schemas and operator report calculations for a replay snapshot."""
from collections import defaultdict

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
DETAIL_DIMS = ("层编号", "专家编号", "投影位置", "GEMM")
TABLES = {
    "口径": ("项目", "说明"),
    "误差_逐步": IDENTITY + DIMS + COVERAGE + ERRORS,
    "符号_逐步": IDENTITY + DIMS + COVERAGE + SIGN_FIELDS,
    "GEMM分类_逐步": IDENTITY + DIMS + COVERAGE + ERRORS + SIGN_FIELDS,
    "小值分段_逐步": IDENTITY + DIMS + ("幅值百分位",) + COVERAGE + ERRORS + SIGN_FIELDS,
    "偏差_累积": IDENTITY + DIMS + ("幅值百分位", "累计采样步数", "累计坐标数", "累计误差和", "累计E[Δ]"),
    "dW分段_逐步": IDENTITY + DETAIL_DIMS + ("幅值百分位", "调用数", "采样坐标", "调用输出坐标总数",
                                                   "有符号误差和", "有符号误差均值"),
    "dW分段_累计": IDENTITY + DETAIL_DIMS + ("幅值百分位", "累计有效采样步数", "累计采样坐标",
                                                   "累计有符号误差和", "累计有符号误差均值"),
    "张量指标_逐步": IDENTITY + DETAIL_DIMS + ("rank", "microbatch", "完整输出shape", "完整输出元素数",
                                                     "信号保留系数alpha", "正交相对L2误差", "状态"),
    "张量指标_累计": IDENTITY + DETAIL_DIMS + ("累计有效采样步数", "累计有效张量数",
                                                     "按步平均alpha", "按步平均正交相对L2误差"),
}


def dimensions(module, operation):
    scope = ("module_operation" if module and operation else "module" if module else
             "operation" if operation else "overall")
    return SCOPE[scope], module or "全部", OP.get(operation, "全部")


def groups_for(rows):
    from .aggregate import merge_stats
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
    from .aggregate import finish_stats, SIGN_CLASSES
    from .store import CumulativeBias, read_steps
    from .detail import DetailCumulative, tensor_metrics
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
            add("偏差_累积", step, dims + (band, record["sampled_steps"], record["n"],
                                        record["error_sum"], record["mean_bias"]))
        for band, band_rows in bands.items():
            band_prefix[band].update(step, band_rows)
            for row in band_prefix[band].rows():
                emit_cumulative(row, band + "%")
        for row in prefix.rows():
            emit_cumulative(row, "全部")
    return sampled_steps, first, last
