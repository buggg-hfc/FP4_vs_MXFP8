"""Export a completed native B200 BF16 run to XLSX using only NumPy and openpyxl."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


OP_NAMES = {"fwd": "前向 Y", "dgrad": "反向 dX", "wgrad": "反向 dW"}
BANDS = ("0-10", "10-30", "30-50", "50-70", "70-100")
EDGES = np.exp2(np.arange(-24, 4.01, .25)).astype(np.float32)
ZERO_BIN = len(EDGES) + 1
BIN_COUNT = 2 * ZERO_BIN + 1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def checkpoint(run, spec, metadata_only):
    tag = (run / "checkpoints/latest").read_text().strip()
    match = re.fullmatch(r"step-([0-9]{8,})-[a-f0-9]{12}", tag)
    if not match:
        raise ValueError("checkpoints/latest 的 tag 格式无效")
    folder = run / "checkpoints" / tag
    marker = read_json(folder / "committed.json")
    step = int(match[1])
    if (folder.is_symlink() or marker.get("version") != 1 or marker.get("run_hash") != fingerprint(spec)
            or marker.get("step") != step or not 1 <= step <= spec["steps"] or not marker.get("files")):
        raise ValueError("latest、committed.json 或 run.json 的身份或步数不一致")
    present = {str(p.relative_to(folder)): p.stat().st_size for p in folder.rglob("*")
               if p.is_file() and p.name != "committed.json"}
    expected = marker["files"]
    if any(expected.get(name) != size for name, size in present.items()) or (not metadata_only and present != expected):
        raise ValueError("checkpoint 文件清单或大小不符。若在轻量副本上运行，可显式指定 --metadata-only")
    return step, tag, f"{len(present)}/{len(expected)}"


def run_protocol(run, spec):
    proto = {k: v for k, v in spec.items() if k not in {"scheme", "data_sha256"}}
    sidecar = run / "diagnostic_config.json"
    side = read_json(sidecar) if sidecar.exists() else {}
    if side:
        if side.get("run_hash") != fingerprint(spec):
            raise ValueError("diagnostic_config.json 与 run.json 不匹配")
        proto.update(code_sha256=side["code_sha256"], diagnostics=side["diagnostics"])
    return fingerprint(proto), proto.get("diagnostics", {}), side.get("first_eligible_operator_update", 1)


def sheet(book, title, headers, widths=None):
    ws = book.create_sheet(title)
    ws.freeze_panes = "B2"
    for index, width in enumerate(widths or [max(14, 2 * len(s)) for s in headers], 1):
        ws.column_dimensions[get_column_letter(index)].width = width
    cells = []
    for name in headers:
        cell = WriteOnlyCell(ws, value=name)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="245672")
        cells.append(cell)
    ws.append(cells)
    return ws


def log_rows(path, through):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if row["step"] <= through:
                    yield row


def export_logs(book, run, spec, through):
    columns = ("step", "tokens", "total_tokens", "mean_ce", "loss", "ppl", "router_z_loss",
               "router_aux_loss", "lr", "tokens_per_second", "max_rank_peak_allocated_bytes",
               "max_rank_peak_reserved_bytes")
    ws = sheet(book, "训练逐步", columns)
    previous = 0
    train_count = 0
    for row in log_rows(run / "metrics.jsonl", through):
        if row["train_scheme"] != "bf16" or row["step"] <= previous:
            raise ValueError("metrics.jsonl 的格式或步序有误")
        ws.append([row.get(key) for key in columns])
        previous = row["step"]
        train_count += 1
    columns = ("step", "train_scheme", "eval_scheme", "valid_tokens", "mean_ce", "ppl", "valid_sha256")
    ws = sheet(book, "验证逐步", columns)
    seen = {}
    for row in log_rows(run / "evaluation.jsonl", through):
        if row["train_scheme"] != "bf16" or row["valid_sha256"] != spec["valid_sha256"]:
            raise ValueError("evaluation.jsonl 的格式或验证集不一致")
        key = row["step"], row["eval_scheme"]
        values = tuple(row[field] for field in columns)
        if key in seen and seen[key] != values:
            raise ValueError(f"同一步存在不同验证结果 {key}")
        if key not in seen:
            ws.append(values)
            seen[key] = values
    return train_count, len(seen)


@dataclass
class Moments:
    n: int = 0
    mean: float = 0.
    m2: float = 0.
    zeros: int = 0
    calls: int = 0
    population: int = 0

    def merge(self, other):
        n = self.n + other.n
        if n:
            delta = other.mean - self.mean
            self.m2 += other.m2 + delta * delta * self.n * other.n / n
            self.mean += delta * other.n / n
        self.n = n
        self.zeros += other.zeros
        self.calls += other.calls
        self.population += other.population

    @property
    def energy(self):
        return self.m2 + self.n * self.mean ** 2

    def columns(self, full_energy):
        if self.n:
            values = [self.mean, math.sqrt(self.m2 / self.n), math.sqrt(self.energy / self.n),
                      self.zeros / self.n, self.energy / full_energy if full_energy else None]
        else:
            values = [None] * 5
        return [self.n, self.zeros, self.calls, self.population] + values


def step_files(directory, suffix, through):
    for path in sorted(directory.glob(f"step-*{suffix}")):
        match = re.fullmatch(r"step-([0-9]{8,})" + re.escape(suffix), path.name)
        if match and 1 <= int(match[1]) <= through:
            yield int(match[1]), path


def export_operators(book, run, spec, through):
    fields = ("更新步", "模块族", "GEMM 输出", "调用内 |参考| 百分位", "采样坐标", "零值坐标",
              "调用数", "调用元素总数（分段前）", "参考均值", "总体标准差", "RMS", "零值占比", "该段平方和占比")
    ws = sheet(book, "GEMM参考分布", fields)
    steps = []
    for step, path in step_files(run / "diagnostics/steps", ".json.gz", through):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            record = json.load(f)
        meta = record["metadata"]
        if (record.get("version") not in (1, 2) or record["step"] != step or meta["scheme"] != "bf16"
                or meta["microbatch"] != 0 or meta["world"] != spec["world"]):
            raise ValueError(f"诊断文件步数、格式、microbatch 或 rank 数不匹配 {path}")
        groups = {}
        for row in record["rows"]:
            module, op, band = row["module"], row["operation"], row["band"]
            raw = row["raw"]
            key = module, op, band
            if key in groups or op not in OP_NAMES or (band != "all" and band not in BANDS):
                raise ValueError(f"未知或重复的 GEMM 分组 {key} in {path}")
            obs = Moments(raw["n"], raw["mean_ref"], raw["m2_ref"], raw["ref_zero_count"], row["calls"], row["population"])
            if (obs.n != raw["ref_nonzero_count"] + obs.zeros or obs.n < 0 or obs.zeros < 0
                    or obs.m2 < 0 or not math.isfinite(obs.mean) or not math.isfinite(obs.m2)
                    or raw["abs_error_sum"] != 0):
                raise ValueError(f"BF16 自比或参考统计异常 {key} in {path}")
            groups[key] = obs
        totals = defaultdict(Moments)
        for (_, op, band), obs in groups.items():
            totals[op, band].merge(obs)
        groups.update({("全部模块", op, band): obs for (op, band), obs in totals.items()})
        for (module, op, band), obs in groups.items():
            energy = groups[module, op, "all"].energy
            label = "全部" if band == "all" else band + "%"
            ws.append([step, module, OP_NAMES[op], label] + obs.columns(energy))
        steps.append(step)
    return steps


def bin_info(index):
    if index == ZERO_BIN:
        return "零", 0., 0.
    sign = "负" if index < ZERO_BIN else "正"
    offset = abs(index - ZERO_BIN) - 1
    low = 0. if offset == 0 else float(EDGES[offset - 1])
    high = float(EDGES[offset]) if offset < len(EDGES) else None
    return sign, low, high


def export_probes(book, run, spec, through, signature):
    summary = sheet(book, "预测分布逐步", ("更新步", "固定验证位置数", "词表大小", "平均预测熵（nat）", "平均 Top1 概率"))
    tokens = sheet(book, "预测分布逐位置", ("更新步", "验证流预测位置（从0起）", "预测熵（nat）", "Top1 概率", "Top1 token ID"))
    weights = sheet(book, "W抽样直方图", ("更新步", "权重族", "族参数量", "族内采样数", "箱编号", "符号",
                                    "|W| 下界（开）", "|W| 上界（闭）", "箱内计数", "族内占比"))
    steps = []
    for step, path in step_files(run / "diagnostic_kl", ".npz", through):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            indices, logs = data["indices"], data["log_probs"].astype(np.float64)
            counts, totals = data["counts"], data["totals"]
        families = meta["families"]
        if (meta.get("version") != "olmoe-kl-v1" or meta["scheme"] != "bf16" or meta["step"] != step
                or meta["protocol_sha256"] != signature or meta["valid_sha256"] != spec["valid_sha256"]
                or meta["train_sha256"] != spec["train_sha256"] or meta["seed"] != spec["seed"]
                or indices.ndim != 1 or len(indices) == 0 or logs.ndim != 2 or logs.shape[0] != len(indices)
                or logs.shape[1] < 2 or not np.isfinite(logs).all() or np.any(np.diff(indices) <= 0)
                or indices[0] < 0 or indices[-1] >= meta["valid_tokens"]
                or counts.shape != (len(families), BIN_COUNT) or totals.shape != (len(families),)
                or np.any(counts < 0) or np.any(totals < 1)
                or not np.array_equal(counts.sum(axis=1), np.minimum(totals, meta["weight_samples"]))):
            raise ValueError(f"KL 探针身份或内容不一致 {path}")
        logs -= logs.max(axis=1, keepdims=True)
        logs -= np.log(np.exp(logs).sum(axis=1, keepdims=True))
        prob = np.exp(logs)
        entropy = -(prob * logs).sum(axis=1)
        top = prob.argmax(axis=1)
        confidence = prob[np.arange(len(indices)), top]
        summary.append([step, len(indices), logs.shape[1], float(entropy.mean()), float(confidence.mean())])
        for idx, h, p, token in zip(indices, entropy, confidence, top):
            tokens.append([step, int(idx), float(h), float(p), int(token)])
        for family, hist, total in zip(families, counts, totals):
            n = int(hist.sum())
            for index, count in enumerate(hist):
                sign, low, high = bin_info(index)
                weights.append([step, family, int(total), n, index, sign, low, high, int(count), int(count) / n])
        steps.append(step)
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="单个 BF16 运行目录，内含 run.json")
    parser.add_argument("--out", type=Path, help="输出 XLSX，默认位于 seed 目录下")
    parser.add_argument("--metadata-only", action="store_true", help="允许轻量副本缺少 .pt，仍校验提交标记和已复制分片大小")
    args = parser.parse_args()
    run = args.run
    spec = read_json(run / "run.json")
    if spec.get("scheme") != "bf16" or spec.get("protocol") != "olmoe-0924-native-bf16-v1":
        parser.error("本工具需要 OLMoE 原生 B200 BF16 预训练记录")
    through, tag, shards = checkpoint(run, spec, args.metadata_only)
    signature, plan, eligible = run_protocol(run, spec)
    out = args.out or run.parent / "bf16_history.xlsx"
    if out.suffix.lower() != ".xlsx":
        parser.error("--out 须为 .xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    book = Workbook(write_only=True)
    cover = sheet(book, "说明与覆盖", ("项目", "值或说明"), [32, 110])
    training, validation = export_logs(book, run, spec, through)
    op_steps = export_operators(book, run, spec, through)
    kl_steps = export_probes(book, run, spec, through, signature)
    interval = plan.get("operator_interval", 0)
    expected_ops = {i for i in range(eligible, through+1) if interval and (i in (1, spec["steps"]) or i % interval == 0)}
    expected_kl = {i for i in plan.get("kl_steps", []) if eligible <= i <= through}
    info = [
        ("运行", str(run)), ("seed", spec["seed"]), ("checkpoint", tag), ("已提交更新步", through),
        ("运行身份 SHA256", fingerprint(spec)), ("验证集 SHA256", spec["valid_sha256"]),
        ("提交清单核验", "仅元数据模式，已核对实际提供的分片大小" if args.metadata_only else "已核对全部文件名称和字节数"),
        ("已核对分片/清单声明数", shards), ("实有训练日志行数", training), ("有效验证记录行数", validation),
        ("算子采样步数", len(op_steps)), ("KL 采样步数", len(kl_steps)),
        ("算子采样步", ",".join(map(str, op_steps))), ("KL 采样步", ",".join(map(str, kl_steps))),
        ("按计划缺少的算子步", ",".join(map(str, sorted(expected_ops-set(op_steps)))) or "无"),
        ("按计划缺少的 KL 步", ",".join(map(str, sorted(expected_kl-set(kl_steps)))) or "无"),
        ("采样配置", json.dumps(plan, ensure_ascii=False)),
        ("训练目标", "训练 PPL 对应 exp(mean_ce)。loss 包含路由辅助项。验证行另列。"),
        ("GEMM 参考分布", "各采样步第一个 microbatch，各 rank 的局部 BF16 操作数做 GEMM，统计最终 BF16 输出取整前的采样值。前向为 Y，dgrad 为 dX，wgrad 为局部 dW。"),
        ("采样总体", "同一模块族跨所选层、专家和 rank 合并；全部模块各方向按实际入样坐标数合并。总体标准差使用分母 n。"),
        ("幅值分段", "每次 GEMM 将采样坐标按参考值绝对值排序，再按坐标排名分段；各段平方和占比相对于本步、同族、同方向的全部采样坐标。全零组留空。"),
        ("分段覆盖", "每一段保留分段前的调用数与元素总数；同一调用会出现在多个分段中。"),
        ("预测熵与置信度", "在每个已保存的固定验证位置计算完整词表分布的 -Σp ln p 和 max(p)，逐步值为位置的算术平均。"),
        ("权重箱", "各族单独采样。非零按符号以及绝对值的 (下界, 上界] 分箱；上界空白表示 +∞；零箱只含精确零。族内占比使用原始计数。"),
    ]
    for row in info:
        cover.append(row)
    with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".xlsx", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        book.save(tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{out}  checkpoint={through}, train={training}, eval={validation}, operator={len(op_steps)}, kl={len(kl_steps)}")


if __name__ == "__main__":
    main()
