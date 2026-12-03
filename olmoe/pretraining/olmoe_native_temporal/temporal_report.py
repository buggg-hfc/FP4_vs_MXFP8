"""Report and load whole GEMM tensors accumulated over sampled training steps."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


TAG = re.compile(r"step-([0-9]{8,})-[a-f0-9]{12}")
MODULE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.experts\.(\d+)\.(up_proj|gate_proj|down_proj))$")
HISTORY_HEADERS = (
    "采样步", "rank", "候选格式", "层编号", "专家编号", "投影", "GEMM", "模块全名", "张量ID",
    "行数", "列数", "本步已观测", "累计调用数", "首次观测步", "最近观测步", "有效坐标数",
    "坐标最少观测数", "坐标最多观测数", "时间和张量_均值", "时间和张量_最小值", "时间和张量_最大值",
    "时间和张量_RMS", "时间和张量_总体标准差", "时间均值张量_均值", "时间均值张量_最小值", "时间均值张量_最大值",
    "时间均值张量_RMS", "时间均值张量_总体标准差",
)
CHECKPOINT_HEADERS = ("checkpoint步",) + HISTORY_HEADERS[1:11]
INDEX_HEADERS = CHECKPOINT_HEADERS + ("累计调用数", "首次观测步", "最近观测步", "坐标对齐", "时间和文件", "有效计数文件")
SCAN_HEADERS = CHECKPOINT_HEADERS + ("张量类型", "有效坐标数", "空间均值", "空间总体标准差", "空间RMS",
                                        "有符号最小值", "最小值行", "最小值列", "有符号最大值", "最大值行", "最大值列", "最大绝对值")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_group(entry):
    match = MODULE.search(entry["module"])
    if not match:
        raise ValueError(f"未知模块名 {entry['module']!r}")
    layer, attn, expert, mlp = match.groups()
    return int(layer), None if expert is None else int(expert), attn or mlp


@dataclass
class Selection:
    scheme: str = None
    layer: int = None
    expert: int = None
    module: str = None
    direction: str = None
    rank: int = None

    def accepts(self, entry):
        layer, expert, proj = parse_group(entry)
        return all(expected is None or expected == actual for expected, actual in (
            (self.scheme, entry["scheme"]), (self.layer, layer), (self.expert, expert),
            (self.module, proj), (self.direction, entry["operation"])))


class Snapshot:
    def __init__(self, run, step=None):
        self.run = Path(run).expanduser().resolve()
        self.spec = read_json(self.run / "run.json")
        base = self.run / "checkpoints"
        latest = (base / "latest").read_text().strip()
        if not TAG.fullmatch(latest):
            raise ValueError(f"无效的最新 checkpoint 标识 {latest}")
        tag = latest
        if step is not None and int(TAG.fullmatch(latest)[1]) != step:
            tags = [p.name for p in base.glob(f"step-{step:08d}-*") if TAG.fullmatch(p.name) and (p / "committed.json").is_file()]
            if len(tags) != 1:
                raise ValueError(f"保留目录中找到 {len(tags)} 个 step {step} 的已提交 checkpoint；历史统计请用 --history-step")
            tag = tags[0]
        self.folder = base / tag
        self.mark = read_json(self.folder / "committed.json")
        self.step = int(TAG.fullmatch(tag)[1])
        raw = json.dumps(self.spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if (self.mark["version"] != 1 or self.mark["step"] != self.step
                or self.mark["run_hash"] != hashlib.sha256(raw).hexdigest() or not self.mark["files"]):
            raise ValueError(f"提交标记与运行身份不匹配 {self.folder}")

    def data_file(self, path):
        rel = path.relative_to(self.folder)
        if ".." in rel.parts or path.is_symlink():
            raise ValueError(f"无效的张量文件路径 {path}")
        expected = self.mark["files"].get(rel.as_posix())
        if expected is None or not path.is_file() or path.stat().st_size != expected:
            raise ValueError(f"文件缺失或大小与 checkpoint 清单不符 {path}")
        return path

    def states(self, rank=None):
        world = self.spec["world"]
        if rank is not None and not 0 <= rank < world:
            raise ValueError(f"rank 必须在 [0,{world}) 范围内")
        for i in range(world) if rank is None else [rank]:
            folder = self.folder / "temporal" / f"rank-{i:05d}"
            state = read_json(self.data_file(folder / "state.json"))
            steps = state["sampled_steps"]
            if (state["version"] != 1 or state["rank"] != i or state["checkpoint_step"] != self.step
                    or steps != sorted(set(steps)) or any(not 0 < s <= self.step for s in steps)):
                raise ValueError(f"张量状态步数或 rank 不匹配 {folder}")
            yield i, folder, state


def unique_tensor(snapshot, selection):
    matches = []
    for rank, folder, state in snapshot.states(selection.rank):
        matches.extend((folder, entry) for entry in state["entries"] if selection.accepts(entry))
    if len(matches) != 1:
        raise ValueError(f"匹配 {len(matches)} 个张量。请使用 rank、scheme、layer、expert、module、direction 精确定位。")
    return matches[0]


def arrays(snapshot, folder, entry):
    total = np.load(snapshot.data_file(folder / entry["sum_file"]), mmap_mode="r", allow_pickle=False)
    count = np.load(snapshot.data_file(folder / entry["count_file"]), mmap_mode="r", allow_pickle=False)
    if (total.ndim != 2 or list(total.shape) != entry["shape"] or count.shape != (total.shape[0],)
            or count.dtype.kind != "u" or total.dtype.kind != "f"):
        raise ValueError(f"张量形状或 dtype 与元数据不符 {entry['id']}")
    return total, count


def blocks(total, counts):
    rows_per_block = max(1, 524288 // max(1, total.shape[1]))
    for start in range(0, len(total), rows_per_block):
        stop = min(start + rows_per_block, len(total))
        values = np.asarray(total[start:stop], dtype=np.float64)
        n = counts[start:stop]
        means = np.full(values.shape, np.nan, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("累计张量含非有限误差")
        np.divide(values, n[:, None], out=means, where=n[:, None] != 0)
        yield start, values, means, n


def load_time_tensor(run, *, scheme, layer, module, direction, rank=0, expert=None,
                     step=None, kind="sum"):
    """Read the full accumulated signed SUM by default (read-only memmap).

    kind="mean" returns a float64 time-averaged tensor; kind="count" returns row observation counts.

    count has shape [rows]. count[:, None] broadcasts to the complete GEMM output shape.
    step identifies a retained checkpoint. Missing observations produce NaN in the mean.
    """
    snap = Snapshot(run, step)
    folder, entry = unique_tensor(snap, Selection(scheme, layer, expert, module, direction, rank))
    total, counts = arrays(snap, folder, entry)
    if kind == "sum":
        return total
    if kind == "count":
        return counts
    if kind != "mean":
        raise ValueError("kind must be mean, sum or count")
    result = np.empty(total.shape, dtype=np.float64)
    for start, _, mean, _ in blocks(total, counts):
        result[start:start + len(mean)] = mean
    return result


class Moments:
    def __init__(self):
        self.n = 0
        self.mean = self.m2 = 0.0
        self.low, self.high = math.inf, -math.inf
        self.arglow = self.arghigh = (None, None)

    def update(self, values, row_ids):
        # values contains only observed rows. Coordinates refer to the original whole tensor.
        n = values.size
        if not n:
            return
        vmean = float(values.mean(dtype=np.float64))
        vm2 = float(values.var(dtype=np.float64)) * n
        diff = vmean - self.mean
        merged = self.n + n
        self.m2 += vm2 + diff * diff * (self.n * n / merged)
        self.mean += diff * (n / merged)
        self.n = merged
        low_i, high_i = int(values.argmin()), int(values.argmax())
        low, high = float(values.flat[low_i]), float(values.flat[high_i])
        if low < self.low:
            row, col = divmod(low_i, values.shape[1])
            self.low, self.arglow = low, (int(row_ids[row]), col)
        if high > self.high:
            row, col = divmod(high_i, values.shape[1])
            self.high, self.arghigh = high, (int(row_ids[row]), col)

    def columns(self):
        if self.n == 0:
            return (0,) + (None,) * 10
        std = math.sqrt(max(0.0, self.m2 / self.n))
        return (self.n, self.mean, std, math.hypot(self.mean, std), self.low, *self.arglow,
                self.high, *self.arghigh, max(abs(self.low), abs(self.high)))


def common(step, rank, entry):
    layer, expert, proj = parse_group(entry)
    return (step, rank, entry["scheme"], layer, expert, proj, entry["operation"], entry["module"],
            entry["id"], *entry["shape"])


def scan(snapshot, folder, rank, entry, export_root):
    total, counts = arrays(snapshot, folder, entry)
    dest = output = sum_output = None
    if export_root is not None:
        layer, expert, module = parse_group(entry)
        dest = (export_root / f"rank-{rank:05d}" / entry["scheme"] / f"L{layer:03d}" /
                ("attention" if expert is None else f"E{expert:03d}") / module / entry["operation"])
        dest.mkdir(parents=True, exist_ok=False)
        output = np.lib.format.open_memmap(dest / "E_delta.npy", mode="w+", dtype=np.float64, shape=total.shape)
        # Export an independent copy so editing it cannot modify a committed checkpoint.
        sum_output = np.lib.format.open_memmap(dest / "sum_delta.npy", mode="w+", dtype=total.dtype, shape=total.shape)
        np.save(dest / "count_rows.npy", np.asarray(counts), allow_pickle=False)
    s, e = Moments(), Moments()
    for start, values, means, n in blocks(total, counts):
        if output is not None:
            output[start:start + len(means)] = means
            sum_output[start:start + len(values)] = values
        observed = np.flatnonzero(n)
        rows = start + observed
        if len(observed) == len(n):
            s.update(values, rows)
            e.update(means, rows)
        else:
            s.update(values[observed], rows)
            e.update(means[observed], rows)
    if output is not None:
        output.flush()
        sum_output.flush()
        del output, sum_output
        (dest / "source.json").write_text(json.dumps({
            "checkpoint": str(snapshot.folder), "checkpoint_step": snapshot.step, "rank": rank,
            "entry": entry, "primary": "sum_delta.npy", "source_sum_path": str(folder / entry["sum_file"]),
            "dtype_E_delta": "float64",
            "count_axes": "rows, broadcast over columns", "unobserved_E_delta": "NaN"
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return e.columns(), s.columns()


class Sheet:
    def __init__(self, book, title, columns):
        self.book, self.title, self.columns = book, title, columns
        self.n = 0
        self._create()

    def _create(self):
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter

        suffix = self.n // 1048575 + 1
        self.ws = self.book.create_sheet(self.title if suffix == 1 else f"{self.title}_{suffix}")
        self.ws.freeze_panes = "C2"
        cells = []
        for idx, col in enumerate(self.columns, 1):
            self.ws.column_dimensions[get_column_letter(idx)].width = 65 if col in (
                "模块全名", "时间和文件", "有效计数文件", "内容") else max(14, 2 * len(col) + 2)
            cell = WriteOnlyCell(self.ws, col)
            cell.font = Font(color="FFFFFF", bold=True)
            cell.fill = PatternFill("solid", fgColor="215869")
            cells.append(cell)
        self.ws.append(cells)

    def append(self, row):
        if self.n and self.n % 1048575 == 0:
            self._create()
        self.ws.append(row)
        self.n += 1


def report(snap, selected, out, export_dir=None, scan_final=False, history_step=None):
    from openpyxl import Workbook

    out = Path(out).resolve()
    export_dir = Path(export_dir).resolve() if export_dir else None
    protected = snap.run / "checkpoints"
    for dest in (out, export_dir):
        if dest is not None and (dest == protected or protected in dest.parents):
            raise ValueError("请将报表和导出目录放在 checkpoint 目录以外")
    if out.suffix.lower() != ".xlsx":
        raise ValueError("--out 需要 .xlsx 文件名")
    if export_dir and (export_dir.exists() or export_dir in out.parents or out in export_dir.parents):
        raise ValueError("--export-dir 应为新目录，并与输出工作簿路径分开")
    if history_step is not None and (scan_final or export_dir):
        raise ValueError("--history-step 仅筛选历史摘要；要导出保留 checkpoint 的张量，请使用 --step")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        xlsx_stage = Path(stack.enter_context(TemporaryDirectory(dir=out.parent))) / "report.xlsx"
        export_stage = None
        if export_dir:
            export_dir.parent.mkdir(parents=True, exist_ok=True)
            export_stage = Path(stack.enter_context(TemporaryDirectory(dir=export_dir.parent))) / "tensors"
            export_stage.mkdir()
        book = Workbook(write_only=True)
        notes = Sheet(book, "说明", ("项目", "内容"))
        for row in (("运行目录", str(snap.run)), ("checkpoint", snap.folder.name),
                    ("主结果：有符号时间和", "S[i,j] 是同一 rank、方案、层、专家、投影、GEMM 坐标在已观测训练步上的有符号误差之和。"),
                    ("时间均值", "E[i,j] = S[i,j] / C[i]。C 是该行实际观测次数，对列广播；未观测坐标不计入均值、最值。"),
                    ("描述统计", "先形成完整的时间累计张量，再对其有效坐标等权统计。表中最值保留符号，行列从 0 开始。"),
                    ("观测时刻", "采样更新的第一个 microbatch，参数更新前；分步表中的历史极值是截至该观测步的累计张量极值。")):
            notes.append(row)
        history = Sheet(book, "时间累计_逐观测", HISTORY_HEADERS)
        index = Sheet(book, "张量目录", INDEX_HEADERS)
        detail = Sheet(book, "末次累计_扫描", SCAN_HEADERS) if scan_final or export_dir else None
        for rank, folder, state in snap.states(selected.rank):
            ids = set()
            for entry in state["entries"]:
                if not selected.accepts(entry):
                    continue
                if entry["id"] in ids:
                    raise ValueError(f"重复数组 ID {entry['id']}")
                ids.add(entry["id"])
                key = common(snap.step, rank, entry)
                index.append(key + (entry["calls"], entry["first_step"], entry["last_step"], entry["alignment"],
                                    str(folder / entry["sum_file"]), str(folder / entry["count_file"])))
                if detail is not None:
                    means, summed = scan(snap, folder, rank, entry, export_stage)
                    detail.append(key + ("时间和",) + summed)
                    detail.append(key + ("时间均值",) + means)
            for step in state["sampled_steps"]:
                if history_step is not None and step != history_step:
                    continue
                path = snap.data_file(folder / "history" / f"step-{step:08d}.json")
                record = read_json(path)
                if (record["version"], record["rank"], record["step"]) != (1, rank, step):
                    raise ValueError(f"历史摘要与 rank/步数不符 {path}")
                for entry in record["entries"]:
                    if entry["id"] not in ids:
                        continue
                    em, ss = entry["temporal_mean"], entry["temporal_sum"]
                    history.append(common(step, rank, entry) + (
                        entry["observed_step"], entry["calls"], entry["first_step"], entry["last_step"],
                        entry["valid_coordinates"], entry["count_min"], entry["count_max"],
                        ss["mean"], ss["min"], ss["max"], ss["rms"], ss["std"],
                        em["mean"], em["min"], em["max"], em["rms"], em["std"]))
        if not index.n or not history.n:
            book.save(xlsx_stage)
            book.close()
            raise ValueError("所选 rank、方案、投影、方向或采样步没有匹配记录")
        book.save(xlsx_stage)
        book.close()
        if export_stage:
            export_stage.rename(export_dir)
        xlsx_stage.replace(out)
    return index.n, history.n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="含 run.json 和 checkpoints 的单一训练运行目录")
    p.add_argument("--step", type=int, help="选择仍保留的某个已提交 checkpoint 步数；默认 latest")
    p.add_argument("--history-step", type=int, help="仅查看一个采样步的历史摘要（使用 latest 或指定 checkpoint 的索引）")
    p.add_argument("--out", type=Path, help="输出 xlsx；默认在运行目录下")
    p.add_argument("--scheme", help="候选格式，如 hif4_thr_3mm")
    p.add_argument("--rank", type=int)
    p.add_argument("--layer", type=int)
    p.add_argument("--expert", type=int)
    p.add_argument("--module", choices=("q_proj","k_proj","v_proj","o_proj","up_proj","gate_proj","down_proj"))
    p.add_argument("--direction", choices=("fwd", "dgrad", "wgrad"))
    p.add_argument("--scan-final", action="store_true", help="流式扫描所选完整张量，并报告有符号最值的行列、总体标准差、RMS")
    p.add_argument("--export-dir", type=Path, help="导出完整有符号时间和 sum_delta.npy、派生均值 E_delta.npy 及有效计数 count_rows.npy 到新目录")
    a = p.parse_args()
    try:
        snapshot = Snapshot(a.run, a.step)
        out = a.out or snapshot.run / f"temporal_bias_step{snapshot.step:08d}.xlsx"
        n, rows = report(snapshot, Selection(a.scheme, a.layer, a.expert, a.module, a.direction, a.rank),
                         out, a.export_dir, a.scan_final, a.history_step)
        print(f"{out}  张量组={n}；历史摘要行={rows}")
        if a.export_dir:
            print(f"完整有符号时间和 sum_delta.npy 与派生均值 E_delta.npy 已导出到 {a.export_dir}")
    except (OSError, ValueError, KeyError) as err:
        p.exit(1, f"报告失败：{err}\n")


if __name__ == "__main__":
    main()
