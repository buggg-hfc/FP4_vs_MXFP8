"""Plot spatial statistics of one coordinate-wise temporal tensor from temporal_report.py."""
import argparse
import math
from pathlib import Path
import re

from openpyxl import load_workbook

from plot_pretrain import Chart, PROJECTIONS, render


HISTORY = "时间累计_逐观测"
STATISTICS = ("均值", "最大值", "最小值", "RMS", "总体标准差")
PANEL_LABELS = ("空间均值", "空间最大值（有符号）", "空间最小值（有符号）", "空间 RMS", "空间总体标准差")


def plot_history(path, *, rank, layer, module, direction, expert, quantity, out):
    title = "逐坐标时间均值 Eₜ[Δ]" if quantity == "mean" else "逐坐标误差累计和 Sₜ = Σₖ Δₖ"
    prefix = "时间均值张量" if quantity == "mean" else "时间和张量"
    note = ("每个坐标的有符号误差沿采样步求和。" if quantity == "sum" else
            "每个坐标的有符号误差和除以该坐标的有效观测次数。")
    note += " 再对有效坐标取空间均值、最值、RMS 与总体标准差。"
    if module in PROJECTIONS[4:] and direction in ("fwd", "dgrad"):
        note += " 专家矩阵的行表示当次路由内的 token 行槽，按行槽对齐。"
    chart = Chart(title, note)
    selection = {"rank": rank, "层编号": layer, "专家编号": expert, "投影": module, "GEMM": direction}
    required = {"候选格式", "采样步", "有效坐标数", *selection, *(f"{prefix}_{s}" for s in STATISTICS)}
    book = load_workbook(path, read_only=True, data_only=True)
    found = False
    try:
        for tab in book.worksheets:
            if re.sub(r"_\d+$", "", tab.title) != HISTORY:
                continue
            found = True
            rows = tab.values
            header = list(next(rows, ()))
            missing = required.difference(header)
            if missing:
                raise ValueError(f"{tab.title} 缺少列 {sorted(missing)}")
            index = {key: header.index(key) for key in required}
            for row in rows:
                if any(row[index[key]] != value for key, value in selection.items()):
                    continue
                scheme, step = row[index["候选格式"]], row[index["采样步"]]
                for stat, panel in zip(STATISTICS, PANEL_LABELS):
                    value = row[index[f"{prefix}_{stat}"]]
                    if not row[index["有效坐标数"]] or value is None:
                        value = None
                    elif not math.isfinite(value):
                        raise ValueError(f"{tab.title} 第 {step} 步 {scheme} 的 {stat} 非有限")
                    chart.put(panel, scheme, step, value)
    finally:
        book.close()
    if not found:
        raise ValueError(f"工作簿缺少 {HISTORY}，请传入 temporal_report.py 导出的工作簿")
    scope = f"rank {rank}　层 {layer}　{module}　{direction}"
    if expert is not None:
        scope += f"　专家 {expert}"
    svg = render(chart, None, scope)
    if svg is None:
        raise ValueError(f"所选张量在历史表内没有有效数据：{scope}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="temporal_report.py 输出的 XLSX")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--module", choices=PROJECTIONS, required=True)
    parser.add_argument("--direction", choices=("fwd", "dgrad", "wgrad"), default="wgrad", help="默认 wgrad")
    parser.add_argument("--expert", type=int, help="专家投影需指定具体专家")
    parser.add_argument("--quantity", choices=("sum", "mean"), default="sum",
                        help="mean 绘制 Eₜ[Δ] 的空间统计，sum 绘制时间累计和的空间统计")
    parser.add_argument("--out", type=Path, required=True, help="输出 SVG 文件")
    args = parser.parse_args()
    if any(x is not None and x < 0 for x in (args.rank, args.layer, args.expert)):
        parser.error("rank、层号与专家号应非负")
    if args.module in PROJECTIONS[:4] and args.expert is not None:
        parser.error("注意力投影不带 --expert")
    if args.module in PROJECTIONS[4:] and args.expert is None:
        parser.error("专家投影需要 --expert <专家编号>")
    if args.out.suffix.lower() != ".svg":
        parser.error("--out 应使用 .svg 扩展名")
    try:
        plot_history(args.workbook, rank=args.rank, layer=args.layer, module=args.module,
                     direction=args.direction, expert=args.expert, quantity=args.quantity, out=args.out)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
