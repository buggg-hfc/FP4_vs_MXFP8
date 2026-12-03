"""Batch plotting for the original B200 temporal checkpoint format."""
from collections import defaultdict
from html import escape
import math
from pathlib import Path


_TEMP_KINDS = (
    ("sum", "temporal_sum", "逐坐标有符号误差时间和 Sₜ"),
    ("mean", "temporal_mean", "逐坐标有符号误差时间均值 Mₜ"),
)
_TEMP_STATS = ("mean", "max", "min", "rms", "std")
_TEMP_DIRS = {"wgrad": "dW", "dgrad": "dX", "fwd": "前向"}


def _temporal_index(output, checkpoint, links, png):
    """Lazy navigation: the browser loads only the SVG selected by the reader."""
    with (output / "index.html").open("w", encoding="utf-8") as page:
        page.write("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>逐坐标累计误差曲线</title><style>
body{max-width:70em;margin:2em auto;padding:0 1em;font:16px/1.6 system-ui,sans-serif;color:#172d39}
table{border-collapse:collapse;margin:.5em 0 1.3em}td,th{text-align:left;border-bottom:1px solid #ddd;padding:.2em 1em .2em 0}
summary{cursor:pointer;font-weight:bold}a{color:#175574}details{margin-bottom:.5em}
</style><main><h1>逐坐标累计误差曲线</h1>""")
        page.write(f"<p>已提交断点 {escape(checkpoint)}。每张图按候选格式比较均值、有符号最大值、"
                   "有符号最小值、RMS 和总体标准差。时间和为同一坐标跨采样步的有符号误差和，"
                   "时间均值按各坐标的有效观测次数求平均。某专家在采样步没有新观测时，保留此前统计。</p>")
        for rank, direction in sorted(links, key=lambda key: (key[0], list(_TEMP_DIRS).index(key[1]))):
            page.write(f"<details><summary>rank {rank} · {_TEMP_DIRS[direction]}</summary>"
                       "<table><thead><tr><th>层</th><th>专家</th><th>投影</th><th>时间和</th><th>时间均值</th>"
                       "</tr></thead><tbody>")
            rows = links[rank, direction]
            for (layer, expert, module), outputs in sorted(
                    rows.items(), key=lambda item: (item[0][0], -1 if item[0][1] is None else item[0][1], item[0][2])):
                page.write(f"<tr><td>{layer}</td><td>{'—' if expert is None else expert}</td><td>{escape(module)}</td>")
                for key, _, _ in _TEMP_KINDS:
                    stem = outputs.get(key)
                    if stem is None:
                        page.write("<td>无有效观测</td>")
                        continue
                    svg = escape(f"svg/{stem}.svg", quote=True)
                    page.write(f'<td><a href="{svg}">SVG</a>')
                    if png:
                        png_path = escape(f"png/{stem}.png", quote=True)
                        page.write(f' · <a href="{png_path}">PNG</a>')
                    page.write("</td>")
                page.write("</tr>")
            page.write("</tbody></table></details>")
        page.write("</main></html>")


def temporal_gallery(run, output, *, png=False):
    """Build all committed temporal plots in one pass over rank-local history JSON."""
    from plot_pretrain import Chart, png_writer, render
    from plot_temporal import PANEL_LABELS
    from temporal_report import Snapshot, parse_group, read_json

    snapshot = Snapshot(run)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    convert = png_writer() if png else None
    links = defaultdict(dict)
    count = 0
    for rank, folder, state in snapshot.states():
        charts = {}
        ids = {entry["id"]: (*parse_group(entry), entry["operation"], entry["scheme"])
               for entry in state["entries"]}
        for step in state["sampled_steps"]:
            path = snapshot.data_file(folder / "history" / f"step-{step:08d}.json")
            record = read_json(path)
            if (record["version"], record["step"], record["rank"]) != (1, step, rank):
                raise ValueError(f"时间累计记录与采样步或 rank 不符：{path}")
            for entry in record["entries"]:
                layer, expert, module, direction, scheme = ids[entry["id"]]
                if direction not in _TEMP_DIRS:
                    raise ValueError(f"未知 GEMM 方向 {direction!r}：{path}")
                for kind, source, title in _TEMP_KINDS:
                    key = (layer, expert, module, direction, kind)
                    if key not in charts:
                        note = ("Σ(候选 − BF16) 按坐标累加。" if kind == "sum"
                                else "每个坐标的误差时间和除以其有效观测次数。")
                        if expert is not None and direction != "wgrad":
                            note += " 专家的行按本 rank 的路由 token 行槽对齐。"
                        charts[key] = Chart(title, note)
                    chart = charts[key]
                    for field, panel in zip(_TEMP_STATS, PANEL_LABELS):
                        value = entry[source][field] if entry["valid_coordinates"] else None
                        if value is not None and not math.isfinite(value):
                            raise ValueError(f"非有限统计量：{path} / {entry['id']} / {field}")
                        chart.put(panel, scheme, step, value)
        rank_total = 0
        for (layer, expert, module, direction, kind), chart in charts.items():
            scope = f"rank {rank}　层 {layer}　{module}　{_TEMP_DIRS[direction]}"
            if expert is not None:
                scope += f"　专家 {expert}"
            svg = render(chart, snapshot.spec.get("seed"), scope)
            if svg is None:
                continue
            expert_tag = "attention" if expert is None else f"E{expert:03d}"
            stem = Path(f"rank-{rank:05d}", direction, f"L{layer:03d}_{expert_tag}_{module}_{kind}")
            dest = output / "svg" / stem.with_suffix(".svg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(svg, encoding="utf-8")
            if convert:
                img = output / "png" / stem.with_suffix(".png")
                img.parent.mkdir(parents=True, exist_ok=True)
                convert(dest, img)
            links[rank, direction].setdefault((layer, expert, module), {})[kind] = stem.as_posix()
            rank_total += 1
        count += rank_total
        print(f"rank {rank}：{len(state['sampled_steps'])} 个采样步，已写入 {rank_total} 张累计曲线", flush=True)
    if not count:
        raise ValueError(f"已提交断点没有可绘制的累计误差摘要：{snapshot.folder}")
    _temporal_index(output, snapshot.folder.name, links, png)
    return count


def write_start_page(directory, snapshot, operators, temporal):
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>B200 预训练曲线</title>
<style>body{{font:17px/1.65 system-ui,sans-serif;color:#162e3c;max-width:48em;margin:5vh auto;padding:0 1em}}a{{color:#135d78}}</style>
<h1>B200 OLMoE 预训练曲线</h1><p>第 {snapshot.step} 步 · {snapshot.spec['world']} 个 rank</p>
<h2><a href="operators/index.html">训练、验证和算子误差</a></h2>
<p>{operators} 张图。按指标、投影和 GEMM 方向查看。四种候选格式使用 BF16 轨迹上的共同操作数。</p>
<h2><a href="temporal/index.html">逐坐标累计误差</a></h2>
<p>{temporal} 张图。按 rank、层、专家和投影查看前向、dX 和 dW。dW 的主要结果见“时间和”。</p></html>"""
    (directory / "index.html").write_text(page, encoding="utf-8")


def create_zip(directory):
    from tempfile import NamedTemporaryFile
    from zipfile import ZIP_DEFLATED, ZipFile

    target = directory.parent / (directory.name + ".zip")
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with ZipFile(temp_path, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(directory.parent))
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"可下载的图册：{target}", flush=True)


def main():
    import argparse
    import sys
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description="从 B200 temporal-v3 BF16 轨迹生成完整离线图册。")
    parser.add_argument("--run", required=True, type=Path, help="本次训练的 bf16 目录")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="原训练脚本目录，默认当前目录")
    parser.add_argument("--out", type=Path, help="新的图册目录，默认 bf16 同级的 plots_complete_stepXXXXXXXX")
    parser.add_argument("--png", action="store_true", help="同时导出全部 PNG，需 CairoSVG、rsvg-convert 或 Inkscape")
    parser.add_argument("--zip", action="store_true", help="在图册目录旁生成可下载的 ZIP")
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    if not all((project / name).is_file() for name in ("plot_pretrain.py", "temporal_report.py", "plot_temporal.py")):
        parser.error("请先进入 olmoe_native_temporal 项目目录，或通过 --project 指定它。")
    sys.path.insert(0, str(project))
    from temporal_report import Snapshot
    from plot_pretrain import png_writer, read_data, write_gallery

    run = args.run.expanduser().resolve()
    snapshot = Snapshot(run)
    if snapshot.spec.get("scheme") != "bf16":
        parser.error("--run 应指向 BF16 共同输入回放轨迹。")
    root = run.parent
    output_name = f"plots_complete_step{snapshot.step:08d}" + ("_png" if args.png else "")
    dest = (args.out or root / output_name).expanduser().resolve()
    if run == dest or run in dest.parents or dest in run.parents:
        parser.error("图册请放在训练目录旁或另一独立目录。")
    if dest.exists():
        parser.error(f"输出已存在：{dest}。可打开其中的 index.html，或用 --out 选择新的图册目录。")
    if args.zip and dest.with_name(dest.name + ".zip").exists():
        parser.error("同名 ZIP 已存在，请用 --out 指定新目录名称。")
    if args.png:
        png_writer()

    workbook = root / "diagnostics.xlsx"
    latest_input = max(p.stat().st_mtime_ns for p in
                       (snapshot.folder / "committed.json", run / "evaluation.jsonl", run / "metrics.jsonl") if p.is_file())
    if not workbook.is_file() or workbook.stat().st_mtime_ns < latest_input:
        from diagnostic_report import publish
        print(f"生成最终诊断工作簿：{workbook}", flush=True)
        publish(root)
    options = argparse.Namespace(by_module=True, module=None, direction=None, layer=None, expert=None,
                                 seed=snapshot.spec.get("seed"), trajectory="shadow", png=args.png)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".plots-", dir=dest.parent) as tmp:
        staged = Path(tmp) / "gallery"
        print(f"正在绘制训练和算子图：{workbook}", flush=True)
        operators = write_gallery(staged / "operators", read_data(workbook, options), options)
        print(f"算子与训练图已生成 {operators} 张。正在读取逐坐标误差的历史统计。", flush=True)
        temporal = temporal_gallery(run, staged / "temporal", png=args.png)
        if Snapshot(run).folder != snapshot.folder:
            raise ValueError("绘图期间断点发生变化，请在训练结束后运行。")
        write_start_page(staged, snapshot, operators, temporal)
        staged.rename(dest)
    print(f"完整图册：{dest / 'index.html'}", flush=True)
    if args.zip:
        create_zip(dest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as error:
        raise SystemExit(str(error))
