"""Stream saved operator statistics one (layer, rank, component) scope at a time."""
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path

_ROLES = {"Y": "fwd", "dX": "dgrad", "dW": "wgrad"}
_BOUNDARIES = {"raw_gemm", "applied_bf16"}
_HISTOGRAMS = ("histogram_ref_prob", "histogram_candidate_prob")


def layout(path):
    """Accept a run directory or the report directory copied from it."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"找不到结果目录 {root}")
    if (root / "records.jsonl").is_file():
        return root
    if (root / "report").is_dir() or (root / "checkpoints").is_dir():
        return root / "report"
    if root.name == "report" and (root.parent / "checkpoints").is_dir():
        return root
    raise ValueError(f"{root} 中找不到位置检查点或 report/records.jsonl")


def _scope(row):
    return row["layer"], row["rank"], row["component"]


def _raw_key(row):
    return (row["step"], row.get("expert"), row.get("microbatch"), row["role"],
            row["direction"], row["boundary"], tuple(row["shape"]),
            tuple(row.get("source_paths") or ()), tuple(row.get("source_keys") or ()))


def _is_output(row):
    return (row.get("role") in _ROLES and _ROLES[row["role"]] == row.get("direction")
            and row.get("boundary") in _BOUNDARIES)


def _operator_charts(report, row):
    rel = row.get("chart_js")
    if not rel:
        return None
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("charts",):
        raise ValueError(f"无效的图表路径 {rel}")
    path = report / path
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    prefix = "window.DSN_CHARTS[" + json.dumps(row["id"]) + "]="
    if not text.startswith(prefix) or not text.endswith(";"):
        raise ValueError(f"图表记录 ID 或封装与记录不符 {path}")
    try:
        data = json.loads(text[len(prefix):-1])
    except json.JSONDecodeError as err:
        raise ValueError(f"图表 JSON 无法解析 {path}：{err}") from err
    return {key: chart for key, chart in data.items()
            if key in _HISTOGRAMS or key.startswith(("segment_", "rank_band_"))}


def _entries(rows, report, charts):
    # A source scope can contain many operands and chart types. Retain only
    # the raw output statistics that can match a pair, plus the output rows.
    raw = {}
    outputs = []
    for row in rows:
        if not _is_output(row):
            continue
        part = row.get("quant_part")
        kind = row["kind"]
        if kind == "raw":
            if (row["run"] == "bf16" and part == "reference") or (
                    row["run"] != "bf16" and part == "output"):
                key = (row["run"], _raw_key(row))
                if key in raw:
                    raise ValueError(f"同一输出位置有多个原值统计：{_scope(row)}，{key}")
                raw[key] = row["metrics"]
        elif part == "output" and (kind == "pair" or
                (kind == "temporal" and row["role"] == "dW" and row["boundary"] == "raw_gemm")):
            outputs.append(row)
    for row in outputs:
        if row["kind"] == "temporal":
            yield row, None, None, None
        else:
            key = _raw_key(row)
            yield (row, raw.get((row.get("reference_run") or "bf16", key)),
                   raw.get((row["run"], key)), _operator_charts(report, row) if charts else None)


def _failed_report_scopes(report):
    # A standalone report can include partial checkpoints. Publication writes
    # every error and fatal issue with its owning scope; informational skips
    # alone do not make the producer mark a scope partial.
    path = report / "issues.csv"
    failed = set()
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for issue in csv.DictReader(stream):
                if (issue.get("severity") or "error") in ("error", "fatal"):
                    failed.add((int(issue["layer"]), int(issue["rank"]), issue["component"]))
    return failed


def iter_scopes(run_dir, *, charts=False, layers=None, ranks=None, components=None, with_signature=False):
    """Yield (scope, entries) for committed scopes matching optional filters.

    Consume each entries iterator before advancing to the next scope. Each
    entry contains the nested metric row, matched raw reference/candidate
    metric dictionaries, and optional shared-bin histogram charts. Missing
    raw rows or copied chart files are represented with None.
    """
    report = layout(run_dir)

    def accept(scope):
        layer, rank, component = scope
        return ((layers is None or layer in layers) and
                (ranks is None or rank in ranks) and
                (components is None or component in components))

    directory = report.parent / "checkpoints"
    paths = sorted(directory.glob("layer_*/rank_*/*.json.gz")) if report.name == "report" else []
    if paths:
        for path in paths:
            scope = (int(path.parent.parent.name.split("_", 1)[1]),
                     int(path.parent.name.split("_", 1)[1]), path.name[:-len(".json.gz")])
            if not accept(scope):
                continue
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                payload = json.load(stream)
            if tuple(payload["scope"]) != scope:
                raise ValueError(f"检查点路径与记录位置不符 {path}")
            if payload["status"] == "success":
                entries = _entries(payload["rows"], report, charts)
                yield (scope, entries, payload.get("signature")) if with_signature else (scope, entries)
        return
    records = report / "records.jsonl"
    if not records.is_file():
        raise ValueError(f"没有已提交的位置检查点，且缺少 {records}")
    failed = _failed_report_scopes(report)
    seen = set()
    with records.open(encoding="utf-8") as stream:
        for scope, rows in groupby((json.loads(line) for line in stream if line.strip()), key=_scope):
            if scope in seen:
                raise ValueError(f"{records} 同一位置的记录不连续：{scope}")
            seen.add(scope)
            if scope not in failed and accept(scope):
                entries = _entries(rows, report, charts)
                yield (scope, entries, None) if with_signature else (scope, entries)
