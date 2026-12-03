#!/usr/bin/env python3
"""Fit one distribution per selected report record and generate independent synthetic tensors."""
import argparse
import csv
import fnmatch
import hashlib
import html
import json
import math
import sys
from pathlib import Path

import numpy as np

from deepseek_numeric.simulation import (METHODS, METRICS, compare_histograms, fit, generated_stats,
                                         load_charts, profile, row_seed, write_samples)

FIELDS = {"ids":"id", "runs":"run", "steps":"step", "ranks":"rank", "layers":"layer",
          "components":"component", "roles":"role", "experts":"expert", "phases":"phase",
          "consumer_roles":"consumer_role", "microbatches":"microbatch"}


def comma(s):
    return [value.strip() for value in s.split(",") if value.strip()]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, type=Path, help="Full report containing records.jsonl and charts/")
    p.add_argument("--out", required=True, type=Path)
    for flag in FIELDS:
        p.add_argument("--" + flag.replace("_", "-"), default="", help="Comma-separated choices or glob patterns")
    p.add_argument("--kind", choices=("raw", "temporal"), default="raw")
    p.add_argument("--temporal-value", choices=("sum", "mean"), default="sum")
    p.add_argument("--method", default="auto", help="Comma-separated: auto,empirical,normal,laplace,student_t")
    p.add_argument("--cdf-threshold", type=float, default=.03, help="Maximum conditional CDF D for auto parametric selection")
    shape = p.add_mutually_exclusive_group()
    shape.add_argument("--shape", help="Positive dimensions separated by commas, or source for the observed shape")
    shape.add_argument("--count", type=int, help="Output elements per row and requested method, default 65536")
    p.add_argument("--dtype", choices=("bfloat16", "bf16", "float32"), default="float32")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nonfinite", choices=("preserve", "exclude"), default="preserve")
    p.add_argument("--chunk-size", type=int, default=262144)
    return p


def selected(args):
    filters = {key: comma(getattr(args, opt)) for opt, key in FIELDS.items()}
    return lambda row: all(not vals or any(fnmatch.fnmatchcase(str(row.get(key)), v) for v in vals)
                           for key, vals in filters.items())


def raw_sources(report, predicate):
    with (report / "records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("kind") == "raw" and predicate(row):
                    # Defer report file I/O until inside per-row error handling.
                    yield row, None


def report_html(path, results):
    def text(value):
        return html.escape(str(value))
    def svg(c):
        if not c:
            return "<p>无有限样本。</p>"
        x = np.asarray(c["x"])
        # Sign-preserving log display. The horizontal axis covers every plotted bin.
        nz = np.abs(x[x != 0])
        scale = max(np.median(nz) * .01, float(np.min(nz))) if len(nz) else 1.
        axis = np.sign(x) * np.log1p(np.abs(x)/scale)
        left, right = float(axis.min()), float(axis.max())
        coords = 24 + 448 * ((axis - left)/(right-left) if right != left else np.full_like(axis,.5))
        lines = []
        for field, color in (("source","#164b7d"), ("synthetic","#c05621")):
            points = " ".join(f"{a:.2f},{118-100*b:.2f}" for a,b in zip(coords,c[field]))
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
        return ('<svg width="500" height="150" viewBox="0 0 500 150"><path d="M24 18V118H472" fill="none" stroke="#888"/>'
                + ''.join(lines) + '<text x="4" y="21">1</text><text x="4" y="120">0</text>'
                + f'<text x="24" y="141">{x[0]:.3g}</text><text x="472" y="141" text-anchor="end">{x[-1]:.3g}</text></svg>')
    with path.open("w", encoding="utf-8") as f:
        f.write('<!doctype html><html lang="zh"><meta charset="utf-8"><title>合成数据分布复核</title>'
                '<style>body{font:16px system-ui;margin:2em;max-width:1000px}details{padding:.6em 0}'
                'table{border-collapse:collapse}th,td{padding:.3em .7em;border:1px solid #ccc}svg text{font:11px sans-serif}'
                '</style><h1>合成数据分布复核</h1><p>蓝线为采集值，橙线为生成值。曲线为有限元素在共同直方图分箱上的累积分布，'
                '横轴为带符号的对数尺度。CDF D 是两条曲线的最大绝对差。</p>')
        for r in results:
            label = " / ".join(str(r["source"].get(k)) for k in ("run","step","layer","component","role","expert")
                               if r["source"].get(k) is not None)
            f.write(f'<details><summary>{text(label)} · {text(r["requested_method"])} → {text(r["selected_method"])} · '
                    f'CDF D {text(r["generated_binned_cdf_distance"])}</summary>{svg(r["cdf_preview"])}'
                    '<table><tr><th>指标</th><th>采集</th><th>生成</th></tr>')
            for k in ("numel", "std", "abs_max", "abs_p99_9", "zero_fraction","excess_kurtosis"):
                f.write(f'<tr><td>{k}</td><td>{text(r["source_metrics"].get(k))}</td>'
                        f'<td>{text(r["generated_metrics"].get(k))}</td></tr>')
            f.write('</table></details>')
        f.write('</html>')


def run(args):
    report = args.report.resolve()
    if not (report / "records.jsonl").is_file() and (report / "report" / "records.jsonl").is_file():
        report /= "report"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.dtype = "bfloat16" if args.dtype == "bf16" else args.dtype
    methods = list(dict.fromkeys(comma(args.method)))
    if not methods or set(methods) - set(METHODS):
        raise ValueError(f"Unknown method list; choose from {METHODS}")
    if not 0 <= args.cdf_threshold <= 1 or args.chunk_size < 1:
        raise ValueError("Invalid CDF threshold or chunk size")
    if args.shape == "source":
        shape = None
    elif args.shape is None:
        shape = (65536 if args.count is None else args.count,)
    else:
        shape = tuple(int(d) for d in args.shape.split(","))
    if shape is not None and (not shape or min(shape) < 1):
        raise ValueError("Output dimensions must be positive")
    predicate = selected(args)
    if args.kind == "temporal":
        from deepseek_numeric.sim_temporal import iter_temporal_sources
        sources = iter_temporal_sources(report, args, matches=predicate)
    else:
        sources = raw_sources(report, predicate)
    results, issues, seen = [], [], set()
    for row, charts in sources:
        row_id = str(row["id"])
        if row_id in seen:
            raise ValueError(f"Duplicate source record ID {row_id!r}")
        seen.add(row_id)
        try:
            if isinstance(charts, Exception):
                raise charts
            charts = load_charts(report, row) if charts is None else charts
            p = profile(row, charts)
            models, automatic = fit(p, args.cdf_threshold)
            dims = tuple(map(int, row["shape"])) if shape is None else shape
            if not dims or min(dims) < 1:
                raise ValueError("Empty source shape; use --count or --shape with positive dimensions")
        except (ValueError, KeyError, OSError, TypeError) as err:
            issues.append(dict(source_id=row_id, reason=str(err)))
            continue
        for requested in methods:
            actual = automatic if requested == "auto" else requested
            if not p.x.size:
                actual = "empirical"  # Only zero or nonfinite classes can be sampled.
            if actual not in models:
                issues.append(dict(source_id=row_id, requested_method=requested,
                                   reason="The source has insufficient spread to estimate this family's scale"))
                continue
            source_key = (row_id + ":" + args.temporal_value if args.kind == "temporal" else row_id)
            seed = row_seed(args.seed, source_key, requested)
            record_name = hashlib.sha256(source_key.encode()).hexdigest()[:24]
            f = out / f'{record_name}.{requested}.{"bf16" if args.dtype == "bfloat16" else "f32"}.npy'
            try:
                gen = write_samples(f, p, models[actual], dims, args.dtype, seed, args.nonfinite, args.chunk_size)
                summary = generated_stats(f, args.dtype, seed, args.chunk_size)
                distance, curves = compare_histograms(charts["signed_hist"], summary["charts"]["signed_hist"])
            except (ValueError, OSError, OverflowError) as err:
                issues.append(dict(source_id=row_id, requested_method=requested, reason=str(err)))
                continue
            results.append(dict(source={k:row[k] for k in dict.fromkeys([*FIELDS.values(), "kind", "shape","path",
                                "temporal_series", "temporal_value", "temporal_source_file","temporal_samples",
                                "sampled_steps","latest_step"]) if k in row},
                                requested_method=requested, selected_method=actual, fit_candidates=models,
                                empirical_basis=p.basis, path=f.name, shape=list(dims), dtype=args.dtype,
                                numpy_storage="uint16_bf16_words" if args.dtype == "bfloat16" else "float32",
                                seed=seed, nonfinite=args.nonfinite, **gen,
                                source_metrics={k:row["metrics"].get(k) for k in METRICS},
                                generated_metrics={k:summary["metrics"].get(k) for k in METRICS},
                                generated_binned_cdf_distance=distance, cdf_preview=curves))
    manifest = dict(version=1, source_kind=args.kind, temporal_value=args.temporal_value if args.kind == "temporal" else None,
                    seed=args.seed, cdf_threshold=args.cdf_threshold,
                    selection_rule="Lowest finite-nonzero parametric CDF D at observed support/bin edges if within threshold; otherwise empirical. Degenerate populations use empirical.",
                    sample_model="Independent marginal samples per selected source. Output category counts use largest remainders. Empirical interpolation for histogram-only reports is uniform within each occupied bin.",
                    generated_distance="Maximum absolute finite CDF difference at common signed histogram bins, including zero.",
                    matched_sources=len(seen), outputs=results, issues=issues)
    temp = out / "manifest.json.partial"
    temp.write_text(json.dumps(manifest, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(out / "manifest.json")
    fields = [*dict.fromkeys(FIELDS.values()),"requested_method","selected_method","path","shape","dtype","seed",
              "empirical_basis","fit_cdf_distance","generated_binned_cdf_distance",
              *[prefix+k for k in METRICS for prefix in ("observed_","synthetic_")]]
    with (out/"fit_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({**r["source"], **r, "fit_cdf_distance":r["fit_candidates"][r["selected_method"]]["cdf_distance"],
                             **{"observed_"+k:v for k,v in r["source_metrics"].items()},
                             **{"synthetic_"+k:v for k,v in r["generated_metrics"].items()}})
    report_html(out / "fit_report.html", results)
    print(f'{len(seen)} source rows, {len(results)} generated tensors, {len(issues)} issues. {out/"manifest.json"}')
    for issue in issues[:5]:
        print(issue["reason"], file=sys.stderr)
    if not seen:
        print("No matching records. Confirm --kind and metadata filters.", file=sys.stderr)
    return 0 if results and not issues else 2


if __name__ == "__main__":
    try:
        raise SystemExit(run(cli().parse_args()))
    except (ValueError, FileNotFoundError, OSError) as err:
        raise SystemExit(str(err))
