"""Read dY quantization comparisons for one committed DeepSeek replay scope."""

from overall_input import _operator_charts


DY_USAGES = ("dgrad", "wgrad")
DY_PARTS = ("main", "effective")


def _view_key(row):
    # dgrad and wgrad can read different orientations of the same physical dY.
    # Use both the consumer view and the recorded source identity to match raw
    # moments to a comparison. Dtype changes between reference and candidate.
    fields = ("layer", "rank", "component", "expert", "microbatch", "step",
              "direction", "side", "quant_axis", "path", "key", "source_key",
              "source_call_id", "source_record_index", "source_consumer_role")
    return tuple(row.get(k) for k in fields) + (tuple(row["shape"]),)


def iter_dy_pairs(rows, report, *, charts=True, steps=None, schemes=None, parts=None, usages=None):
    """Yield (pair row, reference raw metrics, candidate raw metrics, chart data).

    `rows` must belong to one committed (layer, rank, component) scope. A
    missing optional raw/sidecar record yields None for that field. Each
    original comparison contributes once. Caller must retain direction
    (dgrad or wgrad) and quant_part (main or effective) as separate dimensions.
    Steps, schemes, parts and usages optionally take sets of allowed values.
    """
    raw = {}
    pairs = {}
    for row in rows:
        direction = row.get("direction")
        if (row.get("boundary") != "operand" or row.get("role") != "dY"
                or direction not in DY_USAGES
                or (usages is not None and direction not in usages)
                or (steps is not None and row["step"] not in steps)):
            continue
        kind, run, part = row["kind"], row["run"], row["quant_part"]
        reference = (kind, run, part) == ("raw", "bf16", "reference")
        if not reference:
            if (kind not in ("pair", "raw") or run == "bf16" or part not in DY_PARTS
                    or (parts is not None and part not in parts)
                    or (schemes is not None and run not in schemes)):
                continue
            if kind == "pair" and row.get("reference_run") != "bf16":
                raise ValueError(f"dY 配对参考不是 BF16：{row.get('id')}")
        key = (_view_key(row), run, part)
        target = pairs if kind == "pair" else raw
        if key in target:
            raise ValueError(f"同一位置出现重复的 dY {kind} 记录：{key}")
        target[key] = row if kind == "pair" else row["metrics"]

    for (view, run, part), row in pairs.items():
        yield (row, raw.get((view, "bf16", "reference")), raw.get((view, run, part)),
               _operator_charts(report, row) if charts else None)
