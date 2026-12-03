"""Read scalar metrics actually reported by a training/evaluation JSON export."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import PurePosixPath
import re


_REPORT_FILE = re.compile(
    r"(?:^|[_-])(?:accuracy|acc|metrics?|results?|reports?|summar(?:y|ies)|loss(?:es)?|"
    r"eval(?:uation)?|validation|trainer_state|train(?:ing)?[_-]logs?|log_history)(?=[_.-]|$)", re.I)
_RUN = re.compile(r"(?<![a-z0-9])(bf16|bfloat16|mxfp8)(?![a-z0-9])", re.I)
_STEP = re.compile(r"(?:global[_-]?)?(?:step|iter(?:ation)?)[_-]?(\d+)$", re.I)
# Ambiguous scalars retain their original metric name and unit.
_METRICS = set("""
loss train_loss eval_loss val_loss validation_loss lm_loss language_model_loss avg_loss
mean_loss ce mean_ce token_mean_ce cross_entropy cross_entropy_loss nll mean_nll
perplexity ppl train_ppl eval_ppl val_ppl router_z_loss router_aux_loss aux_loss
accuracy acc exact_match f1 acc_norm accuracy_pct accuracy_percent accuracy_percentage
num_correct correct_count num_examples num_samples total_samples valid_tokens token_count
num_tokens tokens total_tokens
""".split())
_COUNTS = set("num_correct correct_count num_examples num_samples total_samples valid_tokens "
              "token_count num_tokens tokens total_tokens".split())
_SKIP = set("""
config configs configuration training_args args hyperparameters hparams defaults thresholds
target targets expected expectations limits tolerances reference_thresholds predictions samples
examples prompt prompts per_example model_config optimizer scheduler tokenizer archive_manifest
""".split())
_SCOPES = {"train", "training", "eval", "evaluation", "test", "validation", "val", "dev"}
_TASK_PARENTS = {"tasks", "datasets", "results", "benchmarks"}
_CONTEXT = ("task", "dataset", "split", "phase", "train_scheme", "eval_scheme")


def is_report_name(name):
    """Accept JSON reports and JSONL records tagged with an optional line suffix."""
    clean = re.sub(r"(?:#L?\d+|:\d+)$", "", str(name), flags=re.I)
    base = PurePosixPath(clean.replace("\\", "/").replace("::", "/")).name.lower()
    if not base.endswith((".json", ".jsonl", ".ndjson")):
        return False
    return bool(_REPORT_FILE.search(base))


def _run(text):
    if not isinstance(text, str):
        return None
    options = {s.lower().replace("bfloat16", "bf16") for s in _RUN.findall(text)}
    return options.pop() if len(options) == 1 else None


def _pointer(parts):
    return "#" + "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def _context_value(obj, names):
    for name in names:
        v = obj.get(name)
        if isinstance(v, str) and 0 < len(v) <= 240:
            return v
    return None


def _integer_field(obj, names):
    for k in names:
        v = obj.get(k)
        if type(v) is int and v >= 0:
            return v
    return None


def _metric_name(key):
    # lm-evaluation-harness uses metric,filter names, e.g. acc,none.
    name, comma, filter_name = key.lower().partition(",")
    if name not in _METRICS or (comma and not re.fullmatch(r"[\w.-]{1,70}", filter_name)):
        return None
    return name + comma + filter_name


def _metric_scalar(key, value, parent, run):
    if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
        return None
    key = key.lower()
    direct = _metric_name(key)
    if direct:
        return run, direct
    markers = r"(bf16|bfloat16|mxfp8)"
    for pattern, reverse in ((markers + r"[_-](.+)", False), (r"(.+)[_-]" + markers, True)):
        match = re.fullmatch(pattern, key)
        if match:
            a, b = match.groups()
            fmt, metric = (b, a) if reverse else (a, b)
            if _metric_name(metric):
                return _run(fmt), _metric_name(metric)
    nested_metric = _metric_name(parent.lower()) if isinstance(parent, str) else None
    if nested_metric and re.fullmatch(markers, key):
        return _run(key), nested_metric
    return None


def _capture_loss_records(name, payload):
    """Unpack the two equivalent exports in the DeepSeek capture bundle.

    per_step_relative_error_pct is a one-based training-step sequence in this
    schema. The threshold is specified for the mean across the complete run.
    """
    file = PurePosixPath(name.replace("\\", "/").replace("::", "/"))
    basename = file.name.lower()
    if not isinstance(payload, dict) or basename not in {"accuracy_result.json", "final_report.json"}:
        return []
    prefix = ("accuracy",) if basename == "final_report.json" else ()
    block = payload.get("accuracy") if prefix else payload
    if not isinstance(block, dict):
        return []
    errors = block.get("per_step_relative_error_pct")
    steps = block.get("steps")
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)
    if not (isinstance(errors, list) and type(steps) is int and steps > 0 and
            steps == len(errors) and all(number(x) for x in errors)):
        return []
    summary_keys = ("mean_absolute_relative_loss_error_pct", "threshold_pct")
    summary = {k: block[k] for k in summary_keys if number(block.get(k))}
    verdict = block.get("status") if isinstance(block.get("status"), str) else None
    # The two files duplicate the report under different JSON pointers. Give
    # exact semantic duplicates the same IDs, while retaining differing reports.
    identity = json.dumps([str(file.parent), errors, steps, summary, verdict],
                          sort_keys=True, separators=(",", ":"))
    series = "loss-report-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
    base = dict(kind="observed", run="bf16_vs_mxfp8", rank=None, layer=None,
                microbatch=None, expert=None, component="training loss", role="reported",
                phase="train", source=name, report_series=series, report_steps=steps,
                dtype=None, shape=None, charts={})
    result = []
    for i, value in enumerate(errors):
        pointer = _pointer(prefix + ("per_step_relative_error_pct", i))
        metric = "per_step_relative_error_pct"
        result.append(dict(base, id=f"{series}-step-{i+1}", step=i+1, name="逐步 loss 相对偏差",
                           metrics={metric: value}, metric_sources={metric: pointer},
                           source_pointer=pointer))
    if summary:
        result.append(dict(base, id=series+"-summary", step=None, name="全程 loss 偏差验收",
                           metrics=summary, acceptance_status=verdict, source_pointer=_pointer(prefix),
                           metric_sources={k: _pointer(prefix + (k,)) for k in summary}))
    return result


def report_records(name, payload):
    """Return one observed row per source JSON object and unambiguous run group.

    Pass one parsed dict/list for JSON, or call once per JSONL line with a unique
    suffix (e.g. metrics.jsonl#L17). source_pointer and metric_sources use JSON
    Pointer escaping. The known capture loss sequence maps to training steps
    1 through the reported length. All other step IDs must be explicit. Results
    preserve reported units and counts accompany a recorded non-count metric.
    """
    name = str(name)
    if not is_report_name(name):
        return []
    parts = name.replace("\\", "/").replace("::", "/").split("/")
    run = next((r for r in map(_run, reversed(parts)) if r), None)
    step = rank = None
    for part in reversed(parts):
        step_match = _STEP.fullmatch(part)
        if step is None and step_match:
            step = int(step_match.group(1))
        rank_match = re.fullmatch(r"(?:global[_-]?)?rank[_-]?(\d+)", part, re.I)
        if rank is None and rank_match:
            rank = int(rank_match.group(1))
    output = _capture_loss_records(name, payload)

    def walk(node, path, ctx):
        if isinstance(node, list):
            for i, child in enumerate(node):
                if isinstance(child, (dict, list)):
                    walk(child, path + (i,), ctx)
            return
        if not isinstance(node, dict):
            return
        ctx = ctx.copy()
        for field in _CONTEXT:
            v = _context_value(node, (field,))
            if v:
                ctx[field] = v
        fmt = _context_value(node, ("run", "run_name", "train_scheme", "scheme", "format", "precision"))
        if _run(fmt):
            ctx["run"] = _run(fmt)
        for field, aliases in (("step", ("global_step", "step", "iteration")),
                               ("rank", ("global_rank", "rank", "rank_id"))):
            value = _integer_field(node, aliases)
            if value is not None:
                ctx[field] = value
        groups = defaultdict(dict)
        sources = defaultdict(dict)
        for key, value in node.items():
            parsed = _metric_scalar(key, value, path[-1] if path else None, ctx.get("run"))
            if parsed:
                group, metric = parsed
                # Preserve explicit aliases in a single object without overwriting.
                if metric in groups[group]:
                    metric = key
                groups[group][metric] = value
                sources[group][metric] = _pointer(path + (key,))
        for group, metrics in groups.items():
            if not any(k.split(",")[0] not in _COUNTS for k in metrics):
                continue
            pointer = _pointer(path)
            ident = json.dumps([name, pointer, group], ensure_ascii=False, separators=(",", ":"))
            phase = ctx.get("phase")
            task = ctx.get("task") or ctx.get("dataset")
            component = " / ".join(x for x in (phase, task, ctx.get("split")) if x) or "run"
            output.append({
                "id": "reported-" + hashlib.sha256(ident.encode()).hexdigest()[:24],
                "kind": "observed", "run": group or "unknown", "step": ctx.get("step"),
                "rank": ctx.get("rank"), "layer": None, "expert": None, "microbatch": None,
                "component": component, "role": "reported", "name": name + pointer,
                "dtype": None, "shape": None, "source": name, "source_pointer": pointer,
                "metric_sources": sources[group], "metrics": metrics, "charts": {},
                **{k: ctx[k] for k in _CONTEXT if k in ctx},
            })
        for key, child in node.items():
            if not isinstance(child, (dict, list)) or key.lower() in _SKIP:
                continue
            sub = ctx.copy()
            label = key.lower()
            branch_run = _run(key)
            if branch_run:
                sub["run"] = branch_run
            step_match = _STEP.fullmatch(label)
            if step_match:
                sub["step"] = int(step_match.group(1))
            if label in _SCOPES:
                sub["phase"] = label
            if (path and isinstance(path[-1], str) and path[-1].lower() in _TASK_PARENTS
                    and not branch_run and label not in _SCOPES and not step_match
                    and not _metric_name(label)):
                sub["task"] = key
            walk(child, path + (key,), sub)

    walk(payload, (), {"run": run, "step": step, "rank": rank})
    return output
