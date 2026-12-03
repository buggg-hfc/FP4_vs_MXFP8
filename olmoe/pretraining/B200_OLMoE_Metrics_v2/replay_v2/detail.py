"""CPU-only schema and cumulative rules for layer/expert GEMM diagnostics."""
from collections import defaultdict
from dataclasses import dataclass
import math


BAND_EDGES = (0, 10, 30, 50, 70, 100)
BANDS = ("all", *(f"{lo}-{hi}" for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:])))
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
EXPERT = ("up_proj", "gate_proj", "down_proj")
DIRECTIONS = ("fwd", "dgrad", "wgrad")
GROUP_FIELDS = ("layer", "expert", "module", "operation")
TENSOR_RAW_FIELDS = ("n", "ref_energy", "dot_product", "orthogonal_energy")


def operator_groups(layers, experts):
    """The same ordered slot manifest on every rank, including idle experts."""
    result = []
    for layer in layers:
        for expert, modules in [(None, ATTENTION), *((i, EXPERT) for i in experts)]:
            for module in modules:
                for operation in DIRECTIONS:
                    result.append(dict(layer=layer, expert=expert, module=module, operation=operation))
    return result


def group_key(row):
    layer, expert, module, operation = (row[k] for k in GROUP_FIELDS)
    if type(layer) is not int or layer < 0:
        raise ValueError("invalid diagnostic layer")
    if expert is not None and (type(expert) is not int or expert < 0):
        raise ValueError("invalid diagnostic expert")
    if (module not in (*ATTENTION, *EXPERT) or operation not in DIRECTIONS
            or (module in ATTENTION) != (expert is None)):
        raise ValueError("inconsistent diagnostic projection/expert/direction")
    return layer, expert, module, operation


def group_order(key):
    layer, expert, module, operation, *tail = key
    return layer, -1 if expert is None else expert, module, operation, *tail


def tensor_metrics(raw):
    n, ref, dot, orth = (raw[k] for k in TENSOR_RAW_FIELDS)
    if not n:
        return None, None, "not_observed"
    if not ref:
        return None, None, "zero_reference_energy"
    return dot / ref, math.sqrt(orth / ref), "ok"


def validate_details(dw_rows, tensor_rows):
    dw_seen, tensor_seen = set(), set()
    for row in dw_rows:
        key = group_key(row) + (row["band"],)
        if row["operation"] != "wgrad" or row["band"] not in BANDS or key in dw_seen:
            raise ValueError("invalid or duplicate detailed dW band")
        dw_seen.add(key)
        for field in ("n", "calls", "population"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"invalid detailed dW {field}")
        total = row["error_sum"]
        if (type(total) not in (int, float) or not math.isfinite(total)
                or (not row["n"] and total != 0)):
            raise ValueError("invalid detailed dW signed sum")
    for row in tensor_rows:
        key = group_key(row) + (row["rank"], row["microbatch"])
        if key in tensor_seen:
            raise ValueError("duplicate tensor observation")
        tensor_seen.add(key)
        if any(type(row[k]) is not int or row[k] < 0 for k in ("rank", "microbatch")):
            raise ValueError("invalid tensor rank/microbatch")
        raw = row["raw"]
        if type(raw["n"]) is not int or raw["n"] < 0:
            raise ValueError("invalid tensor element count")
        for k in TENSOR_RAW_FIELDS[1:]:
            if type(raw[k]) not in (int, float) or not math.isfinite(raw[k]):
                raise ValueError("nonfinite full-tensor summary")
        if min(raw["ref_energy"], raw["orthogonal_energy"]) < 0:
            raise ValueError("negative tensor energy")
        if raw["ref_energy"] == 0 and raw["dot_product"] != 0:
            raise ValueError("nonzero dot product with a zero reference")
        shape = row["shape"]
        if raw["n"]:
            if (not isinstance(shape, list) or len(shape) != 2
                    or any(type(v) is not int or v < 1 for v in shape)
                    or math.prod(shape) != raw["n"]):
                raise ValueError("tensor shape and population disagree")
        elif shape is not None or any(raw[k] for k in TENSOR_RAW_FIELDS[1:]):
            raise ValueError("an unobserved tensor must have no shape or energy")
        alpha, orth, _ = tensor_metrics(raw)
        if any(v is not None and not math.isfinite(v) for v in (alpha, orth)):
            raise ValueError("nonfinite tensor metric")


@dataclass
class _Sum:
    value: float = 0.
    correction: float = 0.

    def add(self, x):
        y = self.value + x
        if abs(self.value) >= abs(x):
            self.correction += (self.value - y) + x
        else:
            self.correction += (x - y) + self.value
        self.value = y

    @property
    def total(self):
        return self.value + self.correction


class DetailCumulative:
    """dW is coordinate weighted; tensor metrics average valid per-step means."""
    def __init__(self):
        self.step = 0
        self.dw = {}
        self.tensors = {}

    def update(self, step, dw_rows, tensor_rows):
        if type(step) is not int or step <= self.step:
            raise ValueError("detailed steps must increase without duplicates")
        validate_details(dw_rows, tensor_rows)
        for row in dw_rows:
            key = group_key(row) + (row["band"],)
            state = self.dw.setdefault(key, dict(n=0, sampled_steps=0, error_sum=_Sum()))
            state["n"] += row["n"]
            state["sampled_steps"] += int(row["n"] > 0)
            state["error_sum"].add(row["error_sum"])
        per_step = defaultdict(list)
        for row in tensor_rows:
            key = group_key(row)
            state = self.tensors.setdefault(key, dict(valid_steps=0, valid_tensors=0,
                                                      alpha_sum=_Sum(), orthogonal_sum=_Sum()))
            alpha, orth, status = tensor_metrics(row["raw"])
            if status == "ok":
                per_step[key].append((alpha, orth))
        for key, values in per_step.items():
            state = self.tensors[key]
            state["valid_steps"] += 1
            state["valid_tensors"] += len(values)
            state["alpha_sum"].add(math.fsum(v[0] for v in values) / len(values))
            state["orthogonal_sum"].add(math.fsum(v[1] for v in values) / len(values))
        self.step = step

    def dw_rows(self):
        for key, state in sorted(self.dw.items(), key=lambda item: group_order(item[0])):
            n = state["n"]
            total = state["error_sum"].total
            yield dict(zip(GROUP_FIELDS, key[:4]), step=self.step, band=key[4], n=n,
                       error_sum=total, signed_mean=total / n if n else None,
                       sampled_steps=state["sampled_steps"])

    def tensor_rows(self):
        for key, state in sorted(self.tensors.items(), key=lambda item: group_order(item[0])):
            n = state["valid_steps"]
            yield dict(zip(GROUP_FIELDS, key), step=self.step, valid_steps=n,
                       valid_tensors=state["valid_tensors"],
                       alpha_mean=state["alpha_sum"].total / n if n else None,
                       orthogonal_relative_l2_mean=state["orthogonal_sum"].total / n if n else None)
