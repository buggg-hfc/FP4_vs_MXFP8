"""Identify real signals or a payload and multiplicative block scale for BF16 reconstruction."""
from __future__ import annotations

import re
from collections import Counter

_REAL = {"bfloat16", "float16", "float32", "float64"}
_PAYLOAD = {"float8_e4m3fn", "float8_e5m2", "uint8"}
_E8 = "float8_e8m0fnu"
_SIGNED = {"int8", "int16", "int32", "int64"}
_AUX = re.compile(r"(?:^|[.\[\]/_])(?:amax|scal(?:e|es|ing)|scaleinv|scaleinverse|scalefactor|exponent|exponents|metadata|meta|dtype|seed|offset|offsets|shape|indices|index|mask|stride|strides|padding|zero_point|zeropoint)(?:$|[.\[\]/_])", re.I)
_SCALE = re.compile(r"(?:^|[.\[\]/_])(?:scale|scales|scalefactor|scale_factor|dequant_scale|exponents?|e8m0)(?:$|[.\[\]/_])", re.I)
_INVERSE = re.compile(r"(?:scale.*(?:inv|recip)|(?:inv|recip).*scale)", re.I)
_PARENT = re.compile(r"^(.*?)(\[\d+\])$|^(.*)[./]([^./]*)$")
_OPTIONS = {"quant_axis", "scale_layout", "element_format", "scale_format"}
_FIELDS = {"element_format": ("element_format", "elem_format", "element_dtype", "fp8_format", "payload_format", "payload_dtype"),
           "scale_format": ("scale_format", "scale_encoding", "scale_dtype"),
           "scale_layout": ("scale_layout",), "quant_axis": ("quant_axis", "block_axis", "mx_axis")}
_ROLE = {"A": ("A", "activation", "activations"), "dA": ("dA", "activation_grad", "activation_grads")}


def _parent(key):
    m = _PARENT.match(key)
    if m is None:
        return "", key
    return (m[1], m[2]) if m[1] is not None else (m[3], m[4])


def _stem(key):
    _, leaf = _parent(key.lower())
    parts = [p for p in leaf.split("_") if p not in {"quant", "quantized", "tensor", "raw", "payload",
             "data", "fp8", "mxfp8", "q", "values", "scale", "scales", "block", "e8m0",
             "dequant", "multiplier", "factor", "exponent", "exponents", "e4m3fn", "e5m2"}]
    return "_".join(parts)


def _format(field, value):
    if field == "quant_axis":
        if type(value) is int:
            return value
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value)
        return None
    v = str(value).lower().removeprefix("torch.").strip()
    if field == "element_format":
        return {"e4m3": "e4m3fn", "e4m3fn": "e4m3fn", "float8_e4m3fn": "e4m3fn",
                "e5m2": "e5m2", "float8_e5m2": "e5m2", "numeric": "numeric", "real": "real"}.get(v)
    if field == "scale_format":
        return {"e8m0": "e8m0", "e8m0fnu":"e8m0", "float8_e8m0fnu": "e8m0", "ue8m0":"e8m0",
                "numeric": "numeric", "multiplier": "numeric", "exponent": "exponent",
                "unbiased_exponent": "exponent"}.get(v)
    return v if v in {"cann-paired", "compact", "auto"} else None


def _meta_options(meta, role, key):
    if isinstance(meta, dict) and ("layer_meta" in meta or "checkpoint_meta" in meta):
        return {**_meta_options(meta.get("layer_meta"), role, key),
                **_meta_options(meta.get("checkpoint_meta"), role, key)}
    return _scoped_options(meta, role, key)


def _role_record(meta, role):
    if not isinstance(meta, dict):
        return {}
    layer = meta.get("layer_meta", meta)
    if isinstance(layer, dict):
        for label in _ROLE.get(role, (role,)):
            if isinstance(layer.get(label), dict):
                return layer[label]
    return {}


def _real_meta_issue(src, meta, role):
    # This dump's layer meta describes each stored operand and separately names
    # the training quantization recipe, even when the serialized leaves are BF16.
    record = _role_record(meta, role)
    dtype = str(record.get("dtype", "")).lower().removeprefix("torch.")
    shape = record.get("shape")
    matches_shape = isinstance(shape, (tuple, list)) and tuple(shape) == src.shape
    if dtype == src.dtype and matches_shape:
        return None
    if src.key == "" and isinstance(shape, (tuple, list)) and not matches_shape:
        return f"Layer metadata declares {list(shape)} for {role}, checkpoint has {src.shape}."
    if src.key == "" and dtype and dtype != src.dtype:
        return f"Layer metadata declares dtype {dtype} for {role}, checkpoint has {src.dtype}."
    declared = _meta_options(meta, role, src.key).get("element_format")
    if declared and declared != "real":
        return (f"Stored tensor has dtype {src.dtype}; metadata declares element_format={declared}. "
                "Specify a real payload rule for reconstructed values, or a numeric payload "
                "rule with its scale for unscaled numeric FP8 elements.")
    return None


def _scoped_options(meta, role, key):
    """Read only global explicit fields, the selected role, and that tensor's specific metadata."""
    if not isinstance(meta, dict):
        return {}
    parents = [meta]
    for scope in ("mxfp8", "quantization", "quant_config", "encoding", "metadata", "meta"):
        if isinstance(meta.get(scope), dict):
            parents.append(meta[scope])
    role_names = _ROLE.get(role, (role,))
    for parent in list(parents):
        for label in role_names:
            if isinstance(parent.get(label), dict):
                parents.append(parent[label])
    for parent in list(parents):
        for label in ("tensors", "signals", "payloads"):
            entries = parent.get(label)
            if isinstance(entries, dict) and isinstance(entries.get(key), dict):
                parents.append(entries[key])
        if key and isinstance(parent.get(key), dict):
            parents.append(parent[key])
    # Scalar annotations can live beside a tensor leaf in its nested checkpoint object.
    path = meta
    for name, index in re.findall(r"(?:^|\.)([^.\[\]]+)|\[(\d+)\]", key):
        if name:
            path = path.get(name) if isinstance(path, dict) else None
        elif isinstance(path, list) and int(index) < len(path):
            path = path[int(index)]
        else:
            path = None
        if isinstance(path, dict):
            parents.append(path)
            for label in ("metadata", "meta", "encoding"):
                if isinstance(path.get(label), dict):
                    parents.append(path[label])
    options = {}
    for scope in parents:
        for field, names in _FIELDS.items():
            for name in names:
                if name in scope:
                    val = _format(field, scope[name])
                    if val is not None:
                        options[field] = val
    return options


def _could_scale(payload, scale, options):
    """A shape must be compatible with at least one declared compact or CANN-paired layout."""
    shape = list(payload.shape)
    axis = options.get("quant_axis")
    axes = range(len(shape)) if axis is None else (axis,)
    for j in axes:
        if not -len(shape) <= j < len(shape):
            continue
        j %= len(shape)
        expected = shape.copy()
        groups = (expected[j] + 31) // 32
        expected[j] = groups
        paired = expected.copy()
        paired[j] = (groups + 1) // 2
        paired.append(2)
        layout = options.get("scale_layout", "auto")
        if layout in {"auto", "compact"} and list(scale.shape) == expected:
            return True
        if layout in {"auto", "cann-paired"} and list(scale.shape) == paired:
            return True
    return False


def _options(values=None):
    return {"quant_axis": None, "element_format": "auto", "scale_format": "auto", "scale_layout": "auto",
            **(values or {})}


def _signal(src, scale, values):
    options = _options(values)
    numeric = src.dtype in _REAL and options["element_format"] == "numeric"
    if src.dtype in _REAL and not numeric:
        if scale is not None or options["element_format"] not in {"auto", "real"}:
            raise ValueError("An already-real floating tensor cannot be paired with an MX scale.")
        return src, None, _options({"element_format": "real"})
    if src.dtype not in _PAYLOAD and not numeric:
        raise ValueError(f"Unsupported signal dtype {src.dtype!r}.")
    if src.dtype == "uint8" and options["element_format"] not in {"e4m3fn", "e5m2"}:
        raise ValueError("Raw uint8 payload needs a declared element_format (e4m3fn or e5m2).")
    if scale is None:
        raise ValueError("FP8 payload has no matching block scale.")
    if scale is src:
        raise ValueError("Payload and scale keys must differ.")
    if not _could_scale(src, scale, options):
        raise ValueError(f"Scale {scale.key!r} {scale.shape} is incompatible with payload {src.shape} for this layout/axis.")
    if options["scale_format"] == "auto":
        if scale.dtype in {_E8, "uint8"}:
            options["scale_format"] = "e8m0"
        elif scale.dtype in _REAL and re.search(r"(?:dequant(?:ization)?[_.]?scale|multiplier)", scale.key, re.I):
            options["scale_format"] = "numeric"
        elif scale.dtype in _SIGNED and re.search(r"(?:unbiased[_.]?exp(?:onent)?s?)", scale.key, re.I):
            options["scale_format"] = "exponent"
        else:
            raise ValueError(f"Scale {scale.key!r} ({scale.dtype}) needs declared multiplier or exponent semantics.")
    return src, scale, options


def plan_sources(sources, meta, role, rules=None):
    """Return ([(payload, scale|None, options)], skipped_by_key, problems_by_key).

    Match sibling paths and block geometry. Multiple assignable scales, shape mismatches,
    or unsupported byte formats produce issues. Exact-key JSON rules override automatic matching.
    """
    sources = list(sources)
    by_key = {src.key: src for src in sources}
    duplicates = [k for k, n in Counter(src.key for src in sources).items() if n > 1]
    if duplicates:
        return [], {}, {k: "Duplicate flattened tensor key; cannot disambiguate checkpoint leaves." for k in duplicates}
    plans, skipped, problems = [], {}, {}
    used, explicit, helpers = set(), set(), set()
    rules = rules or []
    if not isinstance(rules, list):
        raise ValueError("Decoder rules must be a JSON array.")
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("payload_key"), str):
            raise ValueError("Each decoder rule must declare an exact string payload_key.")
        if rule.get("role", "*") not in {"*", "A", "dA"}:
            raise ValueError(f"Invalid role in decoder rule: {rule.get('role')!r}")
        if rule.get("role", "*") not in {"*", role}:
            continue
        k = rule["payload_key"]
        if k in explicit:
            raise ValueError(f"Multiple rules apply to {role} key {k!r}.")
        explicit.add(k)
        sk = rule.get("scale_key")
        if sk is not None:
            if not isinstance(sk, str):
                raise ValueError("scale_key must be an exact string or null.")
            helpers.add(sk)
        if k not in by_key or (sk is not None and sk not in by_key):
            problems[k] = f"Decoder rule key not present here (payload={k!r}, scale={sk!r})."
            continue
        extras = rule.keys() - (_OPTIONS | {"role", "payload_key", "scale_key"})
        if extras:
            raise ValueError(f"Unrecognized decoder rule fields: {sorted(extras)}")
        try:
            options = {opt: rule[opt] for opt in _OPTIONS if opt in rule}
            plans.append(_signal(by_key[k], by_key.get(sk), options))
            if sk is not None:
                used.add(sk)
        except (ValueError, TypeError) as exc:
            problems[k] = str(exc)

    # A known typed E8M0 scale or an explicitly named scale can pair with one sibling.
    named = {s.key for s in sources if s.dtype == _E8 or _SCALE.search(s.key)}
    helpers |= named
    inferred = []
    candidates = [s for s in sources if s.key not in explicit and s.key not in helpers and
                  s.dtype in _PAYLOAD and not _AUX.search(s.key) and s.shape]
    for src in candidates:
        parent, leaf = _parent(src.key)
        options = _meta_options(meta, role, src.key)
        sibs = [v for v in sources if v.key != src.key and _parent(v.key)[0] == parent and
                v.key in named and not _INVERSE.search(v.key)]
        # Tuple positions carry no field labels. Infer the second position's role
        # only for a native FP8 first position paired with an E8M0 or byte scale.
        if leaf == "[0]" and src.dtype.startswith("float8_"):
            sibling = by_key.get(parent + "[1]")
            if sibling is not None and sibling.dtype in {"uint8", _E8}:
                sibs = [v for v in sibs if v.key != sibling.key] + [sibling]
                helpers.add(sibling.key)
        possible = [v for v in sibs if _could_scale(src, v, options)]
        stem_match = [v for v in possible if _stem(src.key) and _stem(v.key) == _stem(src.key)]
        possible = stem_match or possible
        if len(possible) == 1:
            inferred.append((src, possible[0], options))
        else:
            msg = "Missing compatible sibling block scale" if not possible else "Ambiguous block scales"
            problems[src.key] = f"{msg} for {src.shape}; candidate keys: {[s.key for s in sibs]}. Supply an exact decoder rule."
    reuse = Counter(s.key for _, s, _ in inferred)
    for src, scale, options in inferred:
        if src.key in helpers:
            continue
        if reuse[scale.key] > 1 or scale.key in used:
            problems[src.key] = f"Multiple payloads match scale {scale.key!r}; declare each pair explicitly."
            continue
        try:
            plans.append(_signal(src, scale, options))
            used.add(scale.key)
        except (ValueError, TypeError) as exc:
            problems[src.key] = str(exc)

    for src in sources:
        k = src.key
        if k in explicit:
            continue
        if k in helpers:
            problems.pop(k, None)
            skipped[k] = "Block scale used for reconstruction" if k in used else "Scale or scale metadata"
        elif k in problems or src.dtype in _PAYLOAD and any(src is p for p, _, _ in plans):
            continue
        elif _AUX.search(k) or not src.shape:
            skipped[k] = "Auxiliary metadata or scalar"
        elif src.dtype in _REAL:
            issue = _real_meta_issue(src, meta, role)
            if issue:
                problems[k] = issue
            else:
                plans.append(_signal(src, None, {}))
        else:
            problems[k] = f"Unrecognized signal payload dtype {src.dtype!r}; inspect schema."
    return plans, skipped, problems
