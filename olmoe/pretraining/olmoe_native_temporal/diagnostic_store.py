"""Journal of sampled operator statistics. Each file is one completed optimizer update."""
from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import re
import tempfile

from diagnostic_detail import group_key, group_order, validate_details

_VERSION = 2
_STEP_FILE = re.compile(r"step-([0-9]{8,})\.json\.gz\Z")
_TMP_PREFIX = ".writing-operator-step-"


class OperatorRows(list):
    """Legacy family rows plus independently typed detailed observations."""
    def __init__(self, rows=(), *, dw_rows=(), tensor_rows=()):
        super().__init__(rows)
        self.dw_rows = list(dw_rows)
        self.tensor_rows = list(tensor_rows)


def _cursor(step, minimum=1):
    if type(step) is not int or step < minimum:
        raise ValueError(f"step must be an integer >= {minimum}")
    return step


def _directory(run_dir):
    return Path(run_dir) / "diagnostics" / "steps"


def _filename(step):
    return f"step-{step:08d}.json.gz"


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _index(folder):
    if not folder.exists():
        return []
    items = []
    for path in folder.iterdir():
        match = _STEP_FILE.fullmatch(path.name)
        if match and not path.is_symlink() and path.is_file():
            step = int(match[1])
            if step > 0 and _filename(step) == path.name:
                items.append((step, path))
    return sorted(items)


def _row_key(row):
    return row["module"], row["operation"], row["band"]


def _check_rows(rows):
    seen = set()
    for row in rows:
        key = _row_key(row)
        if not all(isinstance(name, str) and name for name in key):
            raise ValueError(f"invalid diagnostic group {key!r}")
        if key in seen:
            raise ValueError(f"duplicate diagnostic group in one update: {key!r}")
        seen.add(key)
        raw = row["raw"]
        n, delta = raw["n"], raw["error_sum"]
        if (type(n) is not int or n < 0 or type(delta) not in (int, float)
                or not math.isfinite(delta) or (n == 0 and delta != 0)):
            raise ValueError(f"invalid paired sample count or signed error sum for {key!r}")


def _read_file(path, expected_step):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        record = json.load(stream)
    if (record.get("version") not in (1, _VERSION) or record.get("step") != expected_step
            or not isinstance(record.get("metadata"), dict) or not isinstance(record.get("rows"), list)):
        raise ValueError(f"unexpected operator summary schema or step in {path}")
    _check_rows(record["rows"])
    if record["version"] == 2:
        if not isinstance(record.get("dw_rows"), list) or not isinstance(record.get("tensor_rows"), list):
            raise ValueError(f"missing detailed operator rows in {path}")
        validate_details(record["dw_rows"], record["tensor_rows"])
    return record


def write_step(run_dir, step, rows, *, metadata=None):
    """Publish a rank-reduced step once, after the optimizer update. No model or gradient tensors."""
    _cursor(step)
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("operator summary metadata must be an object")
    dw_rows = sorted(getattr(rows, "dw_rows", ()),
                     key=lambda r: group_order(group_key(r) + (r["band"],)))
    tensor_rows = sorted(getattr(rows, "tensor_rows", ()),
                         key=lambda r: group_order(group_key(r) + (r["rank"], r["microbatch"])))
    validate_details(dw_rows, tensor_rows)
    rows = sorted(rows, key=_row_key)
    _check_rows(rows)
    record = dict(version=_VERSION, step=step, metadata=metadata or {}, rows=rows,
                  dw_rows=dw_rows, tensor_rows=tensor_rows)
    payload = json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    folder = _directory(run_dir)
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        _fsync_dir(folder.parent)
        _fsync_dir(folder.parent.parent)
    target = folder / _filename(step)
    # link() is atomic and never replaces an already published step, even for concurrent retries.
    with tempfile.NamedTemporaryFile(dir=folder, prefix=_TMP_PREFIX, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=3, mtime=0) as zipped:
                zipped.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            try:
                os.link(tmp, target)
            except FileExistsError:
                if _read_file(target, step) != json.loads(payload):
                    raise ValueError(f"operator summary already exists with different data at {target}") from None
        finally:
            tmp.unlink(missing_ok=True)
    _fsync_dir(folder)
    return target


def read_steps(run_dir, *, through_step=None):
    """Yield complete published steps in order. Set the inclusive bound to a committed checkpoint for reports."""
    if through_step is not None:
        _cursor(through_step, 0)
    for step, path in _index(_directory(run_dir)):
        if through_step is not None and step > through_step:
            break
        yield _read_file(path, step)


def prune_after(run_dir, step):
    """Under the exclusive run lock, discard observations newer than the recovered optimizer state."""
    _cursor(step, 0)
    folder = _directory(run_dir)
    if not folder.exists():
        return
    removed = False
    for cursor, path in _index(folder):
        if cursor > step:
            path.unlink()
            removed = True
    for path in folder.glob(_TMP_PREFIX + "*"):
        if path.is_file() and not path.is_symlink():
            path.unlink()
            removed = True
    if removed:
        _fsync_dir(folder)


@dataclass
class _Bias:
    n: int = 0
    total: float = 0.
    correction: float = 0.
    sampled_steps: int = 0

    def add(self, n, signed_sum):
        # Compensated running sum, since signed errors from many intervals can cancel.
        updated = self.total + signed_sum
        if abs(self.total) >= abs(signed_sum):
            self.correction += (self.total - updated) + signed_sum
        else:
            self.correction += (signed_sum - updated) + self.total
        self.n += n
        self.total = updated
        self.sampled_steps += int(n > 0)


class CumulativeBias:
    """Population-weighted mean over observed scalar pairs across sampled updates, with no repeated prefix."""
    def __init__(self):
        self.step = 0
        self._groups = {}

    def update(self, step, rows):
        if _cursor(step) <= self.step:
            raise ValueError("operator steps must be fed once each in strictly increasing order")
        per_group = defaultdict(list)
        seen = set()
        for row in rows:
            if row["band"] != "all":
                continue  # these same coordinates already contribute to the all-band raw moments
            module, op = row["module"], row["operation"]
            if (module, op) in seen:
                raise ValueError(f"duplicate all-band row for {module}, {op}")
            seen.add((module, op))
            raw = row["raw"]
            for key in (("overall", None, None), ("module", module, None), ("operation", None, op),
                        ("module_operation", module, op)):
                per_group[key].append(raw)
        for key, entries in per_group.items():
            if key not in self._groups:
                self._groups[key] = _Bias()
            self._groups[key].add(sum(r["n"] for r in entries), math.fsum(r["error_sum"] for r in entries))
        self.step = step

    def rows(self):
        rows = []
        for (scope, module, operation), state in sorted(self._groups.items()):
            signed_sum = state.total + state.correction
            rows.append(dict(step=self.step, scope=scope, module=module, operation=operation, n=state.n,
                             error_sum=signed_sum, mean_bias=signed_sum / state.n if state.n else None,
                             sampled_steps=state.sampled_steps))
        return rows


def iter_cumulative_bias(run_dir, *, through_step=None):
    """Stream cumulative E[delta] at each published sample. Other statistics remain per-update."""
    cumulative = CumulativeBias()
    for record in read_steps(run_dir, through_step=through_step):
        cumulative.update(record["step"], record["rows"])
        yield from cumulative.rows()
