"""Coordinate-wise accumulation of GEMM output error over sampled training steps.

Each process owns a private working directory. A native checkpoint links its immutable
files into each rank's checkpoint tree before the trainer publishes the commit.
Subsequent updates copy on write. On restart the only source of truth is the same
committed checkpoint which provided the model and optimizer.
"""
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np


VERSION = 1
_EXPERT = re.compile(r"(?:^|\.)experts\.\d+\.")
_OPERATIONS = {"fwd", "dgrad", "wgrad"}


def _read(path):
    with path.open(encoding="utf-8") as src:
        return json.load(src)


def _write(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".writing-", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(obj, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def _link(source, target):
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK, errno.ENOSYS):
            raise
        shutil.copyfile(source, target)


def _tree(source, target):
    target.mkdir()
    for f in sorted(source.iterdir()):
        if f.is_symlink() or not f.is_file():
            raise ValueError(f"Unexpected temporal state file: {f}")
        _link(f, target / f.name)


def _key(scheme, module, operation):
    return hashlib.sha256(json.dumps([scheme, module, operation], ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _range_rows(rows, columns, chunk_elements):
    stride = max(1, chunk_elements // columns)
    for lo in range(0, rows, stride):
        yield lo, min(rows, lo + stride)


def _writable(path, shape, dtype, chunk_elements):
    """Grow or fork a shared numpy file without touching any published checkpoint."""
    dtype = np.dtype(dtype)
    if not path.exists():
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    old = np.load(path, mmap_mode="r", allow_pickle=False)
    if old.dtype != dtype or old.shape[1:] != shape[1:] or old.shape[0] > shape[0]:
        raise ValueError(f"Cannot reopen temporal array {path} from {old.shape}/{old.dtype} as {shape}/{dtype}")
    if old.shape == shape and path.stat().st_nlink == 1:
        del old
        return np.load(path, mmap_mode="r+", allow_pickle=False)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".fork-", delete=False) as f:
        tmp = Path(f.name)
    try:
        out = np.lib.format.open_memmap(tmp, "w+", dtype=dtype, shape=shape)
        width = math.prod(shape[1:])
        for lo, hi in _range_rows(old.shape[0], width, chunk_elements):
            out[lo:hi] = old[lo:hi]
        os.replace(tmp, path)
        return out
    finally:
        tmp.unlink(missing_ok=True)


def _delta(reference, estimate, start, stop):
    # Native GEMM returns FP32. Match the SFT delta's FP32 subtraction before
    # promoting to the accumulator dtype; transfer only this slice from the GPU.
    ref, est = reference[start:stop], estimate[start:stop]
    if hasattr(ref, "detach"):
        return (est.detach().float() - ref.detach().float()).cpu().numpy()
    return np.subtract(np.asarray(est, dtype=np.float32), np.asarray(ref, dtype=np.float32),
                       dtype=np.float32)


class _SpatialMoments:
    """Pooled, centered FP64 moments over chunks of one already-accumulated tensor."""

    def __init__(self):
        self.n = 0
        self.origin = None
        self.center = 0.0
        self.m2 = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.totals = []

    def update(self, values):
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))
        self.totals.append(float(values.sum(dtype=np.float64)))
        if self.origin is None:
            self.origin = float(values.flat[0])
        # Shift before pooling to preserve small spreads around large offsets.
        centered = np.subtract(values, self.origin, dtype=np.float64)
        local_center = float(centered.mean(dtype=np.float64))
        centered -= local_center
        local_m2 = float(np.einsum("ij,ij->", centered, centered, dtype=np.float64))
        count = values.size
        combined = self.n + count
        difference = local_center - self.center
        self.m2 += local_m2 + difference * difference * (self.n / combined) * count
        self.center += difference * (count / combined)
        self.n = combined

    def finish(self):
        mean = math.fsum(self.totals) / self.n
        std = math.sqrt(self.m2 / self.n)
        return {"mean": mean, "min": self.minimum, "max": self.maximum,
                "std": std, "rms": math.hypot(mean, std)}


def _summary(total, counts, reference, estimate, chunk_elements):
    """Update and summarize in blocks, retaining the matrix for the next observation."""
    rows, cols = total.shape
    present = reference.shape[0]
    if np.any(counts[:present] == np.iinfo(np.uint32).max):
        raise OverflowError("Temporal row counts overflowed uint32")
    counts[:present] += 1
    sums, means = _SpatialMoments(), _SpatialMoments()
    for lo, hi in _range_rows(rows, cols, chunk_elements):
        obs_hi = min(hi, present)
        if lo < obs_hi:
            np.add(total[lo:obs_hi], _delta(reference, estimate, lo, obs_hi), out=total[lo:obs_hi])
        block = np.asarray(total[lo:hi])
        if not np.isfinite(block).all():
            raise FloatingPointError("Nonfinite coordinate in a temporal GEMM error sum")
        sums.update(block)
        means.update(np.divide(block, counts[lo:hi, None], dtype=np.float64))
    return {"valid_coordinates": rows * cols, "count_min": int(counts.min()), "count_max": int(counts.max()),
            "temporal_sum": sums.finish(), "temporal_mean": means.finish()}


class TemporalState:
    """One rank, one run; the trainer holds its ordinary exclusive run lock."""

    def __init__(self, run_dir, rank, *, dtype="float64", chunk_elements=262144):
        self.rank = int(rank)
        if self.rank < 0 or dtype not in ("float32", "float64") or int(chunk_elements) <= 0:
            raise ValueError("Use a nonnegative rank, float32/float64, and a positive chunk size")
        self.name = f"rank-{self.rank:05d}"
        self.work = Path(run_dir) / ".temporal-working" / self.name
        self.dtype = dtype
        self.chunk = int(chunk_elements)
        self.entries = {}
        self.steps = []
        self.current = None
        self.seen = set()
        self.ready = False

    def restore(self, checkpoint_dir_or_none, resume_step):
        if self.ready:
            raise RuntimeError("TemporalState.restore must run once at process startup")
        resume_step = int(resume_step)
        if (checkpoint_dir_or_none is None) != (resume_step == 0) or resume_step < 0:
            raise ValueError("Provide the committed checkpoint directory for nonzero resume_step")
        src = None if checkpoint_dir_or_none is None else Path(checkpoint_dir_or_none) / "temporal" / self.name
        if src is not None:
            if not (src / "state.json").is_file():
                raise ValueError(f"Checkpoint has no temporal state for {self.name}: {src}. "
                                 "A new instrumented trajectory is required to cover earlier steps.")
            state = _read(src / "state.json")
            if (state["version"], state["rank"], state["checkpoint_step"], state["dtype"]) != (
                    VERSION, self.rank, resume_step, self.dtype):
                raise ValueError(f"Incompatible temporal manifest {src}")
            self.steps = state["sampled_steps"]
            if (self.steps != sorted(set(self.steps)) or any(s <= 0 or s > resume_step for s in self.steps)
                    or state["last_sample_step"] != (self.steps[-1] if self.steps else 0)):
                raise ValueError(f"Inconsistent temporal sample history {src}")
            self.entries = {entry["id"]: entry for entry in state["entries"]}
            if len(self.entries) != len(state["entries"]):
                raise ValueError(f"Duplicate tensor IDs in {src}")
            for ident, e in self.entries.items():
                if (ident != _key(e["scheme"], e["module"], e["operation"])
                        or [e["sum_file"], e["count_file"]] != self._names(ident)):
                    raise ValueError(f"Inconsistent tensor ID in {src}")
                shape = tuple(e["shape"])
                for name, dims, dtype in ((e["sum_file"], shape, self.dtype),
                                          (e["count_file"], shape[:1], "uint32")):
                    data = np.load(src / name, mmap_mode="r", allow_pickle=False)
                    if data.shape != dims or data.dtype != np.dtype(dtype):
                        raise ValueError(f"Invalid temporal array {src / name}")
            if {p.name for p in (src / "history").iterdir()} != {f"step-{s:08d}.json" for s in self.steps}:
                raise ValueError(f"Incomplete temporal summary history {src}")
        if self.work.is_symlink():
            raise ValueError(f"Invalid temporal working location {self.work}")
        if self.work.exists():
            shutil.rmtree(self.work)
        self.work.mkdir(parents=True)
        for name in ("arrays", "history"):
            if src is None:
                (self.work / name).mkdir()
            else:
                _tree(src / name, self.work / name)
        self.ready = True

    @staticmethod
    def _names(ident):
        return [f"arrays/{ident}.sum.npy", f"arrays/{ident}.count.npy"]

    def begin(self, step):
        if not self.ready or self.current is not None:
            raise RuntimeError("Temporal state is not ready for a new sample")
        if type(step) is not int or step <= (self.steps[-1] if self.steps else 0):
            raise ValueError(f"Duplicate or out-of-order temporal step {step}")
        self.current = step
        self.seen = set()

    def observe(self, scheme, full_module_name, direction, reference, estimate):
        if self.current is None:
            raise RuntimeError("begin(step) must precede observation")
        if direction not in _OPERATIONS or not scheme or not full_module_name:
            raise ValueError("Invalid GEMM identity")
        dims = tuple(int(d) for d in reference.shape)
        if tuple(estimate.shape) != dims or len(dims) != 2:
            raise ValueError("Temporal replay expects reference and candidate with matching 2-D shapes")
        if min(dims) == 0:
            return
        ident = _key(scheme, full_module_name, direction)
        if ident in self.seen:
            raise ValueError(f"Repeated temporal GEMM in one sample: {scheme}/{full_module_name}/{direction}")
        self.seen.add(ident)
        entry = self.entries.get(ident)
        variable_rows = direction in {"fwd", "dgrad"} and _EXPERT.search(full_module_name) is not None
        if entry is None:
            sums, counts = self._names(ident)
            entry = {"id": ident, "scheme": scheme, "module": full_module_name, "operation": direction,
                     "alignment": "routed_token_slot_feature" if variable_rows else
                                  ("weight_coordinate" if direction == "wgrad" else "local_packed_position_feature"),
                     "sum_file": sums, "count_file": counts, "shape": list(dims),
                     "calls": 0, "first_step": self.current}
            self.entries[ident] = entry
        old_rows, cols = entry["shape"]
        if cols != dims[1] or (dims[0] != old_rows and not variable_rows):
            raise ValueError(f"Output shape or alignment changed for {full_module_name}/{direction}: "
                             f"{entry['shape']} vs {dims}")
        shape = max(old_rows, dims[0]), cols
        total = _writable(self.work / entry["sum_file"], shape, self.dtype, self.chunk)
        counts = _writable(self.work / entry["count_file"], shape[:1], "uint32", self.chunk)
        entry["stats"] = _summary(total, counts, reference, estimate, self.chunk)
        entry["calls"] += 1
        entry["shape"] = list(shape)
        entry["last_step"] = self.current

    def finish(self):
        if self.current is None:
            raise RuntimeError("No active temporal sample")
        entries = []
        for ident, e in sorted(self.entries.items()):
            row = {k: e[k] for k in ("id", "scheme", "module", "operation", "shape", "calls",
                                      "first_step", "last_step")}
            row.update(e["stats"], observed_step=ident in self.seen)
            entries.append(row)
        step = self.current
        _write(self.work / "history" / f"step-{step:08d}.json",
               {"version": VERSION, "step": step, "rank": self.rank, "entries": entries})
        self.steps.append(step)
        self.current = None
        self.seen.clear()

    def snapshot(self, checkpoint_dir, step):
        if not self.ready or self.current is not None or (self.steps and self.steps[-1] > step):
            raise RuntimeError("Cannot publish unfinished temporal state")
        parent = Path(checkpoint_dir) / "temporal"
        parent.mkdir(parents=True, exist_ok=True)
        final = parent / self.name
        if final.exists():
            raise FileExistsError(f"Temporal state already exists in checkpoint staging: {final}")
        with tempfile.TemporaryDirectory(dir=parent, prefix=f".{self.name}-") as tmp:
            stage = Path(tmp) / "ready"
            stage.mkdir()
            for name in ("arrays", "history"):
                _tree(self.work / name, stage / name)
            manifest = {"version": VERSION, "rank": self.rank, "dtype": self.dtype, "checkpoint_step": step,
                        "last_sample_step": self.steps[-1] if self.steps else 0, "sampled_steps": self.steps,
                        "entries": [self.entries[i] for i in sorted(self.entries)]}
            _write(stage / "state.json", manifest)
            os.rename(stage, final)
