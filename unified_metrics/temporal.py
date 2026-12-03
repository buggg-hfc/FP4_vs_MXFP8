"""Coordinate-wise sums of signed dW errors evaluated on the BF16 grid."""
import math
import mmap
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from .stats import flat_chunk, round_bf16


_SCHEMA = "dw-coordinate-sum/applied_bf16/fp64/v1"


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _cpu_values(chunk):
    if isinstance(chunk, np.ndarray):
        return chunk
    return chunk.detach().cpu().numpy()


def _difference(reference, candidate, start, stop):
    ref = round_bf16(flat_chunk(reference, start, stop))
    val = round_bf16(flat_chunk(candidate, start, stop))
    if not isinstance(ref, np.ndarray) and not isinstance(val, np.ndarray) and ref.device == val.device:
        # One device-to-host transfer, even for two CUDA tensors.
        return _cpu_values(val.double() - ref.double())
    return np.subtract(_cpu_values(val), _cpu_values(ref), dtype=np.float64)


def _empty_moments():
    return (0, 0.0, 0.0, math.inf, -math.inf)


def _combine(a, b):
    """Chan merge of (n, mean, centered squared norm, min, max)."""
    na, ma, m2a, loa, hia = a
    nb, mb, m2b, lob, hib = b
    if not na:
        return b
    if not nb:
        return a
    n = na + nb
    shift = mb - ma
    return (n, ma + shift * (nb / n), m2a + m2b + shift * shift * na * (nb / n),
            min(loa, lob), max(hia, hib))


def _row(steps, moments):
    n, mean, m2, lo, hi = moments
    std = math.sqrt(m2 / n) if n else None
    return dict(step=steps[-1], sampled_steps=list(steps), n=n, mean=mean if n else None,
                min=lo if n else None, max=hi if n else None,
                rms=math.hypot(mean, std) if n else None, std=std)


def merge_temporal(rows):
    """Pool spatial statistics at the same observed step prefix, weighted by coordinates."""
    moments = _empty_moments()
    steps = None
    for row in rows:
        prefix = tuple(row["sampled_steps"])
        if not prefix or row["step"] != prefix[-1] or (steps is not None and prefix != steps):
            raise ValueError("cannot pool temporal rows with different sampled step prefixes")
        steps = prefix
        n = _integer(row["n"], "n", 0)
        if n:
            moments = _combine(moments, (n, row["mean"], n * row["std"] ** 2, row["min"], row["max"]))
    if steps is None:
        raise ValueError("no temporal rows to pool")
    return _row(steps, moments)


class DWAccumulator:
    """One model/rank/parameter/expert/scheme only. Call update once per observed step.

    The default keeps the FP64 sum on CPU. Passing scratch_dir uses temporary
    disk-backed arrays. An update constructs the next sum separately and publishes
    it only when every chunk has passed finite checks. One extra tensor is live
    during an update; other temporaries are bounded by chunk_elements.
    """

    def __init__(self, *, chunk_elements=262144, scratch_dir=None):
        self.chunk_elements = _integer(chunk_elements, "chunk_elements", 1)
        self.scratch_dir = Path(scratch_dir) if scratch_dir is not None else None
        self._sum = None
        self._steps = ()

    @property
    def sampled_steps(self):
        return self._steps

    @property
    def total(self):
        """Read-only FP64 view in the shape and coordinate order supplied to update."""
        if self._sum is None:
            return None
        view = self._sum.view()
        view.flags.writeable = False
        return view

    def _allocate(self, shape):
        size = math.prod(shape) * 8
        if self.scratch_dir is None or size == 0:
            return np.empty(shape, dtype=np.float64)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=self.scratch_dir) as backing:
            backing.truncate(size)
            buffer = mmap.mmap(backing.fileno(), size, access=mmap.ACCESS_WRITE)
        return np.ndarray(shape, dtype=np.float64, buffer=buffer)

    def update(self, step, reference, candidate):
        step = _integer(step, "step", 0)
        if self._steps and step <= self._steps[-1]:
            raise ValueError("dW observations must have strictly increasing, unique step numbers")
        if tuple(reference.shape) != tuple(candidate.shape):
            raise ValueError("reference and candidate dW shapes differ")
        shape = tuple(reference.shape)
        if self._sum is not None and shape != self._sum.shape:
            raise ValueError("dW shape changed in a temporal series")
        result = self._allocate(shape)
        target = result.reshape(-1)
        previous = self._sum.reshape(-1) if self._sum is not None else None
        moments = _empty_moments()
        for start in range(0, target.size, self.chunk_elements):
            stop = min(start + self.chunk_elements, target.size)
            values = target[start:stop]
            values[:] = _difference(reference, candidate, start, stop)
            if previous is not None:
                values += previous[start:stop]
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite BF16 dW difference or temporal sum at step {step}")
            n = values.size
            chunk = (n, float(values.mean()), n * float(values.var()),
                     float(values.min()), float(values.max()))
            moments = _combine(moments, chunk)
        self._sum = result
        self._steps += (step,)
        return _row(self._steps, moments)

    def save(self, path):
        """Atomically publish an uncompressed NumPy snapshot. The caller owns its path."""
        if self._sum is None:
            raise ValueError("cannot save an empty temporal series")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with temporary.open("wb") as output:
                np.savez(output, schema=_SCHEMA, sampled_steps=np.asarray(self._steps, dtype=np.int64),
                         sum_delta=self._sum)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, chunk_elements=262144, scratch_dir=None):
        """Restore a complete snapshot in bounded chunks, including in disk-backed mode."""
        acc = cls(chunk_elements=chunk_elements, scratch_dir=scratch_dir)
        with zipfile.ZipFile(path) as archive:
            with archive.open("schema.npy") as src:
                schema = np.load(src, allow_pickle=False).item()
            if schema != _SCHEMA:
                raise ValueError("incompatible temporal snapshot schema")
            with archive.open("sampled_steps.npy") as src:
                steps = np.load(src, allow_pickle=False)
            if (steps.ndim != 1 or steps.size == 0 or steps.dtype.kind != "i" or steps[0] < 0
                    or np.any(steps[1:] <= steps[:-1])):
                raise ValueError("invalid temporal snapshot step prefix")
            with archive.open("sum_delta.npy") as src:
                version = np.lib.format.read_magic(src)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(src)
                elif version == (2, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(src)
                else:
                    raise ValueError("unsupported temporal array header version")
                if fortran_order or dtype != np.float64:
                    raise ValueError("expected a C-order FP64 dW sum")
                nbytes = math.prod(shape) * dtype.itemsize
                if nbytes != archive.getinfo("sum_delta.npy").file_size - src.tell():
                    raise ValueError("inconsistent temporal tensor size")
                total = acc._allocate(shape)
                raw = memoryview(total.reshape(-1).view(np.uint8))
                for start in range(0, nbytes, acc.chunk_elements * 8):
                    buf = raw[start:start + acc.chunk_elements * 8]
                    if src.readinto(buf) != len(buf):
                        raise ValueError("truncated temporal snapshot")
                if not nbytes:
                    src.read(1)
        acc._sum = total
        acc._steps = tuple(int(s) for s in steps)
        return acc
