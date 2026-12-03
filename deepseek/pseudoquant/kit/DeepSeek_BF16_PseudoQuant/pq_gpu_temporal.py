"""Bounded FP64 device accumulation of signed error at fixed tensor coordinates."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from deepseek_numeric.temporal import _Summary, _open_accumulator


class GpuTemporalStorage:
    """Keep pairs of FP64 state tensors on the selected device within a shared budget.

    Larger series retain their state on the existing RAM-backed working filesystem.
    Their updates and prefix statistics still run on the selected device in chunks.
    """

    def __init__(self, device, budget_bytes, chunk_size):
        import torch

        if chunk_size < 1 or budget_bytes < 0:
            raise ValueError("Temporal chunk size must be positive and the resident budget nonnegative")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.budget_bytes = budget_bytes
        self.chunk_size = chunk_size
        self.resident_bytes = 0

    def _release(self, nbytes):
        self.resident_bytes -= nbytes

    def allocate(self, stack, path_prefix, shape):
        """Allocate, initialize, and account for the reference and error sums together."""
        import torch

        nbytes = 2 * math.prod(shape) * 8
        fits = nbytes <= self.budget_bytes - self.resident_bytes
        if fits and self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            reusable = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
            # The temporary tensors needed for the next FP64 update must also fit.
            workspace = max(64 << 20, self.chunk_size * 96)
            fits = nbytes + workspace <= free + max(0, reusable)
        if fits:
            try:
                reference = torch.zeros(shape, dtype=torch.float64, device=self.device)
                try:
                    delta = torch.zeros_like(reference)
                except torch.OutOfMemoryError:
                    del reference
                    raise
            except torch.OutOfMemoryError:
                if self.device.type != "cuda":
                    raise
            else:
                self.resident_bytes += nbytes
                stack.callback(self._release, nbytes)
                return reference, delta

        path = Path(path_prefix)
        reference = _open_accumulator(stack, path.with_name(path.name + "-ref.npy"), shape)
        delta = _open_accumulator(stack, path.with_name(path.name + "-delta.npy"), shape)
        # open_memmap('w+') creates new/truncated zero-initialized storage. A full
        # fill would unnecessarily scan both RAM-backed files before the first step.
        return reference, delta

    def update(self, ref, val, sum_ref, sum_delta):
        """Update both full-shaped sums and return a summary of the current valid cohort."""
        import torch

        from pq_gpu_common import iter_numeric_chunks

        shape = tuple(ref.shape)
        if any(tuple(t.shape) != shape for t in (val, sum_ref, sum_delta)):
            raise ValueError("Incompatible input or accumulated tensor shapes for temporal statistics")
        # The accumulators were allocated contiguous in logical, row-major order.
        base_flat = torch.as_tensor(sum_ref).view(-1)
        delta_flat = torch.as_tensor(sum_delta).view(-1)
        staging = base_flat.device != self.device
        start = 0
        summary = _Summary()
        partials = []
        with torch.no_grad():
            references = iter_numeric_chunks(ref, self.device, self.chunk_size)
            candidates = iter_numeric_chunks(val, self.device, self.chunk_size)
            for r, v in zip(references, candidates, strict=True):
                if r.ndim != 1 or r.shape != v.shape:
                    raise ValueError("Misaligned temporal chunks")
                if not r.numel():
                    continue
                stop = start + r.numel()
                base_view = base_flat[start:stop]
                delta_view = delta_flat[start:stop]
                base = base_view.to(self.device)
                delta = delta_view.to(self.device)
                # Promote each operand separately before subtracting. GEMM
                # outputs and reconstructed operands are often FP32 or BF16.
                r = r.to(torch.float64)
                v = v.to(torch.float64)
                valid = torch.isfinite(r) & torch.isfinite(v) & torch.isfinite(delta)
                delta.add_(v - r)
                base.add_(r)
                invalid = ~valid
                delta.masked_fill_(invalid, float("nan"))
                base.masked_fill_(invalid, float("nan"))

                if staging:
                    base_view.copy_(base)
                    delta_view.copy_(delta)
                partials.append(_chunk_summary(base, delta, valid))
                start = stop
                # Small reductions from many chunks share a single transfer/sync.
                if len(partials) == 256:
                    _merge_partials(summary, partials)
                    partials.clear()
            if partials:
                _merge_partials(summary, partials)
        if start != math.prod(shape):
            raise ValueError("Incomplete temporal input tensor")
        return summary


def _chunk_summary(reference, delta, valid):
    import torch

    count = valid.sum(dtype=torch.float64)
    zeros = torch.where(valid, delta, 0.)
    signal = torch.where(valid, reference, 0.)
    mean = zeros.sum() / count.clamp_min(1.)
    centered = torch.where(valid, delta - mean, 0.)
    low = torch.where(valid, delta, float("inf")).min()
    high = torch.where(valid, delta, -float("inf")).max()
    return torch.stack((count, mean, torch.dot(centered, centered), torch.dot(zeros, zeros),
                        torch.dot(signal, signal), torch.dot(zeros, signal), low, high))


def _merge_partials(summary, partials):
    """Merge centered moments without subtracting the square of a large mean."""
    import torch

    rows = torch.stack(partials).cpu().numpy()
    for row in rows:
        n = int(row[0])
        if n == 0:
            continue
        if not np.isfinite(row).all():
            raise FloatingPointError("FP64 temporal summary overflowed")
        mean, m2, energy, ref_energy, cross, low, high = map(float, row[1:])
        total = summary.count + n
        diff = mean - summary.mean
        summary.m2 += m2 + diff * diff * (summary.count / total) * n
        summary.mean += diff * (n / total)
        summary.count = total
        summary.energy += energy
        summary.ref_energy += ref_energy
        summary.cross += cross
        summary.low = min(summary.low, low)
        summary.high = max(summary.high, high)
