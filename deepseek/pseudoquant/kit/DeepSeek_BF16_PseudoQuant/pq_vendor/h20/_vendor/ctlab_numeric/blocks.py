"""Active CCE Tensor Lab v0.8.2 block primitives specialized to the benchmark."""
from functools import lru_cache
import math

import torch
from torch.nn.functional import pad


CHUNK_ELEMENTS = 1 << 20


@lru_cache(maxsize=32)
def levels(name, device):
    if name == "e2m1":
        values = [0, .5, 1, 1.5, 2, 3, 4, 6]
    elif name == "e4m3":
        values = [m * 2.0 ** -9 for m in range(8)] + [
            (1 + m / 8) * 2.0 ** (e - 7) for e in range(1, 16)
            for m in range(8) if (e, m) != (15, 7)]
    else:
        raise ValueError(f"Unknown operand codebook {name!r}")
    return torch.tensor(values, dtype=torch.float32, device=device)


def nearest(x, table):
    """Index an increasing nonnegative codebook with midpoint ties to the even code."""
    high_index = torch.bucketize(x.contiguous(), table).clamp(max=table.numel() - 1)
    low_index = (high_index - 1).clamp(min=0)
    high, low = table[high_index], table[low_index]
    above, below = high - x, x - low
    select_low = (below < above) | ((below == above) & ((low_index & 1) == 0))
    return torch.where(select_low, low, high)


class Grouped:
    """Pad only at the end of each logical K axis and restore its original shape."""

    def __init__(self, x, axis, size):
        self.axis = axis
        moved = x.movedim(axis, -1)
        self.shape = moved.shape
        self.length = moved.shape[-1]
        self.rows = math.prod(moved.shape[:-1])
        matrix = moved.reshape(self.rows, self.length)
        self.data = pad(matrix, (0, (-self.length) % size)).reshape(self.rows, -1, size)

    def restore(self, values):
        values = values.reshape(self.rows, -1)[:, :self.length]
        return values.reshape(self.shape).movedim(-1, self.axis)


def _mx_groups(x, axis):
    group = Grouped(x, axis, 32)
    maximum = group.data.abs().amax(dim=-1, keepdim=True)
    exponent = (torch.frexp(maximum)[1] - 1 - 8).clamp(-127, 127)
    ones = torch.ones_like(maximum)
    # ceil(log2(amax / 448)), avoiding log2 rounding around the E8M0 boundary.
    exponent = (exponent + (maximum > 448 * torch.ldexp(ones, exponent)).int()).clamp(-127, 127)
    exponent = torch.where(maximum == 0, 0, exponent)
    scale = torch.ldexp(ones, exponent)
    normalized = group.data / scale
    code = torch.copysign(nearest(normalized.abs(), levels("e4m3", x.device)), normalized)
    return group.restore(code * scale)


def quantize_mxfp8_train(data, axis):
    if data.numel() <= CHUNK_ELEMENTS:
        return _mx_groups(data, axis)
    moved = data.movedim(axis, -1)
    length = moved.shape[-1]
    matrix = moved.reshape(-1, length)
    result = torch.empty_like(matrix)
    chunk_rows = max(1, CHUNK_ELEMENTS // length)
    for start in range(0, len(matrix), chunk_rows):
        result[start:start + chunk_rows] = _mx_groups(matrix[start:start + chunk_rows], -1)
    return result.reshape(moved.shape).movedim(-1, axis)
