"""Preserve stored real values or decode OCP MXFP8 tensors to BF16 in bounded row chunks."""
from __future__ import annotations

import math

import numpy as np
import torch


_FPS = {'e4m3fn': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}
_REAL = {torch.bfloat16, torch.float16, torch.float32, torch.float64}
_E8 = getattr(torch, 'float8_e8m0fnu', None)


def _get(value):
    tensor = value if isinstance(value, torch.Tensor) else getattr(value, '_tensor', None)
    if tensor is None:
        raise ValueError('Tensor storage is unavailable; use it while the checkpoint is open.')
    if tensor.device.type != 'cpu' or tensor.layout != torch.strided or tensor.is_quantized:
        raise ValueError('MX decoder requires dense CPU tensor storage.')
    return tensor.detach()


def _axis(value, ndim):
    if not isinstance(value, int) or not -ndim <= value < ndim:
        raise ValueError(f'Axis {value!r} is invalid for a tensor of rank {ndim}.')
    return value % ndim


def _scale_multipliers(scale, fmt):
    # Decode just the block scales once (one per 32 payload values).
    if fmt == 'auto':
        if scale.dtype == _E8 or scale.dtype == torch.uint8:
            fmt = 'e8m0'
        else:
            raise ValueError(f'Scale dtype {scale.dtype} needs declared numeric or exponent semantics.')
    if fmt == 'e8m0':
        if scale.dtype != torch.uint8 and scale.dtype != _E8:
            raise ValueError('E8M0 encoding requires uint8 or float8_e8m0fnu storage.')
        codes = scale.view(torch.uint8).numpy()
        # Use a lookup because some torch.ldexp backends flush exponent edges.
        lookup = np.exp2(np.arange(-127, 129, dtype=np.float64))
        lookup[255] = np.nan
        return torch.from_numpy(lookup.astype(np.float32)[codes]), fmt
    if fmt == 'exponent':
        if scale.dtype not in {torch.int8, torch.int16, torch.int32, torch.int64}:
            raise ValueError('An unbiased exponent must use a signed integer tensor.')
        expo = scale.numpy()
        if expo.size and (expo.min() < -127 or expo.max() > 127):
            raise ValueError('Unbiased scale exponent must be between -127 and 127.')
        return torch.from_numpy(np.exp2(expo.astype(np.float64)).astype(np.float32)), fmt
    if fmt == 'numeric':
        if scale.dtype not in _REAL:
            raise ValueError('A numeric scale multiplier needs a floating-point tensor.')
        if torch.any(scale < 0):
            raise ValueError('Numeric block scale contains a negative multiplier.')
        # Explicitly declared numeric multipliers retain at least FP32 precision.
        return scale.to(torch.float64 if scale.dtype == torch.float64 else torch.float32), fmt
    raise ValueError(f'Unknown scale format {fmt!r}.')


def _layouts(shape, axis):
    expected = list(shape)
    groups = (shape[axis] + 31) // 32
    expected[axis] = groups
    paired = expected.copy()
    paired[axis] = (groups + 1) // 2
    paired.append(2)
    return tuple(expected), tuple(paired)


def _compact_scale(scale, shape, axis, layout):
    expected, paired = _layouts(shape, axis)
    if layout in {'auto', 'compact'} and tuple(scale.shape) == expected:
        return scale, 'compact'
    if layout in {'auto', 'cann-paired'} and tuple(scale.shape) == paired:
        # S[..., g//2 (in the quant axis), ..., g%2 (at the end)]. Move
        # the pair next to the quant axis before combining, even for axis=-2.
        logical = scale.movedim(-1, axis + 1).flatten(axis, axis + 1)
        return logical.narrow(axis, 0, expected[axis]), 'cann-paired'
    raise ValueError(f'Scale shape {tuple(scale.shape)} does not match layout {layout!r} for axis {axis}. '
                     f'Expected compact {tuple(expected)} or CANN paired {tuple(paired)}.')


def _row_indices(start, stop, shape):
    coords = np.unravel_index(np.arange(start, stop, dtype=np.int64), shape)
    return [torch.from_numpy(v.copy()) for v in coords]


def _rows(arr, start, stop):
    if arr.is_contiguous() or arr.ndim <= 2:
        return arr.reshape(-1, arr.shape[-1])[start:stop]
    return arr[tuple(_row_indices(start, stop, arr.shape[:-1]))]


class SignalSource:

    def __init__(self, payload, scale, axis, elem, fmt, layout, parent):
        self.dtype = str(payload.dtype).removeprefix('torch.') if scale is None else 'bfloat16'
        self.shape = tuple(payload.shape)
        self.path = getattr(parent, 'path', '')
        self.key = getattr(parent, 'key', '')
        self.quant_axis = axis
        self.element_format = elem
        self.scale_format = fmt
        self.scale_layout = layout
        self._payload = payload
        self._scale = scale

    def blocks(self, channel_axis=-1, chunk_elements=1_048_576):
        axis = _axis(channel_axis, len(self.shape))
        if chunk_elements <= 0:
            raise ValueError('chunk_elements must be positive.')
        if not math.prod(self.shape):
            return
        matrix = self._payload.movedim(axis, -1)
        width = self.shape[axis]
        rows = math.prod(matrix.shape[:-1])
        stride = max(1, int(chunk_elements) // width)
        scales = self._scale.movedim(axis, -1) if self._scale is not None else None
        for start in range(0, rows, stride):
            stop = min(rows, start + stride)
            block = _rows(matrix, start, stop)
            if scales is not None:
                values = block if self.element_format == 'numeric' else block.view(_FPS[self.element_format]).float()
                if axis == self.quant_axis:
                    sb = _rows(scales, start, stop).repeat_interleave(32, dim=-1)[:, :width]
                else:
                    # The compressed axis is a row coordinate in this traversal.
                    coord = _row_indices(start, stop, matrix.shape[:-1])
                    qpos = self.quant_axis - int(self.quant_axis > axis)
                    coord[qpos] //= 32
                    sb = scales[tuple(coord)]
                block = (values * sb).to(torch.bfloat16)
            # BF16 has no native NumPy scalar here. Widening it is exact.
            result = block.float() if block.dtype == torch.bfloat16 else block
            yield start, result.resolve_neg().numpy().copy(order='C')


def make_signal_source(payload, scale=None, *, quant_axis=None, element_format='auto',
                     scale_format='auto', scale_layout='auto'):
    """Create an analyzer source. 'real' with no scale denotes already-real stored values.

    `compact` replaces the quantized axis K with ceil(K/32). `cann-paired`
    replaces that same axis with ceil(K/64) and appends a final dimension of 2.
    A numeric scale is a multiplicative dequant scale, never its reciprocal.
    """
    x = _get(payload)
    if x.ndim == 0:
        raise ValueError('A signal tensor must have at least one dimension.')
    elem = str(element_format).lower().removeprefix('torch.').removeprefix('float8_')
    elem = {'e4m3': 'e4m3fn'}.get(elem, elem)
    if x.dtype in _REAL and elem != 'numeric':
        if scale is not None or elem not in {'auto', 'real'}:
            raise ValueError('An already-real tensor needs no block scale. If floating values are '
                             'unscaled FP8 elements, declare element_format=numeric explicitly.')
        return SignalSource(x, None, None, 'real', None, None, payload)
    if elem == 'numeric':
        if x.dtype not in _REAL:
            raise ValueError('Numeric FP8 element values require real floating-point storage.')
    else:
        if elem == 'auto':
            elem = next((name for name, dtype in _FPS.items() if x.dtype == dtype), None)
            if elem is None:
                raise ValueError('Raw payload requires an explicit FP8 element_format (e4m3fn or e5m2).')
        if elem not in _FPS or x.dtype not in {torch.uint8, _FPS[elem]}:
            raise ValueError(f'Payload dtype {x.dtype} is incompatible with element format {elem!r}.')
        # Cast storage before gathers so advanced indexing works for every FP8 CPU dtype.
        x = x.view(torch.uint8)
    if scale is None:
        raise ValueError('MXFP8 values require a matching block scale.')
    s = _get(scale)
    if quant_axis is None:
        candidates = []
        for candidate in range(x.ndim):
            compact, paired = _layouts(x.shape, candidate)
            if ((scale_layout in {'auto', 'compact'} and tuple(s.shape) == compact) or
                    (scale_layout in {'auto', 'cann-paired'} and tuple(s.shape) == paired)):
                candidates.append(candidate)
        if len(candidates) != 1:
            raise ValueError(f'Cannot infer unique quant_axis from payload {tuple(x.shape)} and scale '
                             f'{tuple(s.shape)} for {scale_layout!r}: matching axes {candidates}. '
                             "Specify the writer's quant_axis and scale layout.")
        quant_axis = candidates[0]
    axis = _axis(quant_axis, x.ndim)
    s, layout = _compact_scale(s, x.shape, axis, scale_layout)
    multiples, fmt = _scale_multipliers(s, scale_format)
    return SignalSource(x, multiples, axis, elem, fmt, layout, payload)
