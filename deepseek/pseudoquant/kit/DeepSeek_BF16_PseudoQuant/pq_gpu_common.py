"""Bounded transfers in logical C order for tensors, strided views and NumPy maps."""
import numpy as np


def _matrix_slice(x, start, end):
    """Copy at most the requested entries, including partial first and last rows."""
    import torch
    width = x.shape[1]
    first, col = divmod(start, width)
    last, stop_col = divmod(end, width)
    if first == last:
        return x[first, col:stop_col]
    pieces = []
    if col:
        pieces.append(x[first, col:])
        first += 1
    if first < last:
        pieces.append(x[first:last].reshape(-1))
    if stop_col:
        pieces.append(x[last, :stop_col])
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def iter_chunks(tensor, device, chunk_size):
    """Yield exactly chunk_size consecutive logical values except at the end, retaining dtype."""
    import torch
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    target = torch.device(device)
    if not isinstance(tensor, torch.Tensor):
        arr = np.asarray(tensor)
        flat = arr.reshape(-1) if arr.flags.c_contiguous else arr.flat
        for start in range(0, arr.size, chunk_size):
            values = flat[start:start + chunk_size]
            if not values.flags.writeable or any(s < 0 for s in values.strides):
                values = values.copy()
            yield torch.from_numpy(values).to(target)
        return
    x = tensor.detach()
    flat = x.view(-1) if x.is_contiguous() else None
    for start in range(0, x.numel(), chunk_size):
        end = min(x.numel(), start + chunk_size)
        if flat is not None:
            values = flat[start:end]
        elif x.ndim == 1:
            values = x[start:end]
        elif x.ndim == 2:
            values = _matrix_slice(x, start, end)
        else:
            # Higher-rank strided views are rare in Schema 2. Index on the source
            # so that a transposed input never requires a full contiguous copy.
            index = torch.arange(start, end, device=x.device, dtype=torch.int64)
            coordinates = []
            for length in reversed(x.shape):
                coordinates.append(index.remainder(length))
                index = torch.div(index, length, rounding_mode="floor")
            values = x[tuple(reversed(coordinates))]
        yield values.to(target)


def iter_numeric_chunks(tensor, device, chunk_size):
    """Decode BF16 storage bits into FP32 on-device, retaining other numeric dtypes."""
    import torch
    if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16:
        for words in iter_chunks(tensor.detach().view(torch.int16), device, chunk_size):
            yield (words.to(torch.int32) << 16).view(torch.float32)
    else:
        yield from iter_chunks(tensor, device, chunk_size)
