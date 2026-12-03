"""Read tensor leaves and lightweight embedded metadata of a torch.save checkpoint."""
from __future__ import annotations

import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TensorSource:
    key: str
    shape: tuple[int, ...]
    dtype: str
    _tensor: object = field(repr=False)


@contextmanager
def open_checkpoint(path: Path):
    import torch
    path = Path(path)
    sources = []
    def walk(obj, key=''):
        if isinstance(obj, torch.Tensor):
            sources.append(TensorSource(key, tuple(obj.shape), str(obj.dtype).removeprefix('torch.'), obj))
            return None
        if isinstance(obj, dict):
            info = {}
            for k, value in obj.items():
                child = walk(value, f'{key}.{k}' if key else str(k))
                if child is not None:
                    info[str(k)] = child
            return info or None
        if isinstance(obj, (tuple, list)):
            if len(obj) > 512 and all(isinstance(v, (int, float, str, bool)) for v in obj):
                return None
            seq = [walk(value, f'{key}[{i}]') for i, value in enumerate(obj)]
            return seq if any(v is not None for v in seq) else None
        if isinstance(obj, (bool, int, float, str)) or obj is None:
            return obj
        if isinstance(obj, torch.dtype):
            return str(obj)
        return None
    with path.open('rb') as stream:
        if stream.read(64).startswith(b'version https://git-lfs.github.com/spec/v1'):
            raise ValueError('Git LFS pointer: fetch the object bytes first.')
    mapped = zipfile.is_zipfile(path)
    if not mapped and path.stat().st_size > 64*1024**2:
        raise ValueError('Legacy torch.save exceeds 64 MiB; resave with modern torch.save before analysis.')
    obj = torch.load(str(path), map_location='cpu', weights_only=True, mmap=mapped)
    try:
        meta = walk(obj)
        if not sources:
            raise ValueError('Checkpoint contains no tensors.')
        if len({s.key for s in sources}) != len(sources):
            raise ValueError('Ambiguous tensor keys after flattening the checkpoint structure.')
        yield sources, meta
    finally:
        for src in sources:
            src._tensor = None
        del obj
