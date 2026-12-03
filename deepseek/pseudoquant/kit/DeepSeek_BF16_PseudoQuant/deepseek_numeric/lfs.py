"""Resolve existing Git LFS objects without checking out or downloading datasets."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess


class LFSError(ValueError):
    """A pointer or its local object could not be resolved."""


def git_output(root, *args):
    try:
        res = subprocess.run(['git', '-C', str(root), *args], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, errors='replace')
    except FileNotFoundError:
        return ''
    return res.stdout.strip() if res.returncode == 0 else ''


def object_dirs(directory):
    """Look up LFS storage using the repository's own settings, including worktrees."""
    dirs = []
    extra = os.environ.get('DEEPSEEK_LFS_OBJECTS')
    if extra:
        dirs.append(Path(extra).expanduser().resolve())
    for line in git_output(directory, 'lfs', 'env').splitlines():
        if line.startswith('LocalMediaDir='):
            location = line.partition('=')[2].strip()
            if location:
                dirs.append((directory / location).resolve())
    common = git_output(directory, 'rev-parse', '--git-common-dir')
    if common:
        dirs.append((directory / common / 'lfs' / 'objects').resolve())
    return list(dict.fromkeys(dirs))


def read_pointer(path, size):
    if size > 1024:
        return None
    raw = path.read_bytes()
    if not raw.startswith(b'version https://git-lfs.github.com/spec/'):
        return None
    lines = raw.splitlines()
    oids = [m[1].decode('ascii') for line in lines
            if (m := re.fullmatch(rb'oid sha256:([0-9a-f]{64})', line))]
    sizes = [int(m[1]) for line in lines if (m := re.fullmatch(rb'size ([0-9]+)', line))]
    if lines[0] != b'version https://git-lfs.github.com/spec/v1' or len(oids) != 1 or len(sizes) != 1:
        raise LFSError(f'{path} 的 Git LFS 指针无效')
    return oids[0], sizes[0]


def media_file(path, dirs, oid, size):
    bad = []
    for directory in dirs:
        candidate = directory / oid[:2] / oid[2:4] / oid
        if candidate.is_file():
            if candidate.stat().st_size == size:
                return candidate
            bad.append(candidate)
    if bad:
        raise LFSError(f'{path.name} 的 Git LFS 缓存大小错误，预期 {size} 字节：{bad[0]}')
    raise LFSError(f'{path.name} 对应的 Git LFS 对象未在本地找到，OID {oid}。'
                   '请在数据仓库中补齐相应分卷，或将 DEEPSEEK_LFS_OBJECTS 指向已有 objects 目录。')


def checksums(directory):
    """Read the dataset's sibling SHA256SUMS. The payload is not rehashed on every scan."""
    manifest = directory / 'SHA256SUMS'
    entries = {}
    if manifest.is_file():
        with manifest.open(encoding='utf-8-sig') as source:
            for line in source:
                parts = line.rstrip('\r\n').split(maxsplit=1)
                if len(parts) != 2 or not re.fullmatch(r'[0-9a-fA-F]{64}', parts[0]):
                    continue
                relative = Path(parts[1].lstrip('*'))
                if relative.parent == Path('.'):
                    entries[relative.name] = parts[0].lower()
    return entries
