import ctypes
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import warnings

from deepseek_numeric.archives import ArchiveError, catalog, source_signature, stream_groups


def zstd_oneshot(data):
    try:
        lib = ctypes.CDLL('libzstd.so.1')
    except OSError as exc:
        raise unittest.SkipTest('Linux libzstd required for the split archive fixture') from exc
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    output = ctypes.create_string_buffer(lib.ZSTD_compressBound(len(data)))
    size = lib.ZSTD_compress(output, len(output), data, len(data), 3)
    return output.raw[:size]


def write_fixture(root, cache):
    cached = []
    parts = []
    checksums = []
    expected = {}
    for run in ['bf16', 'mxfp8']:
        raw = io.BytesIO()
        payload = ('payload_' + run).encode() * 10
        name = f'{run}/step_0001/rank_0/layer_00/attn.wq_a/activation.pt'
        with tarfile.open(mode='w', fileobj=raw) as tar:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        data = raw.getvalue()
        compressed = zstd_oneshot(data[:300]) + zstd_oneshot(data[300:])
        cuts = [0, 4, len(compressed)//2, len(compressed)]
        for i, (a,b) in enumerate(zip(cuts, cuts[1:])):
            part = root / f'{run}.tar.zst.part{i:04d}'
            blob = compressed[a:b]
            oid = hashlib.sha256(blob).hexdigest()
            if i == 1:
                part.write_bytes(blob)
            else:
                part.write_text(f'version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(blob)}\n')
                obj = cache / oid[:2] / oid[2:4] / oid
                obj.parent.mkdir(parents=True, exist_ok=True)
                obj.write_bytes(blob)
                cached.append((part,obj))
            parts.append(part)
            checksums.append(f'{oid}  {part.name}\n')
        expected[run+'.tar.zst/'+name] = payload
    (root/'SHA256SUMS').write_text(''.join(checksums))
    return cached, parts, expected


class LocalLFSArchives(unittest.TestCase):
    def test_mixed_real_cache_and_invalidation(self):
        if not shutil.which('git') or not shutil.which('git-lfs'):
            self.skipTest('requires git-lfs env')
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base/'repo'
            subprocess.run(['git','init','-q',str(repo)],check=True)
            cache = base/'custom store'/'objects'
            subprocess.run(['git','-C',str(repo),'config','lfs.storage',str(cache.parent)],check=True)
            root = repo/'capture'
            root.mkdir()
            cached,parts,expected = write_fixture(root,cache)
            before = [(p,p.read_bytes()) for p,_ in cached]
            with patch.dict(sys.modules, {'zstandard':None}), patch.dict(os.environ,{'DEEPSEEK_LFS_OBJECTS':''}):
                groups = stream_groups(root)
                result = {}
                for group in groups:
                    for member in group:
                        with member.open() as stream:
                            result[member.name] = stream.read()
                self.assertEqual(result, expected)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    members = catalog(root)
                    for member in members:
                        with member.open() as stream:
                            self.assertEqual(stream.read(),expected[member.name])
                self.assertTrue(all(p.read_bytes()==b for p,b in before))
                prior = source_signature(root)
                stat = cached[-1][1].stat()
                os.utime(cached[-1][1],ns=(stat.st_atime_ns,stat.st_mtime_ns+10**9))
                self.assertNotEqual(source_signature(root),prior)
                cached[-1][1].unlink()
                with self.assertRaisesRegex(ArchiveError, '未在本地找到'):
                    source_signature(root)
                parts[-1].unlink()  # Tail absent: otherwise contiguous 0,1.
                with self.assertRaisesRegex(ArchiveError, 'SHA256SUMS'):
                    source_signature(root)

    def test_pointer_hash_conflict_and_wrong_size(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'capture'
            root.mkdir()
            cache=Path(td)/'objects'
            cached,_,_=write_fixture(root,cache)
            pointer,obj=cached[-1]
            with patch.dict(os.environ,{'DEEPSEEK_LFS_OBJECTS':str(cache)}):
                obj.write_bytes(b'')
                with self.assertRaisesRegex(ArchiveError, '缓存大小错误'):
                    stream_groups(root)
                pointer.write_text(pointer.read_text().replace(obj.name,'0'*64))
                with self.assertRaisesRegex(ArchiveError, 'OID 与 SHA256SUMS 不一致'):
                    stream_groups(root)


if __name__ == '__main__':
    unittest.main()
