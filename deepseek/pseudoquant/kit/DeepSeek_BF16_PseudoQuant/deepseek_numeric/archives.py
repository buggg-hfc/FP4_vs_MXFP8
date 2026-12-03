"""Seekable tensor members in loose files, tar, ZIP and byte-split volumes.

Stored archive members use byte ranges. DEFLATE/GZIP use in-memory decoder
checkpoints; other tar compression streams support bounded-memory replay.
No input archive is extracted into the dataset or working directory.
"""
from __future__ import annotations

import bisect
import bz2
import gzip
import hashlib
import io
import lzma
import os
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import warnings
import zipfile
import zlib
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from functools import lru_cache

from . import lfs

_DATA = (".pt", ".pth", ".pkl", ".bin", ".safetensors", ".npy", ".npz", ".json", ".jsonl")
_ARCHIVE = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz",
            ".txz", ".tar.zst", ".tzst", ".tar.zstd", ".7z")
_SPLIT = re.compile(
    r"(?P<base>.+?)(?:[._-](?:part|split|chunk|volume)[._-]?(?P<part>[0-9]+|[a-z]{2,3})"
    r"(?:[._-]?of[._-]?(?P<total>\d+))?|(?P<plain>[.][0-9]{2,}|[.][a-z]{2}))$", re.I)
_CHUNK = 1 << 20
_CHECKPOINT = 32 << 20


class ArchiveError(ValueError):
    """A dataset container or volume set is missing or inconsistent."""


@dataclass(frozen=True)
class Member:
    name: str
    size: int
    fingerprint: str
    _opener: object = field(repr=False, compare=False)

    def open(self):
        return self._opener()


def _fingerprint(*values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(value).encode("utf-8", "surrogatepass") + b"\0")
    return digest.hexdigest()


class _Reader(io.RawIOBase):
    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


class _Volumes(_Reader):
    def __init__(self, paths, bounds):
        self.paths, self.bounds = paths, bounds
        self.pos, self.index, self.file = 0, None, None

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = _position(offset, whence, self.pos, self.bounds[-1])
        return self.pos

    def read(self, n=-1):
        count = self.bounds[-1] - self.pos
        if n >= 0:
            count = min(count, n)
        parts = []
        while count > 0:
            i = bisect.bisect_right(self.bounds, self.pos) - 1
            if i != self.index:
                if self.file is not None:
                    self.file.close()
                self.file = self.paths[i].open("rb")
                self.index = i
            self.file.seek(self.pos - self.bounds[i])
            piece = self.file.read(min(count, self.bounds[i + 1] - self.pos))
            if not piece:
                raise ArchiveError(f"卷大小在读取期间变化: {self.paths[i]}")
            parts.append(piece)
            self.pos += len(piece)
            count -= len(piece)
        return b"".join(parts)

    def close(self):
        if self.file is not None:
            self.file.close()
        super().close()


def _position(off, whence, pos, size):
    if whence == os.SEEK_CUR:
        off += pos
    elif whence == os.SEEK_END:
        off += size
    elif whence != os.SEEK_SET:
        raise ValueError("invalid whence")
    if off < 0:
        raise ValueError("negative seek")
    return off


class _Range(_Reader):
    def __init__(self, source, start, size):
        self.src, self.start, self.size, self.pos = source, start, size, 0

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = _position(off, whence, self.pos, self.size)
        return self.pos

    def read(self, n=-1):
        count = max(0, self.size - self.pos)
        if n >= 0:
            count = min(count, n)
        if not count:
            return b""
        self.src.seek(self.start + self.pos)
        data = self.src.read(count)
        self.pos += len(data)
        if len(data) != count:
            raise ArchiveError("归档成员提前结束，请检查末卷是否完整。")
        return data

    def close(self):
        self.src.close()
        super().close()


def _op_range(source, start, size):
    return lambda: _Range(source(), start, size)


class _DeflateIndex:
    def __init__(self, source, bits, size=None):
        self.source, self.bits, self.size = source, bits, size
        self.offsets = [0]
        self.states = [(0, zlib.decompressobj(bits))]

    def open(self):
        return _Inflate(self)


class _Inflate(_Reader):
    def __init__(self, index):
        self.index = index
        self.src = index.source()
        self._reset(0)

    def _reset(self, i):
        self.pos = self.index.offsets[i]
        self.cpos, state = self.index.states[i]
        self.z = state.copy()
        self.src.seek(self.cpos)
        self.pending = b""
        self.finished = False

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == os.SEEK_END and self.index.size is None:
            while self.read(_CHUNK):
                pass
        target = _position(offset, whence, self.pos, self.index.size or 0)
        if self.index.size is not None:
            target = min(target, self.index.size)
        i = bisect.bisect_right(self.index.offsets, target) - 1
        if target < self.pos or self.index.offsets[i] > self.pos:
            self._reset(i)
        while self.pos < target and self.read(min(_CHUNK, target - self.pos)):
            pass
        return self.pos

    def read(self, n=-1):
        remaining = None if n < 0 else n
        output = []
        while not self.finished and (remaining is None or remaining > 0):
            if not self.pending:
                self.pending = self.src.read(128 << 10)
            if self.z.eof:
                # RFC 1952 permits a concatenation of gzip members and padding.
                if self.index.bits == 31:
                    payload = self.pending.lstrip(b"\0")
                    self.cpos += len(self.pending) - len(payload)
                    padding = bool(self.pending) and not payload
                    self.pending = payload
                    if padding:
                        continue
                if self.pending and self.index.bits == 31:
                    self.z = zlib.decompressobj(31)
                else:
                    self.finished = True
                    if self.index.size is not None and self.index.size != self.pos:
                        raise ArchiveError("解压后的成员尺寸与目录记录不符。")
                    self.index.size = self.pos
                    break
            if not self.pending:
                raise ArchiveError("压缩流提前结束，请检查分卷是否下载完整。")
            block = self.z.decompress(self.pending, min(_CHUNK, remaining) if remaining is not None else _CHUNK)
            tail = self.z.unused_data if self.z.eof else self.z.unconsumed_tail
            self.cpos += len(self.pending) - len(tail)
            self.pending = tail
            self.pos += len(block)
            output.append(block)
            if remaining is not None:
                remaining -= len(block)
            if self.pos >= self.index.offsets[-1] + _CHECKPOINT:
                self.index.offsets.append(self.pos)
                self.index.states.append((self.cpos, self.z.copy()))
        return b"".join(output)

    def close(self):
        self.src.close()
        super().close()


class _Replayed(_Reader):
    """Bounded-memory seek for compression codecs without copyable decoder state."""
    def __init__(self, source, decoder):
        self.source, self.decoder, self.size = source, decoder, None
        self._reset()

    def _reset(self):
        self.stream = self.source()
        try:
            self.reader = self.decoder(self.stream)
        except Exception:
            self.stream.close()
            raise
        self.pos = 0

    def tell(self):
        return self.pos

    def read(self, n=-1):
        b = self.reader.read(n)
        self.pos += len(b)
        if not b:
            self.size = self.pos
        return b

    def seek(self, off, whence=0):
        if whence == os.SEEK_END and self.size is None:
            while self.read(_CHUNK):
                pass
        target = _position(off, whence, self.pos, self.size or 0)
        if target < self.pos:
            self.reader.close()
            self.stream.close()
            self._reset()
        while self.pos < target and self.read(min(_CHUNK, target - self.pos)):
            pass
        return self.pos

    def close(self):
        self.reader.close()
        self.stream.close()
        super().close()


def _clean(raw):
    path = PurePosixPath(raw.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ArchiveError(f"归档内路径异常: {raw!r}")
    return path.as_posix()


def _part(name):
    if name.lower().endswith(_ARCHIVE + _DATA):
        return None
    match = _SPLIT.fullmatch(name)
    if not match:
        return None
    base = match["base"]
    if match["plain"] and not base.lower().endswith(_ARCHIVE + _DATA):
        return None
    token = match["part"] or match["plain"][1:]
    if token.isdecimal():
        index = int(token)
        style = "numeric"
    else:
        index = 0
        for c in token.lower():
            index = index * 26 + ord(c) - ord("a")
        style = "alpha"
    return base, index, style, int(match["total"] or 0)


def _top_sources(root):
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_dir():
        def walk():
            for directory, directories, files in os.walk(root):
                directories[:] = sorted(d for d in directories if not d.startswith("."))
                for name in sorted(files):
                    yield Path(directory) / name
        entries = walk()
        base_dir = root
    else:
        selected = _part(root.name)
        entries = (path for path in root.parent.iterdir()
                   if (_part(path.name) or (None,))[0] == selected[0]) if selected else [root]
        base_dir = root.parent
    groups, singles = {}, {}
    for path in entries:
        if not path.is_file():
            continue
        relative = path.relative_to(base_dir)
        part = _part(path.name)
        if part:
            base, idx, style, total = part
            groups.setdefault(relative.with_name(base), []).append((idx, style, total, path))
        elif path.name.lower().endswith(_ARCHIVE + _DATA):
            singles[relative] = path
        elif re.search(r"\.z\d\d$", path.name, re.I):
            raise ArchiveError(f"检测到 PKZIP 跨盘格式 {path}。请先用 7z 解出所需成员后指定解压目录。")
    # Resolver caches last only for this enumeration, so another run sees any newly fetched data.
    locate_objects = lru_cache(None)(lfs.object_dirs)
    manifest_for = lru_cache(None)(lfs.checksums)
    for key in sorted(set(groups) | set(singles)):
        if key in groups and key in singles:
            raise ArchiveError(f"同一归档存在合卷与分卷两份副本 {key}，请单独指定其中之一。")
        if key in groups:
            items = sorted(groups[key])
            indices = [p[0] for p in items]
            if indices[0] not in (0, 1) or indices != list(range(indices[0], indices[0]+len(indices))):
                raise ArchiveError(f"分卷缺失或编号重复 {key}: {indices[:12]} ... {indices[-3:]}")
            if len({p[1] for p in items}) != 1 or any(p[2] and p[2] != len(items) for p in items):
                raise ArchiveError(f"分卷编号格式或总卷数不符: {key}")
            if items[0][1] == "alpha" and indices[0] != 0:
                raise ArchiveError(f"缺少首卷: {key}")
            paths = [p[3] for p in items]
        else:
            paths = [singles[key]]
        manifest = manifest_for(paths[0].parent)
        if key in groups and manifest:
            announced = {name for name in manifest if (_part(name) or (None,))[0] == key.name}
            received = {part.name for part in paths}
            if announced and received != announced:
                raise ArchiveError(f"分卷名称与 SHA256SUMS 不符 {key}："
                                   f"缺少 {sorted(announced-received)[:3]}，多出 {sorted(received-announced)[:3]}")
        bounds, signature, physical_paths = [0], [], []
        for logical in paths:
            info = logical.stat()
            physical = logical
            try:
                pointer = lfs.read_pointer(logical, info.st_size)
                if pointer is not None:
                    oid, size = pointer
                    expected = manifest.get(logical.name)
                    if expected is not None and expected != oid:
                        raise ArchiveError(f"{logical.name} 的 LFS OID 与 SHA256SUMS 不一致")
                    physical = lfs.media_file(logical, locate_objects(logical.parent), oid, size)
                    signature.extend((oid, info.st_mtime_ns))
                    info = physical.stat()
            except lfs.LFSError as exc:
                raise ArchiveError(str(exc)) from exc
            if key in groups and info.st_size == 0:
                raise ArchiveError(f"分卷为空: {logical}")
            physical_paths.append(physical)
            bounds.append(bounds[-1] + info.st_size)
            signature.extend((logical.name, str(physical.resolve()), info.st_size, info.st_mtime_ns,
                              info.st_ctime_ns, info.st_ino, info.st_dev))
        op = ((lambda p=physical_paths[0]: p.open("rb")) if len(physical_paths) == 1 else
              (lambda paths=physical_paths, bounds=bounds: _Volumes(paths, bounds)))
        yield key.as_posix(), op, bounds[-1], _fingerprint(*signature)


def source_signature(root):
    """Fingerprint the physical inputs, including unhydrated LFS objects, without reading large payloads."""
    signatures = [(name, signature) for name, _, _, signature in _top_sources(root)]
    return _fingerprint("capture-schema2-source-1", str(Path(root).resolve()), signatures)


def _zip_sources(op, work_dir):
    with op() as f, zipfile.ZipFile(f) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = _clean(item.filename)
            if not name.lower().endswith(_ARCHIVE + _DATA):
                continue
            if item.flag_bits & 1:
                raise ArchiveError(f"加密 ZIP 成员需先解压: {name}")
            f.seek(item.header_offset)
            header = f.read(30)
            if len(header) != 30 or header[:4] != b"PK\x03\x04":
                raise ArchiveError(f"ZIP 本地头无效: {name}")
            namesize, extrasize = struct.unpack_from("<HH", header, 26)
            start = item.header_offset + 30 + namesize + extrasize
            sub = _op_range(op, start, item.compress_size)
            if item.compress_type == zipfile.ZIP_DEFLATED:
                sub = _DeflateIndex(sub, -15, item.file_size).open
            elif item.compress_type != zipfile.ZIP_STORED:
                def spool(info=item):
                    temp = tempfile.TemporaryFile(dir=work_dir)
                    try:
                        with op() as raw, zipfile.ZipFile(raw) as z, z.open(info) as src:
                            shutil.copyfileobj(src, temp, _CHUNK)
                        temp.seek(0)
                        return temp
                    except BaseException:
                        temp.close()
                        raise
                sub = spool
            yield name, sub, item.file_size, (item.CRC, item.header_offset)


def _tar_sources(op, codec):
    if codec == "gz":
        op = _DeflateIndex(op, 31).open
    elif codec in ("bz2", "xz", "zst"):
        original = op
        decoder = {"zst": _zstd_stream, "bz2": bz2.BZ2File, "xz": lzma.LZMAFile}[codec]
        warnings.warn(f"{codec} 单流 TAR 的随机访问会从卷首重新解码；较大归档宜分批解出所需文件。", stacklevel=2)
        op = lambda: _Replayed(original, decoder)
    with op() as f, tarfile.open(fileobj=f, mode="r:") as ar:
        for item in ar:
            if not item.isfile():
                continue
            name = _clean(item.name)
            if not name.lower().endswith(_ARCHIVE + _DATA):
                continue
            if item.sparse is not None:
                raise ArchiveError(f"稀疏 TAR 成员须先用 tar 抽取: {name}")
            yield name, _op_range(op, item.offset_data, item.size), item.size, (item.offset_data, item.size)
        # tarfile may stop at EOF without a complete payload. Check final skipped
        # payload by seeking to its last byte on physical (uncompressed) streams.
        if ar.members:
            last = ar.members[-1]
            if last.isfile() and last.size:
                f.seek(last.offset_data + last.size - 1)
                if not f.read(1):
                    raise ArchiveError("TAR 末个成员不完整，请检查末卷。")


def _scan(name, op, size, signature, work_dir, depth=0):
    if name.lower().endswith(_DATA):
        yield Member(name, size, signature, op)
        return
    if depth > 8:
        raise ArchiveError(f"归档嵌套超过八层: {name}")
    with op() as f:
        head = f.read(512)
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        raise ArchiveError(f"检测到 7z 容器 {name}。请用 7z x 首卷 -o目标目录 分批解压，再将解压目录作为输入。")
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        children = _zip_sources(op, work_dir)
    else:
        codec = next((code for magic, code in [(b"\x1f\x8b","gz"),(b"BZh","bz2"),
                     (b"\xfd7zXZ\0","xz"),(b"\x28\xb5\x2f\xfd","zst")]
                     if head.startswith(magic)), None)
        children = _tar_sources(op, codec)
    try:
        for child, sub, length, detail in children:
            full_name = name + "/" + child
            yield from _scan(full_name, sub, length, _fingerprint(signature, child, *detail), work_dir, depth+1)
    except (tarfile.TarError, zipfile.BadZipFile, zlib.error, OSError, EOFError) as exc:
        raise ArchiveError(f"无法完整读取 {name}。请核对首卷/末卷、文件格式和分卷大小。原因: {exc}") from exc


def catalog(root, *, work_dir=None):
    """List physical tensor and metadata members, preserving container path segments.

    Fingerprints are provenance/cache invalidation keys (sizes, mtimes, offsets,
    central directory CRC when available), not computed content digests.
    """
    result, seen = [], set()
    for name, op, size, signature in _top_sources(root):
        for member in _scan(name, op, size, signature, work_dir):
            if member.name in seen:
                raise ArchiveError(f"重复的成员名称: {member.name}")
            seen.add(member.name)
            result.append(member)
    if not result:
        raise ArchiveError(f"目录中未找到支持的张量/元数据或归档: {root}")
    return result


@dataclass(frozen=True)
class StreamGroup:
    """Reiterable outer container. Consume each compressed TAR group sequentially."""
    name: str
    fingerprint: str
    _make: object = field(repr=False, compare=False)

    def __iter__(self):
        return iter(self._make())


class _LazyMember:
    """During one generator yield, stage a TAR leaf only if a reader opens it."""
    def __init__(self, tar, item, temp_dir, allow_open):
        self.tar, self.item = tar, item
        self.temp_dir, self.allow_open = temp_dir, allow_open
        self.staged, self.expired = None, False

    def open(self):
        if self.expired:
            raise RuntimeError("流式成员已失效，请在推进同一组的迭代器前读取。")
        if not self.allow_open:
            raise RuntimeError("headers_only 目录扫描不读取张量。")
        if self.staged is None:
            temp = tempfile.NamedTemporaryFile(dir=self.temp_dir, prefix="dsv_member_", delete=False)
            self.staged = Path(temp.name)
            with temp, self.tar.extractfile(self.item) as src:
                shutil.copyfileobj(src, temp, _CHUNK)
                if temp.tell() != self.item.size:
                    raise ArchiveError(f"TAR 成员被截断: {self.item.name}")
        return self.staged.open("rb")

    def close(self):
        self.expired = True
        if self.staged:
            self.staged.unlink(missing_ok=True)


def _decompress_stream(raw, codec):
    if codec == "gz":
        return gzip.GzipFile(fileobj=raw, mode="rb")
    if codec == "xz":
        return lzma.LZMAFile(raw)
    if codec == "bz2":
        return bz2.BZ2File(raw)
    if codec == "zst":
        return _zstd_stream(raw)
    return raw


def _zstd_stream(raw):
    """Prefer libzstd for a checked frame boundary, including multi-frame files.

    The streaming API caps both input and output buffers and reports incomplete
    final frames. Python zstandard is a portable fallback when no shared library
    is discoverable (notably Windows).
    """
    import ctypes
    from ctypes.util import find_library
    for library in ("libzstd.so.1", str(Path(sys.prefix) / "lib" / "libzstd.so.1"), find_library("zstd")):
        if not library:
            continue
        try:
            lib = ctypes.CDLL(library)
            break
        except OSError:
            pass
    else:
        try:
            from zstandard import ZstdDecompressor
        except (ImportError, OSError) as exc:
            raise ArchiveError(".tar.zst 需要系统 libzstd 或 Python 包 zstandard。") from exc
        return ZstdDecompressor().stream_reader(raw, read_across_frames=True)
    void, size, ptr = ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER

    class Buffer(ctypes.Structure):
        _fields_ = [("data", void), ("size", size), ("pos", size)]

    lib.ZSTD_createDStream.argtypes, lib.ZSTD_createDStream.restype = [], void
    lib.ZSTD_initDStream.argtypes, lib.ZSTD_initDStream.restype = [void], size
    lib.ZSTD_freeDStream.argtypes, lib.ZSTD_freeDStream.restype = [void], size
    lib.ZSTD_decompressStream.argtypes, lib.ZSTD_decompressStream.restype = [void, ptr(Buffer), ptr(Buffer)], size
    lib.ZSTD_isError.argtypes, lib.ZSTD_isError.restype = [size], ctypes.c_uint
    lib.ZSTD_getErrorName.argtypes, lib.ZSTD_getErrorName.restype = [size], ctypes.c_char_p

    class ZstdStream(io.RawIOBase):
        def __init__(self):
            self.ctx = lib.ZSTD_createDStream()
            if not self.ctx:
                raise MemoryError("ZSTD_createDStream")
            self.check(lib.ZSTD_initDStream(self.ctx))
            self.inbuf = Buffer(None, 0, 0)
            self.frame_complete = False
            self.finished = False

        @staticmethod
        def check(code):
            if lib.ZSTD_isError(code):
                raise ArchiveError("zstd 解码失败: " + lib.ZSTD_getErrorName(code).decode(errors="replace"))

        def readable(self):
            return True

        def readinto(self, b):
            if self.finished or not len(b):
                return 0
            target = (ctypes.c_char * len(b)).from_buffer(b)
            out = Buffer(ctypes.cast(target, void), len(b), 0)
            while out.pos == 0:
                if self.inbuf.pos == self.inbuf.size:
                    self.payload = raw.read(128 << 10)
                    self.inbuf = Buffer(ctypes.cast(ctypes.c_char_p(self.payload), void), len(self.payload), 0)
                if not self.inbuf.size and self.frame_complete:
                    self.finished = True
                    return 0
                result = lib.ZSTD_decompressStream(self.ctx, ctypes.byref(out), ctypes.byref(self.inbuf))
                self.check(result)
                self.frame_complete = result == 0
                if not self.inbuf.size and not out.pos and not self.frame_complete:
                    raise ArchiveError("zstd 在完整帧结束前中断，请检查末卷。")
            return out.pos

        def close(self):
            if self.ctx:
                lib.ZSTD_freeDStream(self.ctx)
                self.ctx = None
            super().close()

    return io.BufferedReader(ZstdStream(), buffer_size=_CHUNK)


class _ProgressReader(_Reader):
    """Observe the physical cursor of one compressed stream without reading twice."""
    def __init__(self, raw, name, size, callback):
        self.raw, self.name, self.size, self.callback = raw, name, size, callback

    def read(self, n=-1):
        data = self.raw.read(n)
        self.callback(self.name, self.raw.tell(), self.size)
        return data

    def tell(self):
        return self.raw.tell()

    def seek(self, offset, whence=os.SEEK_SET):
        return self.raw.seek(offset, whence)


def _stream_scan(name, op, size, signature, work_dir, select, headers_only, depth=0, on_progress=None):
    if name.lower().endswith(_DATA):
        if select is None or select(name):
            yield Member(name, size, signature, op)
        return
    if depth > 8:
        raise ArchiveError(f"归档嵌套超过八层: {name}")
    # Seekable ZIP directory is far cheaper than inflating the dataset. At
    # this point a ZIP nested inside a TAR is one transient, staged archive.
    with op() as raw:
        head = raw.read(512)
        raw.seek(0)
        if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            for child, sub, length, detail in _zip_sources(op, work_dir):
                path = name + "/" + child
                yield from _stream_scan(path, sub, length, _fingerprint(signature, child, *detail),
                                        work_dir, select, headers_only, depth+1)
            return
        if head.startswith(b"7z\xbc\xaf\x27\x1c"):
            raise ArchiveError(f"检测到 7z: {name}。请先从首卷分批解出所需文件，再指定解压目录。")
        codec = next((code for magic, code in [(b"\x1f\x8b","gz"),(b"BZh","bz2"),
                     (b"\xfd7zXZ\0","xz"),(b"\x28\xb5\x2f\xfd","zst")]
                     if head.startswith(magic)), None)
        if codec is None:
            for child, sub, length, detail in _tar_sources(op, None):
                path = name + "/" + child
                yield from _stream_scan(path, sub, length, _fingerprint(signature, child, *detail),
                                        work_dir, select, headers_only, depth+1)
            return
        physical = _ProgressReader(raw, name, size, on_progress) if on_progress is not None else raw
        with closing(_decompress_stream(physical, codec)) as dec, tarfile.open(
                fileobj=dec, mode="r|", bufsize=_CHUNK) as tar:
            for item in tar:
                if not item.isfile():
                    continue
                child = _clean(item.name)
                if not child.lower().endswith(_ARCHIVE + _DATA):
                    continue
                path = name + "/" + child
                leaf = child.lower().endswith(_DATA)
                if leaf and select is not None and not select(path):
                    continue
                if item.sparse is not None:
                    raise ArchiveError(f"稀疏 TAR 成员须先用 tar 抽取: {path}")
                key = _fingerprint(signature, child, item.offset_data, item.size)
                entry = _LazyMember(tar, item, work_dir, not (headers_only and leaf)
                                    or child.lower().endswith((".json", ".jsonl")))
                try:
                    if leaf:
                        yield Member(path, item.size, key, entry.open)
                    else:
                        yield from _stream_scan(path, entry.open, item.size, key, work_dir,
                                                select, headers_only, depth+1)
                finally:
                    entry.close()
            # tarfile also stops quietly at EOF. Check POSIX's second zero
            # block to distinguish a complete TAR from a frame-aligned truncation.
            if tar.fileobj.tell() != tar.offset + tarfile.BLOCKSIZE or (
                    tar.fileobj.read(tarfile.BLOCKSIZE) != bytes(tarfile.BLOCKSIZE)):
                raise ArchiveError(f"TAR 缺少结束块，请核对分卷总数与末卷: {name}")
            # Drain the outer frame to validate its checksum/trailer.
            while dec.read(_CHUNK):
                pass


def stream_groups(root, *, work_dir=None, path_filter=None, headers_only=False, on_progress=None):
    """One iterable per outer run archive or loose file. O(compressed bytes) on TAR.ZST.

    Each selected leaf can be opened repeatedly until its group advances. A
    catalog-only pass skips tensor payload staging, including when headers_only
    is omitted, provided their open() is never called. Read JSON/meta sidecars
    during that pass. path_filter receives the full logical leaf path. For a
    compressed outer TAR, on_progress(name, physical_cursor, size) observes the
    source even while skipping unselected members.
    """
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    groups = []
    for name, op, size, signature in _top_sources(root):
        def generate(name=name, op=op, size=size, signature=signature):
            seen = set()
            try:
                for member in _stream_scan(name, op, size, signature, work_dir, path_filter, headers_only,
                                           on_progress=on_progress):
                    if member.name in seen:
                        raise ArchiveError(f"重复的成员名称: {member.name}")
                    seen.add(member.name)
                    yield member
            except (tarfile.TarError, zipfile.BadZipFile, OSError, zlib.error, EOFError) as exc:
                raise ArchiveError(f"无法完整读取 {name}: {exc}") from exc
        groups.append(StreamGroup(name, signature, generate))
    if not groups:
        raise ArchiveError(f"目录中未找到支持的输入: {root}")
    return groups
