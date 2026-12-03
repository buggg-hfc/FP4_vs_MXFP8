#!/usr/bin/env python3
"""Collect the DeepSeek schema-2 reader and small structural samples from split tar.zst runs."""
import argparse
from collections import Counter
from dataclasses import dataclass
import contextlib
import hashlib
import io
from functools import lru_cache
from itertools import islice
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

RUNS = ('bf16', 'mxfp8')
IDENTIFIERS = {'step','global_step','rank','global_rank','layer','layer_id','layer_idx',
               'layer_index','microbatch','microbatch_id','microbatch_idx','schema','schema_version',
               'version','expert_id','block_size','axis','quant_axis','group_size','group_axis'}
LABEL = re.compile(r'(?:dtype|format|layout|encoding|precision|module|role|name|phase|direction|'
                   r'operand|tag|operation|kind|component|pass|source|branch|mode|stage|type|key|schema|version)')
SAFE_LABEL = re.compile(r'^[a-zA-Z0-9_.:+/ -]{1,120}$')
GEOMETRY = re.compile(r'(?:^|_)(?:shape|stride|strides|dims|dimension|dimensions)$')


def describe(obj, torch, budget=1600):
    """Retain tensor geometry, dictionary keys, and descriptive labels only."""
    left = [budget]

    def visit(x, key='', depth=0):
        if left[0] <= 0 or depth > 12:
            return {'truncated': True}
        left[0] -= 1
        if isinstance(x, torch.Tensor):
            result = {'kind':'tensor', 'dtype':str(x.dtype), 'shape':list(x.shape), 'numel':x.numel()}
            if x.layout == torch.strided:
                result['stride'] = list(x.stride())
            return result
        if isinstance(x, (torch.dtype, torch.device)):
            return str(x)
        if x is None:
            return None
        if isinstance(x, dict):
            items = {}
            for k, v in x.items():
                if len(items) >= 96 or left[0] <= 0:
                    break
                # Numeric dictionary keys may themselves encode token/routing coordinates.
                label = k[:160] if isinstance(k, str) and not k.isdecimal() else f'<key_{len(items)}>'
                items[label] = visit(v, label.lower(), depth+1)
            return {'kind':'dict', 'size':len(x), 'items':items}
        if isinstance(x, (tuple,list)):
            if GEOMETRY.search(key) and len(x) <= 24 and all(type(i) is int for i in x):
                return list(x)
            # Ordinary numeric lists include operand bytes, routing maps and actual token IDs.
            if x and all(isinstance(i,(int,float,bool)) for i in x[:32]):
                return {'kind':'number_sequence','length':len(x)}
            return {'kind':type(x).__name__,'length':len(x),
                    'items':[visit(v,key,depth+1) for v in x[:24] if left[0] > 0]}
        if isinstance(x, (bytes,bytearray,memoryview)):
            return {'kind':'bytes','length':len(x)}
        if type(x) in (int,bool) and key in IDENTIFIERS:
            return x
        if isinstance(x,str):
            if LABEL.search(key) and SAFE_LABEL.fullmatch(x) and not x.lstrip('-').isdecimal():
                return x
            return {'kind':'str','length':len(x)}
        return {'kind':type(x).__name__}
    return visit(obj)


@dataclass
class Volume:
    name: str
    path: Path
    source: str
    size: int
    oid: str = ''


def volume_files(root, run):
    pattern = re.compile(re.escape(run) + r'\.tar\.zst\.part(\d+)$')
    indexed = sorted((int(m[1]), p) for p in root.glob(run + '.tar.zst.part*')
                     if (m := pattern.fullmatch(p.name)))
    if not indexed or [i for i, _ in indexed] != list(range(len(indexed))):
        raise ValueError(f'{run}: 缺卷、重号或首卷不是 part0000')
    declared = {}
    checksum_file = root / 'SHA256SUMS'
    if checksum_file.is_file():
        for line in checksum_file.read_text(encoding='utf-8-sig').splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) == 2:
                name = Path(fields[1].strip().lstrip('*')).name
                if pattern.fullmatch(name):
                    declared[name] = fields[0].lower()
        if declared and set(declared) != {p.name for _, p in indexed}:
            raise ValueError(f'{run}: 分卷名称与 SHA256SUMS 不符')
    return [(p, declared.get(p.name)) for _, p in indexed]


def git_output(root, *args):
    try:
        result = subprocess.run(['git', '-C', str(root), *args], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, errors='replace')
    except FileNotFoundError:
        return ''
    return result.stdout.strip() if result.returncode == 0 else ''


def object_dirs(root, extra):
    dirs = [extra.expanduser().resolve()] if extra else []
    for line in git_output(root, 'lfs', 'env').splitlines():
        if line.startswith('LocalMediaDir='):
            location = line.partition('=')[2].strip()
            if location:
                dirs.append((root / location).resolve())
    common = git_output(root, 'rev-parse', '--git-common-dir')
    if common:
        dirs.append((root / common / 'lfs' / 'objects').resolve())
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
    if lines[0] != b'version https://git-lfs.github.com/spec/v1' or len(oids) != 1 or len(sizes) != 1 or not sizes[0]:
        raise ValueError(f'{path.name} 的 Git LFS 指针不完整，请核对该分卷')
    return oids[0], sizes[0]


def resolve_volumes(root, dirs):
    runs = {}
    for run in RUNS:
        volumes = []
        for path, checksum in volume_files(root, run):
            size = path.stat().st_size
            if size == 0:
                raise ValueError(f'{path.name} 为零字节，请核对该分卷')
            pointer = read_pointer(path, size)
            if pointer is None:
                volumes.append(Volume(path.name, path, 'worktree', size))
                continue
            oid, size = pointer
            if checksum and oid != checksum:
                raise ValueError(f'{path.name} 的指针 OID 与 SHA256SUMS 不一致，请核对数据版本')
            result = Volume(path.name, path, 'missing', size, oid)
            bad = []
            for d in dirs:
                obj = d / oid[:2] / oid[2:4] / oid
                if obj.is_file():
                    if obj.stat().st_size == size:
                        result = Volume(path.name, obj, 'cache', size, oid)
                        break
                    bad.append(obj)
            if bad and result.source == 'missing':
                raise ValueError(f'{path.name} 的已缓存对象尺寸错误，预期 {size:,} 字节，实际文件 {bad[0]}')
            volumes.append(result)
        runs[run] = volumes
    return runs


def show_volumes(runs, dirs):
    for run, rows in runs.items():
        counts = Counter(v.source for v in rows)
        missing = [v for v in rows if v.source == 'missing']
        print(f'{run}: 共 {len(rows)} 卷，工作区实卷 {counts["worktree"]}，'
              f'LFS 缓存 {counts["cache"]}，缺失 {len(missing)}'
              f'（{sum(v.size for v in missing)/2**30:.2f} GiB）', flush=True)
        if missing:
            print('  待获取分卷示例：' + '、'.join(v.name for v in missing[:3]), flush=True)
    if any(v.oid for rows in runs.values() for v in rows):
        print('检查的 LFS 对象目录：' + (', '.join(map(str, dirs)) or '未找到，可用 --lfs-objects 指定'), flush=True)


def fetch_volumes(root, missing):
    repo_text = git_output(root, 'rev-parse', '--show-toplevel')
    if not repo_text:
        raise ValueError('补下载需要在对应的 Git 仓库运行，或用 --lfs-objects 指定已有对象目录')
    repo = Path(repo_text)
    names = [(root / v.name).relative_to(repo).as_posix() for v in missing]
    # LFS interprets include entries as gitignore patterns separated by commas.
    if any(re.search(r'[,*!?\[\]\\\r\n]', name) for name in names):
        raise ValueError('数据路径含 LFS include 特殊字符，请先在仓库完成对应分卷的 git lfs fetch')
    print(f'从 origin 获取当前 HEAD 对应的 {len(names)} 个缺失分卷，预计 '
          f'{sum(v.size for v in missing)/2**30:.2f} GiB。', flush=True)
    command = ['git', '-C', str(repo), '-c', 'lfs.fetchrecentalways=false', 'lfs', 'fetch',
               '--include=' + ','.join(names), '--exclude=', 'origin', 'HEAD']
    if subprocess.run(command).returncode != 0:
        raise ValueError('git lfs fetch 未完成，请查看上方 Git LFS 输出。同一条命令可恢复检查并补齐剩余对象')


class Parts(io.RawIOBase):
    def __init__(self,paths):
        self.paths=iter(paths)
        self.current=None

    def readable(self):
        return True

    def readinto(self,b):
        while True:
            if self.current is None:
                path=next(self.paths,None)
                if path is None:
                    return 0
                self.current=path.open('rb')
            n=self.current.readinto(b)
            if n:
                return n
            self.current.close()
            self.current=None

    def close(self):
        if self.current:
            self.current.close()
        super().close()


@lru_cache(maxsize=1)
def zstd_backend():
    import ctypes
    names = ['libzstd.so.1', str(Path(sys.prefix) / 'lib' / 'libzstd.so.1'), 'libzstd.so']
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            for symbol in ('createDStream', 'initDStream', 'freeDStream', 'decompressStream',
                           'isError', 'getErrorName'):
                getattr(lib, 'ZSTD_' + symbol)
        except (OSError, AttributeError):
            continue
        return 'libzstd', lib
    try:
        from zstandard import ZstdDecompressor
        return 'python-zstandard', ZstdDecompressor
    except (ImportError, OSError):
        pass
    if shutil.which('zstd') and shutil.which('cat'):
        return 'zstd-cli', shutil.which('zstd')
    raise ValueError('未找到可用的 libzstd、zstd 命令或 Python zstandard 包。'
                     '可在当前环境运行 python3 -m pip install zstandard 后重试。')


def native_zstd_stream(raw, lib):
    import ctypes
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
                raise ValueError("zstd 解码失败: " + lib.ZSTD_getErrorName(code).decode(errors="replace"))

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
                    raise ValueError("zstd 在完整帧结束前中断，请检查末卷。")
            return out.pos

        def close(self):
            if self.ctx:
                lib.ZSTD_freeDStream(self.ctx)
                self.ctx = None
            super().close()

    return io.BufferedReader(ZstdStream(), buffer_size=1 << 20)


@contextlib.contextmanager
def decoded_stream(paths):
    backend, implementation = zstd_backend()
    if backend != 'zstd-cli':
        with Parts(paths) as parts:
            stream = (native_zstd_stream(parts, implementation) if backend == 'libzstd'
                      else implementation().stream_reader(parts, read_across_frames=True))
            with stream:
                yield stream
        return
    cat = subprocess.Popen(['cat', '--', *map(str, paths)], stdout=subprocess.PIPE)
    try:
        decoder = subprocess.Popen([implementation, '-dqc'], stdin=cat.stdout, stdout=subprocess.PIPE)
        cat.stdout.close()
        try:
            yield decoder.stdout
        finally:
            prior_exit = decoder.poll()
            decoder.stdout.close()
            if prior_exit is None and decoder.poll() is None:
                decoder.terminate()
            decoder.wait()
        # Probe/preflight deliberately stops before EOF once its targets are found.
        if prior_exit is not None and prior_exit > 0:
            raise ValueError(f'zstd 解压退出码 {prior_exit}')
    finally:
        if not cat.stdout.closed:
            cat.stdout.close()
        if cat.poll() is None:
            cat.terminate()
        cat.wait()


def check_tar_prefixes(runs):
    print('Zstandard 解压方式：' + zstd_backend()[0], flush=True)
    for run, rows in runs.items():
        try:
            with decoded_stream([v.path for v in rows]) as stream:
                with tarfile.open(fileobj=stream, mode='r|', bufsize=10240) as tar:
                    if tar.next() is None:
                        raise ValueError('空 TAR')
        except (tarfile.TarError, OSError, EOFError, ValueError) as err:
            raise ValueError(f'{run} 的首个 TAR 头读取失败：{err}') from err
        print(f'{run}: 首个 TAR 头可读取', flush=True)


def family_signature(name):
    normalized=re.sub(r'[^a-z0-9]+','.',name.lower())
    modules=('wq.a','wq.b','gate.up.proj','down.proj')
    module=next((k for k in modules if '.'+k+'.' in '.'+normalized+'.'),None)
    if module is None:
        module='expert' if '.experts.' in normalized else 'unknown'
    role=re.sub(r'\d+','#',PurePosixPath(name).stem.lower())
    return module, role


class NonCore(ValueError):
    def __init__(self,obj):
        super().__init__('未看到运行操作数字典的 records 和身份/版本标识')
        self.keys=[str(k)[:120] for k in islice(obj,48) if isinstance(k,str) and not k.isdecimal()] if isinstance(obj,dict) else []


def is_core(obj):
    if not isinstance(obj,dict) or not isinstance(obj.get('records'),(list,tuple,dict)):
        return False
    return any(k in obj for k in ('identity','capture_identity','operand_identity')) or (
        any(k in obj for k in ('schema','schema_version','format_version')) and
        any(k in obj for k in ('metadata','routing')))


def read_tree(member, stream, tmp, torch):
    # A modern torch.save ZIP on disk allows lazy CPU storage mappings without
    # retaining an entire 300+ MiB checkpoint in Python memory.
    with tempfile.NamedTemporaryFile(dir=tmp,suffix='.pt') as f:
        if shutil.disk_usage(tmp).free < member.size + (16<<20):
            raise OSError(f'临时盘不足，该成员需要 {member.size:,} 字节')
        shutil.copyfileobj(stream,f,length=1<<20)
        if f.tell()!=member.size:
            raise OSError('TAR 成员提前结束')
        f.flush()
        if not zipfile.is_zipfile(f.name):
            raise ValueError('非标准 torch.save ZIP；探针仅接受可 mmap 的 weights_only 文件')
        obj=torch.load(f.name,weights_only=True,map_location='cpu',mmap=True)
        if not is_core(obj):
            raise NonCore(obj)
        tree=describe(obj,torch)
        del obj
    return tree


def probe_run(paths,run,expected,work,torch,max_files,max_bytes):
    summary={'run':run,'part_count':len(paths),'expected_reader_sha256':expected,
             'reader_verified':False,'pt_samples':[],'exceptions':[],'skipped_over_size':0,
             'torch_available':torch is not None,'tar_headers_seen':0,'pt_headers_seen':0,
             'pt_open_attempts':0,'noncore_probed':0,'core_samples':0}
    verified=None
    seen=set()
    rejected=set()
    fallback_attempts=0
    attempts=0
    last_log=time.monotonic()
    with decoded_stream(paths) as stream, tarfile.open(fileobj=stream,mode='r|',bufsize=1<<20) as archive:
        for member in archive:
            summary['tar_headers_seen']+=1
            if not member.isfile():
                continue
            name=member.name
            if name.lower().endswith('.pt'):
                summary['pt_headers_seen']+=1
            if time.monotonic()-last_log>25:
                print(f'{run} 已扫 {summary["tar_headers_seen"]:,} 个 TAR 头，当前位置 {name[:180]}',flush=True)
                last_log=time.monotonic()
            if PurePosixPath(name).parts[-2:]==('entry_snapshot','read_operands.py') and not summary['reader_verified']:
                if member.size > 1<<20:
                    raise ValueError(f'读取器大小超过 1 MiB：{name}')
                with archive.extractfile(member) as f:
                    data=f.read()
                actual=hashlib.sha256(data).hexdigest()
                summary.update(reader_path=name, actual_reader_sha256=actual)
                if actual==expected:
                    summary['reader_verified']=True
                    verified=data
                    print(f'{run} 已校验读取器 {name}',flush=True)
                else:
                    summary['exceptions'].append({'path':name,'reason':'读取器 SHA256 不符'})
            elif torch is not None and name.lower().endswith('.pt') and len(summary['pt_samples'])<max_files and attempts < max_files*4:
                sig=family_signature(name)
                parent=PurePosixPath(name).parent
                context=re.sub(r'\d+','#','/'.join(parent.parts[-3:]).lower())
                reject_key=(sig,context)
                if sig in seen or reject_key in rejected or (sig[0]=='unknown' and fallback_attempts>=min(12,max_files*2)):
                    continue
                if re.search(r'(?:^|[/_.-])(?:optim(?:izer)?|checkpoints?|rng|trainer.state)(?:[/_.-]|$)', name, re.I) and sig[0]=='unknown':
                    continue
                if member.size>max_bytes:
                    summary['skipped_over_size']+=1
                    if len(summary['exceptions'])<20:
                        summary['exceptions'].append({'path':name,'bytes':member.size,'reason':'超过单 PT 暂存上限'})
                    continue
                attempts+=1
                summary['pt_open_attempts']=attempts
                if sig[0]=='unknown':
                    fallback_attempts+=1
                try:
                    with archive.extractfile(member) as f:
                        tree=read_tree(member,f,work,torch)
                    seen.add(sig)
                    summary['core_samples']+=1
                    summary['pt_samples'].append({'path':name,'size_bytes':member.size,
                                                  'filename_group':list(sig),'schema_tree':tree})
                    print(f'{run} 已探查 {name} ({member.size/2**20:.1f} MiB)',flush=True)
                except NonCore as e:
                    rejected.add(reject_key)
                    summary['noncore_probed']+=1
                    summary.setdefault('unrecognized_example',{'path':name,'top_keys':e.keys})
                except (RuntimeError,OSError,ValueError,TypeError,KeyError,EOFError,zipfile.BadZipFile) as e:
                    if len(summary['exceptions'])<32:
                        summary['exceptions'].append({'path':name,'reason':type(e).__name__+': '+str(e)[:240]})
                except Exception as e:
                    if len(summary['exceptions'])<32:
                        summary['exceptions'].append({'path':name,'reason':type(e).__name__})
            if summary['reader_verified'] and (torch is None or len(seen)>=max_files or attempts>=max_files*4):
                break
    summary['schema_status']=('reader_only' if torch is None else
                              ('sampled' if summary['core_samples'] else 'no_core_samples'))
    return summary,verified


def main():
    p=argparse.ArgumentParser(description='收集 DeepSeek Schema 2 官方读取器与张量结构，不上传、不执行归档代码。')
    p.add_argument('--root',type=Path,required=True,help='含 FINAL_REPORT.json 与分卷的数据集目录')
    p.add_argument('--out',type=Path,default=Path('deepseek_schema2_probe.zip'))
    p.add_argument('--work-dir',type=Path,help='单个临时 PT 所在目录，默认数据集的上一级')
    p.add_argument('--reader-only',action='store_true',help='只收集经校验的读取器')
    p.add_argument('--files-per-run',type=int,default=12,help='每个运行最多读取的不同组件/文件名组合，1–24')
    p.add_argument('--max-pt-mib',type=int,default=512,help='单 PT 磁盘预算，最大 1024 MiB')
    p.add_argument('--check-lfs', action='store_true', help='仅清点工作区、缓存和缺卷，不解压')
    p.add_argument('--fetch-missing', action='store_true', help='使用 git lfs fetch 补齐缺卷后继续，不签出')
    p.add_argument('--lfs-objects', type=Path, help='额外的 Git LFS objects 目录（按 OID 分层的本地缓存）')
    p.add_argument('--preflight', action='store_true', help='核对分卷并实际读取两个归档的首个 TAR 头即退出')
    args=p.parse_args()
    if args.check_lfs and args.preflight:
        p.error('--check-lfs 与 --preflight 请选其中一个')
    if not 1<=args.files_per_run<=24 or not 1<=args.max_pt_mib<=1024:
        p.error('--files-per-run 取 1–24，--max-pt-mib 取 1–1024')
    root=args.root.expanduser().resolve()
    out=args.out.expanduser().resolve()
    work=(args.work_dir or root.parent).expanduser().resolve()
    dirs=object_dirs(root,args.lfs_objects)
    runs=resolve_volumes(root,dirs)
    show_volumes(runs,dirs)
    missing=[v for rows in runs.values() for v in rows if v.source=='missing']
    if missing and args.fetch_missing:
        fetch_volumes(root,missing)
        dirs=object_dirs(root,args.lfs_objects)
        runs=resolve_volumes(root,dirs)
        show_volumes(runs,dirs)
        missing=[v for rows in runs.values() for v in rows if v.source=='missing']
    if missing:
        print('尚缺完整对象。已有下载任务时等其结束再检查；需要补下载时添加 --fetch-missing。',file=sys.stderr)
        return 2
    if args.check_lfs:
        return 0
    check_tar_prefixes(runs)
    if args.preflight:
        return 0
    data=json.loads((root/'FINAL_REPORT.json').read_text(encoding='utf-8-sig'))
    expected={r:data['collection'][r]['reader_sha256'] for r in RUNS}
    if any(not re.fullmatch('[0-9a-f]{64}',h) for h in expected.values()):
        raise ValueError('FINAL_REPORT.json 的 reader_sha256 无效')
    torch=None
    if not args.reader_only:
        try:
            import torch
        except ImportError:
            print('当前 Python 没有 PyTorch，改为收集读取器。PT 结构可在 PyTorch 环境补采。',file=sys.stderr)
    out.parent.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    summary={'source':'DeepSeek schema2 capture probe','torch_version':str(torch.__version__) if torch else None,
             'reader_only':torch is None,'samples_per_run_max':args.files_per_run,'pt_size_cap_mib':args.max_pt_mib,
             'zstd_backend':zstd_backend()[0],'runs':[]}
    with tempfile.TemporaryDirectory(dir=work,prefix='dsv_schema2_') as td, tempfile.NamedTemporaryFile(dir=out.parent, prefix='.'+out.name+'.',suffix='.tmp',delete=False) as temp:
        tmp=Path(temp.name)
        try:
            temp.close()
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
                for run in RUNS:
                    print(f'开始顺序读取 {run} 分卷，读取器若在末尾可能需要扫描整条压缩流。',flush=True)
                    try:
                        item,reader=probe_run([v.path for v in runs[run]],run,expected[run],td,torch,args.files_per_run,args.max_pt_mib<<20)
                    except Exception as e:
                        item={'run':run,'reader_verified':False,'pt_samples':[],
                              'error':type(e).__name__+': '+str(e)[:320]}
                        reader=None
                    if reader is not None:
                        z.writestr(run+'/entry_snapshot/read_operands.py',reader)
                    summary['runs'].append(item)
                summary['status']=('reader_only_verified' if torch is None else 'reader_and_core_sampled') if all(
                    it['reader_verified'] and (torch is None or it['pt_samples']) for it in summary['runs']) else 'partial'
                z.writestr('schema_report.json',json.dumps(summary,ensure_ascii=False,indent=1))
            has_evidence=any(it['reader_verified'] or it['pt_samples'] for it in summary['runs'])
            destination=out if summary['status']!='partial' else out.with_suffix('.partial.zip')
            if has_evidence:
                os.replace(tmp,destination)
            else:
                destination=out.with_suffix('.failed.json')
                with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=out.parent,
                                                 delete=False) as diagnostics:
                    json.dump(summary,diagnostics,ensure_ascii=False,indent=2)
                os.replace(diagnostics.name,destination)
        finally:
            tmp.unlink(missing_ok=True)
    complete=True
    for item in summary['runs']:
        print(f"{item['run']}: reader_verified={item['reader_verified']}, samples={len(item['pt_samples'])}",flush=True)
        if item.get('error'):
            print(item['error'],file=sys.stderr)
        complete&=item['reader_verified'] and (torch is None or bool(item['pt_samples']))
    print(f'结果 {summary["status"]}：{destination}（{destination.stat().st_size:,} 字节）',flush=True)
    return 0 if complete else 2


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,KeyError,OSError) as e:
        raise SystemExit(f'未完成：{e}')
