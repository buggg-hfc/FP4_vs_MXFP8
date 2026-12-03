"""Linux RAM-backed work placement and process/thread planning for a Schema 2 capture.

No NumPy, torch, BLAS or other third-party imports: apply thread limits before
importing numerical modules in the launcher and in spawned children.
"""
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re


GIB = 2**30
_MOUNT_ESCAPE = re.compile(r'\\([0-7]{3})')


@dataclass(frozen=True)
class Mount:
    mountpoint: Path
    root: Path
    fstype: str
    options: frozenset


def _mounts():
    try:
        lines = Path('/proc/self/mountinfo').read_text().splitlines()
    except OSError as exc:
        raise ValueError('无法读取 /proc/self/mountinfo，无法核对 Linux tmpfs 临时目录') from exc
    table = []
    def path(text):
        return Path(_MOUNT_ESCAPE.sub(lambda m: chr(int(m[1],8)), text))
    for line in lines:
        left, sep, right = line.partition(' - ')
        a, b = left.split(), right.split()
        if sep and len(a) >= 6 and len(b) >= 3:
            table.append(Mount(path(a[4]), path(a[3]), b[0], frozenset(b[2].split(','))))
    return table


def _mount_for(folder, table):
    candidates = (m for m in reversed(table) if folder.is_relative_to(m.mountpoint))
    return max(candidates, key=lambda m:len(m.mountpoint.parts), default=None)


def _cgroup_paths(mounts):
    """Active leaf and visible ancestors, in both namespace- and host-relative mounts."""
    try:
        lines = Path('/proc/self/cgroup').read_text().splitlines()
    except OSError:
        return set()
    paths = set()
    for line in lines:
        fields = line.split(':',2)
        if len(fields) != 3:
            continue
        _, controller_list, rel = fields
        membership = Path(rel)
        # Kernel may report /../... for a process outside the namespace root.
        # Never interpret such a path as a way to leave its control mount.
        if not membership.is_absolute() or '..' in membership.parts:
            continue
        controllers = set(controller_list.split(','))
        for m in mounts:
            if not controller_list and m.fstype == 'cgroup2':
                kinds = {'unified'}
            elif m.fstype == 'cgroup':
                kinds = controllers & m.options & {'cpu','memory'}
            else:
                continue
            if not kinds:
                continue
            candidates = [m.mountpoint/membership.relative_to('/')]
            if membership.is_relative_to(m.root):
                candidates.insert(0,m.mountpoint/membership.relative_to(m.root))
            folder = next((p for p in candidates if p.is_dir()), m.mountpoint)
            while True:
                paths.update((kind,folder) for kind in kinds)
                if folder == m.mountpoint:
                    break
                folder = folder.parent
    return paths


def _integer(file):
    try:
        return int(file.read_text().strip())
    except (OSError, ValueError):
        return None


def _resources(paths):
    """Return CPU slots and free RAM inside the tightest visible hierarchical constraints."""
    try:
        cpu = max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        cpu = os.cpu_count() or 1
    try:
        ram = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:'))
    except (OSError, ValueError, IndexError, StopIteration) as exc:
        raise ValueError('无法读取 /proc/meminfo 的 MemAvailable') from exc
    for kind,folder in paths:
        if kind in ('memory','unified'):
            cap, use = (('memory.max','memory.current') if kind == 'unified' else
                        ('memory.limit_in_bytes','memory.usage_in_bytes'))
            limit, used = _integer(folder/cap), _integer(folder/use)
            if limit is not None and limit >= 0 and used is not None:
                ram = min(ram,max(0,limit-used))
        if kind == 'unified':
            try:
                quota, period = map(int,(folder/'cpu.max').read_text().split())
            except (OSError, ValueError):
                continue
        elif kind == 'cpu':
            quota = _integer(folder/'cpu.cfs_quota_us')
            period = _integer(folder/'cpu.cfs_period_us')
        else:
            continue
        if quota is not None and period is not None and quota > 0 and period > 0:
            cpu = min(cpu,max(1,quota//period))
    return cpu, ram


def _tmpfs(folder):
    """Check the filesystem before creating any missing directory components."""
    table = _mounts()
    which = _mount_for(folder,table)
    if which is None or which.fstype != 'tmpfs':
        fs = which.fstype if which else '未知'
        raise ValueError(f'--work-dir {folder} 使用 {fs}。请指定 /dev/shm 中的目录或其他已挂载的 tmpfs。')
    return table


def _free(folder):
    s = os.statvfs(folder)
    return s.f_bavail*s.f_frsize


@dataclass(frozen=True)
class RamPlan:
    work_dir: Path
    layers_per_batch: int
    workers: int
    blas_threads: int
    cpu_count: int
    available_ram_bytes: int
    available_tmpfs_bytes: int
    notes: tuple

    def as_dict(self):
        return {**asdict(self),'work_dir':str(self.work_dir)}


def _choose(cpu, ram, space, layers_per_batch, workers, blas_threads):
    for value,name in ((layers_per_batch,'--layers-per-batch'),(workers,'--workers'),(blas_threads,'--blas-threads')):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'{name} 必须是正整数')
    # Published sample: ~31 GiB per layer over the three captured steps and eight ranks.
    # 48 GiB allows for larger routed groups. Operand staging is capped at 8+16 GiB.
    # Estimates choose automatic settings, not a minimum archive or machine size.
    layer_bytes, pair_bytes = 48*GIB, 24*GIB
    per_worker_tmp, per_worker_heap = 6*GIB, 8*GIB
    ram_budget, tmp_budget = (ram*3)//4, (space*4)//5
    nworkers = workers
    if nworkers is None:
        ref_batch = layers_per_batch or 1
        cap_tmp = (tmp_budget-ref_batch*layer_bytes)//per_worker_tmp
        cap_ram = (ram_budget-ref_batch*layer_bytes)//(per_worker_tmp+per_worker_heap)
        cap_cpu = cpu//(blas_threads or 4)
        nworkers = max(1,min(8,cap_tmp,cap_ram,cap_cpu))
    tmp_scratch = max(pair_bytes,nworkers*per_worker_tmp)
    headroom = min(tmp_budget-tmp_scratch, ram_budget-tmp_scratch-nworkers*per_worker_heap)
    batches = layers_per_batch or max(1,min(4,headroom//layer_bytes))
    threads = blas_threads or max(1,min(8,cpu//nworkers))
    messages = []
    if nworkers*threads > cpu:
        messages.append(f'工作进程数 × BLAS 线程数为 {nworkers*threads}，高于当前可用 CPU 的 {cpu} 个配额。')
    if batches*layer_bytes > headroom:
        messages.append('采样尺寸推算的临时用量超过规划余量；实际用量随数据而变。可减小每批层数、工作数或选更大的 tmpfs。')
    return batches, nworkers, threads, tuple(messages)


def plan_ram_work(work_dir='/dev/shm', layers_per_batch=None, workers=None, blas_threads=None):
    """Resolve an explicit tmpfs and plan the parallel GEMM jobs; no disk fallback."""
    folder = Path(work_dir).expanduser().resolve()
    table = _tmpfs(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not folder.is_dir() or not os.access(folder,os.W_OK|os.X_OK):
        raise ValueError(f'tmpfs 临时目录不可写：{folder}')
    cpu, ram = _resources(_cgroup_paths(table))
    space = _free(folder)
    if min(space,ram) <= 0:
        raise ValueError('tmpfs 或所在进程的内存余量已经耗尽，请检查 df -h /dev/shm 与 free -h')
    batches, procs, threads, notes = _choose(cpu,ram,space,layers_per_batch,workers,blas_threads)
    return RamPlan(folder,batches,procs,threads,cpu,ram,space,notes)


def check_write_space(path, nbytes):
    """Check actual bytes needed for the next member; point-in-time, not a reservation."""
    if nbytes < 0:
        raise ValueError('负文件大小')
    folder = Path(path).resolve(strict=True)
    table = _tmpfs(folder)
    _, available = _resources(_cgroup_paths(table))
    tmp_free = _free(folder)
    if nbytes > min(available,tmp_free):
        raise OSError(f'内存暂存不足：下一份数据需要 {nbytes/GIB:.2f} GiB，'
                      f'tmpfs 可用 {tmp_free/GIB:.2f} GiB，系统/容器内存余量 {available/GIB:.2f} GiB。'
                      '请减小 --layers-per-batch、--workers，或指定更大的 tmpfs 后续跑。')


def operand_worker_count(path, plan_workers, layers_count):
    """Plan concurrently analyzed layers after staging, using fresh RAM/tmpfs headroom.

    The layer analysis can hold 8+16 GiB in input spools plus per-tensor reduction
    buffers. Leave roughly 28 GiB on tmpfs and 8 GiB of process memory per worker.
    Small captures can run well below the estimate, so always permit one worker.
    """
    if plan_workers < 1 or layers_count < 0:
        raise ValueError('工作数应为正数，层数不能为负数')
    if layers_count == 0:
        return 0
    folder = Path(path).resolve(strict=True)
    _,ram = _resources(_cgroup_paths(_tmpfs(folder)))
    space = _free(folder)
    return max(1,min(plan_workers,layers_count,(space*4//5)//(28*GIB),(ram*3//4)//(36*GIB)))


def apply_thread_limits(threads):
    """Set native CPU thread limits inherited by NumPy, PyTorch and spawned processes."""
    if type(threads) is not int or threads < 1:
        raise ValueError('线程数必须是正整数')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','GOTO_NUM_THREADS',
                 'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = str(threads)
