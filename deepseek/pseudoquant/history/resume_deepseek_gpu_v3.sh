#!/usr/bin/env bash
# Hand the full BF16 V100 job over to the installed v3 runner.
set -eu
if (( $# > 1 )); then
    echo "用法: bash $0 [数据目录]" >&2
    exit 2
fi
base=${1:-/data/lz/jia_austin_data}
tool="$base/pq_gpu_stats_release/DeepSeek_BF16_PseudoQuant"
old="$base/deepseek_bf16_pseudoquant_gpu"
new="$base/deepseek_bf16_pseudoquant_gpu_fast"
log="$base/deepseek_pseudoquant_gpu_fast.log"
runner="$tool/run_pseudoquant.py"
if [[ ! -r "$runner" ]]; then
    echo "找不到已解压的 v3 程序 $runner" >&2
    exit 2
fi
source_root=$(python3 - "$old/configuration.json" "$new/.pq.lock" <<'PYCONFIG'
import fcntl, json, sys
from pathlib import Path
lock_path = Path(sys.argv[2])
if lock_path.is_file():
    with lock_path.open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
if sys.version_info < (3, 10):
    sys.exit(f'当前解释器 {sys.executable} 为 {sys.version.split()[0]}。请在之前通过数值验收的回放环境中启动，旧任务仍在运行时不会收到信号。')
with open(sys.argv[1], encoding='utf8') as f:
    path = Path(json.load(f)['source'])
if not path.is_dir():
    sys.exit(f'找不到旧配置里的输入目录 {path}')
print(path)
PYCONFIG
)
if [[ -z "$source_root" ]]; then
    echo "目标目录已有任务。日志 $log"
    exit 0
fi
args=(--device cuda --stats-device cuda --gpus 0,1,2,3,4,5,6,7
      --root "$source_root" --profile sft-v2 --carrier fp32
      --workers 8 --blas-threads 6 --gpu-tile-mib 128 --gpu-temporal-mib 512
      --reuse-from "$old" --out "$new")
cd "$tool"
echo "正在检查正式参数、输入路径与八张 GPU。"
python3 -u "$runner" "${args[@]}" --plan
python3 -u - "$old" <<'PYPAUSE'
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import time

def pause(directory):
    root = Path(directory).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f'需要旧结果目录: {root}')
    path = root / '.pq.lock'
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        print(f'{path} 不存在，没有持锁任务。')
        return
    original = os.fstat(fd)
    if not stat.S_ISREG(original.st_mode) or original.st_nlink != 1:
        raise ValueError(f'锁文件类型或链接数异常: {path}')
    identity = (os.major(original.st_dev), os.minor(original.st_dev), original.st_ino)

    def free():
        if not os.path.samestat(original, path.lstat()):
            raise ValueError(f'检查期间锁文件被替换: {path}')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True  # Retain the lock until this process exits.
        except BlockingIOError:
            return False

    def owner():
        for line in Path('/proc/locks').read_text().splitlines():
            fields = line.split()
            if fields[1:4] == ['FLOCK','ADVISORY','WRITE']:
                major, minor, inode = fields[5].split(':')
                if (int(major,16), int(minor,16), int(inode)) == identity:
                    return int(fields[4])
        return None

    if free():
        print(f'{path} 当前空闲。')
        return
    pid = owner()
    try:
        if pid is None or pid <= 0:
            raise ValueError(f'/proc/locks 无法确认 {path} 的独占锁持有者')
        config = json.loads((root/'configuration.json').read_text(encoding='utf8'))
        if (config.get('code') != '761e4edb6117f034556c22399c47278cfbe12ab0464747f910244a6ed684afeb' or
                config.get('options',{}).get('device') != 'cuda'):
            raise ValueError('旧结果不属于可导入的 V100 尺度修复版 CUDA 作业，继续保留原任务')
        # Pin the procfs directory so that all identity checks address the same task.
        proc = Path(f'/proc/{pid}')
        procfd = os.open(proc, os.O_RDONLY | os.O_DIRECTORY)
        pinned = Path(f'/proc/self/fd/{procfd}')
        # Field 22 of /proc/PID/stat is process start time in clock ticks. The comm
        # field can contain spaces and ')', hence split only after the last ')'.
        def starttime():
            return (pinned/'stat').read_bytes().rsplit(b') ', 1)[1].split()[19]
        born = starttime()

        def verify_owner():
            executable = Path(os.readlink('exe', dir_fd=procfd)).name
            argv = (pinned/'cmdline').read_bytes().split(b'\0')[1:]
            while argv and re.fullmatch(br'-[BEIOPbsSuvx]+', argv[0]):
                argv.pop(0)
            if argv[:1] == [b'--']:
                argv.pop(0)
            if (not re.fullmatch(r'python(?:\d+(?:\.\d+)*)?[dt]?', executable) or
                    not argv or os.path.basename(argv[0]) != b'run_pseudoquant.py'):
                raise ValueError(f'独占锁进程 PID {pid} 的命令与回放主程序不匹配')
            if (owner() != pid or not os.path.samestat(original, path.lstat())
                    or not os.path.samestat(os.fstat(procfd), proc.stat()) or starttime() != born):
                raise ValueError(f'{path} 的持有者发生变化')
        if free():
            print(f'{path} 已释放。')
            return
        sent = False
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            unsupported = (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL)
            try:
                handle = os.pidfd_open(pid)
            except OSError as exc:
                if exc.errno not in unsupported:
                    raise
            else:
                try:
                    verify_owner()
                    try:
                        signal.pidfd_send_signal(handle, signal.SIGTERM)
                    except OSError as exc:
                        if exc.errno not in unsupported:
                            raise
                    else:
                        sent = True
                finally:
                    os.close(handle)
        if not sent:
            # POSIX kill is numeric. Narrow the unavoidable check/signal window:
            # verify the exact flock, live procfs entry, start ticks and script
            # immediately before sending to this one PID.
            verify_owner()
            os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        if free():
            print(f'{path} 已释放。')
            return
        raise
    print(f'已向回放主进程 PID {pid} 发送 TERM，等待在途工作退出并释放 {path}。')
    while not free():
        current = owner()
        if current != pid and not free():
            raise ValueError(f'等待期间锁持有者变为 {current}，请核对 {path}')
        time.sleep(1)
    print(f'旧任务已释放 {path}。')

try:
    pause(sys.argv[1])
except (OSError, ValueError) as exc:
    sys.exit(f'暂停检查未完成: {exc}')
PYPAUSE
nohup python3 -u "$runner" "${args[@]}" </dev/null >>"$log" 2>&1 &
echo "已启动八卡回放 PID=$!。日志 $log"
