"""Schedule independent SFT evaluations on idle, user-selected physical GPUs."""
import argparse
from collections import deque
import csv
import ctypes
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from eval_downstream import SCHEMES, TASKS


HERE = Path(__file__).resolve().parent
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F-]{36}")
STOP = threading.Event()


def log(message):
    print(time.strftime("%F %T"), message, flush=True)


def try_lock(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def query(kind, fields):
    result = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=12, check=True,
        env=dict(os.environ, LC_ALL="C"),
    )
    return [[v.strip() for v in row] for row in csv.reader(result.stdout.splitlines()) if row]


def inherited_gpus():
    """CUDA resolves numeric parent masks in its own enumeration order."""
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return None
    driver = ctypes.CDLL("libcuda.so.1")

    def call(fn, *params):
        status = getattr(driver, fn)(*params)
        if status:
            raise RuntimeError(f"{fn} returned {status}; cannot verify CUDA_VISIBLE_DEVICES")

    call("cuInit", 0)
    n = ctypes.c_int()
    call("cuDeviceGetCount", ctypes.byref(n))
    visible = set()
    for i in range(n.value):
        device = ctypes.c_int()
        call("cuDeviceGet", ctypes.byref(device), i)
        raw = (ctypes.c_ubyte * 16)()
        call("cuDeviceGetUuid", ctypes.byref(raw), device)
        visible.add("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return visible


def inventory(ids):
    gpus = {int(i): u for i, u in query("gpu", "index,uuid")}
    if any(i not in gpus or not GPU_UUID.fullmatch(gpus[i]) for i in ids):
        raise ValueError(f"GPU 编号无效；nvidia-smi 可见物理卡为 {list(gpus)}")
    visible = inherited_gpus()
    if visible is not None and any(gpus[i] not in visible for i in ids):
        raise ValueError("指定物理卡超出上层 CUDA_VISIBLE_DEVICES 允许的范围，请核对分配的物理编号")
    return {i: gpus[i] for i in ids}


def free_uuids(args):
    free = set()
    for uid, memory, util, mig in query("gpu", "uuid,memory.used,utilization.gpu,mig.mode.current"):
        if (memory.isdigit() and util.isdigit() and mig.lower() in ("disabled", "[n/a]", "n/a")
                and int(memory) <= args.max_used_mib and int(util) <= args.max_util):
            free.add(uid)
    for row in query("compute-apps", "gpu_uuid,pid"):
        if len(row) == 1 and row[0].rstrip(".") == "No running processes found":
            continue
        if len(row) != 2 or not GPU_UUID.fullmatch(row[0]) or not row[1].isdigit():
            raise ValueError(f"无法确认 GPU 进程归属：{row}")
        free.discard(row[0])
    return free


def outputs(args):
    if args.out:
        return args.out.expanduser().resolve()
    if args.root is None:
        raise ValueError("请指定 --root 或 --out")
    subset = f"first-{args.limit}" if args.limit else "full"
    return args.root.expanduser().resolve() / "downstream_accuracy" / subset


def worker_command(args, scheme):
    batched = args.arc_question_batch_size > 1 and "arc_challenge" in args.tasks
    script = "eval_downstream_batched.py" if batched else "eval_downstream.py"
    cmd = [sys.executable, "-u", str(HERE / script), "--root", str(args.root),
           "--out", str(args.out), "--schemes", scheme, "--tasks", *args.tasks,
           "--batch-size", str(args.batch_size), "--arc-choice-batch-size", str(args.arc_choice_batch_size),
           "--max-new-tokens", str(args.max_new_tokens), "--limit", str(args.limit)]
    if batched:
        cmd.extend(["--arc-question-batch-size", str(args.arc_question_batch_size)])
    for flag, path in (("--code", args.code), ("--model-dir", args.model_dir)):
        if path:
            cmd.extend([flag, str(path.expanduser().resolve())])
    return cmd


def scheme_available(out, scheme):
    lock = out / scheme / ".eval.lock"
    if not lock.exists():
        return True
    with lock.open("a") as file:
        return try_lock(file)


def stop_workers(running):
    for proc, _scheme in running.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 15
    for proc, _scheme in running.values():
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def run(args, logdir):
    gpus = inventory(args.gpus)
    pending = deque(args.schemes)
    running, failures, idle = {}, {}, {}
    lockdir = Path(tempfile.gettempdir()) / f"olmoe-sft-gpu-{os.getuid()}"
    lockdir.mkdir(mode=0o700, exist_ok=True)
    last_status = None
    def stopping():
        return STOP.is_set() or (logdir / "stop").exists()

    log(f"PID={os.getpid()} GPUs={args.gpus} 并发上限={args.max_parallel} 格式={','.join(pending)} "
        f"GSM 每批 {args.batch_size} 题；ARC 每组 {args.arc_question_batch_size} 题，每次至多 {args.arc_choice_batch_size} 个选项")
    try:
        while (pending or running) and not stopping():
            for index, (proc, scheme) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                del running[index]
                if code:
                    failures[scheme] = code
                log(f"GPU {index} 结束 {scheme}，退出码 {code}；日志 {logdir / (scheme + '.log')}")
            if pending and len(running) < args.max_parallel:
                try:
                    available = free_uuids(args)
                    now = time.monotonic()
                    for index, uid in gpus.items():
                        if stopping():
                            break
                        if uid not in available or index in running:
                            idle.pop(index, None)
                            continue
                        if now - idle.setdefault(index, now) < args.idle_seconds:
                            continue
                        if not pending or len(running) >= args.max_parallel:
                            continue
                        with (lockdir / uid).open("a") as lease:
                            if not try_lock(lease):
                                idle.pop(index, None)
                                continue
                            # Include the model-loading period in this process's GPU reservation.
                            if uid not in free_uuids(args):
                                idle.pop(index, None)
                                continue
                            if stopping():
                                break
                            scheme = next((s for s in pending if scheme_available(args.out, s)), None)
                            if scheme is None:
                                break
                            cmd = worker_command(args, scheme)
                            with (logdir / (scheme + ".log")).open("a") as stream:
                                print(f"\n{time.strftime('%F %T')} GPU {index} {scheme}", file=stream, flush=True)
                                proc = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=uid),
                                                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                                        pass_fds=(lease.fileno(),), start_new_session=True)
                            pending.remove(scheme)
                            running[index] = proc, scheme
                            idle.pop(index, None)
                            log(f"GPU {index} 启动 {scheme}，worker PID={proc.pid}")
                except (ValueError, subprocess.SubprocessError) as exc:
                    idle.clear()
                    log(f"采样失败，本轮暂停派发：{exc}")
            if len(running) >= args.max_parallel:
                idle.clear()
            status = (tuple(pending), tuple(running))
            if status != last_status:
                log(f"等待 {list(pending)}，运行中 {[(i,s) for i,(_,s) in running.items()]}")
                last_status = status
            if pending or running:
                deadline = time.monotonic() + args.poll_seconds
                while not stopping() and time.monotonic() < deadline:
                    STOP.wait(min(1, max(0, deadline - time.monotonic())))
    finally:
        stop_workers(running)
    if stopping():
        log("队列已停止；下次运行会校验并续评")
        return 130
    log(f"队列结束；失败项 {failures}" if failures else "所有格式评测完成")
    return int(bool(failures))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--code", type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--gpus", help="nvidia-smi 物理编号，如 4,5,6,7")
    p.add_argument("--schemes", choices=SCHEMES, nargs="+", default=list(SCHEMES))
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    p.add_argument("--max-parallel", type=int)
    p.add_argument("--poll-seconds", type=int, default=10)
    p.add_argument("--idle-seconds", type=int, default=30)
    p.add_argument("--max-used-mib", type=int, default=1024)
    p.add_argument("--max-util", type=int, default=5, help="百分比")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--arc-choice-batch-size", type=int, default=4)
    p.add_argument("--arc-question-batch-size", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stop", action="store_true", help="停止同一输出目录下的当前队列及其子任务")
    args = p.parse_args()
    if not args.stop:
        if not args.root or not args.root.is_dir() or not args.gpus:
            p.error("请提供训练结果 --root 和 --gpus")
        args.root = args.root.expanduser().resolve()
        if not re.fullmatch(r"\d+(,\d+)*", args.gpus):
            p.error("--gpus 使用逗号分隔的物理编号")
        args.gpus = [int(s) for s in args.gpus.split(",")]
        if any(len(set(items)) != len(items) for items in (args.gpus, args.schemes, args.tasks)):
            p.error("GPU、格式和任务列表中的值各自必须唯一")
        if args.max_parallel is None:
            args.max_parallel = len(args.gpus)
        if min(args.max_parallel, args.poll_seconds, args.batch_size, args.arc_question_batch_size,
               args.arc_choice_batch_size, args.max_new_tokens) < 1 or min(args.limit, args.idle_seconds, args.max_used_mib)<0 or not 0<=args.max_util<=100:
            p.error("请检查并发数、轮询秒数、空闲阈值和 batch size")
        if not shutil.which("nvidia-smi"):
            p.error("找不到 nvidia-smi")
    args.out = outputs(args)
    if args.root and not args.stop and (args.out == args.root or any(args.out.is_relative_to(args.root / s) for s in SCHEMES)):
        p.error("--out 请使用独立评测目录")
    return args


def main():
    args = arguments()
    logdir = args.out / "queue_logs"
    if args.stop and not logdir.is_dir():
        log("这个目录当前没有活动队列")
        return 0
    logdir.mkdir(parents=True, exist_ok=True)
    # Serialize start/stop across shells; the run lock lasts for the whole queue.
    with (logdir / "queue.lock").open("a") as runlock:
        with (logdir / "control.lock").open("a") as ctl:
            fcntl.flock(ctl, fcntl.LOCK_EX)
            acquired = try_lock(runlock)
            if args.stop:
                if not acquired:
                    (logdir / "stop").touch()
                log("已请求停止当前队列" if not acquired else "这个目录当前没有活动队列")
                return 0
            if not acquired:
                raise ValueError("此输出目录已有队列在运行")
            (logdir / "stop").unlink(missing_ok=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: STOP.set())
        return run(args, logdir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"队列启动或运行失败：{exc}")
