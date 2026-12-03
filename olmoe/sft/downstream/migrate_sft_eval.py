"""Copy and verify OLMoE downstream evaluation progress on a new filesystem."""
import argparse
from contextlib import ExitStack
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time


SCHEMES = ("bf16", "mxfp8_train", "hif4_thr_3mm",
           "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
TASKS = ("gsm8k", "arc_challenge")
WORKERS = {"eval_downstream.py", "eval_downstream_batched.py"}
MARKER = ".sft-eval-migration.json"


def matches(pid, scripts, old):
    proc = Path("/proc") / str(pid)
    try:
        if proc.stat().st_uid != os.getuid():
            return False
        args = [os.fsdecode(b) for b in (proc / "cmdline").read_bytes().split(b"\0") if b]
        if not args or not Path(args[0]).name.startswith("python"):
            return False
        i = 1
        while i < len(args) and args[i] in ("-u", "-B", "-I", "-E", "-s", "-O"):
            i += 1
        if i >= len(args) or Path(args[i]).name not in scripts:
            return False
        for j in range(i + 1, len(args)):
            if args[j] == "--out" and j + 1 < len(args):
                output = args[j + 1]
            elif args[j].startswith("--out="):
                output = args[j][len("--out="):]
            else:
                continue
            return (proc / "cwd" / output).resolve() == old
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        pass
    return False


def stop(scripts, old):
    deadline = time.monotonic() + 60
    signaled = set()
    while True:
        pids = [int(p.name) for p in Path("/proc").iterdir()
                if p.name.isdigit() and matches(p.name, scripts, old)]
        if not pids:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"进程仍在退出，请稍后重试：{pids}")
        for pid in set(pids) - signaled:
            try:
                fd = None
                if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                    try:
                        fd = os.pidfd_open(pid)
                    except OSError as exc:
                        if exc.errno not in (errno.ENOSYS, errno.EINVAL):
                            raise
                try:
                    if matches(pid, scripts, old):
                        print(f"终止本用户旧评测进程 {pid} ({','.join(sorted(scripts))})", flush=True)
                        if fd is None:
                            os.kill(pid, signal.SIGTERM)
                        else:
                            signal.pidfd_send_signal(fd, signal.SIGTERM)
                        signaled.add(pid)
                finally:
                    if fd is not None:
                        os.close(fd)
            except ProcessLookupError:
                pass
        time.sleep(0.25)


def lock(stack, path, mode):
    handle = stack.enter_context(path.open(mode))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"文件仍被其他进程锁定，请稍后重试：{path}") from None


def files_to_copy(old):
    paths = [old / "queue.log", old / "accuracy_summary.csv"]
    for scheme in SCHEMES:
        paths.append(old / "queue_logs" / (scheme + ".log"))
        for task in TASKS:
            folder = old / scheme / task
            protocol = folder / "protocol.json"
            journal = folder / "predictions.jsonl"
            if journal.is_file() and not protocol.is_file():
                raise RuntimeError(f"已有逐题记录但缺少配置：{protocol}")
            paths.extend((protocol, journal))
    for path in paths:
        if path.is_file():
            yield path.relative_to(old)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def migrate(old, new):
    if not old.is_dir() or not ((old / "queue_logs").is_dir() or any(old.glob("*/*/protocol.json"))):
        raise ValueError(f"未发现旧评测目录：{old}")
    if new.is_relative_to(old) or old.is_relative_to(new):
        raise ValueError("请使用与源目录相互独立的新输出目录")
    new.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock(stack, new.parent / f".{new.name}.migration.lock", "ab")
        existing = new.is_dir() and (new / MARKER).is_file()
        if existing and json.loads((new / MARKER).read_text())["old"] != str(old):
            raise ValueError(f"新目录已从其他来源迁移：{new}")
        if new.exists() and not existing and (not new.is_dir() or any(new.iterdir())):
            raise ValueError(f"目标已存在且有其他内容，请用空目录：{new}")
        stop({"gpu_queue.py"}, old)
        stop(WORKERS, old)
        locks = [old / "queue_logs" / "queue.lock", old / ".accuracy-summary.lock"]
        locks.extend(old / scheme / ".eval.lock" for scheme in SCHEMES)
        for path in locks:
            if path.exists():
                lock(stack, path, "rb")
        if existing:
            print(f"已从同一源目录迁移；保留目标进度。NEW_OUT={new}", flush=True)
            return
        staging = Path(tempfile.mkdtemp(prefix=f".{new.name}.copy-", dir=new.parent))
        try:
            checksums = {}
            for rel in files_to_copy(old):
                source = old / rel
                target = staging / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open("rb") as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
                digest = sha256(source)
                if sha256(target) != digest:
                    raise RuntimeError(f"复制校验失败：{rel}")
                checksums[str(rel)] = digest
                print(f"OK  {rel}  ({target.stat().st_size:,} bytes)", flush=True)
            with (staging / MARKER).open("x", encoding="utf-8") as f:
                json.dump({"old": str(old), "sha256_at_copy": checksums}, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.rename(staging, new)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        print(f"MIGRATION_PASS  {len(checksums)} 个文件通过 SHA-256 校验。NEW_OUT={new}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    a = parser.parse_args()
    try:
        migrate(a.old.expanduser().resolve(), a.new.expanduser().resolve())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"迁移中止：{error}\n")
