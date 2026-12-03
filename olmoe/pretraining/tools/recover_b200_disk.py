#!/usr/bin/env python3
"""Copy a committed eight-rank BF16 run into a fresh output filesystem."""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _stopped(run):
    # The trainer holds an exclusive flock on this same inode while writing.
    with (run / ".train.lock").open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"训练仍在写入 {run}，请等它退出。") from None
        yield


def _checkpoint(run, identity, trainer):
    candidates = trainer.complete_checkpoints(run / "checkpoints", trainer.fingerprint(identity))
    if not candidates:
        raise RuntimeError(f"未找到清单和分片大小均通过检查的完整断点：{run}")
    step, tag = candidates[0]
    folder = run / "checkpoints" / tag
    for rank in range(8):
        state = _read_json(folder / "temporal" / f"rank-{rank:05d}" / "state.json")
        if (state["rank"], state["checkpoint_step"]) != (rank, step):
            raise RuntimeError(f"{tag} 的 rank {rank} 累计状态与断点步数不符")
    return step, tag


def _copy_set(run, tag):
    checkpoint = run / "checkpoints" / tag
    roots = [p for p in sorted(run.iterdir())
             if not p.name.startswith(".") and p.name not in {"checkpoints", "STOP"}]
    roots.append(checkpoint)
    files, directories = [], []
    for root in roots:
        for path in [root, *sorted(root.rglob("*"))]:
            if path.is_symlink():
                raise RuntimeError(f"复制范围中有符号链接，请检查：{path}")
            if path.is_dir():
                directories.append(path.relative_to(run))
            elif path.is_file():
                files.append((path.relative_to(run), path.stat()))
            else:
                raise RuntimeError(f"不支持复制此文件类型：{path}")
    return directories, files


def _available(path):
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def _gib(size):
    return f"{size / 2**30:.1f} GiB"


def _copied(path, stat):
    if path.is_symlink():
        raise RuntimeError(f"迁移临时目录中有符号链接：{path}")
    if not path.is_file():
        return False
    written = path.stat()
    return (written.st_size, written.st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)


def _copy_files(source, stage, directories, files):
    for path in directories:
        (stage / path).mkdir(parents=True, exist_ok=True)
    links = {}
    # The temp is deliberately outside the copied tree. Interruptions cannot
    # turn a short write into a file that a later retry regards as complete.
    tmp = stage.parent / (stage.name + ".part")
    tmp.unlink(missing_ok=True)
    try:
        for relative, stat in files:
            dest = stage / relative
            inode = stat.st_dev, stat.st_ino
            if not _copied(dest, stat):
                if inode in links:
                    os.link(links[inode], tmp)
                else:
                    shutil.copy2(source / relative, tmp)
                os.replace(tmp, dest)
            if stat.st_nlink > 1:
                links[inode] = dest
    finally:
        tmp.unlink(missing_ok=True)


def migrate(source_run: Path, destination_run: Path, project: Path, *,
            inspect_only: bool = False) -> tuple[int, str]:
    import train as trainer  # the CLI prepends the user's original project directory

    if Path(trainer.__file__).resolve().parent != project.resolve():
        raise RuntimeError("载入的断点检查函数与指定训练项目不符。")
    source, dest = source_run.resolve(strict=True), destination_run.resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        raise ValueError("来源与目标目录必须独立。")
    with _stopped(source):
        identity = _read_json(source / "run.json")
        if (identity.get("scheme"), identity.get("world")) != ("bf16", 8):
            raise ValueError(f"所选运行与八卡 BF16 不符：{source}")
        staged = sorted(p.name for p in (source / "checkpoints").glob(".saving-step-*"))
        print("旧盘未提交的临时目录：", ", ".join(staged) or "无", flush=True)
        step, tag = _checkpoint(source, identity, trainer)
        print(f"旧盘最近完整断点：step={step}，{tag}", flush=True)
        if dest.exists():
            with _stopped(dest):
                if _read_json(dest / "run.json") != identity:
                    raise RuntimeError(f"目标目录已属于另一条轨迹：{dest}")
                found = _checkpoint(dest, identity, trainer)
                if found[0] < step or (found[0] == step and found[1] != tag):
                    raise RuntimeError(f"目标已有不同断点 {found}，请选择空目标。")
                print(f"新盘已存在可用断点：step={found[0]}，余量 {_gib(_available(dest))}", flush=True)
                return found
        dirs, files = _copy_set(source, tag)
        selected = { (s.st_dev, s.st_ino): s.st_size for _, s in files }
        generation = sum(s.st_size for p, s in files if p.parts[0] == "checkpoints")
        size = sum(selected.values())
        free = _available(dest)
        print(f"迁移数据 {_gib(size)}，完整断点 {_gib(generation)}，目标当前可用 {_gib(free)}。\n"
              f"按当前断点规模，迁移后再写下一代约需另留 {_gib(generation)}；专家张量可能继续增长。",
              flush=True)
        if inspect_only:
            return step, tag
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = dest.parent / f".{dest.name}.copy-{trainer.fingerprint(identity)[:16]}-{tag}"
        # Serialize migrations to this output, including retries from another shell.
        with (dest.parent / f".{dest.name}.migration.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if dest.exists():
                raise FileExistsError(f"另一进程刚创建目标：{dest}")
            stage.mkdir(exist_ok=True, mode=0o700)
            if stage.is_symlink():
                raise RuntimeError(f"临时目录不能是符号链接：{stage}")
            part = stage.parent / (stage.name + ".part")
            part.unlink(missing_ok=True)
            needed = {(s.st_dev, s.st_ino): s.st_size for p, s in files if not _copied(stage / p, s)}
            if sum(needed.values()) > _available(stage):
                raise OSError(f"目标空间不足，待复制 {_gib(sum(needed.values()))}。")
            _copy_files(source, stage, dirs, files)
            if _read_json(stage / "run.json") != identity or _checkpoint(stage, identity, trainer) != (step, tag):
                raise RuntimeError("复制后的断点清单或运行身份未通过验证。")
            (stage / "checkpoints" / "latest").write_text(tag + "\n", encoding="utf-8")
            (stage / ".train.lock").touch()
            stage.rename(dest)
            print(f"迁移完成：{dest}，step={step}，目标余量 {_gib(_available(dest))}", flush=True)
            return step, tag


import re
import stat
from collections import Counter


def _cleanup_inventory(path, filesystem):
    entries = {}
    for node in [path, *path.rglob("*")]:
        item = node.lstat()
        if (item.st_dev != filesystem or node.is_mount()
                or not (stat.S_ISREG(item.st_mode) or stat.S_ISDIR(item.st_mode))):
            raise ValueError(f"有跨文件系统、符号链接或特殊文件：{node}")
        entries[node] = item
    return entries


def _cleanup_bytes(entries, reclaim=False):
    names = Counter((s.st_dev, s.st_ino) for s in entries.values())
    sizes = {}
    for s in entries.values():
        key = s.st_dev, s.st_ino
        if not reclaim or stat.S_ISDIR(s.st_mode) or names[key] == s.st_nlink:
            sizes[key] = 512 * s.st_blocks
    return sum(sizes.values())


def _working_step(work, entries):
    rank = r"rank-0000[0-7]"
    dirs = re.compile(rf"{rank}(/(arrays|history))?")
    arrays = re.compile(rf"{rank}/arrays/([0-9a-f]{{64}}\.(sum|count)\.npy|\.fork-[\w-]+)")
    histories = re.compile(rf"{rank}/history/step-(\d{{8,}})\.json")
    temporary = re.compile(rf"{rank}/history/\.writing-[\w-]+")
    last = 0
    for path, item in entries.items():
        if path == work:
            continue
        rel = path.relative_to(work).as_posix()
        if stat.S_ISDIR(item.st_mode) and dirs.fullmatch(rel):
            continue
        match = histories.fullmatch(rel)
        if stat.S_ISREG(item.st_mode):
            if match:
                last = max(last, int(match[1]))
                continue
            if arrays.fullmatch(rel) or temporary.fullmatch(rel):
                continue
        raise ValueError(f"工作目录有未识别内容：{path}")
    return last


def _validate_saved_temporal(checkpoint, spec, step):
    from diagnostic_plan import sample_operators

    plan = spec["diagnostics"]
    expected_steps = [s for s in range(1, step + 1) if sample_operators(plan, s, spec["steps"])]
    for rank in range(8):
        root = checkpoint / "temporal" / f"rank-{rank:05d}"
        state = _read_json(root / "state.json")
        if (state.get("version") != 1 or state.get("sampled_steps") != expected_steps
                or state.get("dtype") != plan["temporal"]["dtype"]
                or state.get("last_sample_step") != (expected_steps[-1] if expected_steps else 0)):
            raise ValueError(f"断点累计采样步或精度不一致：{root}")
        history = {p.name for p in (root / "history").iterdir()}
        if history != {f"step-{s:08d}.json" for s in expected_steps}:
            raise ValueError(f"断点累计曲线清单不一致：{root}")
        files = set()
        for entry in state["entries"]:
            ident = entry["id"]
            expected = (f"arrays/{ident}.sum.npy", f"arrays/{ident}.count.npy")
            if (not re.fullmatch("[a-f0-9]{64}", ident)
                    or (entry["sum_file"], entry["count_file"]) != expected):
                raise ValueError(f"断点张量映射不一致：{root}")
            files.update(expected)
        if files != {"arrays/" + p.name for p in (root / "arrays").iterdir()}:
            raise ValueError(f"断点张量文件清单不一致：{root}")


def cleanup(source: Path, project: Path, apply=False, discard_working=False):
    import train as trainer

    source = source.resolve(strict=True)
    if Path(trainer.__file__).resolve().parent != project.resolve():
        raise RuntimeError("载入的断点检查函数与指定项目不符。")
    directory = source / "checkpoints"
    lock = source / ".train.lock"
    if directory.is_symlink() or lock.is_symlink() or not directory.is_dir():
        raise ValueError(f"检查点或训练锁路径异常：{source}")
    with lock.open("rb") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"训练或迁移仍在使用 {source}，请等它退出。") from None
        spec = _read_json(source / "run.json")
        if (spec.get("world"), spec.get("scheme")) != (8, "bf16"):
            raise ValueError("此清理只支持八卡 BF16 运行。")
        step, tag = _checkpoint(source, spec, trainer)
        filesystem = source.stat().st_dev
        cp = directory / tag
        cp_entries = _cleanup_inventory(cp, filesystem)
        _validate_saved_temporal(cp, spec, step)
        print(f"保留完整断点 {tag}（第 {step} 步），已分配 {_gib(_cleanup_bytes(cp_entries))}。", flush=True)
        candidates = {}
        for path in sorted(directory.glob(".saving-step-*")):
            staged_tag = path.name[len(".saving-"):]
            try:
                if not trainer.TAG.fullmatch(staged_tag) or path.is_symlink() or not path.is_dir():
                    raise ValueError("目录名或类型异常")
                listing = _cleanup_inventory(path, filesystem)
                if any(node.name == "committed.json" for node in listing):
                    raise ValueError("含提交标记，保留供恢复")
                if _read_json(path / "owner.json") != {"tag": staged_tag, "run_hash": trainer.fingerprint(spec)}:
                    raise ValueError("owner.json 与该轨迹不匹配")
                if {p.name for p in path.iterdir()} - {"owner.json", staged_tag}:
                    raise ValueError("含其他顶层文件")
            except (OSError, ValueError) as exc:
                print(f"保留 {path.name}：{exc}", flush=True)
                continue
            candidates[path] = listing
            print(f"废弃暂存 {path.name}，单独删除预计释放 {_gib(_cleanup_bytes(listing, True))}。", flush=True)
        work = source / ".temporal-working"
        if work.exists() or work.is_symlink():
            try:
                if work.is_symlink() or not work.is_dir():
                    raise ValueError("工作目录类型异常")
                listing = _cleanup_inventory(work, filesystem)
                last = _working_step(work, listing)
            except (OSError, ValueError) as exc:
                print(f"保留 {work.name}：{exc}", flush=True)
            else:
                print(f"工作目录各 rank 的历史文件最大步数 {last}，单独删除预计释放 "
                      f"{_gib(_cleanup_bytes(listing, True))}。", flush=True)
                if discard_working:
                    candidates[work] = listing
                    print(f"已选择丢弃工作目录；超过第 {step} 步的样本须随训练重算。", flush=True)
                else:
                    print("默认保留工作目录及其中较新的采样。", flush=True)
        combined = {p: s for group in candidates.values() for p, s in group.items()}
        before = _available(source)
        print(f"旧盘当前可用 {_gib(before)}；合并硬链接后预计可释放 "
              f"{_gib(_cleanup_bytes(combined, True))}。", flush=True)
        if not apply:
            return
        for path in candidates:
            shutil.rmtree(path)
        if _checkpoint(source, spec, trainer) != (step, tag):
            raise RuntimeError("清理后断点复核失败。")
        after = _available(source)
        print(f"清理完成；断点复核通过。旧盘现可用 {_gib(after)}，本次 df 可用量变化 "
              f"{_gib(after-before)}（含其他进程的同时读写）。", flush=True)


def packed_data(old_work, override, manifest_hash, fingerprint):
    if override:
        folders = [Path(override).resolve()]
    else:
        folders = sorted(p.parent for p in (old_work / "data").glob("*/manifest.json"))
    for folder in folders:
        try:
            manifest = json.loads((folder / "manifest.json").read_text())
        except (OSError, ValueError):
            continue
        if (fingerprint(manifest) == manifest_hash
                and all((folder / f"{split}.bin").is_file() for split in ("train", "valid"))):
            return folder
    raise ValueError("在旧盘找不到与 run.json 匹配的数据；如曾自定义 DATA_DIR，请用 --data-dir 指定。")


def main():
    import argparse
    import pwd
    import subprocess

    parser = argparse.ArgumentParser(description="检查 B200 八卡 BF16 断点，或复制到新盘并用原项目继续。")
    parser.add_argument("action", choices=["space", "clean", "check", "resume"])
    user = pwd.getpwuid(os.getuid()).pw_name
    parser.add_argument("--discard-working", action="store_true",
                        help="clean 时同时删除可回放的工作张量，可能需要重算最近断点之后的采样")
    parser.add_argument("--old-work", type=Path, default=Path("/mnt/olmoe-b200") / user / "olmoe-work")
    parser.add_argument("--new-work", type=Path, default=Path("/mnt/nvme3n1") / user / "olmoe-work")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run-name", default="olmoe0924-native-mix-100663296-8gpu-temporal-v3")
    parser.add_argument("--seed", type=int, default=6198)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--python-bin", type=Path)
    args = parser.parse_args()
    if (Path(args.run_name).name != args.run_name or not args.run_name.endswith("-temporal-v3")):
        parser.error("--run-name 请填写 runs/ 下以 -temporal-v3 结尾的目录名")
    project = args.project.resolve()
    old, new = args.old_work.resolve(), args.new_work.resolve()
    run = Path("runs") / args.run_name / f"seed{args.seed}" / "bf16"
    source, dest = old / run, new / run
    if not (project / "train.py").is_file():
        parser.error("请在原 olmoe_native_temporal 项目目录中运行，或传入 --project")
    if not (source / "run.json").is_file():
        names = ", ".join(sorted(p.parent.parent.parent.name for p in (old/"runs").glob(f"*/seed{args.seed}/bf16/run.json")))
        parser.error(f"未找到 {source}/run.json。当前可见运行目录：{names or '无'}")
    sys.path.insert(0, str(project))
    from train import fingerprint
    spec = json.loads((source / "run.json").read_text())
    if (spec.get("world"), spec.get("scheme"), spec.get("seed")) != (8, "bf16", args.seed):
        parser.error("所选 run.json 与八卡 BF16、指定 seed 不一致")
    plan = spec.get("diagnostics", {})
    if not plan.get("temporal"):
        parser.error("所选运行缺少逐张量时间累计配置，请选八卡 temporal-v3 目录")
    if args.discard_working and args.action != "clean":
        parser.error("--discard-working 请与 clean 一起使用")
    if args.action in ("space", "clean"):
        cleanup(source, project, apply=args.action == "clean", discard_working=args.discard_working)
        return 0
    ancestor = new
    while not ancestor.exists():
        ancestor = ancestor.parent
    if ancestor.stat().st_dev == old.stat().st_dev or ancestor.stat().st_dev == Path("/").stat().st_dev:
        parser.error("目标目录落在原训练盘或根分区。请先确认 /mnt/nvme3n1 已挂载，再指定目标工作目录。")

    if args.action == "check":
        migrate(source, dest, project, inspect_only=True)
        return 0
    launcher = project / "run_b200_workerfix_r2.sh"
    python = (args.python_bin or (old / "envs/olmoe-b200/bin/python")).absolute()
    if not launcher.is_file() or not os.access(python, os.X_OK):
        parser.error(f"请确认原启动脚本 {launcher} 和 Python {python} 可用")
    data = packed_data(old, args.data_dir or os.environ.get("DATA_DIR"), spec["data_sha256"], fingerprint)
    env = os.environ.copy()
    env.update(OLMOE_WORK=str(new), DATA_DIR=str(data), PYTHON_BIN=str(python),
               RUN_NAME=args.run_name, TRAIN_SEED=str(args.seed), PYTHONDONTWRITEBYTECODE="1",
               GLOBAL_BATCH=str(8 * spec["micro_batch"] * spec["accum"]),
               MICRO_BATCH=str(spec["micro_batch"]), SEQ_LEN=str(spec["seq_len"]),
               STEPS=str(spec["steps"]), BASE_LR=str(spec["lr"]), EVAL_BATCHES=str(spec["eval_batches"]),
               OPTIMIZER_OFFLOAD=spec["optimizer_offload"], SCHEDULE=spec["schedule"],
               TEMPORAL_DTYPE=plan["temporal"]["dtype"], DIAG_EVERY=str(plan["operator_interval"]),
               DIAG_ELEMENTS=str(plan["max_elements_per_gemm"]),
               DIAG_LAYERS=",".join(map(str, plan["layers"])), DIAG_EXPERTS=",".join(map(str, plan["experts"])),
               KL_SNAPSHOTS=str(len(plan["kl_steps"])), KL_POSITIONS=str(plan["kl_positions"]),
               KL_WEIGHT_SAMPLES=str(plan["kl_weight_samples"]))
    if spec["schedule"] == "pilot":
        env["WARMUP_STEPS"] = str(spec["warmup_steps"])
    else:
        env.pop("WARMUP_STEPS", None)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    for var, folder in {"TMPDIR":"tmp", "XDG_CACHE_HOME":"cache", "HF_HOME":"hf",
                        "TORCH_EXTENSIONS_DIR":"torch_extensions", "TRITON_CACHE_DIR":"triton",
                        "TORCHINDUCTOR_CACHE_DIR":"inductor", "CUDA_CACHE_PATH":"cuda-cache",
                        "MPLCONFIGDIR":"matplotlib"}.items():
        path = new / folder
        path.mkdir(parents=True, exist_ok=True)
        env[var] = str(path)
    count = int(subprocess.check_output([str(python), "-c", "import torch; print(torch.cuda.device_count())"],
                                        env=env, text=True).strip().splitlines()[-1])
    if count != 8:
        parser.error(f"当前 Python 只看到 {count} 张 GPU，恢复此断点需要 8 张")
    step, tag = migrate(source, dest, project)
    committed = dest / "checkpoints" / tag
    files = _read_json(committed / "committed.json")["files"]
    shards = sum(size for name, size in files.items() if name.endswith(("model_states.pt", "optim_states.pt")))
    free = _available(dest)
    if free < shards:
        raise RuntimeError(f"新盘剩余 {_gib(free)}，上代 ZeRO 分片就占 {_gib(shards)}。"
                           "迁移结果已保留，请扩大目标可用空间后再执行 resume。")
    print(f"使用断点 {tag}（第 {step} 步），新输出目录 {dest}，数据目录 {data}", flush=True)
    os.chdir(project)
    os.execvpe("bash", ["bash", str(launcher), "train", "bf16"], env)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"恢复未启动：{exc}")
