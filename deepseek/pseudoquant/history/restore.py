#!/usr/bin/env python3
"""Reconstruct the source tree of a historical release and verify its contents."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


HERE = Path(__file__).resolve().parent
KNOWN = sorted(p.parent.name for p in HERE.glob("*/manifest.json"))


def tree_digest(directory):
    result = hashlib.sha256()
    paths = sorted(path for path in directory.rglob("*") if path.is_file())
    for path in paths:
        result.update(path.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        result.update(hashlib.sha256(path.read_bytes()).digest())
    return len(paths), result.hexdigest()


def restore(release, destination):
    historical = HERE / release
    manifest = json.loads((historical / "manifest.json").read_text(encoding="utf-8"))
    destination = destination.expanduser().resolve()
    original = (HERE.parent / manifest["base"]).resolve()
    if destination.exists() or destination.is_relative_to(original):
        raise ValueError(f"请指定源码目录之外尚未使用的目标路径 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.py[co]", ".DS_Store")
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        work = Path(staging) / "tree"
        shutil.copytree(original, work, ignore=ignore)
        for name in manifest["remove"]:
            (work / name).unlink()
        shutil.copytree(historical / "files", work, dirs_exist_ok=True, ignore=ignore)
        actual = tree_digest(work)
        expected = (manifest["source_files"], manifest["tree_sha256"])
        if expected != actual:
            raise ValueError(f"还原内容与发布记录不符，预期 {expected}，实际 {actual}")
        work.rename(destination)
    print(f"{release}  {actual[0]} files  {actual[1]}  {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", choices=KNOWN)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        restore(args.release, args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
