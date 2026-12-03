#!/usr/bin/env python3
"""Restore and verify one historical DeepSeek source release, using only Python."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile


def tree_digest(contents):
    digest = hashlib.sha256()
    # Match the release hash convention (path components sorted before filenames).
    for name in sorted(contents, key=Path):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(contents[name]).digest())
    return digest.hexdigest()


def apply_delta(original, delta):
    """Apply a standard RCS line-number delta (GNU diff -n), preserving bytes at EOF."""
    lines = io.BytesIO(original).readlines()
    cursor = 0
    output = []
    with delta.open("rb") as commands:
        while command := commands.readline():
            match = re.fullmatch(rb"([ad])(\d+) ([1-9]\d*)\n", command)
            if not match:
                raise ValueError(f"无效的行差异指令 {delta}: {command!r}")
            operation, line, count = match.groups()
            remove = operation == b"d"
            start = int(line) - int(remove)
            length = int(count)
            if not cursor <= start <= len(lines) or (remove and start + length > len(lines)):
                raise ValueError(f"差异指令超出原文件行范围 {delta}: {command!r}")
            output.extend(lines[cursor:start])
            cursor = start
            if remove:
                cursor += length
            else:
                for _ in range(length):
                    literal = commands.readline()
                    if not literal:
                        raise ValueError(f"差异指令缺少新增行 {delta}")
                    output.append(literal)
    output.extend(lines[cursor:])
    return b"".join(output)


def materialize(history, manifest, release):
    if release in manifest["bases"]:
        spec = manifest["bases"][release]
        base = history.parent / spec["path"]
        contents = {name: (base / name).read_bytes() for name in spec["files"]}
    else:
        spec = manifest["releases"][release]
        contents = materialize(history, manifest, spec["parent"])
        for name in spec["remove"]:
            del contents[name]
        changes = history / "changes" / release
        literals = changes / "files"
        for path in literals.rglob("*"):
            if path.is_file():
                contents[path.relative_to(literals).as_posix()] = path.read_bytes()
        deltas = changes / "delta"
        for path in deltas.rglob("*.rcs"):
            name = path.relative_to(deltas).with_suffix("").as_posix()
            contents[name] = apply_delta(contents[name], path)
    if tree_digest(contents) != spec["tree_sha256"]:
        raise ValueError(f"版本 {release} 的内容未通过 SHA-256 校验")
    return contents


def main():
    # The two toolkits share this entry point as a relative symlink. The caller's
    # path selects its manifest even when running a copied, standalone toolkit.
    history = Path(__file__).absolute().parent
    manifest = json.loads((history / "releases.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", choices=sorted(manifest["releases"]))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        parser.error(f"请选择尚不存在的目标目录 {dest}")
    try:
        spec = manifest["releases"][args.release]
        contents = materialize(history, manifest, args.release)
        if len(contents) != spec["source_files"]:
            raise ValueError(f"版本 {args.release} 的文件数量不符")
        executables = set(spec["executables"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            tree = Path(tmp) / "tree"
            tree.mkdir()
            for name, content in contents.items():
                path = tree / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                path.chmod(0o755 if name in executables else 0o644)
            tree.rename(dest)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"还原失败：{exc}\n")
    print(f"{args.release}  {len(contents)} files  {spec['tree_sha256']}  {dest}")


if __name__ == "__main__":
    main()
