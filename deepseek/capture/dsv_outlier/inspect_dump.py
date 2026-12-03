"""Inspect one layer of a DSV41 ZIP. Needs only Python and CPU PyTorch."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

DUMP_DIR = "DSV41_flash_a5_mxfp8_step1_step2"
ARCHIVE_RE = re.compile(r"smoke_step(\d+)_rank(\d+)\.zip", re.IGNORECASE)
MEMBER_RE = re.compile(r"(?:^|/)step_(\d+)/rank_(\d+)/layer_(\d+)/([^/]+)$")
TARGETS = ("meta.json", "activation.pt", "activation_grad.pt")


def locate(root, step, rank):
    root = Path(root).expanduser()
    if (root / DUMP_DIR).is_dir():
        root = root / DUMP_DIR
    files = [root] if root.is_file() else sorted(root.glob("*.zip"))
    names = []
    for path in files:
        m = ARCHIVE_RE.fullmatch(path.name)
        if m and tuple(map(int, m.groups())) == (step, rank):
            names.append(path)
    if len(names) != 1:
        raise ValueError(f"Expected one step {step}, rank {rank} ZIP in {root}, got {len(names)}.")
    return names[0]


def scalar(value):
    if isinstance(value, (str, int, bool, type(None))):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return str(value)


def describe(obj, torch, previews):
    nodes = []
    def visit(x, path, field=""):
        node = {"path": path, "type": type(x).__name__}
        nodes.append(node)
        if isinstance(x, torch.Tensor):
            node.update(dtype=str(x.dtype), shape=list(x.shape), layout=str(x.layout),
                        device=str(x.device), is_quantized=x.is_quantized,
                        requires_grad=x.requires_grad, numel=x.numel())
            if x.layout == torch.strided:
                node["stride"] = list(x.stride())
            if x.is_quantized:
                node["qscheme"] = str(x.qscheme())
            if previews and re.search(r"(?:scale|amax|exponent)", field, re.I) and x.numel() and x.layout == torch.strided:
                try:
                    sample = []
                    for i in range(min(x.numel(), previews)):
                        index = []
                        j = i
                        for dim in reversed(x.shape):
                            index.append(j % dim)
                            j //= dim
                        v = x[tuple(reversed(index))]
                        if x.is_quantized:
                            v = v.dequantize()
                        sample.append(scalar(v.item()))
                    node["scale_preview"] = sample
                except (RuntimeError, TypeError, ValueError) as exc:
                    node["scale_preview_error"] = str(exc)
        elif isinstance(x, dict):
            node["keys"] = [str(k) for k in x]
            for k, val in x.items():
                visit(val, path + "[" + repr(k) + "]", str(k))
        elif isinstance(x, (tuple, list)):
            node["length"] = len(x)
            if len(x) > 32 and all(isinstance(v, (str, int, float, bool, type(None))) for v in x):
                node["metadata_preview"] = [scalar(v) for v in x[:32]]
            else:
                for i, val in enumerate(x):
                    visit(val, f"{path}[{i}]", field)
        else:
            node["value"] = scalar(x)
    visit(obj, "$")
    return nodes


def scan(root, step, rank, layer, tmpdir, previews):
    archive = locate(root, step, rank)
    report = {"archive": archive.name, "step": step, "rank": rank, "layer": layer,
              "python_version": sys.version.split()[0], "members": {}, "errors": []}
    try:
        import torch
        report["torch_version"] = str(torch.__version__)
    except (ImportError, OSError) as exc:
        torch = None
        report["torch_import_error"] = str(exc)
        report["errors"].append("PyTorch import failed. Install CPU PyTorch to inspect PT contents.")
    with zipfile.ZipFile(archive) as z:
        paths = {}
        for info in z.infolist():
            m = MEMBER_RE.search(info.filename.replace("\\", "/"))
            if m and tuple(map(int, m.groups()[:3])) == (step, rank, layer) and m.group(4) in TARGETS:
                if m.group(4) in paths:
                    raise ValueError(f"Duplicate member {m.group(4)}")
                paths[m.group(4)] = info
        for name in TARGETS:
            if name not in paths:
                report["errors"].append(f"Missing member {name} in layer {layer}")
                continue
            info = paths[name]
            result = {"member": info.filename, "bytes": info.file_size}
            report["members"][name] = result
            try:
                if name == "meta.json":
                    result["metadata"] = json.loads(z.read(info).decode("utf-8-sig"))
                    continue
                if torch is None:
                    continue
                with tempfile.TemporaryDirectory(dir=tmpdir) as tmp:
                    f = Path(tmp) / name
                    with z.open(info) as src, f.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 4 << 20)
                    # A legacy torch.save may require an in-memory load of this one member.
                    opts = {"mmap": True} if zipfile.is_zipfile(f) else {}
                    obj = torch.load(str(f), weights_only=True, map_location="cpu", **opts)
                    try:
                        result["nodes"] = describe(obj, torch, previews)
                    finally:
                        del obj
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                result["error"] = message
                report["errors"].append(f"{name}: {message}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".", help="Dump directory or its parent (default: current directory)")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--tmp-dir", help="Directory with room for the largest selected PT member")
    p.add_argument("--out", default="inspect_step1_rank0_layer0.json", help="UTF-8 JSON output file")
    p.add_argument("--scale-preview", type=int, default=4, help="Values per explicitly named scale tensor (0 to disable)")
    args = p.parse_args()
    try:
        report = scan(args.root, args.step, args.rank, args.layer, args.tmp_dir, max(0, min(16, args.scale_preview)))
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        report = {"step": args.step, "rank": args.rank, "layer": args.layer, "errors": [f"{type(exc).__name__}: {exc}"]}
    body = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".zip", ".pt", ".pth"} or (path.exists() and path.with_suffix(".zip").exists()):
        p.error("Choose a new JSON report name distinct from the original dump.")
    path.write_text(body + "\n", encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(body)
    print(f"Saved {os.path.abspath(path)}", file=sys.stderr)
    return 1 if report.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
