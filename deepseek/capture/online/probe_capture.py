#!/usr/bin/env python3
"""Probe a short prefix of each capture for member names, dictionary keys, and shapes.

Examples:
    python probe_capture.py --root /data/DeepSeek --out probe.json
    python probe_capture.py --root /data/DeepSeek --out activation.json --path-glob '*activation*'

For a targeted glob in a sequential compressed TAR the matching member must be
reached by streaming past earlier bytes. A missing match can require a full scan.
"""

import argparse
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping
from contextlib import closing
from fnmatch import fnmatchcase
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np

from deepseek_numeric.archives import stream_groups
from deepseek_numeric.reader import _load, infer_meta, supported_path


_FIELDS = set("run run_name step global_step rank global_rank layer layer_id expert expert_id "
              "microbatch module module_name component role dtype source_dtype element_format scale_format "
              "scale_encoding scale_layout block_size quant_axis axis data_key scale_key format "
              "scheme precision synthetic tensor_role encoding group_size".split())
_LIMIT = 80
_JSON_LIMIT = 128 * 1024


def _keytext(key):
    if isinstance(key, (str, int)):
        return str(key)[:160]
    return f"<{type(key).__name__} key>"


def _public_meta(key, value):
    if key in _FIELDS:
        if isinstance(value, str):
            return value[:160]
        if type(value) in (int, bool):
            return value
    if (key in {"shape", "scale_shape", "original_shape"} and isinstance(value, (list, tuple)) and
            len(value) <= 24 and all(type(x) is int for x in value)):
        return list(value)
    return None


def _schema(obj):
    """Expose payload layout and descriptive fields; array contents are never formatted."""
    rows = []
    truncated = False

    def walk(v, path, key, depth):
        nonlocal truncated
        if len(rows) >= _LIMIT or depth > 7:
            truncated = True
            return
        row = {"key": path[:640], "type": type(v).__name__}
        rows.append(row)
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            row.update(type="array", shape=[int(d) for d in v.shape], dtype=str(v.dtype).removeprefix("torch."))
        elif isinstance(v, Mapping):
            row["key_count"] = len(v)
            for k, child in v.items():
                if len(rows) >= _LIMIT or depth >= 7:
                    truncated = True
                    break
                label = _keytext(k)
                walk(child, path + "/" + label.replace("~","~0").replace("/","~1"), label, depth+1)
        else:
            descriptive = _public_meta(key,v)
            if descriptive is not None:
                row["metadata"] = descriptive
            if isinstance(v, (list, tuple)):
                row["length"] = len(v)
                # Lists of tensors/nested structures are common with MoE. Numerical
                # lists (token IDs, text sequences, etc.) expose only their length.
                for i, item in enumerate(v[:min(12, len(v))]):
                    if not (hasattr(item,"shape") or isinstance(item,Mapping)):
                        continue
                    walk(item, f"{path}/{i}", "", depth+1)
                if len(v) > 12:
                    row["items_inspected"] = 12

    walk(obj, "", "", 0)
    return {"fields":rows, "truncated":truncated}


def _npy_header(fileobj, key):
    version = np.lib.format.read_magic(fileobj)
    # 2.0 and 3.0 use four-byte header lengths. 3.0 differs in its UTF-8 names.
    if version == (1,0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fileobj)
    elif version == (2,0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(fileobj)
    elif version == (3,0):
        shape, fortran, dtype = np.lib.format._read_array_header(fileobj, version)
    else:
        raise ValueError(f"Unsupported NPY header version {version}")
    return {"key":key[:640], "type":"array", "dtype":str(dtype)[:160], "shape":list(shape),
            "fortran_order":bool(fortran)}


def _member_schema(member):
    suffix = PurePosixPath(member.name).suffix.lower()
    with member.open() as src:
        if suffix == ".npy":
            return {"fields":[_npy_header(src,"")], "truncated":False}
        if suffix == ".npz":
            rows = []
            with ZipFile(src) as z:
                entries = [i for i in z.infolist() if not i.is_dir() and i.filename.endswith(".npy")]
                for item in entries[:_LIMIT]:
                    key = "/" + item.filename[:-4].replace("~","~0").replace("/","~1")
                    with z.open(item) as stream:
                        rows.append(_npy_header(stream,key))
            return {"fields":rows, "truncated":len(entries)>_LIMIT}
        if suffix == ".safetensors":
            length = int.from_bytes(src.read(8), "little")
            if not 0 < length <= 8 * 1024**2:
                raise ValueError("safetensors header exceeds probe budget or is empty")
            header = json.loads(src.read(length))
            rows = []
            for key, item in header.items():
                if key == "__metadata__":
                    continue
                if len(rows) >= _LIMIT:
                    break
                rows.append({"key":"/"+key[:640].replace("~","~0").replace("/","~1"), "type":"array",
                             "dtype":str(item["dtype"])[:80], "shape":[int(x) for x in item["shape"]]})
            return {"fields":rows, "truncated":len(header)-("__metadata__" in header)>_LIMIT}
        # The project loader requests weights_only=True and memory-maps staged
        # modern Torch files. No tensor values are visited when walking the object.
        data = _load(member.name, src)
        return _schema(data)


def _side_names(name):
    p = PurePosixPath(name)
    return [str(q) for q in (p.parent/"metadata.json",p.parent/"meta.json",p.with_suffix(".json"),
                             p.with_name(p.stem+".meta.json"))]


def probe(root, files_per_run=3, glob="*", work_dir=None):
    if files_per_run < 1:
        raise ValueError("--files-per-run must be at least 1")
    rows = defaultdict(list)
    eligible = Counter()
    signatures = defaultdict(list)
    visited = 0
    sidecars = OrderedDict()
    root_path = Path(root)
    root_run = infer_meta(root_path.name)["run"]
    # At most two extra candidates per run to replace duplicates, then stop.
    def done(run):
        return (len(rows[run]) >= files_per_run and
                (len(set(signatures[run])) == len(rows[run]) or eligible[run] >= files_per_run+2))
    def want(name):
        return (supported_path(name) and fnmatchcase(name,glob)) or name.lower().endswith(".json")

    for group in stream_groups(root, work_dir=work_dir, path_filter=want):
        outer_run = infer_meta(group.name)["run"]
        if outer_run == "unknown":
            outer_run = root_run
        if done(outer_run) or (done("bf16") and done("mxfp8")):
            continue
        visited += 1
        with closing(iter(group)) as entries:
            for m in entries:
                if m.name.lower().endswith(".json"):
                    if m.size <= _JSON_LIMIT:
                        try:
                            with m.open() as f:
                                obj = json.load(f)
                            sidecars[m.name] = _schema(obj)
                            if len(sidecars)>12:
                                sidecars.popitem(last=False)
                        except (ValueError, OSError, RecursionError):
                            pass
                    continue
                meta = infer_meta(m.name)
                run = meta["run"] if meta["run"] != "unknown" else outer_run
                if done(run):
                    continue
                signature = (PurePosixPath(m.name).name, meta["component"], meta["role"])
                eligible[run] += 1
                replace = None
                if len(rows[run]) >= files_per_run and signature not in signatures[run]:
                    replace = next((i for i in range(len(signatures[run])-1,0,-1)
                                    if signatures[run][i] in signatures[run][:i]), None)
                if len(rows[run]) < files_per_run or replace is not None:
                    sample = {"path":m.name, "size_bytes":m.size, "run":run}
                    try:
                        sample["schema"] = _member_schema(m)
                    except Exception as exc:
                        sample["load_error"] = f"{type(exc).__name__}: {str(exc)[:320]}"
                    names = _side_names(m.name)
                    nearby = {k:sidecars[k] for k in names if k in sidecars}
                    # A loose member can have metadata after it in filename order.
                    # Archived files keep their streaming prefix only.
                    if root_path.is_dir() and group.name == m.name:
                        for k in names:
                            f = root_path / k
                            if k not in nearby and f.is_file() and f.stat().st_size <= _JSON_LIMIT:
                                try:
                                    nearby[k] = _schema(json.loads(f.read_bytes()))
                                except (ValueError, OSError, RecursionError):
                                    pass
                    if nearby:
                        sample["nearby_metadata"] = nearby
                    if replace is not None:
                        rows[run][replace] = sample
                        signatures[run][replace] = signature
                    else:
                        rows[run].append(sample)
                        signatures[run].append(signature)
                if done(outer_run) or (done("bf16") and done("mxfp8")):
                    break
    return {"schema_version":1, "path_glob":glob, "files_per_run":files_per_run,
            "groups_visited":visited, "matching_members_visited":dict(eligible),
            "files":{k:v for k,v in rows.items() if v}}


def main():
    parser = argparse.ArgumentParser(description="快速探查少量张量的文件结构、键、dtype、shape、编码元数据")
    parser.add_argument("--root", required=True, type=Path, help="下载目录或单份归档")
    parser.add_argument("--out", required=True, type=Path, help="小型 JSON 输出文件")
    parser.add_argument("--files-per-run", type=int, default=3)
    parser.add_argument("--work-dir", type=Path, help="压缩归档中已选成员的临时目录，可指定 /data 下路径")
    parser.add_argument("--path-glob", default="*", help="筛选成员路径，如 '*activation*'；压缩 TAR 要顺序读到匹配成员")
    args = parser.parse_args()
    if args.files_per_run < 1:
        parser.error("--files-per-run 至少为 1")
    report = probe(args.root, args.files_per_run, args.path_glob, args.work_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    count = sum(map(len,report["files"].values()))
    print(f"已探查 {count} 个文件，输出 {args.out}")
    return 0 if count else 2


if __name__ == "__main__":
    sys.exit(main())
