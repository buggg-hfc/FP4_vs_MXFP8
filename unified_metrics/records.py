"""Read and write mergeable, BF16-writeback sufficient statistics."""
import gzip
import hashlib
import io
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .stats import summarize_pair

BOUNDARY = "applied_bf16"
VERSION = 1
SCHEMES = ("mxfp8_train", "hif4_thr_3mm", "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm")
GROUPS = ("Y", "dW", "dA")
SCOPE = ("experiment", "trajectory", "seed", "scheme", "group", "step", "rank", "layer",
         "component", "expert", "microbatch")


def _metadata(meta):
    for key in SCOPE:
        if key not in meta:
            raise ValueError(f"Missing scope field {key}")
    if meta["scheme"] not in SCHEMES or meta["group"] not in GROUPS:
        raise ValueError(f"Unknown scheme or operator: {meta['scheme']}, {meta['group']}")
    if not meta["experiment"] or not meta["trajectory"] or not meta["component"]:
        raise ValueError("Experiment, trajectory and component are required")
    if meta.get("boundary", BOUNDARY) != BOUNDARY:
        raise ValueError("Expected BF16-writeback outputs")
    return dict(meta, schema=VERSION, boundary=BOUNDARY)


def pair_records(meta, reference, candidate, *, chunk_elements=262144):
    meta = _metadata(meta)
    states = summarize_pair(reference, candidate, dw_bands=meta["group"] == "dW",
                            chunk_elements=chunk_elements)
    return [dict(meta, kind="pair", band=band, state=state) for band, state in states.items()]


def temporal_record(meta, summary):
    meta = _metadata(meta)
    if meta["group"] != "dW" or summary["step"] != meta["step"]:
        raise ValueError("Temporal statistics must describe this dW scope and step")
    return dict(meta, kind="temporal", summary=summary)


@contextmanager
def _open(path, mode):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, mode, encoding="utf-8") as stream:
        yield stream


def write_records(path, rows):
    """Atomically replace one completed scope/step. Concurrent readers see whole files."""
    path = Path(path)
    if not path.name.endswith((".jsonl.gz", ".jsonl")):
        raise ValueError("Record shards must use .jsonl.gz or .jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".writing-") as temp:
        staged = Path(temp) / path.name
        with _open(staged, "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        os.replace(staged, path)


def _shards(source):
    """DeepSeek publishes a coverage marker after its complete compressed scope."""
    if source.is_file():
        yield source, None
        return
    root = source if source.name == "records" else source / "records"
    if not root.is_dir():
        raise ValueError(f"{root} 缺少 BF16 写回后的统一统计，请先运行对应采集或回放入口")
    if (root.parent / "applied_configuration.json").is_file():
        coverage = root.parent / "coverage"
        for marker in sorted(coverage.rglob("*.json")):
            doc = json.loads(marker.read_text(encoding="utf8"))
            yield root / marker.relative_to(coverage).with_suffix(".jsonl.gz"), doc
    else:
        for path in sorted(root.rglob("*")):
            if path.name.endswith((".jsonl.gz", ".jsonl")) and not any(
                    s.startswith(".") for s in path.relative_to(root).parts):
                yield path, None


@contextmanager
def _read_shard(path, marker):
    if marker is None:
        with _open(path, "rt") as stream:
            yield stream
        return
    # Scope snapshots are compact summaries. Validate and decode the same bytes,
    # including when a replay process replaces a damaged shard concurrently.
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != marker["sha256"]:
        raise ValueError(f"记录校验失败，重新运行回放可修复该范围 {path}")
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as zipped, io.TextIOWrapper(zipped, encoding="utf8") as stream:
        yield stream


def iter_records(source):
    for path, marker in _shards(Path(source)):
        count = 0
        with _read_shard(path, marker) as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if row.get("schema") != VERSION or row.get("boundary") != BOUNDARY:
                        raise ValueError("Incompatible schema or writeback boundary")
                    _metadata(row)
                    if row.get("kind") not in ("pair", "temporal"):
                        raise ValueError("Unknown record kind")
                    if marker and [row[k] for k in ("layer", "rank", "component")] != marker["scope"]:
                        raise ValueError("Scope does not match commit marker")
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
                count += 1
                yield row
        if marker and count != marker["record_count"]:
            raise ValueError(f"记录行数与采集清单不符 {path}")
