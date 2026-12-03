"""Recover deferred snapshot pairs by rereading only their known member paths."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import importlib.util
import io
import math
from pathlib import Path

import numpy as np

from .archives import stream_groups
from .reader import iter_tensors


def _allocation(record):
    """Upper bound on both Spool.put's reservation and the stored NPY bytes."""
    dtype = str(record["dtype"]).removeprefix("torch.")
    if dtype == "bfloat16":
        expanded = (record.get("representation") == "decoded_mxfp8_bf16"
                    and importlib.util.find_spec("torch") is None)
        dtype = "float32" if expanded else "int16"
    dt = np.dtype(dtype)
    item_size = int(record.get("spool_itemsize", dt.itemsize))
    shape = tuple(int(n) for n in record["shape"])
    if any(n < 0 for n in shape):
        raise ValueError(f"无效张量维度 {shape}")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(descr=dt.str, fortran_order=False, shape=shape))
    return math.prod(shape)*item_size + max(256, header.tell())


def _batches(tasks, available):
    batch, reserved = [], 0
    for task in tasks:
        _, ref, val = task
        size = max(_allocation(ref), _allocation(val))
        if size > available:
            raise OSError(f"延迟配对的单个张量可能需要 {size:,} 字节，缓存余量 {available:,} 字节。"
                          f"请增大 --cache-gib 或减少并存的累计张量。成员 {ref['path']} / {val['path']}")
        if batch and reserved + size > available:
            yield batch
            batch, reserved = [], 0
        batch.append(task)
        reserved += size
    if batch:
        yield batch


def _leaves(group, paths, metadata_for, rules):
    # The caller has an inventory from a full, validated pass. Stop reading a
    # compressed archive after the last member required in this batch.
    remaining = set(paths)
    with closing(iter(group)) as members:
        for member in members:
            if member.name not in remaining:
                continue
            remaining.remove(member.name)
            issues = []
            with member.open() as src:
                for meta, tensor in iter_tensors(member.name, src, metadata=metadata_for(member.name),
                                                 overrides=rules, issues=issues):
                    yield member.name, meta, tensor
            if not remaining:
                break
        if remaining:
            raise ValueError(f"回读时输入已变化，找不到归档成员 {sorted(remaining)[:3]}")


def _group_paths(groups, selected):
    by_name = {g.name: g for g in groups}
    buckets = defaultdict(set)
    for path in selected:
        # Start with the whole path for loose tensors. Walk up to the outer ZIP/TAR.
        parent = path
        while parent not in by_name:
            if "/" not in parent:
                raise ValueError(f"回读时找不到含 {path} 的归档")
            parent = parent.rsplit("/", 1)[0]
        buckets[parent].add(path)
    return [(g, buckets[g.name]) for g in groups if g.name in buckets]


def _process_batch(root, batch, *, work_dir, rules, metadata_for, spool, on_pair):
    required = defaultdict(dict)
    for k, ref, val in batch:
        for side, rec in enumerate((ref, val)):
            identity = rec["key"], rec.get("representation")
            if identity in required[rec["path"]]:
                raise ValueError(f"延迟配对清单有重复位置 {rec['path']} {identity}")
            required[rec["path"]][identity] = (k, side, ref, val)
    groups = stream_groups(root, work_dir=work_dir, path_filter=required.__contains__)
    first, finished = {}, set()
    try:
        for group, paths in _group_paths(groups, required):
            with closing(_leaves(group, paths, metadata_for, rules)) as leaves:
                for path, meta, tensor in leaves:
                    item = required[path].get((meta["key"], meta.get("representation")))
                    if item is None:
                        continue
                    k, side, ref, val = item
                    rec = val if side else ref
                    if meta["shape"] != rec["shape"] or meta["dtype"] != rec["dtype"]:
                        raise ValueError(f"回读时张量形状或 dtype 发生变化 {path} {meta['key']}")
                    if k in finished or (k in first and first[k][0] == side):
                        raise ValueError(f"回读张量标识发生重复 {path} {meta['key']}")
                    if k not in first:
                        first[k] = side, spool.put("replay-"+rec["id"], tensor)
                        continue
                    _, saved = first[k]
                    other = spool.get(saved)
                    try:
                        if side == 1:
                            on_pair(k, ref, val, other, tensor)
                        else:
                            on_pair(k, ref, val, tensor, other)
                    finally:
                        del other
                    spool.drop(saved)
                    del first[k]
                    finished.add(k)
        if len(finished) != len(batch):
            missing = [ref["path"]+"::"+str(ref["key"])+" / "+val["path"]+"::"+str(val["key"])
                       for k, ref, val in batch if k not in finished]
            raise ValueError(f"回读时缺少已索引的张量，未恢复 {len(missing)} 对: {missing[:2]}")
        return len(finished)
    finally:
        for _, saved in first.values():
            spool.drop(saved)


def replay_pairs(root, tasks, *, work_dir, budget, rules, metadata_for, spool, on_pair):
    """Call on_pair(k, reference_record, estimate_record, reference, estimate) for every task.

    tasks is a collection of unique (logical_key, reference_record, estimate_record)
    triples with unambiguous/original tensor identities. budget is in bytes. Each
    batch reserves at most the available disk cache allowance. on_pair should
    consume its inputs before returning and leave the same available spool budget.
    """
    available = min(int(budget), int(spool.budget)) - spool.used
    n = 0
    for batch in _batches(tasks, available):
        n += _process_batch(Path(root), batch, work_dir=work_dir, rules=rules,
                            metadata_for=metadata_for, spool=spool, on_pair=on_pair)
    return n
