"""Coordinate-wise accumulation over observed BF16/MXFP8 capture pairs.

The caller groups by logical parameter, shard/rank and microbatch before calling
temporal_stats. Accumulation and block summaries use FP64. All statistics at a
prefix use the same valid cohort: coordinates finite at *every* included step.
A missing capture contributes no step (and no zero) to either sum.
"""
from contextlib import ExitStack
import errno
import json
import math
from numbers import Integral
import os
from pathlib import Path
import tempfile

import numpy as np

from .rawstats import iter_flat_chunks


SAMPLE_EVIDENCE = {'sample_id','sample_ids','sample_ids_hash','sample_ids_sha256','batch_uid'}
TOKEN_EVIDENCE = {'token_ids','token_ids_hash','token_ids_sha256'}
ROUTE_EVIDENCE = {'route_indices','route_indices_sha256','route_ids','expert_token_indices',
                  'expert_permutation','permutation_sha256'}
ROW_ORDER_EVIDENCE = {'expert_token_indices','expert_permutation','permutation_sha256'}


def temporal_coordinate_key(ref, est, position_policy='verified'):
    """Return a within-series coordinate fingerprint plus a human-readable decision.

    The caller additionally groups by logical path, rank, layer, module, global
    expert, microbatch and role, after rejecting repeated consumer invocations
    in either run at a given step. Schema2 call IDs identify events within a run
    and can change across steps. The unique logical slot and actual consumer
    operation identify the corresponding invocation across time.
    """
    if position_policy not in ('verified','slots'):
        raise ValueError(f'Unknown temporal coordinate policy {position_policy}')
    if ref['role'] != est['role'] or ref['shape'] != est['shape']:
        return None,'两个运行的角色或坐标形状不同'
    if ref.get('parameter_layout') != est.get('parameter_layout'):
        return None,'两个运行的参数分片布局不同或只有单侧提供布局'
    fields = ('phase','consumer_role','consumer_op','consumer_row_axis','parameter_layout')
    view = [ref['shape'], [[r.get(k) for k in fields] for r in (ref, est)]]
    if ref.get('schema_version') != 2 or est.get('schema_version') != 2:
        view.append([ref.get('call_id'),est.get('call_id')])
    if ref['role'] in ('W','dW'):
        basis='参数分片内固定坐标'
    else:
        a, b = (r.get('identity_evidence') or {} for r in (ref,est))
        common = a.keys() & b.keys()
        if any(a[k] != b[k] for k in common):
            return None,'两侧记录的样本、token 或路由标识冲突'
        if position_policy=='slots':
            basis='张量下标（跨步可对应不同样本或 token）'
        else:
            expert = ref.get('expert') is not None or 'expert' in str(ref.get('component','')).lower()
            required = TOKEN_EVIDENCE if ref['role']=='logits' else SAMPLE_EVIDENCE | TOKEN_EVIDENCE
            if not (common & required):
                return None,'缺少两个运行共有的样本或 token 顺序证据'
            if expert and not (common & ROW_ORDER_EVIDENCE):
                return None,'缺少两个运行共有的专家 token 路由顺序证据'
            # Include one-sided supplemental evidence too. A change in either
            # capture splits the series even if its weaker shared ID is stable.
            view.extend((a,b))
            basis='相同样本或 token 顺序' + ('及专家路由' if expert else '')
    return json.dumps(view,sort_keys=True,separators=(',',':')),basis


class _Summary:
    def __init__(self):
        self.count = 0
        self.mean = self.m2 = self.energy = 0.0
        self.ref_energy = self.cross = 0.0
        self.low, self.high = float("inf"), float("-inf")

    def update(self, delta, reference):
        if not delta.size:
            return
        n = delta.size
        total = self.count + n
        batch_mean = float(delta.mean())
        centered = delta - batch_mean
        diff = batch_mean - self.mean
        self.m2 += float(np.sum(centered * centered)) + diff * diff * (self.count / total) * n
        self.mean += diff * (n / total)
        self.count = total
        self.energy += float(np.sum(delta * delta))
        self.ref_energy += float(np.sum(reference * reference))
        self.cross += float(np.sum(delta * reference))
        self.low = min(self.low, float(delta.min()))
        self.high = max(self.high, float(delta.max()))

    def metrics(self, numel, samples):
        n = self.count
        summary = {"mean": self.mean, "min": self.low, "max": self.high}
        summary["std"] = math.sqrt(self.m2 / n) if n else None
        summary["rms"] = math.sqrt(self.energy / n) if n else None
        result = {
            "temporal_samples": samples,
            "temporal_numel": numel,
            "temporal_valid_count": n,
            "temporal_excluded_count": numel - n,
            "temporal_signal_alpha": (1.0 + self.cross / self.ref_energy
                                      if self.ref_energy > 0 else None),
            "temporal_relative_l2": (math.sqrt(self.energy / self.ref_energy)
                                     if self.ref_energy > 0 else None),
        }
        for key, val in summary.items():
            result["temporal_sum_" + key] = val if n else None
            result["temporal_mean_" + key] = val / samples if n else None
        if any(isinstance(x, float) and not math.isfinite(x) for x in result.values()):
            raise ArithmeticError("FP64 temporal summary overflowed")
        return result


def _open_accumulator(stack, path, shape):
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)
    stack.callback(array._mmap.close)
    # A full disk during a mapped write can kill the process with SIGBUS. Where
    # supported, reserve both arrays before reading the first pair.
    if hasattr(os, "posix_fallocate"):
        try:
            with path.open("r+b") as f:
                os.posix_fallocate(f.fileno(), 0, path.stat().st_size)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
    return array


def _update(ref, val, sum_ref, sum_delta, chunk_size):
    summary = _Summary()
    refs = iter_flat_chunks(ref, chunk_size)
    vals = iter_flat_chunks(val, chunk_size)
    start = 0
    for r, v in zip(refs, vals, strict=True):
        r = np.asarray(r, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if r.ndim != 1 or r.shape != v.shape:
            raise ValueError("Misaligned temporal input chunks")
        stop = start + r.size
        accum = sum_delta[start:stop]
        base = sum_ref[start:stop]
        finite = np.isfinite(r) & np.isfinite(v) & np.isfinite(accum)
        with np.errstate(over="raise", invalid="raise"):
            if finite.all():
                accum += v - r
                base += r
                summary.update(accum, base)
            else:
                accum[finite] += v[finite] - r[finite]
                base[finite] += r[finite]
                accum[~finite] = np.nan
                base[~finite] = np.nan
                summary.update(accum[finite], base[finite])
        start = stop
    if start != sum_delta.size:
        raise ValueError("Incomplete temporal input tensor")
    return summary


def _step_int(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Expected a nonnegative integer step, received {value!r}")
    return int(value)


def temporal_stats(pairs, *, work_dir, chunk_size=1_048_576, expected_steps=None,
                   save_latest=None, save_mean=None, profile_final=None):
    """Return one scalar record per observed step; optionally publish final sum as .npy.

    `pairs` yields (step, reference, test) for a single fixed parameter identity,
    with matching shapes and steps strictly increasing. `expected_steps` describes
    the capture schedule (e.g. 1,15,30). Missing pairs are reported, never imputed.
    `missing_steps` in each returned record is the full missing capture list.
    `sampled_steps` is the observed prefix used in that record. Shape changes and
    duplicated steps are rejected. An empty iterable returns [] and publishes no file.

    Two scratch arrays cost 16 bytes/coordinate in total. The optional latest
    file is the signed *sum* in the original shape, with NaN in any position for
    which either run was nonfinite at any included step. save_mean optionally
    writes that coordinate tensor divided by the number of observed steps.
    profile_final, if supplied, reads the final sum in place and returns raw_stats
    metrics and charts. Only the final observed prefix receives this profile.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    expected = None
    if expected_steps is not None:
        order = [_step_int(s) for s in expected_steps]
        expected = set(order)
        if len(order) != len(expected):
            raise ValueError("Duplicate expected sampling step")
    records, observed = [], []
    shape = None
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    dest = Path(save_latest) if save_latest is not None else None
    mean_dest = Path(save_mean) if save_mean is not None else None
    if dest is not None and mean_dest is not None and dest.resolve() == mean_dest.resolve():
        raise ValueError('Signed sum and mean need separate destination files')
    for p in (dest,mean_dest):
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        scratch = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=work_dir)))
        staging = (Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=dest.parent)))
                   if dest is not None else scratch)
        sum_path = staging / "signed-sum.npy"
        if mean_dest is not None:
            mean_path = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=mean_dest.parent))) / 'signed-mean.npy'
        with ExitStack() as mapped:
            for step, ref, val in pairs:
                step = _step_int(step)
                if observed and step <= observed[-1]:
                    raise ValueError(f"Temporal steps must strictly increase: {observed[-1]} then {step}")
                dims = tuple(ref.shape)
                if tuple(val.shape) != dims or (shape is not None and shape != dims):
                    raise ValueError(f"Temporal tensor shape mismatch at step {step}: "
                                     f"expected {shape}, reference {dims}, test {tuple(val.shape)}")
                if shape is None:
                    shape = dims
                    ref_map = _open_accumulator(mapped, scratch / "ref-sum.npy", shape)
                    delta_map = _open_accumulator(mapped, sum_path, shape)
                    sum_ref, sum_delta = ref_map.reshape(-1), delta_map.reshape(-1)
                summary = _update(ref, val, sum_ref, sum_delta, chunk_size)
                del ref, val
                observed.append(step)
                records.append({"step": step, "sampled_steps": observed.copy(), "shape": list(shape),
                                "dtype": "float64", "charts": {},
                                "metrics": summary.metrics(math.prod(shape), len(observed))})
            if records:
                if profile_final is not None:
                    profile = profile_final(delta_map)
                    records[-1]['metrics'].update(profile['metrics'])
                    records[-1]['charts'] = profile['charts']
                    records[-1]['temporal_profile'] = 'sum'
                if dest is not None:
                    delta_map.flush()
                if mean_dest is not None:
                    means = _open_accumulator(mapped, mean_path, shape)
                    dst = means.reshape(-1)
                    for start in range(0, sum_delta.size, chunk_size):
                        stop = min(start+chunk_size, sum_delta.size)
                        np.divide(sum_delta[start:stop], len(observed), out=dst[start:stop])
                    means.flush()
        if dest is not None and records:
            os.replace(sum_path, dest)
        if mean_dest is not None and records:
            os.replace(mean_path, mean_dest)
    missing = sorted(expected.difference(observed)) if expected is not None else []
    for record in records:
        record["missing_steps"] = missing.copy()
        record["unexpected_steps"] = ([s for s in record["sampled_steps"] if s not in expected]
                                      if expected is not None else [])
        record["metrics"]["temporal_missing_expected_total"] = len(missing)
    return records
