"""Bounded BF16-vs-trained-model KL probes. The offline reader only needs NumPy."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np


VERSION = "olmoe-kl-v1"
# Distinct negative/positive underflow and overflow, plus a singleton exact zero.
MAGNITUDES = np.exp2(np.arange(-24, 4.01, .25, dtype=np.float64))
SIDE = len(MAGNITUDES) + 1
BINS = SIDE * 2 + 1
SMOOTHING = .5


def _hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _coordinates(length, limit, key):
    """One reproducible uniform draw per stratum of the flattened tensor stream."""
    n = min(length, limit)
    if n == length:
        return np.arange(n, dtype=np.int64)
    boundaries = np.arange(n + 1, dtype=np.int64) * length // n
    seed = int.from_bytes(hashlib.sha256(f"{VERSION}/{key}".encode()).digest()[:8], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(boundaries[:-1], boundaries[1:], dtype=np.int64)


def _family(name):
    module = name.split(".")[-2] if "." in name else name
    if module in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"}:
        return module
    if module == "gate":
        return "router"
    if module == "embed_tokens":
        return "embedding"
    return "norm" if "norm" in module.lower() else "other"


def _distributed():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _local_weight_histograms(model, device, limit, rank, world):
    """Sample disjoint regions of each rank's flat ZeRO shard, excluding padding."""
    import torch
    import torch.distributed as dist

    parameters, layout = {}, []
    for name, param in sorted(model.named_parameters()):
        if not param.requires_grad:
            continue
        shape = tuple(getattr(param, "ds_shape", param.shape))
        numel = int(np.prod(shape, dtype=np.int64))
        family = _family(name)
        layout.append((name, shape))
        parameters.setdefault(family, []).append((param, numel))

    families = sorted(parameters)
    if not families:
        raise ValueError("No trainable weights for KL histograms")
    totals = np.array([sum(n for _, n in parameters[f]) for f in families], dtype=np.int64)
    # An extra bin makes non-finite values visible to every rank after the collective.
    counts = torch.zeros(len(families), BINS + 1, dtype=torch.int64, device=device)
    edges = torch.tensor(MAGNITUDES, dtype=torch.float32, device=device)
    for i, family in enumerate(families):
        coords = _coordinates(int(totals[i]), limit, "weights/" + family)
        offset, local_samples = 0, []
        for param, numel in parameters[family]:
            if hasattr(param, "ds_tensor"):
                tensor = param.ds_tensor
                pg = getattr(param, "ds_process_group", None)
                group_rank = dist.get_rank(pg) if world > 1 and pg is not None else rank
                if world > 1 and pg is not None and dist.get_world_size(pg) != world:
                    raise ValueError("KL sampling requires one full-world ZeRO data-parallel group")
                shard_size = tensor.numel()
                local_start = min(group_rank * shard_size, numel)
                local_end = min((group_rank + 1) * shard_size, numel)
            else:
                tensor = param.detach()
                local_start, local_end = (0, numel) if rank == 0 else (0, 0)
            start, stop = np.searchsorted(coords, (offset + local_start, offset + local_end))
            if stop > start:
                idx = torch.as_tensor(coords[start:stop] - offset - local_start, device=tensor.device)
                local_samples.append(tensor.detach().reshape(-1).index_select(0, idx).to(device, torch.float32))
            offset += numel
        if local_samples:
            values = torch.cat(local_samples)
            mag = torch.bucketize(values.abs(), edges)
            idx = torch.where(values < 0, SIDE - 1 - mag, SIDE + 1 + mag)
            idx = torch.where(values == 0, SIDE, idx)
            idx = torch.where(values.isfinite(), idx, BINS)
            counts[i].scatter_add_(0, idx, torch.ones_like(idx))
    return families, totals, counts, _hash(layout)


def _weight_histograms(model, device, limit):
    import torch.distributed as dist

    rank, world = _distributed()
    families, totals, counts, layout = _local_weight_histograms(model, device, limit, rank, world)
    if world > 1:
        dist.all_reduce(counts)
    hist = counts.cpu().numpy()
    if hist[:, -1].any() or not np.array_equal(hist[:, :-1].sum(axis=1), np.minimum(totals, limit)):
        raise ValueError("Invalid weight coverage or non-finite sampled weights")
    return families, totals, hist[:, :-1].copy(), layout


class ValidationKL:
    """Collect selected autoregressive distributions during an existing same-format eval."""
    def __init__(self, total_tokens, positions=16):
        if total_tokens < 1 or positions < 1:
            raise ValueError("KL validation tokens and sampled positions must be positive")
        self.total_tokens = int(total_tokens)
        self.indices = _coordinates(self.total_tokens, positions, "validation")
        self.log_probs = None
        self.seen = np.zeros(len(self.indices), dtype=np.int32)

    def observe(self, logits, first_token):
        """first_token is the zero-based global offset of the first prediction target."""
        import torch

        if logits.ndim != 3:
            raise ValueError("KL expects logits shaped [batch, sequence, vocabulary]")
        batch, length, vocab = logits.shape
        first_token = int(first_token)
        stop = first_token + batch * length
        if first_token < 0 or stop > self.total_tokens:
            raise ValueError("KL batch was outside the declared validation window")
        if self.log_probs is None:
            self.log_probs = torch.zeros(len(self.indices), vocab, dtype=torch.float32, device=logits.device)
        if self.log_probs.shape[1] != vocab:
            raise ValueError("Vocabulary changed during validation")
        a, b = np.searchsorted(self.indices, (first_token, stop))
        if b > a:
            relative = self.indices[a:b] - first_token
            rows = torch.as_tensor(relative // length, device=logits.device)
            columns = torch.as_tensor(relative % length, device=logits.device)
            with torch.no_grad():
                self.log_probs[a:b].copy_(logits[rows, columns].float().log_softmax(-1))
            self.seen[a:b] += 1

    def collect(self, model, device, weight_samples=65536):
        """Collective across all ranks, returning the persistable payload on rank zero."""
        import torch
        import torch.distributed as dist

        if weight_samples < 1:
            raise ValueError("KL weight sample budget per family must be positive")
        if self.log_probs is None:
            raise ValueError("KL needs at least one validation batch on each rank")
        rank, world = _distributed()
        coverage = torch.as_tensor(self.seen, device=device)
        if world > 1:
            dist.all_reduce(coverage)
        if not torch.all(coverage == 1).item():
            raise ValueError("KL validation positions must each be observed exactly once")
        if world > 1:
            dist.all_reduce(self.log_probs)
        if not torch.isfinite(self.log_probs).all().item():
            raise ValueError("Nonfinite validation KL distributions")
        groups, totals, hist, layout = _weight_histograms(model, device, weight_samples)
        if rank == 0:
            return dict(log_probs=self.log_probs.detach().cpu().numpy(), positions=self.indices,
                        families=groups, totals=totals, hist=hist, layout=layout,
                        valid_tokens=self.total_tokens, weight_samples=weight_samples)
        return None


def probe_path(output, step):
    return Path(output) / "diagnostic_kl" / f"step-{step:08d}.npz"


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _protocol(output, spec):
    if spec is None:
        spec = json.loads((Path(output) / "run.json").read_text(encoding="utf-8"))
    for key in ("scheme", "seed", "model_config", "train_sha256", "valid_sha256", "seq_len"):
        if key not in spec:
            raise ValueError(f"Missing run protocol entry for KL: {key}")
    protocol = {k: v for k, v in spec.items() if k not in ("scheme", "data_sha256")}
    config = Path(output) / "diagnostic_config.json"
    if config.exists():
        sidecar = json.loads(config.read_text(encoding="utf-8"))
        if sidecar["run_hash"] != _hash(spec):
            raise ValueError("KL diagnostic config belongs to a different base run")
        protocol["code_sha256"] = sidecar["code_sha256"]
        protocol["diagnostics"] = sidecar["diagnostics"]
    return spec, _hash(protocol)


def protocol_signature(output, spec=None):
    """Pairing key from the numeric training protocol and verified instrumentation."""
    return _protocol(output, spec)[1]


def valid_probe(output, step, spec=None):
    """Validate ZIP checksums, coverage, ownership and cursor before skipping an eval."""
    try:
        meta, *_ = _load(probe_path(output, step))
        spec, signature = _protocol(output, spec)
        return (meta["step"] == step and meta["scheme"] == spec["scheme"]
                and meta["protocol_sha256"] == signature)
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return False


def save_probe(output, step, spec, payload):
    """Publish one completed snapshot atomically on rank zero."""
    spec, signature = _protocol(output, spec)
    meta = dict(version=VERSION, protocol_sha256=signature, step=int(step),
                scheme=spec["scheme"], seed=spec["seed"], valid_sha256=spec["valid_sha256"],
                train_sha256=spec["train_sha256"], layout_sha256=payload["layout"],
                families=payload["families"], valid_tokens=payload["valid_tokens"],
                weight_samples=payload["weight_samples"])
    path = probe_path(output, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".kl-", delete=False) as tmp:
            temp = Path(tmp.name)
            np.savez(tmp, metadata=np.array(json.dumps(meta, sort_keys=True)), log_probs=payload["log_probs"],
                     indices=payload["positions"], counts=payload["hist"], totals=payload["totals"])
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temp, path)
        _sync_dir(path.parent)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path


def prune_probes(output, max_step):
    """Drop orphaned temporary files and future probes under the caller's run lock."""
    directory = probe_path(output, 0).parent
    if directory.is_dir():
        removed = False
        for orphan in directory.glob(".kl-*"):
            if orphan.is_file():
                orphan.unlink()
                removed = True
        for path in directory.glob("step-*.npz"):
            number = path.stem.removeprefix("step-")
            if number.isdigit() and int(number) > max_step:
                path.unlink()
                removed = True
        if removed:
            _sync_dir(directory)


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        indices, logs, counts, totals = [archive[x] for x in ("indices", "log_probs", "counts", "totals")]
    if (meta["version"] != VERSION or logs.ndim != 2 or logs.shape[0] != len(indices)
            or indices.ndim != 1 or len(indices) == 0 or logs.shape[1] < 2 or not np.isfinite(logs).all()
            or np.any(np.diff(indices) <= 0)
            or indices[0] < 0 or indices[-1] >= meta["valid_tokens"]
            or counts.shape != (len(meta["families"]), BINS) or np.any(counts < 0)
            or totals.shape != (len(counts),) or np.any(totals < 1)
            or not np.array_equal(counts.sum(axis=1), np.minimum(totals, meta["weight_samples"]))):
        raise ValueError(f"Malformed KL snapshot: {path}")
    return meta, indices, logs.astype(np.float64), counts, totals


def _kl(p, q):
    return max(0., float(np.sum(p * (np.log(p) - np.log(q)))))


def compare_probes(reference_path, candidate_path):
    """CPU-only KL(BF16 || candidate) for separately trained same-precision deployments."""
    ref, indices, left, hr, totals = _load(reference_path)
    cand, indices_q, right, hq, totals_q = _load(candidate_path)
    if ref["scheme"] != "bf16":
        raise ValueError("Reference KL snapshot must come from the BF16 arm")
    if ({k: v for k, v in ref.items() if k != "scheme"} !=
            {k: v for k, v in cand.items() if k != "scheme"}
            or not np.array_equal(indices, indices_q) or not np.array_equal(totals, totals_q)
            or left.shape != right.shape):
        raise ValueError("KL snapshots differ in protocol, step, validation positions, weights, or vocabulary")

    def normalize_logs(logs):
        shifted = logs - logs.max(axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    lp, lq = normalize_logs(left), normalize_logs(right)
    token_kl = max(0., float(np.mean(np.sum(np.exp(lp) * (lp - lq), axis=1))))
    p = hr + SMOOTHING
    q = hq + SMOOTHING
    p /= p.sum(axis=1, keepdims=True)
    q /= q.sum(axis=1, keepdims=True)
    mixture = totals / totals.sum()
    wkl = [_kl(mixture @ p, mixture @ q), *(_kl(a, b) for a, b in zip(p, q))]
    scopes = ["overall", *ref["families"]]
    samples = [int(hr.sum()), *hr.sum(axis=1).tolist()]
    sizes = [int(totals.sum()), *totals.tolist()]
    return [dict(step=ref["step"], seed=ref["seed"], valid_sha256=ref["valid_sha256"],
                 reference_scheme="bf16", train_scheme=cand["scheme"], scope=scope,
                 sampled_weights=samples[i], total_weights=sizes[i], weight_hist_kl=wkl[i],
                 positions=len(indices) if i == 0 else 0, next_token_kl=token_kl if i == 0 else None)
            for i, scope in enumerate(scopes)]
