"""Rank-local, BF16-writeback diagnostics attached to the original OLMoE probes."""
from functools import wraps
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile

from unified_metrics.records import pair_records, temporal_record, write_records
from unified_metrics.temporal import DWAccumulator


ROLES = {"fwd": "Y", "dgrad": "dA", "wgrad": "dW"}


def bind_identity(root, experiment, run_hash, starting_step, *, checkpoint_tag=None):
    """Bind a sidecar to both the original model identity and its independent numerical code."""
    from unified_metrics import records, stats, temporal
    here = Path(__file__).resolve().parent
    files = [Path(m.__file__) for m in (records, stats, temporal)] + [here / "capture.py", here / "worker.py"]
    sources = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
    identity = dict(version=1, experiment=experiment, boundary="applied_bf16",
                    run_hash=run_hash, code_sha256=sources, checkpoint_tag=checkpoint_tag)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = root / "identity.json"
    if path.is_file():
        doc = json.loads(path.read_text())
        if doc.get("identity") != identity or doc.get("capture_id") != digest:
            raise ValueError("applied_bf16 的数值源码或训练身份已变化，恢复时请使用原版本和对应的状态")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"existing applied directory lacks its identity: {root}")
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            target = Path(tmp) / path.name
            target.write_text(json.dumps(dict(identity=identity, capture_id=digest,
                                              starting_model_step=starting_step), indent=2))
            target.replace(path)
    return digest


def rank_call(fn):
    # Expert routing can differ by rank. Synchronize errors only at boundaries
    # at which every worker has returned from the distributed model.
    import torch.distributed as dist
    error = None
    try:
        fn()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [error]
    if dist.is_initialized() and dist.get_world_size() > 1:
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"applied_bf16 capture failed: {errors}")


class Capture:
    def __init__(self, experiment, seed, rank, endpoint=False):
        self.experiment, self.seed, self.rank = experiment, seed, rank
        self.endpoint = endpoint
        self.capture_id = None
        self.accumulators = {}
        self.rows = []
        self.error = None
        self.chunk = int(os.environ.get("APPLIED_CHUNK_ELEMENTS", "262144"))
        if self.chunk <= 0:
            raise ValueError("APPLIED_CHUNK_ELEMENTS must be positive")

    def pair(self, module, direction, location, scheme, trajectory, step, reference, candidate):
        if self.error is not None:
            return
        try:
            layer, expert, component = location
            group = ROLES[direction]
            meta = dict(experiment=self.experiment, trajectory=trajectory, seed=self.seed,
                        scheme=scheme, step=step, group=group, layer=layer, rank=self.rank,
                        component=component, expert=expert, microbatch=0)
            if self.capture_id:
                meta["capture_id"] = self.capture_id
            self.rows.extend(pair_records(meta, reference, candidate, chunk_elements=self.chunk))
            if group == "dW":
                # A qualified module name is stable when expert token counts change.
                key = (trajectory, scheme, module)
                acc = self.accumulators.get(key)
                if isinstance(acc, Path):
                    acc = DWAccumulator.load(acc, chunk_elements=self.chunk)
                if acc is None:
                    acc = DWAccumulator(chunk_elements=self.chunk)
                summary = acc.update(step, reference, candidate)
                self.rows.append(temporal_record(meta, summary))
                if not self.endpoint:
                    self.accumulators[key] = acc
        except Exception as exc:
            self.error = exc

    def finish_step(self, step):
        if self.error is not None:
            raise self.error
        if not self.endpoint:
            write_records(self.pending / f"step-{step:08d}.jsonl.gz", self.rows)
            self.rows.clear()

    @property
    def rank_name(self):
        return f"rank-{self.rank:05d}"

    def restore(self, output, step, run_hash):
        self.root = Path(output) / "applied_bf16"
        self.run_hash = run_hash
        self.capture_id = json.loads((self.root / "identity.json").read_text())["capture_id"]
        self.rows.clear()
        self.error = None
        self.accumulators = {}
        self.pending = self.root / ".pending" / self.rank_name
        self.pending.mkdir(parents=True, exist_ok=True)
        (self.root / "records").mkdir(exist_ok=True)
        # Only records whose model checkpoint was committed become report inputs.
        checkpoint = self.root / ".state" / f"step-{step:08d}" / self.rank_name
        if checkpoint.is_dir():
            doc = json.loads((checkpoint / "index.json").read_text())
            if (doc["run_hash"], doc["step"], doc["capture_id"]) != (run_hash, step, self.capture_id):
                raise ValueError("applied state belongs to another model checkpoint")
            self.accumulators = {tuple(key): checkpoint / file for key, file in doc["states"]}
            for path in self.accumulators.values():
                if not path.is_file():
                    raise ValueError(f"incomplete applied temporal checkpoint: {path}")
        elif any((self.root / "records").glob("step-*/" + self.rank_name + "/*")) and step:
            raise ValueError("missing applied state at the restored model step; restore its matching sidecar")
        for p in self.pending.glob("step-*.jsonl.gz"):
            p.unlink()  # committed fragments already live in .batch or records

    def reconcile(self, step, run_hash):
        # Called on rank 0 only, after the trainer acquired the run lock.
        records = self.root / "records"
        records.mkdir(exist_ok=True)
        prefix = f"step-{step:08d}"
        for path in records.glob("step-*"):
            if path.name > prefix:
                shutil.rmtree(path)
        batch_root = self.root / ".batch"
        for path in batch_root.glob("step-*"):
            if path.name == prefix and not (records / prefix).exists():
                states = self.root / ".state" / prefix
                for rank in path.iterdir():
                    doc = json.loads((states / rank.name / "index.json").read_text())
                    if (doc["run_hash"], doc["step"], doc["capture_id"]) != (run_hash, step, self.capture_id):
                        raise ValueError("staged applied records do not match the restored checkpoint")
                path.rename(records / prefix)
            else:
                shutil.rmtree(path)

    def prepare_checkpoint(self, step):
        prefix = f"step-{step:08d}"
        path = self.root / ".state" / prefix / self.rank_name
        path.parent.mkdir(parents=True, exist_ok=True)
        # A previous attempt may have staged a sidecar just before model save failed.
        if path.exists():
            shutil.rmtree(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "state"
            stage.mkdir()
            states = []
            for idx, (key, value) in enumerate(sorted(self.accumulators.items())):
                file = f"dw-{idx:05d}.npz"
                if isinstance(value, Path):
                    os.link(value, stage / file)
                else:
                    value.save(stage / file)
                states.append([key, file])
            (stage / "index.json").write_text(json.dumps(dict(step=step, states=states, run_hash=self.run_hash,
                                                         capture_id=self.capture_id)))
            stage.rename(path)
        self.accumulators = {tuple(key): path / file for key, file in states}
        batch = self.root / ".batch" / prefix / self.rank_name
        if batch.exists():
            shutil.rmtree(batch)
        batch.mkdir(parents=True)
        for fragment in self.pending.glob("step-*.jsonl.gz"):
            os.link(fragment, batch / fragment.name)

    def publish_checkpoint(self, output, step):
        prefix = f"step-{step:08d}"
        if self.rank == 0:
            (self.root / ".batch" / prefix).rename(self.root / "records" / prefix)
        for p in self.pending.glob("step-*.jsonl.gz"):
            p.unlink()
        # Match model retention, so restart can recover any retained generation.
        model_checkpoints = Path(output) / "checkpoints"
        have = {mark.parent.name.rsplit("-", 1)[0] for mark in model_checkpoints.glob("step-*/committed.json")}
        for path in (self.root / ".state").glob("step-*/" + self.rank_name):
            if path.parent.name not in have:
                shutil.rmtree(path)


def instrument(probe, capture, lookup, trajectory, step):
    """Intercept only selected complete pairs, before the legacy probe samples coordinates."""
    def attach(observer, scheme, source):
        original = observer.record_pair

        @wraps(original)
        def record(name, direction, reference, candidate):
            capture.pair(name, direction, lookup(name), scheme, source, step, reference, candidate)
            return original(name, direction, reference, candidate)
        observer.record_pair = record

    if trajectory not in ("bf16", "endpoint_bf16"):
        attach(probe, trajectory, "own")
    for scheme, observer in probe.replays.items():
        source = "endpoint_bf16" if trajectory == "endpoint_bf16" else "shared_bf16"
        attach(observer, scheme, source)
    original_finish = probe.finish

    def finish():
        rank_call(lambda: capture.finish_step(step))
        return original_finish()
    probe.finish = finish
    return probe
