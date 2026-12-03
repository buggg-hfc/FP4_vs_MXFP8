"""Replay every candidate on the BF16 SFT trajectory's sampled GEMM operands."""
from pathlib import Path

import torch

from diagnostic_probe import OperatorProbe, SLOT_INDEX, _module_path
from diagnostic_stats import coordinate_indices, merge_vectors, paired_vector
from diagnostic_store import prune_after, write_step
from quant_sim.quant_linear import SIMULATION_SCHEMES, gemm

CANDIDATES = tuple(name for name in SIMULATION_SCHEMES if name != "bf16")


class SFTProbe(OperatorProbe):
    """A common-input replay and the regular own-trajectory observer share one hook."""

    def __init__(self, *, trajectory, shadow=True, **options):
        super().__init__(**options)
        self.trajectory = trajectory
        self.replays = {name: OperatorProbe(**options) for name in CANDIDATES
                        if trajectory == "bf16" and shadow}

    @torch.no_grad()
    def observe(self, name, direction, lhs, rhs, candidate, scheme, backend):
        calls = len(self.seen)
        super().observe(name, direction, lhs, rhs, candidate, scheme, backend)
        if not self.replays or len(self.seen) == calls:
            return
        if scheme != "bf16":
            raise RuntimeError("Common-input replay requires an actual BF16 training GEMM")
        family = _module_path(name)[2]
        slot = SLOT_INDEX[family, direction]
        index = coordinate_indices(self.seed, name, direction, candidate.shape, self.limit, self.device)
        reference = candidate.reshape(-1)
        if index is not None:
            reference = reference.index_select(0, index)
        for fmt, observer in self.replays.items():
            estimate = gemm(lhs, rhs, fmt, lhs_is_dy=direction != "fwd", backend=backend).reshape(-1)
            if index is not None:
                estimate = estimate.index_select(0, index)
            vector = paired_vector(reference, estimate, bands=direction != "wgrad")
            observer.vectors[slot] = merge_vectors(observer.vectors[slot], vector)
            observer.coverage[slot][0] += 1
            observer.coverage[slot][1] += candidate.numel()
            del estimate

    def finish(self):
        own = super().finish()
        return own, {fmt: observer.finish() for fmt, observer in self.replays.items()}


def write_shadow(output, step, by_scheme):
    for scheme, rows in by_scheme.items():
        write_step(Path(output) / "shadow" / scheme, step, rows,
                   metadata={"scheme": scheme, "trajectory": "bf16", "microbatch": 0})


def prune_shadow(output, resume_step):
    for scheme in CANDIDATES:
        prune_after(Path(output) / "shadow" / scheme, resume_step)


def report_shadow(run, spec, bound, tables):
    from diagnostic_report import record_operators
    for scheme in CANDIDATES:
        folder = run / "shadow" / scheme
        if not folder.is_dir():
            continue
        label = f"{run.name}/shadow/{scheme}"
        def add(sheet, step, rest):
            tables.append(sheet, (label, spec["seed"], "bf16", step) + rest)
        record_operators(folder, {"scheme": scheme}, bound, add)
