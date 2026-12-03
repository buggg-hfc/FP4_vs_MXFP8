"""Collect SFT v2 metrics and time-resolved errors on native pretraining GEMMs."""
from pathlib import Path

import torch

from diagnostic_probe import OperatorProbe
from diagnostic_store import prune_after, write_step
from quant_sim.quant_linear import SIMULATION_SCHEMES, gemm

CANDIDATES = tuple(name for name in SIMULATION_SCHEMES if name != "bf16")


class TrainingProbe(OperatorProbe):
    """A common-input replay and the regular own-trajectory observer share one hook."""

    def __init__(self, *, trajectory, shadow=True, **options):
        # Self-reference on BF16 is exactly zero wherever observed. Persist its
        # SFT coverage and tensor shape, but do not materialize redundant zero sums.
        super().__init__(temporal_scheme=None if trajectory == "bf16" else trajectory, **options)
        self.trajectory = trajectory
        self.replays = {name: OperatorProbe(temporal_scheme=name, **options) for name in CANDIDATES
                        if trajectory == "bf16" and shadow}

    @torch.no_grad()
    def observe(self, name, direction, lhs, rhs, candidate, scheme, backend):
        calls = len(self.seen)
        super().observe(name, direction, lhs, rhs, candidate, scheme, backend)
        if not self.replays or len(self.seen) == calls:
            return
        if scheme != "bf16":
            raise RuntimeError("Common-input replay requires an actual BF16 training GEMM")
        for fmt, observer in self.replays.items():
            estimate = gemm(lhs, rhs, fmt, lhs_is_dy=direction != "fwd", backend=backend)
            observer.record_pair(name, direction, candidate, estimate)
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
