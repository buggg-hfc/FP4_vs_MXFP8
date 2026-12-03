"""Replay every candidate on the BF16 SFT trajectory's sampled GEMM operands."""
from pathlib import Path

import torch
import torch.distributed as dist

from diagnostic_probe import DIRECTIONS, OperatorProbe
from diagnostic_stats import coordinate_indices, paired_vector
from diagnostic_store import prune_after, write_step
from quant_sim.quant_linear import SIMULATION_SCHEMES, gemm

CANDIDATES = tuple(name for name in SIMULATION_SCHEMES if name != "bf16")


def sampled_matrix(matrix, index):
    if index is None:
        return matrix.reshape(-1).float()
    # The dW left operand and forward weights can be non-contiguous transposes.
    # Sample their logical coordinates without flattening the full matrix.
    return matrix[index // matrix.shape[1], index % matrix.shape[1]].float()


def tensor_moments(reference, estimate):
    """Two populations x (count, sum of delta, reference energy, cross term, error energy)."""
    r = reference.double()
    delta = (estimate.float() - reference.float()).double()
    data = torch.stack((torch.ones_like(r), delta, r.square(), r * delta, delta.square()), dim=1)
    return torch.stack((data.sum(dim=0), (data * r.ne(0)[:, None]).sum(dim=0)))


class TensorReplay(OperatorProbe):
    def __init__(self, **options):
        super().__init__(**options)
        self.tensor_points = {}

    def _attach_extra_points(self, rows, keys, world):
        target = {(r["module"], r["operation"]): r for r in rows if r["band"] == "all"}
        for row in target.values():
            row["tensor_points"] = []
        if not keys:
            return
        zero = self.vectors.new_zeros((3, 2, 5))
        packed = torch.stack([self.tensor_points.get(key, zero) for key in keys])
        if world > 1:
            dist.all_reduce(packed)
        if not torch.isfinite(packed).all().item():
            raise FloatingPointError("nonfinite tensor diagnostic")
        if self.rank == 0:
            for (layer, expert, family, direction), stats in zip(keys, packed.cpu().tolist()):
                if stats[2][0][0]:
                    target[family, direction]["tensor_points"].append({
                        "layer": layer, "expert": None if expert < 0 else expert, "moments": stats})


class SFTProbe(OperatorProbe):
    """Observe only replays on the BF16 training operands."""

    def __init__(self, *, trajectory, shadow=True, **options):
        options.update(track_points=True, with_nonzero=True, band_directions=DIRECTIONS)
        super().__init__(**options)
        self.trajectory = trajectory
        self.replays = {name: TensorReplay(**options) for name in CANDIDATES
                        if trajectory == "bf16" and shadow}

    @torch.no_grad()
    def observe(self, name, direction, lhs, rhs, candidate, scheme, backend):
        if not self.replays:
            return
        if scheme != "bf16":
            raise RuntimeError("Common-input replay requires an actual BF16 training GEMM")
        info = self.select_call(name, direction, lhs, candidate)
        if info is None:
            return
        index = coordinate_indices(self.seed, name, direction, candidate.shape, self.limit, self.device)
        reference = candidate.reshape(-1)
        if index is not None:
            reference = reference.index_select(0, index)
        inputs = {"lhs": lhs, "rhs": rhs}
        indices = {side: coordinate_indices(self.seed, name, f"{direction}/{side}", tensor.shape,
                                            self.limit, self.device) for side, tensor in inputs.items()}
        references = {side: sampled_matrix(tensor, indices[side]) for side, tensor in inputs.items()}
        layer, expert, family = info
        point_key = layer, -1 if expert is None else expert, family, direction
        for fmt, observer in self.replays.items():
            moments = {}
            def observe_operand(side, main, residual):
                values = sampled_matrix(main, indices[side])
                if residual is not None:
                    values = values + sampled_matrix(residual, indices[side])
                moments[side] = tensor_moments(references[side], values)

            estimate = gemm(lhs, rhs, fmt, lhs_is_dy=direction != "fwd", backend=backend,
                            observe_operand=observe_operand).reshape(-1)
            if index is not None:
                estimate = estimate.index_select(0, index)
            observer.tensor_points[point_key] = torch.stack(
                (moments["lhs"], moments["rhs"], tensor_moments(reference, estimate)))
            vector = paired_vector(reference, estimate, bands=direction in self.band_directions, with_nonzero=True)
            observer.record_vector(info, direction, vector, candidate.numel())
            del estimate

    def finish(self):
        if self.finished:
            raise RuntimeError("probe was already finished")
        self.finished = True
        return [], {fmt: observer.finish() for fmt, observer in self.replays.items()}


def write_shadow(output, step, by_scheme):
    for scheme, rows in by_scheme.items():
        write_step(Path(output) / "shadow" / scheme, step, rows,
                   metadata={"scheme": scheme, "trajectory": "bf16", "microbatch": 0,
                             "band_directions": list(DIRECTIONS), "tensor_moments_version": 1})


def prune_shadow(output, resume_step):
    for scheme in CANDIDATES:
        prune_after(Path(output) / "shadow" / scheme, resume_step)


def report_shadow(run, spec, bound, tables):
    from diagnostic_report import report_shadow as write_report
    return write_report(run, spec, bound, tables)
