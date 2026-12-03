"""Bounded, same-operand BF16 reference observations for one training microbatch."""
from functools import lru_cache
import re

import torch
import torch.distributed as dist

from diagnostic_stats import (BAND_EDGES, STAT_COLUMNS, coordinate_indices, merge_vectors,
                              paired_vector, raw_from_vector)
from quant_sim.quant_linear import gemm, observe_linear_gemms


FAMILIES = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj")
DIRECTIONS = ("fwd", "dgrad", "wgrad")
SLOTS = tuple((family, direction) for family in FAMILIES for direction in DIRECTIONS)
SLOT_INDEX = {slot: i for i, slot in enumerate(SLOTS)}
BANDS = ("all", *(f"{low}-{high}" for low, high in zip(BAND_EDGES, BAND_EDGES[1:])))
MODULE_PATH = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.experts\.(\d+)\.(up_proj|gate_proj|down_proj))$"
)


@lru_cache(maxsize=8192)
def _module_path(name):
    match = MODULE_PATH.search(name)
    if match is None:
        return None
    layer, attention, expert, ffn = match.groups()
    return int(layer), (int(expert) if expert is not None else None), attention or ffn


class OperatorProbe:
    """Use one instance per sampled update on every rank. finish() is collective."""

    def __init__(self, *, device, step, max_elements=1024, layers=None, experts=None, sample_seed=0,
                 track_points=False, with_nonzero=False, band_directions=("fwd", "dgrad")):
        if not isinstance(max_elements, int) or max_elements <= 0:
            raise ValueError("max_elements must be a positive per-GEMM coordinate cap")
        self.device = torch.device(device)
        self.layers = None if layers is None else frozenset(layers)
        self.experts = None if experts is None else frozenset(experts)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.step = step
        # Stable across formats and sampled updates for a given module, rank
        # and shape. Changes in expert load can change the output shape.
        self.seed = f"{sample_seed}:{self.rank}"
        self.limit = max_elements
        self.seen = set()
        self.band_directions = frozenset(band_directions)
        self.with_nonzero = with_nonzero
        self.vectors = torch.zeros((len(SLOTS), len(BANDS) * (2 if with_nonzero else 1), len(STAT_COLUMNS)),
                                   device=self.device, dtype=torch.float64)
        self.coverage = [[0, 0] for _ in SLOTS]
        self.finished = False
        self.point_values = {} if track_points else None

    def capture(self):
        if self.finished:
            raise RuntimeError("cannot reuse a finished probe")
        return observe_linear_gemms(self)

    def select_call(self, name, direction, lhs, candidate):
        info = _module_path(name)
        if info is None or not candidate.numel() or not lhs.shape[1]:
            return
        layer, expert, family = info
        if self.layers is not None and layer not in self.layers:
            return
        if expert is not None and self.experts is not None and expert not in self.experts:
            return
        key = (name, direction)
        if key in self.seen:
            # Each OLMoE linear runs once per real microbatch. Reentrant
            # checkpoint backward repeats its forward before computing gradients.
            return
        self.seen.add(key)
        return info

    @torch.no_grad()
    def observe(self, name, direction, lhs, rhs, candidate, scheme, backend):
        info = self.select_call(name, direction, lhs, candidate)
        if info is None:
            return
        # Use the same shape and strides for the reference as a complete BF16
        # forward would use. Replaying isolated scalar dot products can change
        # the accumulation kernel and report an artificial baseline error.
        reference = candidate if scheme == "bf16" else gemm(lhs, rhs, "bf16", backend=backend)
        index = coordinate_indices(self.seed, name, direction, candidate.shape, self.limit, self.device)
        ref, est = reference.reshape(-1), candidate.reshape(-1)
        if index is not None:
            ref = ref.index_select(0, index)
            est = est.index_select(0, index)
        del reference
        batch = paired_vector(ref, est, bands=direction in self.band_directions, with_nonzero=self.with_nonzero)
        self.record_vector(info, direction, batch, candidate.numel())

    def record_vector(self, info, direction, batch, population):
        layer, expert, family = info
        slot = SLOT_INDEX[family, direction]
        self.vectors[slot] = merge_vectors(self.vectors[slot], batch)
        self.coverage[slot][0] += 1
        self.coverage[slot][1] += population
        if self.point_values is not None:
            # observe() deduplicates checkpoint recomputation by module and direction.
            key = (layer, -1 if expert is None else expert, family, direction)
            self.point_values[key] = batch[::len(BANDS), [0, STAT_COLUMNS.index("error_sum")]].reshape(-1)

    def _point_keys(self, world):
        if world == 1:
            keys = sorted(self.point_values)
        elif self.layers is not None and self.experts is not None:
            # The training plan is common to all ranks, including ranks with idle experts.
            keys = [(layer, expert, family, direction) for layer in sorted(self.layers)
                    for family, direction in SLOTS
                    for expert in (sorted(self.experts) if family in ("up_proj", "gate_proj", "down_proj") else [-1])]
        else:
            # The public probe API also allows unfiltered sampling.
            rank_keys = [None] * world
            dist.all_gather_object(rank_keys, list(self.point_values))
            keys = sorted(set().union(*rank_keys))
        return keys

    def _attach_points(self, rows, world):
        if self.point_values is None:
            return
        keys = self._point_keys(world)
        self._attach_extra_points(rows, keys, world)
        points = {}
        nz_points = {}
        if keys:
            zero = self.vectors.new_zeros(4 if self.with_nonzero else 2)
            values = torch.stack([self.point_values.get(key, zero) for key in keys])
            if world > 1:
                dist.all_reduce(values)
            if self.rank == 0:
                for (layer, expert, family, direction), totals in zip(keys, values.cpu().tolist()):
                    for mapping, (n, total) in zip((points, nz_points), zip(totals[::2], totals[1::2])):
                        if n:
                            mapping.setdefault((family, direction), []).append(
                                dict(layer=layer, expert=None if expert == -1 else expert, n=int(n), error_sum=total))
        for row in rows:
            if row["band"] == "all":
                key = row["module"], row["operation"]
                row["point_bias"] = points.get(key, [])
                if self.with_nonzero:
                    row["nonzero_point_bias"] = nz_points.get(key, [])

    def _attach_extra_points(self, rows, keys, world):
        """Specialized replay probes can reduce extra statistics on the same rank keys."""

    def finish(self):
        if self.finished:
            raise RuntimeError("probe was already finished")
        self.finished = True
        # One fixed-shape collective per sample. Ranks that routed no tokens to
        # a given expert contribute zeros in its family slot. Gather rather than
        # summing means so centered moments can be pooled across ranks correctly.
        local = torch.cat((self.vectors.flatten(), self.vectors.new_tensor(self.coverage).flatten()))
        world = dist.get_world_size() if dist.is_initialized() else 1
        if world > 1:
            gathered = torch.empty(world * local.numel(), dtype=local.dtype, device=self.device)
            dist.all_gather_into_tensor(gathered, local)
        else:
            gathered = local
        gathered = gathered.reshape(world, -1).cpu()
        cut = self.vectors.numel()
        tensors = gathered[:, :cut].reshape(world, *self.vectors.shape)
        merged = tensors[0]
        for other in tensors[1:]:
            merged = merge_vectors(merged, other)
        coverage = gathered[:, cut:].reshape(world, len(SLOTS), 2).sum(0)
        # Validate on every rank: a nonfinite probe should raise everywhere
        # instead of leaving the remaining workers blocked in the next collective.
        rows = []
        for slot, (family, direction) in enumerate(SLOTS):
            calls, population = (int(v) for v in coverage[slot].tolist())
            for i, band in enumerate(BANDS if direction in self.band_directions else BANDS[:1]):
                raw = raw_from_vector(merged[slot, i])
                if self.rank == 0 and (band == "all" or raw["n"]):
                    rows.append({"module": family, "operation": direction, "band": band,
                                 "calls": calls, "population": population, "raw": raw})
                    if self.with_nonzero:
                        rows[-1]["nonzero_raw"] = raw_from_vector(merged[slot, len(BANDS)+i])
        self._attach_points(rows, world)
        return rows
