"""Bounded, same-operand BF16 reference observations for one training microbatch."""
from functools import lru_cache
import re

import torch
import torch.distributed as dist

from .stats import (BAND_EDGES, STAT_COLUMNS, coordinate_indices, merge_vectors,
                              paired_vector, raw_from_vector, TENSOR_COLUMNS, tensor_vector,
                              tensor_raw_from_vector)
from .detail import group_key, validate_details
from .store import OperatorRows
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
                 detail_groups=None, tensor_chunk_elements=262144):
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
        self.vectors = torch.zeros((len(SLOTS), len(BANDS), len(STAT_COLUMNS)),
                                   device=self.device, dtype=torch.float64)
        self.coverage = [[0, 0] for _ in SLOTS]
        self.detail_groups = list(detail_groups or ())
        self.detail_index = {group_key(g): i for i, g in enumerate(self.detail_groups)}
        if len(self.detail_index) != len(self.detail_groups):
            raise ValueError("duplicate detailed operator group")
        self.tensor_chunk_elements = tensor_chunk_elements
        # Fixed group indexes keep collectives aligned even if expert activity differs by rank.
        self.tensor_vectors = torch.zeros((len(self.detail_groups), len(TENSOR_COLUMNS) + 2),
                                          device=self.device, dtype=torch.float64)
        self.dw_vectors = torch.zeros((len(self.detail_groups), len(BANDS), 3),
                                      device=self.device, dtype=torch.float64)
        self.finished = False

    def capture(self):
        if self.finished:
            raise RuntimeError("cannot reuse a finished probe")
        return observe_linear_gemms(self)

    @torch.no_grad()
    def observe(self, name, direction, lhs, rhs, candidate, scheme, backend):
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
        # Use the same shape and strides for the reference as a complete BF16
        # forward would use. Replaying isolated scalar dot products can change
        # the accumulation kernel and report an artificial baseline error.
        reference = candidate if scheme == "bf16" else gemm(lhs, rhs, "bf16", backend=backend)
        self.record_pair(name, direction, reference, candidate)

    @torch.no_grad()
    def record_pair(self, name, direction, reference, candidate):
        """Shared own-trajectory/shadow path. Full geometry precedes coordinate sampling."""
        layer, expert, family = _module_path(name)
        detail = None
        if self.detail_groups:
            detail = self.detail_index[layer, expert, family, direction]
            vector = tensor_vector(reference, candidate, chunk_elements=self.tensor_chunk_elements)
            self.tensor_vectors[detail, :len(TENSOR_COLUMNS)] = vector
            self.tensor_vectors[detail, -2:] = self.tensor_vectors.new_tensor(candidate.shape)
        index = coordinate_indices(self.seed, name, direction, candidate.shape, self.limit, self.device)
        ref, est = reference.reshape(-1), candidate.reshape(-1)
        if index is not None:
            ref = ref.index_select(0, index)
            est = est.index_select(0, index)
        del reference
        slot = SLOT_INDEX[family, direction]
        batch = paired_vector(ref, est, bands=(direction != "wgrad" or detail is not None))
        self.vectors[slot] = merge_vectors(self.vectors[slot], batch)
        self.coverage[slot][0] += 1
        self.coverage[slot][1] += candidate.numel()
        if detail is not None and direction == "wgrad":
            columns = [STAT_COLUMNS.index(k) for k in ("n", "error_sum", "nonfinite_count")]
            self.dw_vectors[detail] = batch[:, columns]

    def finish(self):
        if self.finished:
            raise RuntimeError("probe was already finished")
        self.finished = True
        # One fixed-shape collective per sample. Ranks that routed no tokens to
        # a given expert contribute zeros in its family slot. Gather rather than
        # summing means so centered moments can be pooled across ranks correctly.
        local = torch.cat((self.vectors.flatten(), self.vectors.new_tensor(self.coverage).flatten(),
                           self.tensor_vectors.flatten(), self.dw_vectors.flatten()))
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
        coverage_end = cut + len(SLOTS) * 2
        coverage = gathered[:, cut:coverage_end].reshape(world, len(SLOTS), 2).sum(0)
        # Validate on every rank: a nonfinite probe should raise everywhere
        # instead of leaving the remaining workers blocked in the next collective.
        rows = []
        for slot, (family, direction) in enumerate(SLOTS):
            calls, population = (int(v) for v in coverage[slot].tolist())
            for band, vector in zip(BANDS if direction != "wgrad" else BANDS[:1], merged[slot]):
                raw = raw_from_vector(vector)
                if self.rank == 0 and (band == "all" or raw["n"]):
                    rows.append({"module": family, "operation": direction, "band": band,
                                 "calls": calls, "population": population, "raw": raw})
        tensor_rows, dw_rows = [], []
        if self.detail_groups:
            tensor_end = coverage_end + self.tensor_vectors.numel()
            tensor_frames = gathered[:, coverage_end:tensor_end].reshape(world, *self.tensor_vectors.shape)
            dw_frames = gathered[:, tensor_end:].reshape(world, *self.dw_vectors.shape)
            if dw_frames[..., 2].sum().item():
                raise FloatingPointError("nonfinite detailed dW observation")
            for i, group in enumerate(self.detail_groups):
                calls = population = 0
                for rank in range(world):
                    frame = tensor_frames[rank, i]
                    raw = tensor_raw_from_vector(frame[:len(TENSOR_COLUMNS)])
                    shape = [int(v) for v in frame[-2:].tolist()] if raw["n"] else None
                    calls += int(raw["n"] > 0)
                    population += raw["n"]
                    tensor_rows.append({**group, "rank": rank, "microbatch": 0, "shape": shape, "raw": raw})
                if group["operation"] == "wgrad":
                    pooled = dw_frames[:, i].sum(0)
                    for band, vector in zip(BANDS, pooled):
                        dw_rows.append({**group, "band": band, "n": int(vector[0]),
                                        "error_sum": float(vector[1]), "calls": calls,
                                        "population": population})
            # Validate on every rank before any worker can enter the next collective.
            validate_details(dw_rows, tensor_rows)
        return OperatorRows(rows, dw_rows=dw_rows if self.rank == 0 else (),
                            tensor_rows=tensor_rows if self.rank == 0 else ())


class ReplayProbe(OperatorProbe):
    """Use one BF16 pass and sequential candidates on the same selected GEMM operands."""

    def __init__(self, *, candidates, **options):
        super().__init__(**options)
        self.replays = {fmt: OperatorProbe(**options) for fmt in candidates}

    @torch.no_grad()
    def observe(self, name, direction, lhs, rhs, candidate, scheme, backend):
        calls = len(self.seen)
        super().observe(name, direction, lhs, rhs, candidate, scheme, backend)
        if len(self.seen) == calls:
            return
        if scheme != 'bf16':
            raise ValueError('The checkpoint replay must use a BF16 model')
        for fmt, observer in self.replays.items():
            estimate = gemm(lhs, rhs, fmt, lhs_is_dy=direction != 'fwd', backend=backend)
            observer.record_pair(name, direction, candidate, estimate)
            del estimate

    def finish(self):
        by_scheme = {'bf16': super().finish()}
        for scheme, observer in self.replays.items():
            by_scheme[scheme] = observer.finish()
        return by_scheme
