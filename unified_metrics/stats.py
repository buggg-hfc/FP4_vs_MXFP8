"""Pooled GEMM metrics on the BF16 output grid. Arrays stay on the selected device.

States contain sums, centered moments and projection residual energies. They can
be merged across slices, ranks and steps without averaging ratios or rates.
"""
import math
import numpy as np


BAND_LABELS = ("0%-10%", "10%-30%", "30%-70%", "70%-100%")
_SIGNS = ("same_direction_shrink", "same_direction_equal", "same_direction_expand",
          "zeroed", "sign_flip")
METRIC_KEYS = ("ulp_geomean", "relative_mae", "mae", "variance_retention", "alpha",
               "orthogonal_relative_l2", "sign_flip_rate", "zeroed_rate",
               "same_direction_expand_rate", "same_direction_shrink_rate",
               "same_direction_equal_rate")
_COUNTS = ("total_count", "paired_finite_count", "ref_nonzero_count", "ulp_zero_count",
           *(name + "_count" for name in _SIGNS))
_ADDITIVE = (*_COUNTS, "abs_sum", "relative_abs_sum", "positive_ulp_log_sum")
_CENTERED = ("ref_mean", "est_mean", "ref_m2", "est_m2")
_FIELDS = (*_ADDITIVE, *_CENTERED, "ref_energy", "projection", "orthogonal_energy")
_INF_CODE = 0x7f80


def _is_tensor(x):
    return hasattr(x, "detach") and hasattr(x, "device")


def round_bf16(x):
    """Round FP32 to BF16, ties to even; return the rounded values in FP32."""
    if _is_tensor(x):
        import torch
        return x.detach().to(torch.float32).to(torch.bfloat16).float()
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    odd = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7fff) + odd) & np.uint32(0xffff0000)
    # NaNs with only a discarded payload must not be rounded to infinity/zero.
    is_nan = (bits & np.uint32(0x7fffffff)) > np.uint32(0x7f800000)
    nan_bits = (bits | np.uint32(0x00400000)) & np.uint32(0xffff0000)
    return np.where(is_nan, nan_bits, rounded).view(np.float32)


def empty_state():
    return {name: 0 if name in _COUNTS else 0.0 for name in _FIELDS}


def merge_states(a, b):
    """Return the statistics of the disjoint union of two state populations."""
    out = {key: a[key] + b[key] for key in _ADDITIVE}
    na, nb = a["paired_finite_count"], b["paired_finite_count"]
    n = na + nb
    for side in ("ref", "est"):
        mean, m2 = side + "_mean", side + "_m2"
        shift = b[mean] - a[mean]
        if not na or not nb:
            out[mean] = a[mean] if na else b[mean]
        else:
            out[mean] = math.fsum((a[mean] * (na / n), b[mean] * (nb / n)))
        out[m2] = a[m2] + b[m2] + (shift * shift * (na / n) * nb if n else 0.0)
    # For each group q = slope * r + orth. Fitting one slope to the union
    # adds the between-group slope variation to the two residual energies.
    wa, wb = a["ref_energy"], b["ref_energy"]
    energy = wa + wb
    if not wa or not wb:
        slope = a["projection"] if wa else b["projection"]
        between = 0.0
    else:
        change = b["projection"] - a["projection"]
        slope = math.fsum((a["projection"] * wa, b["projection"] * wb)) / energy
        between = change * change * (wa / energy) * wb
    out.update(ref_energy=energy, projection=slope,
               orthogonal_energy=a["orthogonal_energy"] + b["orthogonal_energy"] + between)
    return out


def finalize(state):
    """Convert one (possibly merged) state into counts and the report's metrics."""
    n, nz = state["paired_finite_count"], state["ref_nonzero_count"]
    zeros = state["ulp_zero_count"]
    positives = n - zeros
    result = {name: state[name] for name in _COUNTS}
    result.update(nonfinite_count=state["total_count"] - n, ref_zero_count=n - nz,
                  ulp_positive_count=positives,
                  ulp_geomean=math.exp(state["positive_ulp_log_sum"] / positives) if positives else None,
                  relative_mae=state["relative_abs_sum"] / nz if nz else None,
                  mae=state["abs_sum"] / n if n else None,
                  variance_retention=state["est_m2"] / state["ref_m2"] if state["ref_m2"] else None,
                  alpha=state["projection"] if state["ref_energy"] else None,
                  orthogonal_relative_l2=(math.sqrt(state["orthogonal_energy"] / state["ref_energy"])
                                          if state["ref_energy"] else None))
    for name in _SIGNS:
        result[name + "_rate"] = state[name + "_count"] / nz if nz else None
    return result


def flat_chunk(array, start, stop):
    """Row-major logical coordinates, including transposed dW without a full copy."""
    if not _is_tensor(array):
        if array.flags.c_contiguous:
            return array.reshape(-1)[start:stop]
        return array.flat[start:stop]
    if array.is_contiguous():
        return array.view(-1)[start:stop]
    if array.ndim == 2 and array.shape[1] <= stop - start:
        width = array.shape[1]
        rows = array[start // width:(stop + width - 1) // width].reshape(-1)
        return rows[start % width:start % width + stop - start]
    import torch
    indices = torch.arange(start, stop, device=array.device)
    coords = []
    for width in reversed(array.shape):
        coords.append(indices % width)
        indices = indices // width
    return array[tuple(reversed(coords))]


class _Arrays:
    def __init__(self, inputs):
        self.device = next((x.device for x in inputs if _is_tensor(x) and x.device.type != "cpu"), None)
        if self.device is None:
            self.xp = np
        else:
            import torch
            self.xp = torch

    def prepare(self, x):
        if self.device is None:
            if _is_tensor(x):
                x = x.detach().float().numpy()
        else:
            x = self.xp.as_tensor(x, device=self.device)
        return round_bf16(x)

    def codes(self, x):
        if self.device is None:
            return ((x.view(np.uint32) >> 16) & 0x7fff).astype(np.int32)
        return (x.contiguous().view(self.xp.int32) >> 16) & 0x7fff

    def doubles(self, x):
        return x.astype(np.float64, copy=False) if self.device is None else x.double()

    def host(self, x):
        return x if self.device is None else x.cpu().numpy()


def _rank_cuts(ref, size, chunk, arrays):
    """Count the exact BF16 magnitude codes (32K bins) to find three rank cuts."""
    xp = arrays.xp
    histogram = None
    for start in range(0, size, chunk):
        r = arrays.prepare(flat_chunk(ref, start, min(start + chunk, size)))
        codes = arrays.codes(r)
        if arrays.device is not None:
            codes = codes.long()
        counts = xp.bincount(codes, minlength=32768)
        if histogram is None:
            histogram = counts
        else:
            histogram += counts
    # Infinity and NaNs cannot be ranked. Candidate values never affect the ranks.
    cumulative = arrays.host(histogram)[:_INF_CODE].cumsum()
    total = int(cumulative[-1])
    cuts = []
    for pct in (10, 30, 70):
        rank = total * pct // 100
        code = int(cumulative.searchsorted(rank, side="left"))
        before = int(cumulative[code - 1]) if code else 0
        cuts.append((code, rank - before))
    return cuts


def _band_masks(codes, cuts, offsets, xp):
    """Split tied magnitude codes by original flat index across chunk boundaries."""
    tied_ranks = {}
    earlier = codes < 0
    for code, quota in cuts:
        if code not in tied_ranks:
            tied = codes == code
            ranks = xp.cumsum(tied, 0) + offsets[code]
            tied_ranks[code] = tied, ranks
            offsets[code] = ranks[-1]
        tied, ranks = tied_ranks[code]
        prefix = (codes < code) | (tied & (ranks <= quota))
        yield prefix & ~earlier
        earlier = prefix
    yield (codes < _INF_CODE) & ~earlier


def _chunk_state(r, q, codes, total, arrays):
    state = empty_state()
    state["total_count"] = total
    size = len(r)
    if not size:
        return state
    xp = arrays.xp
    r, q = arrays.doubles(r), arrays.doubles(q)
    ar, aq = abs(r), abs(q)
    nonzero = ar != 0
    same = nonzero & (aq != 0) & ((r < 0) == (q < 0))
    error = abs(q - r)
    positive = error != 0
    # Finite BF16 pairs fit in the FP64 ULP range, even at zero/subnormals.
    exponent = (codes >> 7) - 134
    exponent = xp.maximum(exponent, -133) if arrays.device is None else exponent.clamp_min(-133)
    ulp = xp.ldexp(error, -exponent)
    log_sum = xp.log(xp.where(positive, ulp, 1.0)).sum()
    ref_mean, est_mean = r.mean(), q.mean()
    energy = (r * r).sum()
    slope = (r * q).sum() / xp.where(energy != 0, energy, 1.0)
    orth = q - slope * r
    values = (nonzero.sum(), (~positive).sum(), (same & (aq < ar)).sum(),
              (same & (aq == ar)).sum(), (same & (aq > ar)).sum(),
              (nonzero & (aq == 0)).sum(), (nonzero & (aq != 0) & ~same).sum(),
              error.sum(), xp.where(nonzero, error / xp.where(nonzero, ar, 1.0), 0.0).sum(), log_sum,
              ref_mean, est_mean, ((r - ref_mean)**2).sum(), ((q - est_mean)**2).sum(),
              energy, slope, (orth * orth).sum())
    # One device transfer for all aggregate fields; no raw tensor is saved.
    packed = arrays.host(xp.stack(values)).tolist()
    state["paired_finite_count"] = size
    for name, value in zip(_FIELDS[2:], packed):
        state[name] = int(value) if name in _COUNTS else float(value)
    return state


def summarize_pair(reference, candidate, *, dw_bands=False, chunk_elements=262144):
    """Reduce one local GEMM pair, returning serializable states by rank band.

    Rank fractions refer to each tensor's entire finite rounded reference, with
    stable ties. A pair enters a metric only when both rounded values are finite.
    Pool 'all' and like-named bands separately with merge_states.
    """
    ref = reference.detach() if _is_tensor(reference) else np.asarray(reference)
    val = candidate.detach() if _is_tensor(candidate) else np.asarray(candidate)
    if tuple(ref.shape) != tuple(val.shape):
        raise ValueError(f"pair shapes differ: {tuple(ref.shape)} vs {tuple(val.shape)}")
    if not isinstance(chunk_elements, int) or chunk_elements < 1:
        raise ValueError("chunk_elements must be a positive integer")
    arrays = _Arrays((ref, val))
    keys = ("all", *BAND_LABELS) if dw_bands else ("all",)
    states = {key: empty_state() for key in keys}
    size = math.prod(ref.shape)
    if not size:
        return states
    cuts = _rank_cuts(ref, size, chunk_elements, arrays) if dw_bands else ()
    offsets = {code: 0 for code, _ in cuts}
    for start in range(0, size, chunk_elements):
        stop = min(start + chunk_elements, size)
        r = arrays.prepare(flat_chunk(ref, start, stop))
        q = arrays.prepare(flat_chunk(val, start, stop))
        codes = arrays.codes(r)
        valid = (codes < _INF_CODE) & arrays.xp.isfinite(q)
        if dw_bands:
            for label, mask in zip(BAND_LABELS, _band_masks(codes, cuts, offsets, arrays.xp)):
                # The number of finite reference entries assigned to this band,
                # including any entries with a nonfinite candidate.
                band_total = int(mask.sum())
                keep = mask & valid
                sample = _chunk_state(r[keep], q[keep], codes[keep], band_total, arrays)
                states[label] = merge_states(states[label], sample)
        else:
            sample = _chunk_state(r[valid], q[valid], codes[valid], stop - start, arrays)
            states["all"] = merge_states(states["all"], sample)
    if dw_bands:
        for label in BAND_LABELS:
            states["all"] = merge_states(states["all"], states[label])
        states["all"]["total_count"] = size
    return states
