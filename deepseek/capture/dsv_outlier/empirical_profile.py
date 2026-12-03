"""Mergeable signed finite-value frequencies without storing samples."""
import numpy as np


class EmpiricalProfile:
    """Count native BF16/FP16 exactly; cap other supports reproducibly.

    High-cardinality FP32/FP64 uses fixed signed log-magnitude cells, with
    8 equal-width significand intervals per binary octave. Exact observed
    min/max are preserved, including rare extrema.
    Each remaining cell is represented by its magnitude lower edge. Moving
    an interior value to that representative changes its magnitude by at
    most 1/9 relative to that value, with a smaller bound in higher cells.
    """
    def __init__(self, dtype=None, exact_limit=4096):
        self.dtype = str(dtype or '').lower().removeprefix('torch.')
        self.exact_limit = exact_limit
        self.small = {}
        self.native = None
        self.cells = None
        self.zero = 0
        self.low = self.high = None
        self.n_low = self.n_high = 0

    @staticmethod
    def _cell_ids(values):
        mag, exponent = np.frexp(np.abs(values))
        # For IEEE float64, 2**-1074 through just below 2**1024 (inclusive).
        return ((exponent.astype(np.int32) + 1073) * 8 +
                (mag * 16).astype(np.int32) - 8 + np.signbit(values).astype(np.int32) * 16784)

    def _compress(self, values, weights=None):
        if not len(values):
            return
        lo, hi = float(values.min()), float(values.max())
        for attr, val, cmp in (('low', lo, min), ('high', hi, max)):
            prev = getattr(self, attr)
            if prev is None or cmp(prev, val) == val:
                mask = values == val
                count = int(weights[mask].sum()) if weights is not None else int(np.count_nonzero(mask))
                if prev == val:
                    count += getattr(self, 'n_' + attr)
                setattr(self, attr, val)
                setattr(self, 'n_' + attr, count)
        nonzero = values != 0
        if weights is None:
            self.zero += len(values) - int(nonzero.sum())
            ids = self._cell_ids(values[nonzero])
            freq = np.bincount(ids)
            self.cells[:len(freq)] += freq
        else:
            self.zero += int(weights[~nonzero].sum())
            np.add.at(self.cells, self._cell_ids(values[nonzero]), weights[nonzero])

    def add(self, values):
        """Consume one finite-only NumPy vector, preserving native precision."""
        if not len(values):
            return
        native = self.dtype in ('bfloat16', 'float16') or (not self.dtype and values.dtype == np.float16)
        if native:
            if self.native is None:
                self.native = np.zeros(65536, dtype=np.int64)
            if self.dtype == 'bfloat16':
                # Tensor reader widens the underlying BF16 values exactly.
                codes = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) >> 16
            else:
                codes = np.ascontiguousarray(values, dtype=np.float16).view(np.uint16)
            freq = np.bincount(codes.astype(np.intp))
            self.native[:len(freq)] += freq
            return
        if self.cells is not None:
            self._compress(values)
            return
        unique, counts = np.unique(values, return_counts=True)
        if len(unique) <= self.exact_limit:
            for val, n in zip(unique, counts):
                key = float(val)
                self.small[key] = self.small.get(key, 0) + int(n)
            if len(self.small) <= self.exact_limit:
                return
            # This chunk was already merged; migrate the accumulated entries once.
            unique = np.fromiter(self.small.keys(), dtype=np.float64)
            counts = np.fromiter(self.small.values(), dtype=np.int64)
        else:
            # The current chunk already exceeds our exact limit independently.
            # Fold prior entries and this chunk, then bypass sorting future chunks.
            self.cells = np.zeros(33568, dtype=np.int64)
            self._compress(np.fromiter(self.small.keys(), dtype=np.float64),
                           np.fromiter(self.small.values(), dtype=np.int64))
        self.small.clear()
        if self.cells is None:
            self.cells = np.zeros(33568, dtype=np.int64)
        self._compress(unique, counts)

    def result(self):
        if self.native is not None:
            freq = self.native.copy()
            freq[0] += freq[32768]
            freq[32768] = 0
            ids = np.flatnonzero(freq)
            if self.dtype == 'bfloat16':
                values = (ids.astype(np.uint32) << 16).view(np.float32)
            else:
                values = ids.astype(np.uint16).view(np.float16)
            order = np.argsort(values)
            return dict(mode='exact', method='native_16bit_frequencies',
                        values=values[order].tolist(), counts=freq[ids][order].tolist())
        if self.cells is None:
            vals = sorted(self.small)
            return dict(mode='exact', method='distinct_value_frequencies',
                        values=[0. if x == 0 else x for x in vals], counts=[self.small[x] for x in vals])
        cells = self.cells.copy()
        freq = {}
        if self.zero:
            freq[0.] = self.zero
        for x, n in ((self.low, self.n_low), (self.high, self.n_high)):
            if x != 0:
                cells[int(self._cell_ids(np.asarray([x]))[0])] -= n
                freq[x] = n
        ids = np.flatnonzero(cells)
        local = ids % 16784
        # ldexp handles even the smallest float64 subnormal. Each occupied
        # subnormal cell lower edge is representable, because coarse cells
        # narrower than one subnormal ulp only have representable lower edges.
        magnitude = np.ldexp(1. + (local % 8) / 8., local // 8 - 1074)
        reps = np.where(ids >= 16784, -magnitude, magnitude)
        # A truncated representative in the cell nearest zero could lie outside
        # an entirely positive/negative observed range. Clamp to retain support bounds.
        reps = np.clip(reps, np.nextafter(self.low, self.high), np.nextafter(self.high, self.low))
        for x, n in zip(reps, cells[ids]):
            key = float(x)
            freq[key] = freq.get(key, 0) + int(n)
        vals = sorted(freq)
        return dict(mode='approx', method='signed_binary_octaves_8_lower_edges_plus_extrema',
                    values=vals, counts=[freq[x] for x in vals], max_relative_value_error=1/9)
