"""Bound device memory while retaining the full contraction dimension of each FP32 GEMM."""
from __future__ import annotations

from math import ceil, isqrt
import sys

from pq_formats import PROFILES, SCHEMES


def _stripes(length, size):
    for start in range(0, length, size):
        yield slice(start, min(start + size, length))


def _grouped_width(k, scheme):
    group = {'bf16': 1, 'mxfp8_train': 32, 'hif4_thr_3mm': 64}.get(scheme, 16)
    return ((k + group - 1) // group) * group


def _limits(m, k, n, budget, bytes_per_input):
    """Bound each input stripe and the product workspace separately."""
    stripes = max(1, budget // (max(k, 1) * bytes_per_input))
    rows, cols = min(m, stripes), min(n, stripes)
    area = max(1, budget // 8)  # FP32 partial product and running total
    if rows * cols > area:
        if rows <= cols:
            rows = min(rows, isqrt(area))
            cols = min(cols, area // rows)
        else:
            cols = min(cols, isqrt(area))
            rows = min(rows, area // cols)
    return rows, cols


class CudaBackend:
    """Read CPU capture matrices and return CPU FP32 matrices for streaming statistics.

    tile_mib budgets the main working buffers, rather than imposing an allocator
    reservation. A CUDA allocation failure retries smaller non-K stripes.
    device='cpu' uses the same production tile path for numerical verification.
    """

    def __init__(self, profile='sft-v2', tile_mib=128, *, device='cuda', tile_bytes=None, carrier='fp32'):
        import torch
        if profile not in PROFILES or carrier != 'fp32':
            raise ValueError('The GPU replay needs a known numerical profile and the fp32 carrier')
        self.profile = profile
        self.device = torch.device(device)
        self.budget = tile_mib * 1024 * 1024 if tile_bytes is None else tile_bytes
        if self.device.type not in ('cpu', 'cuda') or not isinstance(self.budget, int) or self.budget < 1:
            raise ValueError('Expected cpu/cuda and a positive tile budget')

    @staticmethod
    def _matrix(x):
        import torch
        x = torch.as_tensor(x).detach()
        if x.ndim != 2 or x.device.type != 'cpu' or not x.is_floating_point():
            raise ValueError('The tiled replay expects two-dimensional floating-point CPU capture tensors')
        return x

    def _upload(self, x):
        # Decode BF16 on the host. CUDA sees only FP32 storage, even on Volta.
        return x.float().contiguous().to(self.device)

    def _is_oom(self, err):
        import torch
        return self.device.type == 'cuda' and (isinstance(err, torch.cuda.OutOfMemoryError) or
            'cuda out of memory' in str(err).lower() or 'cublas_status_alloc_failed' in str(err).lower())

    def _clear_oom(self, label, previous, new):
        import torch
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
        print(f'CUDA memory retry: {label}, tile {previous} -> {new}, full K retained',
              file=sys.stderr, flush=True)

    def _scale(self, x, scheme, is_dy):
        import torch
        import pq_cuda_formats as quant
        if not is_dy or scheme not in SCHEMES[2:]:
            return None
        peak = torch.zeros((), dtype=torch.float32, device='cpu')
        # Max and BF16 grid rounding commute for magnitudes. nv_scale rounds the
        # single maximum, including for FP32 test fixtures. No full FP32 dY copy.
        if x.numel():
            axis = 0 if x.stride(1) <= x.stride(0) else 1
            width = x.shape[1 - axis]
            # Host scan size is independent of the device tile budget.
            rows = max(1, 4 * 1024**2 // max(width, 1))
            for span in _stripes(x.shape[axis], rows):
                block = x[span] if axis == 0 else x[:, span]
                peak = torch.maximum(peak, block.float().abs().amax())
        return quant.nv_scale(peak.to(self.device), scheme, self.profile)

    def _quant(self, x, scheme, axis, is_dy, scale):
        import pq_cuda_formats as quant
        return quant.parts(self._upload(x), scheme, axis, is_dy=is_dy, profile=self.profile, tensor_scale=scale)

    def parts(self, x, scheme, axis, *, is_dy=False):
        """Return host copies of the reconstructed inputs for operand statistics."""
        import torch
        if scheme not in ('bf16', *SCHEMES) or axis not in (-2, -1, 0, 1):
            raise ValueError('Unknown operand format or K axis')
        x = self._matrix(x)
        axis %= 2
        scale = self._scale(x, scheme, is_dy)
        main = torch.empty(x.shape, dtype=torch.float32, device='cpu')
        residual = torch.empty_like(main) if scheme in SCHEMES[1:] else None
        length = x.shape[1 - axis]
        if not x.numel():
            return main, residual
        size = min(length, max(1, self.budget // (16 * _grouped_width(x.shape[axis], scheme))))

        def evaluate(span):
            index = (span, slice(None)) if axis == 1 else (slice(None), span)
            m, r = self._quant(x[index], scheme, axis, is_dy, scale)
            main[index].copy_(m)
            if r is not None:
                residual[index].copy_(r)

        pos = 0
        with torch.no_grad():
            while pos < length:
                span = slice(pos, min(pos + size, length))
                try:
                    evaluate(span)
                except RuntimeError as err:
                    if not self._is_oom(err) or size == 1:
                        raise
                else:
                    pos = span.stop
                    continue
                new = max(1, size // 2)
                self._clear_oom('quantize', size, new)
                size = new
        return main, residual

    def _matmul(self, lhs, rhs, load_left, load_right, bytes_per_input, scheme='bf16'):
        import torch
        from pq_vendor.h20.gemm import carrier_context
        m, k = lhs.shape
        k_right, n = rhs.shape
        if k != k_right:
            raise ValueError(f'Incompatible GEMM shapes {lhs.shape} @ {rhs.shape}')
        if not m or not n or not k:
            return torch.zeros((m, n), dtype=torch.float32, device='cpu')
        result = torch.empty((m, n), dtype=torch.float32, device='cpu')
        rows, cols = _limits(m, _grouped_width(k, scheme), n, self.budget, bytes_per_input)

        def write(row, col, left, right):
            a0, a1 = left
            b0, b1 = right
            total = torch.mm(a0, b0)
            if a1 is not None:
                total.add_(torch.mm(a0, b1))
                total.add_(torch.mm(a1, b0))
            if self.profile == 'h20-r2' and not torch.isfinite(total).all():
                raise FloatingPointError('H20-R2 GEMM produced nonfinite values')
            result[row, col].copy_(total)

        def evaluate():
            # Keep one operand stripe resident; choose the outer loop that
            # minimizes reloading or requantizing the opposite operand.
            row_cost = (ceil(m / rows) - 1) * n
            col_cost = (ceil(n / cols) - 1) * m
            if row_cost <= col_cost:
                for row in _stripes(m, rows):
                    left = load_left(row)
                    for col in _stripes(n, cols):
                        write(row, col, left, load_right(col))
                    del left
            else:
                for col in _stripes(n, cols):
                    right = load_right(col)
                    for row in _stripes(m, rows):
                        write(row, col, load_left(row), right)
                    del right

        with torch.no_grad(), carrier_context(self.device):
            while True:
                try:
                    evaluate()
                    return result
                except RuntimeError as err:
                    if not self._is_oom(err) or (rows, cols) == (1, 1):
                        raise
                previous = (rows, cols)
                if rows >= cols:
                    rows = max(1, rows // 2)
                else:
                    cols = max(1, cols // 2)
                self._clear_oom('GEMM', previous, (rows, cols))

    def matmul_parts(self, lhs_parts, rhs_parts):
        a, ac = lhs_parts
        b, bc = rhs_parts
        a, b = self._matrix(a), self._matrix(b)
        if (ac is None) != (bc is None):
            raise ValueError('Left and right operands require matched 1MM or 3MM components')
        if ac is not None:
            ac, bc = self._matrix(ac), self._matrix(bc)
            if a.shape != ac.shape or b.shape != bc.shape:
                raise ValueError('Residual shape differs from the main operand shape')

        def left(row):
            return self._upload(a[row]), None if ac is None else self._upload(ac[row])

        def right(col):
            return self._upload(b[:, col]), None if bc is None else self._upload(bc[:, col])

        return self._matmul(a, b, left, right, 4 if ac is None else 8)

    def quantized_gemm(self, lhs, rhs, scheme, *, lhs_is_dy=False):
        """Fuse operand reconstruction and GEMM when host operand profiles are skipped."""
        if scheme not in ('bf16', *SCHEMES):
            raise ValueError(f'Unknown scheme: {scheme}')
        a, b = self._matrix(lhs), self._matrix(rhs)
        scale = self._scale(a, scheme, lhs_is_dy)

        def left(row):
            return self._quant(a[row], scheme, 1, lhs_is_dy, scale)

        def right(col):
            return self._quant(b[:, col], scheme, 0, False, None)

        return self._matmul(a, b, left, right, 16, scheme)

    def reference_gemm(self, lhs, rhs):
        import torch
        import pq_cuda_formats as quant
        a, b = self._matrix(lhs), self._matrix(rhs)

        def prepare(x):
            val = self._upload(x)
            return (val if x.dtype == torch.bfloat16 else quant.round_bf16(val)), None

        return self._matmul(a, b, lambda row: prepare(a[row]), lambda col: prepare(b[:, col]), 4)

    @staticmethod
    def applied_output(raw):
        # Complete GEMM output is already on the host. Apply the model boundary
        # there without uploading it again; no native BF16 runs on the GPU.
        import pq_formats
        return pq_formats.applied_output(raw)
