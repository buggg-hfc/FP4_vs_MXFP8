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
    """Replay on a device with either tiled host outputs or opportunistic resident outputs.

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
        import torch
        # Dense transposed views (including dY.T in wgrad) have an underlying
        # contiguous matrix. Transfer that stride order and reorder on the GPU.
        def copy(view):
            if not view.is_contiguous() and view.T.is_contiguous():
                return view.T.to(self.device).T
            return view.contiguous().to(self.device)

        if x.dtype == torch.bfloat16:
            # Transfer the two captured bytes per element, then expand their IEEE
            # bit pattern on Volta using integer operations. No native BF16 kernel.
            words = copy(x.view(torch.int16))
            bits = words.to(torch.int32).bitwise_left_shift_(16)
            return bits.view(torch.float32).contiguous()
        return copy(x.float()).contiguous()

    def _can_reside(self, needed):
        if self.device.type == 'cpu':
            return True
        import torch
        free, total = torch.cuda.mem_get_info(self.device)
        cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        # Leave room for reductions, temporal state, cuBLAS and allocator fragmentation.
        reserve = max(512 * 1024**2, total // 4)
        return needed + reserve <= free + cached

    def _resident_parts(self, value, scheme, axis, is_dy):
        """Reconstruct GPU-resident matrices with bounded transient grouping buffers."""
        import torch
        import pq_cuda_formats as quant
        if not value.numel():
            return quant.parts(value, scheme, axis, is_dy=is_dy, profile=self.profile)
        scale = None
        if is_dy and scheme in SCHEMES[2:]:
            low, high = torch.aminmax(value)
            scale = quant.nv_scale(torch.maximum(-low, high), scheme, self.profile)
        length = value.shape[1 - axis]
        width = _grouped_width(value.shape[axis], scheme)
        size = min(length, max(1, self.budget // (48 * width)))
        def reconstruct(v):
            return quant.parts(v, scheme, axis, is_dy=is_dy, profile=self.profile, tensor_scale=scale)
        if size == length:
            return reconstruct(value)
        main = torch.empty_like(value)
        residual = torch.empty_like(value) if scheme in SCHEMES[1:] else None
        for span in _stripes(length, size):
            index = (span, slice(None)) if axis == 1 else (slice(None), span)
            m, r = reconstruct(value[index])
            main[index].copy_(m)
            if residual is not None:
                residual[index].copy_(r)
            del m, r
        return main, residual

    def _multiply(self, left, right):
        import torch
        a0, a1 = left
        b0, b1 = right
        value = torch.mm(a0, b0)
        if a1 is not None:
            value.add_(torch.mm(a0, b1))
            value.add_(torch.mm(a1, b0))
        if self.profile == 'h20-r2' and not torch.isfinite(value).all():
            raise FloatingPointError('H20-R2 GEMM produced nonfinite values')
        return value

    def try_resident_reference(self, lhs, rhs, *, cache_bytes):
        """Return a device FP32 reference if it fits the caller's remaining cache budget."""
        import torch
        import pq_cuda_formats as quant
        from pq_vendor.h20.gemm import carrier_context
        lhs, rhs = self._matrix(lhs), self._matrix(rhs)
        if lhs.shape[1] != rhs.shape[0]:
            raise ValueError('Incompatible GEMM shapes')
        output = lhs.shape[0] * rhs.shape[1]
        if 4 * output > cache_bytes or not self._can_reside(16 * (lhs.numel() + rhs.numel()) + 8 * output):
            return None

        def prepare(x):
            val = self._upload(x)
            return (val if x.dtype == torch.bfloat16 else quant.round_bf16(val)), None

        try:
            with torch.no_grad(), carrier_context(self.device):
                return self._multiply(prepare(lhs), prepare(rhs))
        except RuntimeError as err:
            if not self._is_oom(err):
                raise
        # The failed frame (and its CUDA temporaries) is released before fallback.
        return None

    def try_resident_step(self, lhs, rhs, scheme, *, lhs_is_dy=False):
        """Return sources, reconstructed parts and raw FP32 GEMM on one device, or None.

        A None result selects the existing host-backed tiled replay. The admission
        estimate includes active sources, reconstructed and effective operands,
        outputs and padded quantizer scratch. Full K is preserved throughout.
        """
        import torch
        from pq_vendor.h20.gemm import carrier_context
        if scheme not in SCHEMES:
            raise ValueError(f'Unknown low-precision format: {scheme}')
        lhs, rhs = self._matrix(lhs), self._matrix(rhs)
        m, k = lhs.shape
        kr, n = rhs.shape
        if k != kr:
            raise ValueError('Incompatible GEMM shapes')
        components = 1 if scheme == 'mxfp8_train' else 2
        padded = _grouped_width(k, scheme)
        quant_scratch = min(self.budget, max(m, n) * padded * 48) + padded * 48
        needed = (4 * (1 + components) * (m + n) * k
                  + 8 * max(m, n) * k + 16 * m * n + quant_scratch)
        if not self._can_reside(needed):
            return None

        def evaluate():
            a, b = self._upload(lhs), self._upload(rhs)
            left = self._resident_parts(a, scheme, 1, lhs_is_dy)
            right = self._resident_parts(b, scheme, 0, False)
            return a, b, left, right, self._multiply(left, right)

        try:
            with torch.no_grad(), carrier_context(self.device):
                return evaluate()
        except RuntimeError as err:
            if not self._is_oom(err):
                raise
        return None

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
            result[row, col].copy_(self._multiply(left, right))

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

    def applied_output(self, raw):
        if raw.device.type == 'cpu':
            import pq_formats
            return pq_formats.applied_output(raw)
        import torch
        import pq_cuda_formats as quant

        def evaluate():
            if not raw.numel():
                return raw.clone()
            axis = 0 if raw.stride(1) <= raw.stride(0) else 1
            width = raw.shape[1 - axis]
            size = max(1, self.budget // (24 * width))
            if size >= raw.shape[axis]:
                return quant.round_bf16(raw)
            rounded = torch.empty_like(raw)
            for span in _stripes(raw.shape[axis], size):
                index = (span, slice(None)) if axis == 0 else (slice(None), span)
                rounded[index].copy_(quant.round_bf16(raw[index]))
            return rounded

        try:
            return evaluate()
        except RuntimeError as err:
            if not self._is_oom(err):
                raise
        import pq_formats
        return pq_formats.applied_output(raw.cpu())
