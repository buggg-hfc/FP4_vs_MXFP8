import unittest
from unittest.mock import patch

import torch
from quant_sim.quant_formats import bf16_residual, compute_nv_tensor_scale, quantize
from quant_sim.quant_linear import SIMULATION_SCHEMES, NV_SCHEMES, _SimulatedLinear, gemm, install_quantization


def bf(x):
    return x.bfloat16().float()


def reference(a, b, scheme, backward=False, *, native_operands=False):
    a, b = bf(a), bf(b)
    if scheme == "bf16":
        return a @ b
    ts = compute_nv_tensor_scale(a, scheme) if backward and scheme in NV_SCHEMES else False
    a0, b0 = quantize(a, scheme, 1, tensor_scale=ts), quantize(b, scheme, 0)
    if native_operands:
        a0, b0 = bf(a0), bf(b0)
    if scheme == "mxfp8_train":
        return a0 @ b0
    a1 = quantize((a.bfloat16() - a0.bfloat16()).float(), scheme, 1, tensor_scale=ts)
    b1 = quantize((b.bfloat16() - b0.bfloat16()).float(), scheme, 0)
    if native_operands:
        a1, b1 = bf(a1), bf(b1)
    return (a0 @ b0 + a0 @ b1) + a1 @ b0


class QuantTraining(unittest.TestCase):
    def test_native_fwd_dx_dw_and_bias_against_fp32_oracle(self):
        # CPU-only runner models the CUDA BF16-input/FP32-output mm overload.
        # Inspect the actual operands and out_dtype for each call before replay.
        def emulate_cuda_mm(a, b, *, out_dtype):
            self.assertEqual((a.dtype, b.dtype, out_dtype),
                             (torch.bfloat16, torch.bfloat16, torch.float32))
            return a.float() @ b.float()

        torch.manual_seed(351)
        for scheme in SIMULATION_SCHEMES:
            with self.subTest(scheme=scheme):
                x = torch.randn(15, 65).bfloat16().requires_grad_()
                w = torch.randn(17, 65, requires_grad=True)
                bias = torch.randn(17, requires_grad=True)
                dy = (torch.randn(15, 17) / 1024).bfloat16()
                with patch("quant_sim.quant_linear.torch.mm", side_effect=emulate_cuda_mm) as mm:
                    y = _SimulatedLinear.apply(x, w, bias, scheme, "native_bf16")
                    y.backward(dy)
                self.assertEqual(y.dtype, torch.bfloat16)
                self.assertEqual(mm.call_count, 3 if scheme in ("bf16", "mxfp8_train") else 9)
                for observed, expected in (
                    (y, reference(x, w.T, scheme, native_operands=True) + bf(bias)),
                    (x.grad, reference(dy, w, scheme, True, native_operands=True)),
                    (w.grad, reference(dy.T, x, scheme, True, native_operands=True)),
                    (bias.grad, dy.float().sum(0)),
                ):
                    self.assertTrue(torch.equal(observed.float(), bf(expected)))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
                         "requires CUDA with native BF16")
    def test_cuda_native_five_formats_and_empty_expert(self):
        # Compare real CUDA kernels with an independent CPU FP32 replay.
        torch.manual_seed(373)
        x = torch.randn(13, 64, device="cuda").bfloat16().requires_grad_()
        w = torch.randn(16, 64, device="cuda").bfloat16().requires_grad_()
        dy = torch.randn(13, 16, device="cuda").bfloat16()
        a, b, grad = x.detach().cpu(), w.detach().cpu(), dy.cpu()
        model = torch.nn.Module()
        model.q_proj = torch.nn.Linear(64, 16, bias=False, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            model.q_proj.weight.copy_(w)
        for scheme in SIMULATION_SCHEMES:
            with self.subTest(scheme=scheme):
                install_quantization(model, scheme, backend="native_bf16")
                model.zero_grad(set_to_none=True)
                x.grad = None
                y = model.q_proj(x)
                y.backward(dy)
                for observed, expected in (
                    (y, reference(a, b.T, scheme, native_operands=True)),
                    (x.grad, reference(grad, b, scheme, True, native_operands=True)),
                    (model.q_proj.weight.grad, reference(grad.T, a, scheme, True, native_operands=True)),
                ):
                    self.assertEqual(observed.dtype, torch.bfloat16)
                    torch.testing.assert_close(observed.detach().cpu().float(), bf(expected),
                                               rtol=0.008, atol=3e-5)
                empty = x.detach()[:0].requires_grad_()
                model.q_proj(empty).sum().backward()
                self.assertEqual(empty.grad.shape, empty.shape)

    def test_roles_and_boundaries(self):
        for scheme in SIMULATION_SCHEMES:
            with self.subTest(scheme=scheme):
                torch.manual_seed(91)
                x = torch.randn(7, 65, requires_grad=True)
                w = torch.randn(17, 65, requires_grad=True)
                dy = torch.randn(7, 17) / 1024
                y = _SimulatedLinear.apply(x, w, None, scheme)
                y.backward(dy)
                for observed, expected in ((y, reference(x, w.T, scheme)),
                                           (x.grad, reference(dy, w, scheme, True)),
                                           (w.grad, reference(dy.T, x, scheme, True))):
                    self.assertTrue(torch.equal(observed, bf(expected)))

    def test_dy_scale_identity(self):
        for scheme in sorted(NV_SCHEMES):
            with self.subTest(scheme=scheme):
                a, b = bf(torch.randn(8, 48)), bf(torch.randn(48, 20))
                with patch("quant_sim.quant_linear.quantize", wraps=quantize) as q:
                    gemm(a, b, scheme, lhs_is_dy=True)
                    scales = [call.kwargs["tensor_scale"] for call in q.call_args_list if "tensor_scale" in call.kwargs]
                    self.assertEqual(len(scales), 2)
                    self.assertIs(scales[0], scales[1])
                with patch("quant_sim.quant_linear.compute_nv_tensor_scale", wraps=compute_nv_tensor_scale) as s:
                    gemm(a, b, scheme)
                    s.assert_not_called()
