import unittest
from unittest.mock import patch

import torch
from quant_sim.quant_formats import bf16_residual, compute_nv_tensor_scale, quantize
from quant_sim.quant_linear import SIMULATION_SCHEMES, NV_SCHEMES, _SimulatedLinear, gemm


def bf(x):
    return x.bfloat16().float()


def reference(a, b, scheme, backward=False):
    a, b = bf(a), bf(b)
    if scheme == "bf16":
        return a @ b
    ts = compute_nv_tensor_scale(a, scheme) if backward and scheme in NV_SCHEMES else False
    a0, b0 = quantize(a, scheme, 1, tensor_scale=ts), quantize(b, scheme, 0)
    if scheme == "mxfp8_train":
        return a0 @ b0
    a1 = quantize((a.bfloat16() - a0.bfloat16()).float(), scheme, 1, tensor_scale=ts)
    b1 = quantize((b.bfloat16() - b0.bfloat16()).float(), scheme, 0)
    return (a0 @ b0 + a0 @ b1) + a1 @ b0


class QuantTraining(unittest.TestCase):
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
