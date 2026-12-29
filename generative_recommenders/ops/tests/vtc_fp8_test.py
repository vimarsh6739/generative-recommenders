"""Check the active full-precision outputs and the passive FP8 encodings."""

import unittest

import torch
from generative_recommenders.ops.triton import triton_fp8 as fp8


def compare(actual, reference):
    y = actual.detach().double()
    target = reference.detach().double()
    delta = y - target
    rel = 0.008 if actual.dtype == torch.bfloat16 else 1.0e-5
    if (
        delta.norm() > target.norm() * rel
        or delta.abs().max() > target.abs().max() * 2 * rel
    ):
        raise AssertionError(
            f"relative L2 {delta.norm() / target.norm()}, max error {delta.abs().max()}"
        )
    if not torch.isfinite(delta).all():
        raise AssertionError("Found nonfinite values")


def check_storage(codes, scale, expected):
    target = expected.detach().abs().amax(1).clamp_min(1.0e-12) / 448.0
    compare(scale, target)
    quantized = (expected.detach() / target[:, None]).float().to(torch.float8_e4m3fn)
    torch.testing.assert_close(codes.float(), quantized.float(), atol=0, rtol=0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FP8DerivativeTest(unittest.TestCase):
    def test_layer_norm(self):
        torch.manual_seed(711)
        for n, d, dtype in ((37, 93, torch.float32), (413, 64, torch.bfloat16)):
            x = torch.randn(n, d + 2, dtype=dtype, device="cuda")[:, :d]
            weight, bias = [
                torch.randn(d, device="cuda", dtype=dtype) for _ in range(2)
            ]
            inputs = [t.requires_grad_() for t in (x, weight, bias)]
            oracle = [t.detach().double().requires_grad_() for t in inputs]
            expected = torch.nn.functional.layer_norm(
                oracle[0], (d,), *oracle[1:], 1.0e-6
            )
            y, codes, scale = fp8.triton_layer_norm_fp8_quantize(*inputs, 1.0e-6)
            compare(y, expected)
            check_storage(codes, scale, expected)
            dy = torch.randn(n, 2 * d, dtype=dtype, device="cuda")[:, ::2]
            before = [t.detach().clone() for t in (*inputs, dy, y, codes, scale)]
            targets = torch.autograd.grad(expected, oracle, dy.double())
            for factor in (1.0, 0.0, 1.0):
                # The training op consumes only dY even when its passive
                # side outputs receive nonzero seeds.
                gradients = torch.autograd.grad(
                    (y, codes, scale),
                    inputs,
                    (
                        dy if factor else torch.zeros_like(dy),
                        torch.ones_like(y).to(codes.dtype),
                        torch.randn_like(scale),
                    ),
                    retain_graph=True,
                )
                for grad, ref in zip(gradients, targets, strict=True):
                    compare(grad, ref * factor)
            for a, b in zip((*inputs, dy, y, codes, scale), before, strict=True):
                torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=0)
            with torch.no_grad():
                omitted, q, s = fp8.triton_layer_norm_fp8_quantize(
                    *inputs, 1.0e-6, False
                )
                self.assertIsNone(omitted)
                check_storage(q, s, expected)
