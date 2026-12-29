"""The ordinary SwiGLU primal has no upstream handwritten pullback."""

import unittest

import torch
from generative_recommenders.ops.triton import triton_swiglu as swi


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SwiGLUTest(unittest.TestCase):
    def test_training(self):
        torch.manual_seed(223)
        torch.backends.cuda.matmul.allow_tf32 = False
        for m, n, k, dtype, active in (
            (71, 95, 79, torch.float32, (True, True, True)),
            (33, 35, 64, torch.bfloat16, (True, True, True)),
            (65, 99, 61, torch.float16, (True, False, True)),
            (71, 95, 79, torch.float32, (False, True, False)),
        ):

            def rand(rows, cols):
                return torch.randn(rows, cols, device="cuda", dtype=dtype) * 0.25

            args = (rand(m, k + 3)[:, :k], rand(n, k), rand(k, n).t())
            leaves = [a.requires_grad_() for a, need in zip(args, active) if need]
            values = [
                a.detach().double().requires_grad_(need)
                for a, need in zip(args, active)
            ]
            x, gate, up = values
            ref = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
            dy = rand(n, m).t()
            reference = torch.autograd.grad(
                ref, [a for a in values if a.requires_grad], dy.double()
            )
            seen = (*args, dy)
            copies = [a.detach().clone() for a in seen]
            y = swi.triton_swiglu_fwd(*args)
            with torch.no_grad():
                torch.testing.assert_close(
                    y, swi.triton_swiglu_fwd(*args), rtol=0, atol=0
                )
            limit = {torch.float32: 1e-5, torch.bfloat16: 0.008, torch.float16: 0.002}[
                dtype
            ]
            for scale in (1, 0, -1):
                grads = torch.autograd.grad(
                    y, leaves, dy if scale == 1 else dy * scale, retain_graph=True
                )
                for got, want in zip(
                    (y, *grads), (ref, *(a * scale for a in reference)), strict=True
                ):
                    diff = got.detach().double() - want.detach()
                    self.assertLessEqual(
                        float(diff.norm()), float(limit * want.detach().norm())
                    )
                    self.assertLessEqual(
                        float(diff.abs().max()),
                        float(2 * limit * want.detach().abs().max()),
                    )
            for actual, before in zip(seen, copies, strict=True):
                torch.testing.assert_close(actual, before, rtol=0, atol=0)

    def test_empty(self):
        for m, n in ((0, 17), (13, 0)):
            args = [
                torch.randn(shape, device="cuda", requires_grad=True)
                for shape in ((m, 32), (n, 32), (n, 32))
            ]
            out = swi.triton_swiglu_fwd(*args)
            self.assertEqual(out.shape, (m, n))
            for grad in torch.autograd.grad(out.sum(), args):
                torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=0)
