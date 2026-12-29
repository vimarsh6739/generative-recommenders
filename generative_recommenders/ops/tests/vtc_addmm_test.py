"""Exercise the training API, including the legacy bias-free backward call."""

import unittest

import torch
from generative_recommenders.ops.triton import triton_addmm as generic


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AddmmTest(unittest.TestCase):
    def check_mm(self, op, dtype, vector, m=83, k=99, n=127):
        torch.manual_seed(19)
        x, w = (
            torch.randn(s, device="cuda", dtype=dtype).t().requires_grad_()
            for s in ((k, m), (n, k))
        )
        y = torch.randn(
            (n,) if vector else (m, n), device="cuda", dtype=dtype, requires_grad=True
        )
        leaves = (x, w, y)
        operand = [v.detach().double().requires_grad_() for v in leaves]
        ref = operand[0] @ operand[1] + operand[2]
        out = op.triton_addmm(y, x, w)

        def check(actual, expected):
            error = (actual.detach().double() - expected.detach()).norm()
            limit = {torch.float32: 1e-5, torch.float16: 0.002, torch.bfloat16: 0.008}[
                dtype
            ]
            self.assertLessEqual(
                float(error / expected.detach().norm().clamp_min(1e-15)), limit
            )

        check(out, ref)
        for seed in (
            torch.randn(n, m, device=x.device, dtype=dtype).t(),
            torch.zeros_like(out),
        ):
            saved = seed.clone()
            actual = torch.autograd.grad(out, leaves, seed, retain_graph=True)
            expected = torch.autograd.grad(
                ref, operand, seed.double(), retain_graph=True
            )
            legacy = op.triton_addmm_bwd(x, w, seed, vector)
            for got, indirect, want in zip(actual, legacy, expected, strict=True):
                check(got, want)
                check(indirect, want)
            torch.testing.assert_close(seed, saved, rtol=0, atol=0)

    def test_matrix(self):
        self.check_mm(generic, torch.float32, False)

    def test_vector(self):
        self.check_mm(generic, torch.bfloat16, True)

    def test_empty(self):
        self.check_mm(generic, torch.float32, True, m=0)
        self.check_mm(generic, torch.float32, True, k=0)

    def test_aot_training(self):
        from generative_recommenders.ops.triton_aot import triton_addmm as aot

        self.check_mm(aot, torch.bfloat16, True)
        self.check_mm(aot, torch.float16, False)

    def test_aot_tf32(self):
        from generative_recommenders.ops.triton_aot import triton_addmm as aot

        # The training API defaults to TF32 in the primal even when the
        # two historical torch.mm calls would use IEEE FP32 in reverse.
        torch.manual_seed(73)
        x, w, b = [
            torch.randn(s, device="cuda", requires_grad=True)
            for s in ((83, 99), (99, 127), (127,))
        ]
        out = aot.triton_addmm(b, x, w)
        original = aot._triton_aot_addmm_fwd(x, w, b, allow_tf32=True)
        torch.testing.assert_close(out, original, atol=0, rtol=0)
        dz = torch.randn_like(out)
        ref = x.double() @ w.double() + b.double()
        target = torch.autograd.grad(ref, (x, w, b), dz.double())
        got = torch.autograd.grad(out, (x, w, b), dz)
        for actual, want in zip(got, target, strict=True):
            self.assertLess(float((actual - want).norm() / want.norm()), 1e-5)

    def test_persistent(self):
        if torch.cuda.get_device_capability()[0] < 9 or not generic.TMA_AVAILABLE:
            self.skipTest("Tensor descriptors require SM90+")
        torch.manual_seed(82)
        # Exercise a partial row tile, a broadcast, and a second wave.
        for m, n, k, vector, dtype in [
            # Same shape and warp specialization, distinct TMA requirements.
            (131, 144, 80, True, torch.bfloat16),
            (131, 144, 80, False, torch.bfloat16),
            (131, 144, 80, True, torch.float32),
            (131, 144, 80, False, torch.float16),
            (1541, 320, 64, True, torch.float16),
        ]:
            x, w, bias = [
                torch.randn(shape, dtype=dtype, device="cuda")
                for shape in ((m, k), (k, n), (n,) if vector else (m, n))
            ]
            args = [v.double().requires_grad_() for v in (x, w, bias)]
            expected = args[0] @ args[1] + args[2]
            z = generic.triton_addmm_fwd_tma_persistent(
                x, w, bias, warp_specialize=False
            )
            # The omitted output receives either a borrowable contiguous
            # cotangent or a strided view that needs a compact copy.
            dz = (
                torch.randn_like(z)
                if vector
                else torch.randn(m, 2 * n, device=z.device, dtype=z.dtype)[:, ::2]
            )
            seed = dz.clone()
            target = torch.autograd.grad(expected, args, dz.double())
            actual = generic.triton_addmm_tma_bwd(x, w, bias, dz)
            torch.testing.assert_close(dz, seed, atol=0, rtol=0)
            for got, want in zip((z, *actual), (expected, *target), strict=True):
                error = (got.detach().double() - want.detach()).norm()
                self.assertLessEqual(
                    float(error / want.detach().norm()),
                    {torch.float32: 1e-5, torch.float16: 0.002, torch.bfloat16: 0.008}[
                        dtype
                    ],
                )

        # Do not allow a coincidentally small winning tile to mask reuse.
        variants = {
            (key[4], key[5])
            for key in generic._addmm_fwd_tma_persistent.cache
            if key[:4] == (131, 144, 80, False)
        }
        for vector, dtype in (
            (True, torch.bfloat16),
            (False, torch.bfloat16),
            (True, torch.float32),
            (False, torch.float16),
        ):
            self.assertIn((vector, f"{dtype},{dtype},{dtype}"), variants)
