"""Check the two public callers of the same jagged product kernel."""

import unittest

import torch
from generative_recommenders.ops.triton import triton_jagged as ops


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class BmmTest(unittest.TestCase):
    def check_product(self, mode, dtype, k=35):
        torch.manual_seed(47)
        sizes = [73, 0, 131, 17]
        offsets = torch.tensor([0, *sizes], device="cuda").cumsum(0)
        x = torch.randn(sum(sizes), k, dtype=dtype, device="cuda", requires_grad=True)
        w = (
            torch.randn(len(sizes), 47, k, dtype=dtype, device="cuda")
            .transpose(1, 2)
            .requires_grad_()
        )
        n_bias = sum(sizes) if mode == "element" else len(sizes)
        bias = torch.randn(n_bias, 47, dtype=dtype, device="cuda", requires_grad=True)
        if mode == "none":
            actual = ops.triton_jagged_dense_bmm(max(sizes), offsets, x, w)
            inputs = (x, w)
        else:
            actual = ops.triton_jagged_dense_bmm_add(
                max(sizes), offsets, x, w, bias, mode == "element"
            )
            inputs = (x, w, bias)
        expected = torch.cat(
            [a @ b for a, b in zip(x.double().split(sizes), w.double(), strict=True)]
        )
        if mode == "broadcast":
            expected = expected + bias.double().repeat_interleave(offsets.diff(), dim=0)
        if mode == "element":
            expected = expected + bias.double()

        def check(actual, expected):
            err = (actual.double() - expected.double()).norm()
            scale = expected.double().norm().clamp_min(1e-12)
            limit = {torch.float32: 1e-5, torch.float16: 0.002, torch.bfloat16: 0.008}[
                dtype
            ]
            self.assertLessEqual(float(err / scale), limit)

        check(actual, expected)
        for dy in (
            torch.randn_like(actual),
            torch.zeros_like(actual),
            torch.randn_like(actual.t()).contiguous().t(),
        ):
            original = dy.clone()
            got = torch.autograd.grad(actual, inputs, dy, retain_graph=True)
            want = torch.autograd.grad(expected, inputs, dy.double(), retain_graph=True)
            live = [t for t in got if t.numel()]
            pointers = {t.untyped_storage().data_ptr() for t in live}
            self.assertEqual(len(pointers), len(live))
            for grad, ref, value in zip(got, want, inputs, strict=True):
                self.assertEqual(grad.dtype, value.dtype)
                check(grad, ref)
            torch.testing.assert_close(dy, original, rtol=0, atol=0)

    def test_broadcast(self):
        self.check_product("broadcast", torch.float32)
        self.check_product("broadcast", torch.float16)

    def test_no_bias(self):
        self.check_product("none", torch.float32)
        self.check_product("none", torch.bfloat16)

    def test_elementwise(self):
        self.check_product("element", torch.bfloat16)

    def test_zero_width(self):
        self.check_product("broadcast", torch.float32, k=0)

    def test_narrow_tile_cancellation(self):
        # The first two rows share a tile. Rounding their partial to the
        # input dtype loses the unit before a later tile cancels the scale.
        lengths = [73, 0, 131, 17]
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        for dtype, scale in ((torch.bfloat16, 256), (torch.float16, 2048)):
            for k in (35, 0):
                x, w, b = inputs = [
                    torch.ones(shape, device="cuda", dtype=dtype, requires_grad=True)
                    for shape in ((sum(lengths), k), (4, k, 47), (4, 47))
                ]
                y = ops.triton_jagged_dense_bmm_add(max(lengths), offsets, x, w, b)
                seed = torch.zeros_like(y)
                seed[0, 0], seed[1, 0], seed[72, 0] = scale, 1, -scale
                original = seed.clone()
                xx, ww, bb = oracle = [
                    t.detach().double().requires_grad_() for t in inputs
                ]
                ref = torch.cat(
                    [
                        v @ m + bias
                        for v, m, bias in zip(xx.split(lengths), ww, bb, strict=True)
                    ]
                )
                got = torch.autograd.grad(y, inputs, seed)
                expected = torch.autograd.grad(ref, oracle, seed.double())
                for actual, truth in zip((y, *got), (ref, *expected), strict=True):
                    torch.testing.assert_close(actual.double(), truth, rtol=0, atol=0)
                torch.testing.assert_close(seed, original, rtol=0, atol=0)

    def test_wide_sparse_grid(self):
        # The upstream storage test uses this grid with random dense lengths.
        # Keep both end sequences so the oracle fits on smaller GPUs. Saving
        # a copy of every reduction tile in reverse would take 390 GiB here.
        torch.manual_seed(41)
        batch, maximum, width = 130, 32768, 512
        lengths = [maximum] + [0] * (batch - 2) + [17]
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        x, w, b = (
            torch.randn(shape, device="cuda", requires_grad=True)
            for shape in (
                (sum(lengths), width),
                (batch, width, width),
                (batch, width),
            )
        )
        got = ops.triton_jagged_dense_bmm_add(maximum, offsets, x, w, b)
        dy = torch.randn_like(got)
        inputs = (x, w, b)
        grads = torch.autograd.grad(got, inputs, dy)
        a, weight, bias = oracle_inputs = [
            t.detach().double().requires_grad_() for t in inputs
        ]
        ref = torch.cat(
            [
                a[:maximum] @ weight[0] + bias[0],
                a[maximum:] @ weight[-1] + bias[-1],
            ]
        )
        expected = torch.autograd.grad(ref, oracle_inputs, dy.double())
        for value, truth in zip((got, *grads), (ref, *expected), strict=True):
            diff = value.detach().double() - truth.detach()
            self.assertLess(float(diff.norm() / truth.detach().norm()), 1e-5)
            self.assertLess(
                float(diff.abs().max() / truth.detach().abs().max()), 3e-5
            )
        for grad in grads[1:]:
            self.assertEqual(torch.count_nonzero(grad[1:-1]).item(), 0)
