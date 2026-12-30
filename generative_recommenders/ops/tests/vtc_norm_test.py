"""Check the normalization API and the saved output contract."""

import unittest
import torch
from generative_recommenders.ops.triton import triton_layer_norm as ops


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class NormTest(unittest.TestCase):
    def check_case(
        self,
        name,
        dtype,
        *,
        rows=137,
        width=93,
        padded=False,
        affine_dtype=torch.float32,
    ):
        torch.manual_seed(81)
        eps = 1.0e-5
        x = torch.randn(rows, width + int(padded), device="cuda", dtype=dtype)[
            :, :width
        ].requires_grad_()
        tensors = [x]
        if name != "plain":
            tensors.append(
                torch.randn(
                    width, device="cuda", dtype=affine_dtype, requires_grad=True
                )
            )
            if name not in ("rms", "silu"):
                tensors.append(torch.randn_like(tensors[1], requires_grad=True))
        saved = [t.detach().clone() for t in tensors]
        oracle = [t.detach().double().requires_grad_() for t in tensors]
        if name in ("rms", "silu"):
            ref = (
                oracle[0]
                * torch.rsqrt(oracle[0].square().mean(-1, keepdim=True) + eps)
                * oracle[1]
            )
            if name == "silu":
                ref = torch.nn.functional.silu(ref)
        else:
            ref = torch.nn.functional.layer_norm(
                oracle[0], (width,), *oracle[1:], eps=eps
            )
            if name in ("swish", "traceable"):
                ref = oracle[0] * torch.sigmoid(ref)

        def check(actual, expected):
            v = actual.detach().double()
            delta = (v - expected.detach()).norm()
            scale = expected.detach().norm().clamp_min(1e-15)
            tol = {torch.float32: 1e-5, torch.float16: 0.002, torch.bfloat16: 0.008}[
                dtype
            ]
            self.assertLessEqual(float(delta / scale), tol)

        if name == "plain":
            out = ops.triton_layer_norm(x, None, None, eps)
        elif name in ("swish", "traceable"):
            fn = (
                ops.triton_swish_layer_norm
                if name == "swish"
                else ops.triton_traceable_swish_layer_norm
            )
            out = fn(x, [width], *tensors[1:], eps)
        elif name in ("rms", "silu"):
            out = ops.triton_rms_norm(x, tensors[1], eps, name == "silu")
        else:
            out = ops.triton_layer_norm(*tensors, eps)
        check(out, ref)
        saved_outputs = out.grad_fn.saved_tensors
        clones = [t.detach().clone() for t in saved_outputs]
        for seed in [
            torch.randn(width, rows, device=x.device, dtype=dtype).t(),
            torch.zeros_like(out),
        ]:
            original = seed.clone()
            actual = torch.autograd.grad(out, tensors, seed, retain_graph=True)
            expected = torch.autograd.grad(
                ref, oracle, seed.double(), retain_graph=True
            )
            pointers = {t.untyped_storage().data_ptr() for t in actual if t.numel()}
            self.assertEqual(len(pointers), sum(t.numel() > 0 for t in actual))
            for got, want, src in zip(actual, expected, tensors, strict=True):
                self.assertEqual(got.dtype, src.dtype)
                check(got, want)
            torch.testing.assert_close(seed, original, rtol=0, atol=0)
            torch.testing.assert_close(saved_outputs, tuple(clones), rtol=0, atol=0)
            torch.testing.assert_close(tensors, saved, rtol=0, atol=0)

    def test_plain(self):
        self.check_case("plain", torch.float32)
        self.check_case("plain", torch.bfloat16, padded=True)
        self.check_case("plain", torch.float32, rows=0)

    def test_call_order(self):
        # The standalone backward belongs to the first of these two calls.
        a = torch.randn(83, 93, device="cuda", requires_grad=True)
        b = torch.randn(39, 258, device="cuda")
        y = ops.triton_layer_norm(a, None, None, 1.0e-5)
        ops.triton_layer_norm(b, None, None, 1.0e-5)
        seed = torch.randn_like(y)
        ref = torch.nn.functional.layer_norm(a.double(), (93,), eps=1.0e-5)
        got = torch.autograd.grad(y, a, seed)
        expected = torch.autograd.grad(ref, a, seed.double())
        torch.testing.assert_close(got, expected)

    def test_weighted(self):
        self.check_case("weighted", torch.float32)
        self.check_case("weighted", torch.bfloat16, padded=True)
        self.check_case("weighted", torch.float32, rows=0)

    def test_long_weighted(self):
        # Exercise a partial final row tile with full and padded features.
        self.check_case("weighted", torch.float32, rows=8193, width=128)
        self.check_case("weighted", torch.bfloat16, rows=4097, width=193, padded=True)
        self.check_case("weighted", torch.float16, rows=4096, width=37)
        self.check_case(
            "weighted", torch.bfloat16, rows=4115, width=65, affine_dtype=torch.bfloat16
        )

    def test_swish(self):
        self.check_case("swish", torch.float32)
        self.check_case("swish", torch.bfloat16, affine_dtype=torch.bfloat16)
        self.check_case("traceable", torch.float16)

    def test_swish_short_reduction(self):
        # Upstream traces a 37 x 48 Swish loss with increasing cotangents.
        # The same eager pullback must also be consistent across launches.
        torch.manual_seed(1)
        x, w, b = args = [
            torch.randn(*shape, device="cuda", requires_grad=True)
            for shape in ((37, 48), (48,), (48,))
        ]
        y = ops.triton_traceable_swish_layer_norm(x, [48], w, b, 1e-5)
        dy = torch.arange(y.numel(), device=y.device, dtype=y.dtype).view_as(y)
        oracle = x.double() * torch.sigmoid(
            torch.nn.functional.layer_norm(
                x.double(), (48,), w.double(), b.double(), 1e-5
            )
        )
        expected = torch.autograd.grad(oracle, args, dy.double())
        first = torch.autograd.grad(y, args, dy, retain_graph=True)
        for got, ref in zip(first, expected, strict=True):
            self.assertLess(float((got - ref).norm() / ref.norm()), 1e-5)
        for _ in range(9):
            torch.testing.assert_close(
                torch.autograd.grad(y, args, dy, retain_graph=True), first
            )

    def test_unit_scale_partial_sums(self):
        torch.manual_seed(0)
        x = torch.randn(1000, 256, device="cuda")
        w = (torch.rand(256, device="cuda") + 0.5).requires_grad_()
        b = torch.randn(256, device="cuda")
        dy = torch.randn_like(x)

        def grad(a):
            y = ops.triton_layer_norm(a, w, b, 1e-6)
            return torch.autograd.grad(y, w, dy)[0]

        actual = grad(x)
        torch.testing.assert_close(actual, grad(x.t().contiguous().t()))
        ref = torch.nn.functional.layer_norm(
            x.double(), (256,), w.double(), b.double(), 1e-6
        )
        (dw,) = torch.autograd.grad(ref, w, dy.double())
        torch.testing.assert_close(actual, dw)

    def test_many_affine_partials(self):
        torch.manual_seed(42)
        x = torch.randn(8440, 36, dtype=torch.bfloat16, device="cuda")
        w, b = [
            torch.empty(36, device="cuda").uniform_(-1, 1).requires_grad_()
            for _ in range(2)
        ]
        out = ops.triton_layer_norm(x, w, b, 1e-6)
        ref = torch.nn.functional.layer_norm(
            x.double(), (36,), w.double(), b.double(), 1e-6
        )
        for _ in range(8):
            dy = torch.randn_like(out) * 0.05
            expected = torch.autograd.grad(ref, (w, b), dy.double(), retain_graph=True)
            actual = torch.autograd.grad(out, (w, b), dy, retain_graph=True)
            torch.testing.assert_close(actual, expected)

    def test_rms(self):
        self.check_case("rms", torch.float32)
        self.check_case("rms", torch.bfloat16, padded=True)
        self.check_case("rms", torch.float32, rows=0)

    def test_silu(self):
        self.check_case("silu", torch.float32)
        self.check_case("silu", torch.float16)
        self.check_case("silu", torch.bfloat16, affine_dtype=torch.bfloat16)
