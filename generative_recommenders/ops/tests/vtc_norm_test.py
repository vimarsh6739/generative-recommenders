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
            for got, want in zip(actual, expected, strict=True):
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
