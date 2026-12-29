"""Check the active full-precision outputs and the passive FP8 encodings."""

import unittest
from unittest.mock import patch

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

    def test_hstu_training(self):
        torch.manual_seed(923)
        for d, concat_u, concat_x in (
            (93, True, True),
            (64, True, False),
            (79, False, True),
            (64, False, False),
        ):
            n = 51
            inputs = tuple(
                torch.randn(*s, device="cuda") for s in ((n, d), (n, d), (d,), (d,))
            )
            options = dict(
                eps=1e-6,
                dropout_ratio=0.375,
                training=True,
                seed=2**41 + 11,
                silu_u=True,
                concat_u=concat_u,
                concat_x=concat_x,
                mul_u_activation_type="sigmoid",
            )
            y, q, s, *_ = fp8.triton_hstu_output_fp8_quantize_fwd(
                *inputs, save_y=True, **options
            )
            leaves = [t.double().requires_grad_() for t in inputs]
            x, u, w, b = leaves
            parts = [torch.nn.functional.layer_norm(x, (d,), w, b, 1e-6) * u.sigmoid()]
            if concat_x:
                parts.insert(0, x)
            if concat_u:
                parts.insert(0, torch.nn.functional.silu(u))
            value = torch.cat(parts, 1) * (y != 0) / 0.625
            compare(y, value)
            check_storage(q, s, value)
            dy = torch.randn(n, y.shape[1] * 2, device="cuda")[:, ::2]
            expected = torch.autograd.grad(value, leaves, dy.double())
            seen = (*inputs, y, q, s, dy)
            snapshots = [t.clone() for t in seen]
            for compute in (True, False):
                stored, encoded, scale, _, _, block, warps, _ = (
                    fp8.triton_hstu_output_fp8_quantize_fwd(
                        *inputs, save_y=not compute, **options
                    )
                )
                self.assertEqual(stored is None, compute)
                check_storage(encoded, scale, value)
                *grads, replayed = fp8.triton_hstu_output_fp8_quantize_bwd(
                    dy, *inputs, block, warps, compute_y=compute, **options
                )
                if compute:
                    compare(replayed, value)
                else:
                    self.assertIsNone(replayed)
                for actual, ref in zip(grads, expected, strict=True):
                    compare(actual, ref)
            for a, b in zip(seen, snapshots, strict=True):
                torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=0)

    def test_projection_recomputes_y(self):
        from generative_recommenders.ops.triton.triton_hstu_linear import (
            triton_hstu_compute_output,
        )

        torch.manual_seed(3)
        n, d, cols = 37, 64, 48

        def rand(*shape):
            return torch.randn(
                *shape, dtype=torch.bfloat16, device="cuda", requires_grad=True
            )

        values = (
            rand(n, d),
            rand(n, d),
            rand(n, cols),
            rand(d),
            rand(d),
            rand(3 * d, cols),
        )
        attn, u, residual, w, b, weight = values
        options = dict(
            eps=1e-6,
            dropout_ratio=0.375,
            training=True,
            silu_u=False,
            concat_u=True,
            concat_x=True,
            mul_u_activation_type="silu",
            seed=42,
        )
        y, q, s, *_ = fp8.triton_hstu_output_fp8_quantize_fwd(
            attn, u, w, b, save_y=True, **options
        )
        packed, scales = fp8.triton_quantize_fp8_per_row(weight.T.contiguous())
        quantized = (
            residual.double()
            + (q.double() * s[:, None]) @ (packed.double() * scales[:, None]).T
        )
        oracle = [a.detach().double().requires_grad_() for a in values]
        a, g, x, p, c, mat = oracle
        z = torch.nn.functional.layer_norm(a, (d,), p, c, 1e-6)
        full = torch.cat((g, a, z * torch.nn.functional.silu(g)), 1) * (y != 0) / 0.625
        seed = torch.randn_like(residual)
        ref = torch.autograd.grad(x + full @ mat, oracle, seed.double())
        for recompute in (True, False):
            result = triton_hstu_compute_output(
                *values,
                **options,
                fp8_in_addmm_fwd=True,
                output_weight_fp8=packed,
                output_weight_scale=scales,
                recompute_y_in_backward=recompute,
            )
            compare(result, quantized)
            for factor in (1, 0, 1):
                with patch.object(
                    torch,
                    "mm",
                    side_effect=AssertionError("unexpected projection backward"),
                ):
                    grads = torch.autograd.grad(
                        result,
                        values,
                        seed if factor else torch.zeros_like(seed),
                        retain_graph=True,
                    )
                for actual, expected in zip(grads, ref, strict=True):
                    compare(actual, expected * factor)

    def test_addmm_training_surrogate(self):
        torch.manual_seed(817)
        for rows, cols, k, matrix, fast, dtype in (
            (32, 48, 64, False, True, torch.bfloat16),
            (129, 95, 73, False, False, torch.float32),
            (131, 91, 71, True, True, torch.float32),
        ):

            def rand(*shape):
                return torch.randn(*shape, device="cuda", dtype=dtype)

            bias = rand(rows, cols) if matrix else rand(2 * cols)[::2]
            a, b = rand(rows, k), rand(cols, k).T
            qa, sa = fp8.triton_quantize_fp8_per_row(a)
            qb, sb = fp8.triton_quantize_fp8_per_row(b.T)
            dy = rand(rows, cols * 2)[:, ::2]
            saved = (bias, a, b, qa, qb, sa, sb, dy)
            copies = [t.clone() for t in saved]
            expected = (qa.double() @ qb.double().T) * sa.double()[
                :, None
            ] * sb.double()[None, :] + bias.double()
            # The public training contract has two different mathematical
            # functions for the output and its surrogate gradient.
            leaves = [t.double().requires_grad_() for t in (bias, a, b)]
            c, x, w = leaves
            grad = torch.autograd.grad(c + x @ w, leaves, dy.double())
            inputs = [t.requires_grad_() for t in (bias, a, b)]
            y = fp8.triton_fp8_rowwise_addmm(*inputs, qa, qb, sa, sb, dtype, fast)
            compare(y, expected)
            for factor in (1, 0, 1):
                actual = torch.autograd.grad(
                    y, inputs, dy if factor else torch.zeros_like(dy), retain_graph=True
                )
                for value, target in zip(actual, grad, strict=True):
                    compare(value, target * factor)
            for value, copy in zip(saved, copies, strict=True):
                torch.testing.assert_close(value.float(), copy.float(), rtol=0, atol=0)

    def test_quantize_padded_rows(self):
        torch.manual_seed(19)
        raw = torch.randn(31, 64, device="cuda")
        copy = raw.clone()
        x = raw[:, :53]
        quantized, scale = fp8.triton_quantize_fp8_per_row(x)
        check_storage(quantized, scale, x.double())
        torch.testing.assert_close(copy, raw, atol=0, rtol=0)

    def test_row_scale_vjp(self):
        torch.manual_seed(711)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for width in (75, 513):
                with self.subTest(dtype=dtype, width=width):
                    raw = torch.randn(31, width + 2, device="cuda", dtype=dtype)
                    raw[0].zero_()
                    raw[1, 2], raw[1, width - 1] = 8, -8
                    before = raw.clone()
                    x = raw[:, :width].requires_grad_()
                    ref = x.detach().double().requires_grad_()
                    expected = ref.abs().amax(1).clamp_min(1e-12) / 448.0
                    codes, scale = fp8.triton_quantize_fp8_per_row_with_scale_grad(x)
                    self.assertFalse(codes.requires_grad)
                    self.assertFalse(
                        fp8.triton_quantize_fp8_per_row(x)[1].requires_grad
                    )
                    compare(scale, expected)
                    saved = codes.view(torch.uint8).clone()
                    seeds = torch.randn(len(x), 3, device="cuda")
                    original = seeds.clone()
                    for seed in (seeds[:, 0], torch.zeros_like(scale), seeds[:, 1]):
                        (want,) = torch.autograd.grad(
                            expected, ref, seed.double(), retain_graph=True
                        )
                        (got,) = torch.autograd.grad(scale, x, seed, retain_graph=True)
                        limit = {
                            torch.float32: 1e-5,
                            torch.bfloat16: 0.008,
                            torch.float16: 0.002,
                        }[dtype]
                        self.assertLessEqual(
                            (got - want).norm().item(), limit * want.norm().item()
                        )
                        self.assertFalse(got[0].count_nonzero())
                    torch.testing.assert_close(raw, before, rtol=0, atol=0)
                    torch.testing.assert_close(seeds, original, rtol=0, atol=0)
                    torch.testing.assert_close(codes.view(torch.uint8), saved)

        empty = torch.empty(0, 63, device="cuda", requires_grad=True)
        _, scale = fp8.triton_quantize_fp8_per_row_with_scale_grad(empty)
        self.assertEqual(torch.autograd.grad(scale.sum(), empty)[0].shape, empty.shape)
