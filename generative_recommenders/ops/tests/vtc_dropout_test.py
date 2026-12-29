"""Pullbacks of fused norm, gating and dropout on real training masks."""

import unittest
from unittest.mock import patch

import torch
from generative_recommenders.ops.triton import triton_hstu_linear as ops


def normalized(x, weight, bias, rms, eps):
    if rms:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight
    return torch.nn.functional.layer_norm(x, (x.shape[1],), weight, bias, eps)


def apply_gate(x, u, normalized, concat_u, concat_x, activation, silu_u):
    gate = {
        "silu": torch.nn.functional.silu,
        "sigmoid": torch.sigmoid,
        "none": lambda t: t,
    }
    parts = [normalized * gate[activation](u)]
    if concat_x:
        parts.insert(0, x)
    if concat_u:
        parts.insert(0, torch.nn.functional.silu(u) if silu_u else u)
    return torch.cat(parts, dim=1)


def check_result(actual, expected):
    ref = expected.detach().double()
    error = actual.detach().double() - ref
    scale = 0.008 if actual.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(
        error.norm(),
        torch.zeros((), device=ref.device, dtype=ref.dtype),
        atol=float(scale * ref.norm()),
        rtol=0,
    )
    torch.testing.assert_close(
        error.abs().max(),
        torch.zeros((), device=ref.device, dtype=ref.dtype),
        atol=float(2 * scale * ref.abs().max()),
        rtol=0,
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DropoutTest(unittest.TestCase):
    def layer_case(
        self,
        n,
        d,
        *,
        rms=False,
        concat_u=False,
        concat_x=False,
        activation="none",
        compute_y=False,
        bf16=False,
        inline=False,
    ):
        torch.manual_seed(973)
        prob, eps = 0.375, 1e-6
        dtype = torch.bfloat16 if bf16 else torch.float32
        x, u = [
            torch.randn(n, d + 4, dtype=dtype, device="cuda")[:, :d] for _ in range(2)
        ]
        weight = torch.randn(d, device="cuda")
        bias = torch.randn(0 if rms else d, device="cuda")
        inputs = (x, u, weight, bias)
        saved = [a.clone() for a in inputs]
        options = dict(
            eps=eps,
            dropout_ratio=prob,
            training=True,
            silu_u=True,
            concat_u=concat_u,
            concat_x=concat_x,
            mul_u_activation_type=activation,
            use_rms_norm=rms,
        )
        with patch.object(ops, "is_sm100_plus", return_value=not inline):
            y, mean, rstd, block, warps, seed, mask = (
                ops.triton_layer_norm_mul_dropout_fwd(
                    *inputs, seed=2**40 + 57, **options
                )
            )
        if inline:
            self.assertIsNone(mask)
            # Hold the sampled mask fixed while differentiating. The
            # paired benchmark also derives these bits from the seed.
            keep = y != 0
        else:
            self.assertIsNotNone(mask)
            keep = torch.cat(
                [
                    (mask & (1 << j)) != 0
                    for j in range(int(concat_u) + int(concat_x), -1, -1)
                ],
                1,
            )
        args = [a.double().requires_grad_() for a in inputs]
        a, b, w, c = args
        ref = apply_gate(
            a, b, normalized(a, w, c, rms, eps), concat_u, concat_x, activation, True
        )
        ref = ref * keep / (1 - prob)
        check_result(y, ref)
        dy = torch.randn(n, y.shape[1] * 2, device="cuda", dtype=dtype)[:, ::2]
        expected = torch.autograd.grad(ref, args[:3] if rms else args, dy.double())
        passive = [dy, y, rstd]
        if mask is not None:
            passive.append(mask)
        if not rms:
            passive.append(mean)
        before = [a.clone() for a in passive]
        for cotangent, factor in ((dy, 1.0), (torch.zeros_like(dy), 0.0), (dy, 1.0)):
            *grads, replay = ops.triton_layer_norm_mul_dropout_bwd(
                cotangent,
                *inputs,
                mean,
                rstd,
                block,
                warps,
                seed=seed,
                random_mask=mask,
                compute_y=compute_y,
                **options,
            )
            if rms:
                torch.testing.assert_close(
                    grads.pop(), torch.zeros_like(weight), rtol=0, atol=0
                )
            for grad, target in zip(grads, expected, strict=True):
                check_result(grad, target * factor)
            if compute_y:
                check_result(replay, ref)
            else:
                self.assertIsNone(replay)
        for value, copy in zip([*inputs, *passive], saved + before, strict=True):
            torch.testing.assert_close(value, copy, atol=0, rtol=0)

    def test_packed_mask(self):
        self.layer_case(
            61, 93, concat_u=True, concat_x=True, activation="sigmoid", compute_y=True
        )
        self.layer_case(53, 128, activation="silu")
        self.layer_case(57, 93, concat_x=True, rms=True)
        self.layer_case(523, 128, concat_u=True, rms=True, compute_y=True, bf16=True)

    def test_inline_philox(self):
        self.layer_case(61, 93, inline=True, activation="silu", compute_y=True)
        self.layer_case(
            83,
            127,
            inline=True,
            concat_u=True,
            concat_x=True,
            activation="sigmoid",
            compute_y=True,
        )
        self.layer_case(63, 128, inline=True, concat_u=True, rms=True)
        with patch.object(ops, "COMPUTE_OUTPUT_LN_FAST_DROPOUT", True):
            self.layer_case(79, 85, inline=True, concat_x=True, compute_y=True)
            self.layer_case(
                521, 128, inline=True, concat_u=True, concat_x=True, bf16=True
            )

    def test_inline_shared_cotangent(self):
        # Autograd expands a scalar seed along both axes in the sum case.
        torch.manual_seed(102)
        inputs = [
            torch.randn(*shape, device="cuda", requires_grad=True)
            for shape in ((71, 93), (71, 93), (93,), (93,))
        ]
        x, u, w, b = [a.detach().double().requires_grad_() for a in inputs]
        ref = normalized(x, w, b, False, 1e-6) * u
        expected = torch.autograd.grad(ref.sum(), (x, u, w, b))
        y = ops.LayerNormMulDropoutFunction.apply(
            *inputs, 1e-6, 0.0, True, False, False, 42, False
        )
        check_result(y, ref)
        for grad, target in zip(
            torch.autograd.grad(y.sum(), inputs), expected, strict=True
        ):
            check_result(grad, target)

    def test_group_dropout(self):
        torch.manual_seed(110)
        for n, h, d, concat in ((75, 3, 47, False), (319, 4, 32, True)):
            x, u = [
                torch.randn(n, h * d + 4, device="cuda")[:, : h * d] for _ in range(2)
            ]
            weight, bias = [torch.randn(h, device="cuda") for _ in range(2)]
            inputs = x, u, weight, bias
            args = dict(
                eps=1e-6,
                dropout_ratio=0.375,
                training=True,
                silu_u=True,
                concat_ux=concat,
                num_heads=h,
                linear_dim=d,
            )
            y, mean, rstd, bd, bh, nw, seed = ops.triton_group_norm_mul_dropout_fwd(
                *inputs, seed=42, **args
            )
            oracle = [t.double().requires_grad_() for t in inputs]
            a, b, w, c = oracle
            norm = torch.nn.functional.group_norm(a.reshape(n, h, d), h, w, c, 1e-6)
            gate = torch.nn.functional.silu(b)
            expected = norm.reshape(n, h * d) * gate
            if concat:
                expected = torch.cat([gate, a, expected], 1)
            expected = expected * (y != 0) / 0.625
            check_result(y, expected)
            dy = torch.randn(n, y.shape[1] * 2, device="cuda")[:, ::2]
            grads = torch.autograd.grad(expected, oracle, dy.double())
            saved = [t.clone() for t in (*inputs, dy, mean, rstd)]
            for need in (True, False):
                *actual, replay = ops.triton_group_norm_mul_dropout_bwd(
                    dy,
                    *inputs,
                    mean,
                    rstd,
                    bd,
                    bh,
                    nw,
                    seed=seed,
                    compute_y=need,
                    **args,
                )
                if need:
                    check_result(replay, expected)
                else:
                    self.assertIsNone(replay)
                for grad, target in zip(actual, grads, strict=True):
                    check_result(grad, target)
            for t, value in zip((*inputs, dy, mean, rstd), saved, strict=True):
                torch.testing.assert_close(t, value, atol=0, rtol=0)

    def test_helion_dropout(self):
        torch.manual_seed(763)
        for n, d, concat, silu in (
            (73, 97, False, True),
            (323, 93, True, True),
            (43, 128, True, False),
        ):
            x, u = [torch.randn(n, d, device="cuda") for _ in range(2)]
            w, b = [torch.randn(d, device="cuda") for _ in range(2)]
            inputs = (x, u, w, b)
            options = dict(
                eps=1e-6,
                dropout_ratio=0.375,
                training=True,
                silu_u=silu,
                concat_ux=concat,
                seed=2**40 + 53,
            )
            y, m, r, block, warps, _ = ops.helion_layer_norm_mul_dropout_fwd(
                *inputs, **options
            )
            args = [a.double().requires_grad_() for a in inputs]
            a, g, p, q = args
            if silu:
                g = torch.nn.functional.silu(g)
            ref = normalized(a, p, q, False, 1e-6) * g
            if concat:
                ref = torch.cat((g, a, ref), -1)
            ref = ref * (y != 0) / 0.625
            check_result(y, ref)
            dy = torch.randn(n, 2 * y.shape[1], device="cuda")[:, ::2]
            before = [a.clone() for a in (*inputs, m, r, dy)]
            grads = torch.autograd.grad(ref, args, dy.double())
            *actual, reconstructed = ops.helion_layer_norm_mul_dropout_bwd(
                dy, *inputs, m, r, block, warps, compute_y=True, **options
            )
            check_result(reconstructed, ref)
            for value, target in zip(actual, grads, strict=True):
                check_result(value, target)
            leaves = [t.detach().requires_grad_() for t in inputs]
            result = ops.helion_norm_mul_dropout(*leaves, **options)
            checked = torch.autograd.grad(result, leaves, dy)
            for value, target in zip(checked, grads, strict=True):
                check_result(value, target)
            for t, original in zip((*inputs, m, r, dy), before, strict=True):
                torch.testing.assert_close(t, original, atol=0, rtol=0)

    def test_projection_with_and_without_saved_y(self):
        torch.manual_seed(197)
        n, d, output = 71, 61, 39

        def rand(*shape):
            return torch.randn(*shape, device="cuda", requires_grad=True)

        inputs = (
            rand(n, d),
            rand(n, d),
            rand(n, output),
            rand(d),
            rand(d),
            rand(3 * d, output),
        )
        options = dict(
            eps=1.0e-6,
            training=True,
            dropout_ratio=0.375,
            seed=73,
            silu_u=True,
            concat_u=True,
            concat_x=True,
            mul_u_activation_type="sigmoid",
        )
        x, u, residual, w, b, proj = inputs
        saved_y, *_ = ops.triton_layer_norm_mul_dropout_fwd(
            x.detach(), u.detach(), w.detach(), b.detach(), **options
        )
        leaves = [t.detach().double().requires_grad_() for t in inputs]
        a, g, r, p, c, weight = leaves
        z = normalized(a, p, c, False, 1.0e-6)
        y = apply_gate(a, g, z, True, True, "sigmoid", True) * (saved_y != 0) / 0.625
        value = r + y @ weight
        seed = torch.randn(output, n, device="cuda").t()
        expected = torch.autograd.grad(value, leaves, seed.double())
        copies = [t.detach().clone() for t in (*inputs, seed)]
        for replay in (True, False):
            actual = ops.triton_hstu_compute_output(
                *inputs, recompute_y_in_backward=replay, **options
            )
            check_result(actual, value)
            for factor in (1, 0, 1):
                with patch.object(
                    torch,
                    "mm",
                    side_effect=AssertionError("unexpected projection backward"),
                ):
                    grads = torch.autograd.grad(
                        actual,
                        inputs,
                        seed if factor else torch.zeros_like(seed),
                        retain_graph=True,
                    )
                for got, want in zip(grads, expected, strict=True):
                    check_result(got, want * factor)
            for t, before in zip((*inputs, seed), copies, strict=True):
                torch.testing.assert_close(t, before, rtol=0, atol=0)

    def test_bf16_projection_cancellation(self):
        # Use the upstream tolerances on both paths where rounding dY
        # on the other side of a BF16 midpoint amplified cancellation.
        from generative_recommenders.ops.tests.hstu_compute_test import (
            HammerKernel,
            HSTUComputeTest,
        )

        for group in (True, False):
            HSTUComputeTest()._test_compute_output(
                N=1000,
                D=128,
                L=512,
                concat_u=True,
                concat_x=True,
                mul_u_activation_type="silu",
                group_norm=group,
                num_heads=4,
                training=False,
                recompute_y_in_backward=True,
                dtype=torch.bfloat16,
                test_backward=True,
                ref_kernel=HammerKernel.PYTORCH,
                opt_kernel=HammerKernel.TRITON,
            )
