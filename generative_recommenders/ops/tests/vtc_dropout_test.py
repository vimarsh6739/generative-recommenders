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
        with patch.object(ops, "is_sm100_plus", return_value=True):
            y, mean, rstd, block, warps, seed, mask = (
                ops.triton_layer_norm_mul_dropout_fwd(
                    *inputs, seed=2**40 + 57, **options
                )
            )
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
        passive = [dy, y, rstd, mask]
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
