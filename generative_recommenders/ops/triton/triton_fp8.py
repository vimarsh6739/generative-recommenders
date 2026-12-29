# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton FP8 kernels used by HSTU Ultra."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
import vtc
from generative_recommenders.common import switch_to_contiguous_if_needed
from generative_recommenders.ops.triton.triton_addmm import _bind_mm_input
from generative_recommenders.ops.triton.triton_layer_norm import (
    _affine_accumulator_dtype,
)


_FP8_MAX: float = 448.0
_FP8_EPS: float = 1e-12


@triton.jit
# Triton TR001: BLOCK_D is fixed to the next power of two of the row width.
def _quantize_fp8_per_row_kernel(  # noqa: TR001
    X,
    X_FP8,
    SCALE,
    D,
    stride_x,
    stride_out,
    BLOCK_D: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    values = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=mask, other=0.0)
    row_max = tl.maximum(tl.max(tl.abs(values)), FP8_EPS)
    inverse_scale = FP8_MAX / row_max
    tl.store(SCALE + row, 1.0 / inverse_scale)
    if X_FP8 is not None:
        tl.store(
            X_FP8 + row.to(tl.int64) * stride_out + cols,
            (values * inverse_scale).to(X_FP8.dtype.element_ty),
            mask=mask,
        )


def _row_quantization_config(width):
    block_width = triton.next_power_of_2(width)
    return block_width, min(max(block_width // 256, 1), 8)


def triton_quantize_fp8_per_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous 2-D tensor with one E4M3 scale per row."""
    if x.ndim != 2:
        raise ValueError("row-wise FP8 quantization requires a 2D tensor")
    x = switch_to_contiguous_if_needed(x)
    rows, width = x.shape
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    if rows == 0:
        return quantized, scale
    block_width, num_warps = _row_quantization_config(width)
    _quantize_fp8_per_row_kernel[(rows,)](
        x,
        quantized,
        scale,
        width,
        x.stride(0),
        quantized.stride(0),
        BLOCK_D=block_width,
        FP8_MAX=_FP8_MAX,  # pyrefly: ignore [bad-argument-type]
        FP8_EPS=_FP8_EPS,  # pyrefly: ignore [bad-argument-type]
        num_warps=num_warps,  # pyrefly: ignore [unexpected-keyword]
    )
    return quantized, scale


_row_scale_vjp = vtc.autodiff(
    _quantize_fp8_per_row_kernel,
    fast_math=True,
    zeroed_grad_args=("X",),
)


class _QuantizeWithScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        codes, scale = triton_quantize_fp8_per_row(x)
        ctx.save_for_backward(x)
        ctx.mark_non_differentiable(codes)
        ctx.set_materialize_grads(False)
        return codes, scale

    @staticmethod
    def backward(ctx, _dcodes, dscale):
        if dscale is None:
            return None
        (x,) = ctx.saved_tensors
        x = x.contiguous()
        dx = torch.zeros_like(x)
        if x.numel():
            rows, width = x.shape
            block, warps = _row_quantization_config(width)
            # Only the continuous scale has an incoming seed. Specialize
            # out the unused E4M3 cast and store when replaying the primal.
            _row_scale_vjp[(rows,)](
                vtc.Duplicated(x, dx),
                None,
                vtc.DuplicatedNoNeed.from_seed(dscale.contiguous()),
                width,
                x.stride(0),
                width,
                BLOCK_D=block,
                FP8_MAX=_FP8_MAX,
                FP8_EPS=_FP8_EPS,
                num_warps=warps,
            )
        return dx


def triton_quantize_fp8_per_row_with_scale_grad(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opt in to the scale VJP. The discrete codes stay non-differentiable."""
    return _QuantizeWithScaleGrad.apply(x)


@triton.jit
# Triton TR001: BLOCK_D is fixed by the one-program-per-row reduction.
def _layer_norm_fp8_quantize_kernel(  # noqa: TR001
    X,
    Y,
    Y_FP8,
    WEIGHT,
    BIAS,
    MEAN,
    RSTD,
    SCALE,
    D,
    eps,
    stride_x,
    stride_y,
    BLOCK_D: tl.constexpr,
    SAVE_Y: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    x = tl.load(X + row.to(tl.int64) * stride_x + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    mean = tl.sum(x, axis=0) / D
    centered = tl.where(mask, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / D
    rstd = tl.rsqrt(variance + eps)
    weight = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
    y = centered * rstd * weight + bias

    if MEAN is not None:
        tl.store(MEAN + row, mean)
        tl.store(RSTD + row, rstd)
    if SAVE_Y:
        tl.store(
            Y + row.to(tl.int64) * stride_y + cols,
            y.to(Y.dtype.element_ty),
            mask=mask,
        )

    # Quantization is a passive side output of the training primitive.
    # Specialize it away only for the full-precision pullback.
    if Y_FP8 is not None:
        row_max = tl.maximum(tl.max(tl.abs(y)), FP8_EPS)
        inverse_scale = FP8_MAX / row_max
        tl.store(SCALE + row, 1.0 / inverse_scale)
        tl.store(
            Y_FP8 + row.to(tl.int64) * stride_y + cols,
            (y * inverse_scale).to(Y_FP8.dtype.element_ty),
            mask=mask,
        )


def _layer_norm_fp8_quantize_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    save_y: bool,
) -> tuple[
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    if x.ndim != 2:
        raise ValueError("fused LayerNorm FP8 quantization requires a 2D tensor")
    x = switch_to_contiguous_if_needed(x)
    rows, width = x.shape
    if weight.shape != (width,) or bias.shape != (width,):
        raise ValueError("LayerNorm weight and bias must match the input width")
    y_storage = torch.empty_like(x) if save_y else torch.empty(0, device=x.device)
    y_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    mean = torch.empty((rows,), dtype=torch.float32, device=x.device)
    rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
    block_width = triton.next_power_of_2(width)
    max_fused_width = 65536 // x.element_size()
    if width > max_fused_width:
        raise RuntimeError("fused LayerNorm does not support feature sizes >= 64KB")
    num_warps = min(max(block_width // 256, 1), 8)
    if rows > 0:
        _layer_norm_fp8_quantize_kernel[(rows,)](
            x,
            y_storage,
            y_fp8,
            weight,
            bias,
            mean,
            rstd,
            scale,
            width,
            eps,
            x.stride(0),
            # empty_like compacts padded rows. Both outputs use this
            # layout even when the full-precision store is disabled.
            y_fp8.stride(0),
            BLOCK_D=block_width,  # pyrefly: ignore [bad-argument-type]
            SAVE_Y=save_y,  # pyrefly: ignore [bad-argument-type]
            FP8_MAX=_FP8_MAX,  # pyrefly: ignore [bad-argument-type]
            FP8_EPS=_FP8_EPS,  # pyrefly: ignore [bad-argument-type]
            num_warps=num_warps,  # pyrefly: ignore [unexpected-keyword]
        )
    return (y_storage if save_y else None), y_fp8, scale, mean, rstd, block_width


_fp8_norm_vjp = vtc.autodiff(
    _layer_norm_fp8_quantize_kernel,
    fast_math=True,
    zeroed_grad_args=("X", "WEIGHT", "BIAS"),
)


class _LayerNormFP8Quantize(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        save_y: bool,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        y, y_fp8, scale, _, _, block_width = _layer_norm_fp8_quantize_fwd(
            x=x,
            weight=weight,
            bias=bias,
            eps=eps,
            save_y=save_y,
        )
        # The quantized store changes specialization, so replay the
        # statistics from inputs rather than retaining any extra outputs.
        ctx.save_for_backward(x, weight, bias)
        ctx.eps = eps
        ctx.block_width = block_width
        return y, y_fp8, scale

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(
        ctx,
        grad_y: Optional[torch.Tensor],
        grad_y_fp8: Optional[torch.Tensor],
        grad_scale: Optional[torch.Tensor],
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        None,
        None,
    ]:
        if grad_y is None:
            # save_y=False exposes only passive quantized data and scales.
            return None, None, None, None, None
        x, weight, bias = ctx.saved_tensors
        rows, width = x.shape
        if not rows:
            return (
                torch.zeros_like(x),
                torch.zeros_like(weight),
                torch.zeros_like(bias),
                None,
                None,
            )
        acc_type = _affine_accumulator_dtype(rows)
        x, dy = x.contiguous(), grad_y.contiguous()
        w, b = weight.to(acc_type).contiguous(), bias.to(acc_type).contiguous()
        dx, dw, db = (torch.zeros_like(t) for t in (x, w, b))
        _fp8_norm_vjp[(rows,)](
            vtc.Duplicated(x, dx),
            vtc.DuplicatedNoNeed.from_seed(dy),
            None,
            vtc.Duplicated(w, dw),
            vtc.Duplicated(b, db),
            None,
            None,
            None,
            width,
            ctx.eps,
            x.stride(0),
            dy.stride(0),
            BLOCK_D=ctx.block_width,
            SAVE_Y=True,
            FP8_MAX=_FP8_MAX,
            FP8_EPS=_FP8_EPS,
            num_warps=min(max(ctx.block_width // 256, 1), 8),
        )
        return dx, dw.to(weight.dtype), db.to(bias.dtype), None, None


def triton_layer_norm_fp8_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    save_y: bool = True,
) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Fuse LayerNorm and row-wise FP8 quantization."""
    return _LayerNormFP8Quantize.apply(x, weight, bias, eps, save_y)


@triton.jit
# Triton TR001: BLOCK_D is fixed by the one-program-per-row reduction.
def _hstu_output_fp8_quantize_kernel(  # noqa: C901, TR001
    X,
    U,
    Y,
    Y_FP8,
    WEIGHT,
    BIAS,
    MEAN,
    RSTD,
    SCALE,
    D,
    eps,
    seed,
    dropout_ratio,
    stride_x,
    stride_u,
    stride_y,
    SILU_U: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TRAINING: tl.constexpr,
    CONCAT_U: tl.constexpr,
    CONCAT_X: tl.constexpr,
    MUL_U_ACTIVATION_TYPE: tl.constexpr,
    SAVE_Y: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    row_offset = row.to(tl.int64)
    x = tl.load(X + row_offset * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + row_offset * stride_u + cols, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / D
    centered = tl.where(mask, x - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / D
    rstd = tl.rsqrt(variance + eps)
    weight = tl.load(WEIGHT + cols, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(BIAS + cols, mask=mask, other=0.0).to(tl.float32)
    y = centered * rstd * weight + bias
    sigmoid_u = tl.sigmoid(u)
    silu_u = u * sigmoid_u
    if MUL_U_ACTIVATION_TYPE == "silu":
        y *= silu_u
    elif MUL_U_ACTIVATION_TYPE == "sigmoid":
        y *= sigmoid_u
    else:
        y *= u
    if CONCAT_U and SILU_U:
        u = silu_u

    if MEAN is not None:
        tl.store(MEAN + row, mean)
        tl.store(RSTD + row, rstd)
    if TRAINING:
        random_offsets = 3 * row * BLOCK_D + cols
        if CONCAT_U and CONCAT_X:
            u = tl.where(
                tl.rand(seed, random_offsets) > dropout_ratio,
                u / (1.0 - dropout_ratio),
                0.0,
            )
            x = tl.where(
                tl.rand(seed, random_offsets + BLOCK_D) > dropout_ratio,
                x / (1.0 - dropout_ratio),
                0.0,
            )
            y = tl.where(
                tl.rand(seed, random_offsets + 2 * BLOCK_D) > dropout_ratio,
                y / (1.0 - dropout_ratio),
                0.0,
            )
        elif CONCAT_U:
            u = tl.where(
                tl.rand(seed, random_offsets) > dropout_ratio,
                u / (1.0 - dropout_ratio),
                0.0,
            )
            y = tl.where(
                tl.rand(seed, random_offsets + BLOCK_D) > dropout_ratio,
                y / (1.0 - dropout_ratio),
                0.0,
            )
        elif CONCAT_X:
            x = tl.where(
                tl.rand(seed, random_offsets) > dropout_ratio,
                x / (1.0 - dropout_ratio),
                0.0,
            )
            y = tl.where(
                tl.rand(seed, random_offsets + BLOCK_D) > dropout_ratio,
                y / (1.0 - dropout_ratio),
                0.0,
            )
        else:
            y = tl.where(
                tl.rand(seed, random_offsets) > dropout_ratio,
                y / (1.0 - dropout_ratio),
                0.0,
            )

    output_offset = row_offset * stride_y
    if SAVE_Y:
        if CONCAT_U and CONCAT_X:
            tl.store(Y + output_offset + cols, u.to(Y.dtype.element_ty), mask=mask)
            tl.store(Y + output_offset + D + cols, x.to(Y.dtype.element_ty), mask=mask)
            tl.store(
                Y + output_offset + 2 * D + cols,
                y.to(Y.dtype.element_ty),
                mask=mask,
            )
        elif CONCAT_U:
            tl.store(Y + output_offset + cols, u.to(Y.dtype.element_ty), mask=mask)
            tl.store(Y + output_offset + D + cols, y.to(Y.dtype.element_ty), mask=mask)
        elif CONCAT_X:
            tl.store(Y + output_offset + cols, x.to(Y.dtype.element_ty), mask=mask)
            tl.store(Y + output_offset + D + cols, y.to(Y.dtype.element_ty), mask=mask)
        else:
            tl.store(Y + output_offset + cols, y.to(Y.dtype.element_ty), mask=mask)
    # Only the full-precision value carries a cotangent in training.
    if Y_FP8 is not None:
        row_max = tl.max(tl.abs(y))
        if CONCAT_U:
            row_max = tl.maximum(row_max, tl.max(tl.abs(u)))
        if CONCAT_X:
            row_max = tl.maximum(row_max, tl.max(tl.abs(x)))
        row_max = tl.maximum(row_max, FP8_EPS)
        inverse_scale = FP8_MAX / row_max
        tl.store(SCALE + row, 1.0 / inverse_scale)

        if CONCAT_U and CONCAT_X:
            tl.store(
                Y_FP8 + output_offset + cols,
                (u * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                Y_FP8 + output_offset + D + cols,
                (x * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                Y_FP8 + output_offset + 2 * D + cols,
                (y * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
        elif CONCAT_U:
            tl.store(
                Y_FP8 + output_offset + cols,
                (u * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                Y_FP8 + output_offset + D + cols,
                (y * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
        elif CONCAT_X:
            tl.store(
                Y_FP8 + output_offset + cols,
                (x * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                Y_FP8 + output_offset + D + cols,
                (y * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )
        else:
            tl.store(
                Y_FP8 + output_offset + cols,
                (y * inverse_scale).to(Y_FP8.dtype.element_ty),
                mask=mask,
            )


def triton_hstu_output_fp8_quantize_fwd(
    x: torch.Tensor,
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    dropout_ratio: float,
    training: bool,
    silu_u: bool,
    concat_u: bool,
    concat_x: bool,
    mul_u_activation_type: str,
    seed: Optional[int],
    save_y: bool,
) -> tuple[
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    int,
]:
    """Fuse HSTU output postprocessing and row-wise FP8 quantization."""
    if x.ndim != 2:
        raise ValueError("fused HSTU output quantization requires a 2D tensor")
    x = switch_to_contiguous_if_needed(x)
    u = switch_to_contiguous_if_needed(u)
    rows, width = x.shape
    output_width = width * (1 + int(concat_u) + int(concat_x))
    y = (
        torch.empty((rows, output_width), dtype=x.dtype, device=x.device)
        if save_y
        else torch.empty(0, dtype=x.dtype, device=x.device)
    )
    y_fp8 = torch.empty(
        (rows, output_width), dtype=torch.float8_e4m3fn, device=x.device
    )
    scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    mean = torch.empty((rows,), dtype=torch.float32, device=x.device)
    rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
    block_width = triton.next_power_of_2(width)
    max_fused_width = 65536 // x.element_size()
    if width > max_fused_width:
        raise RuntimeError("fused HSTU output does not support feature sizes >= 64KB")
    if seed is None:
        seed = (
            int(torch.randint(0, 2**62, (1,), dtype=torch.int64).item())
            if training
            else 0
        )
    num_warps = min(max(block_width // 256, 1), 8)
    if rows > 0:
        _hstu_output_fp8_quantize_kernel[(rows,)](
            x,
            u,
            y,
            y_fp8,
            weight,
            bias,
            mean,
            rstd,
            scale,
            width,
            eps,
            seed,
            dropout_ratio,
            x.stride(0),
            u.stride(0),
            output_width,
            SILU_U=silu_u,  # pyrefly: ignore [bad-argument-type]
            BLOCK_D=block_width,  # pyrefly: ignore [bad-argument-type]
            TRAINING=training,  # pyrefly: ignore [bad-argument-type]
            CONCAT_U=concat_u,  # pyrefly: ignore [bad-argument-type]
            CONCAT_X=concat_x,  # pyrefly: ignore [bad-argument-type]
            MUL_U_ACTIVATION_TYPE=mul_u_activation_type,  # pyrefly: ignore [bad-argument-type]
            SAVE_Y=save_y,  # pyrefly: ignore [bad-argument-type]
            FP8_MAX=_FP8_MAX,  # pyrefly: ignore [bad-argument-type]
            FP8_EPS=_FP8_EPS,  # pyrefly: ignore [bad-argument-type]
            num_warps=num_warps,  # pyrefly: ignore [unexpected-keyword]
        )
    return (
        y if save_y else None,
        y_fp8,
        scale,
        mean,
        rstd,
        block_width,
        num_warps,
        seed,
    )


_fp8_hstu_vjp = vtc.autodiff(
    _hstu_output_fp8_quantize_kernel,
    fast_math=True,
    zeroed_grad_args=("X", "U", "WEIGHT", "BIAS"),
)


def triton_hstu_output_fp8_quantize_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    u: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    BLOCK_D: int,
    num_warps: int,
    eps: float,
    dropout_ratio: float,
    training: bool,
    silu_u: bool,
    concat_u: bool,
    concat_x: bool,
    mul_u_activation_type: str,
    seed: int,
    compute_y: bool,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]
]:
    """Replay the full-precision HSTU value with its original Philox counters."""
    n, d = x.shape
    y = (
        torch.empty_like(dy, memory_format=torch.contiguous_format)
        if compute_y
        else None
    )
    if not n:
        return (
            torch.zeros_like(x),
            torch.zeros_like(u),
            torch.zeros_like(weight),
            torch.zeros_like(bias),
            y,
        )
    x, u, dy = x.contiguous(), u.contiguous(), dy.contiguous()
    acc_type = _affine_accumulator_dtype(n)
    w, b = weight.to(acc_type).contiguous(), bias.to(acc_type).contiguous()
    dx, du, dw, db = (torch.zeros_like(t) for t in (x, u, w, b))
    # Quantization is not part of this pullback. Recompute mean and
    # reciprocal standard deviation rather than saving a new tape.
    _fp8_hstu_vjp[(n,)](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(u, du),
        vtc.Duplicated(y, dy.clone())
        if compute_y
        else vtc.DuplicatedNoNeed.from_seed(dy),
        None,
        vtc.Duplicated(w, dw),
        vtc.Duplicated(b, db),
        None,
        None,
        None,
        d,
        eps,
        seed,
        dropout_ratio,
        x.stride(0),
        u.stride(0),
        dy.stride(0),
        SILU_U=silu_u,
        BLOCK_D=BLOCK_D,
        TRAINING=training,
        CONCAT_U=concat_u,
        CONCAT_X=concat_x,
        MUL_U_ACTIVATION_TYPE=mul_u_activation_type,
        SAVE_Y=True,
        FP8_MAX=_FP8_MAX,
        FP8_EPS=_FP8_EPS,
        num_warps=num_warps,
    )
    return dx, du, dw.to(weight.dtype), db.to(bias.dtype), y


# Adapted from FBGEMM GPU's experimental row-wise FP8 Triton GEMM.
_FP8_MATMUL_CONFIGS: list[triton.Config] = [
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=8,
    ),
    triton.Config(
        {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_stages=3,
        num_warps=8,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_stages=4,
        num_warps=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_stages=4,
        num_warps=4,
    ),
]


@triton.autotune(configs=_FP8_MATMUL_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _fp8_rowwise_addmm_kernel(
    A,
    B,
    C,
    A_SCALE,
    B_SCALE,
    BIAS,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_bias_m,
    stride_bias_n,
    NUM_SMS: tl.constexpr,
    USE_INT64: tl.constexpr,
    USE_1D_BIAS: tl.constexpr,
    USE_2D_BIAS: tl.constexpr,
    FAST_ACCUM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    REPLAY_TILES: tl.constexpr = 0,
    REPLAY_STEPS: tl.constexpr = 0,
):
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    index_dtype = tl.int64 if USE_INT64 else tl.int32

    # Keep the original dynamic persistent schedule in forward. The
    # surrogate replay knows both loop bounds from the input shapes.
    for tile in range(
        0 if REPLAY_TILES else start_pid,
        REPLAY_TILES if REPLAY_TILES else num_tiles,
        NUM_SMS,
    ):
        tile_id = tile + start_pid if REPLAY_TILES else tile
        if not REPLAY_TILES or tile_id < num_tiles:
            group_id = tile_id // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            # pyrefly: ignore [unsupported-operation]
            pid_m = first_pid_m + tile_id % group_size_m
            pid_n = (tile_id % num_pid_in_group) // group_size_m
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            safe_m = tl.max_contiguous(
                tl.multiple_of(tl.where(offs_m < M, offs_m, 0), BLOCK_M), BLOCK_M
            )
            safe_n = tl.max_contiguous(
                tl.multiple_of(tl.where(offs_n < N, offs_n, 0), BLOCK_N), BLOCK_N
            )
            accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k_start in range(
                0, REPLAY_STEPS if REPLAY_TILES else tl.cdiv(K, BLOCK_K)
            ):
                offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
                a = tl.load(
                    A
                    + safe_m[:, None].to(index_dtype) * stride_am
                    + offs_k[None, :] * stride_ak,
                    mask=offs_k[None, :] < K,
                    other=0.0,
                )
                b = tl.load(
                    B + safe_n[None, :] * stride_bn + offs_k[:, None] * stride_bk,
                    # Triton TR003: guard both tiled dimensions explicitly.
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                    other=0.0,
                )
                if FAST_ACCUM:
                    # Triton TR011: keep Tensor Core behavior stable across versions.
                    accumulator = tl.dot(
                        a, b, accumulator, allow_tf32=A_SCALE is not None
                    )
                else:
                    # Triton TR011: keep Tensor Core behavior stable across versions.
                    accumulator += tl.dot(a, b, allow_tf32=A_SCALE is not None)

            output_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            # The public training rule uses the full-precision inputs,
            # which need no row-wise dequantization.
            if A_SCALE is not None:
                a_scale = tl.load(A_SCALE + offs_m, mask=offs_m < M)
                b_scale = tl.load(B_SCALE + offs_n, mask=offs_n < N)
                accumulator *= a_scale[:, None] * b_scale[None, :]
            if USE_1D_BIAS:
                accumulator += tl.load(BIAS + offs_n * stride_bias_n, mask=offs_n < N)[
                    None, :
                ]
            if USE_2D_BIAS:
                accumulator += tl.load(
                    BIAS
                    + offs_m[:, None].to(index_dtype) * stride_bias_m
                    + offs_n[None, :] * stride_bias_n,
                    mask=output_mask,
                )
            tl.store(
                C
                + offs_m[:, None].to(index_dtype) * stride_cm
                + offs_n[None, :] * stride_cn,
                accumulator.to(C.dtype.element_ty),
                mask=output_mask,
            )


def triton_fp8_rowwise_addmm_fwd(
    input: torch.Tensor,
    mat1_fp8: torch.Tensor,
    mat2_fp8: torch.Tensor,
    mat1_scale: torch.Tensor,
    mat2_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Persistent row-wise FP8 GEMM with vector or matrix bias."""
    mat1_fp8 = mat1_fp8.view(-1, mat1_fp8.shape[-1])
    rows, reduction = mat1_fp8.shape
    columns, weight_reduction = mat2_fp8.shape
    if reduction != weight_reduction:
        raise ValueError("FP8 inputs must have the same reduction dimension")
    if mat1_scale.shape != (rows,) or mat2_scale.shape != (columns,):
        raise ValueError("FP8 scales must contain one value per row")
    if input.shape not in ((columns,), (rows, columns)):
        raise ValueError("input must be a vector or matrix matching the output")
    output = torch.empty((rows, columns), dtype=out_dtype, device=mat1_fp8.device)
    if rows == 0 or columns == 0:
        return output + input
    num_sms = torch.cuda.get_device_properties(mat1_fp8.device).multi_processor_count
    use_int64 = mat1_fp8.numel() > 2**31 - 1 or output.numel() > 2**31 - 1
    grid = lambda meta: (  # noqa: E731
        min(
            num_sms,
            triton.cdiv(rows, meta["BLOCK_M"]) * triton.cdiv(columns, meta["BLOCK_N"]),
        ),
    )
    _fp8_rowwise_addmm_kernel[grid](
        mat1_fp8,
        mat2_fp8,
        output,
        mat1_scale,
        mat2_scale,
        input,
        rows,
        columns,
        reduction,
        mat1_fp8.stride(0),
        mat1_fp8.stride(1),
        mat2_fp8.stride(0),
        mat2_fp8.stride(1),
        output.stride(0),
        output.stride(1),
        input.stride(0) if input.ndim == 2 else 0,
        input.stride(-1),
        NUM_SMS=num_sms,
        USE_INT64=use_int64,
        USE_1D_BIAS=input.ndim == 1,
        USE_2D_BIAS=input.ndim == 2,
        FAST_ACCUM=use_fast_accum,
    )
    return output


@lru_cache(maxsize=None)
def _fp8_surrogate_vjp(active):
    names = ("A", "B", "BIAS")
    return vtc.autodiff(
        _fp8_rowwise_addmm_kernel.fn,
        fast_math=True,
        zeroed_grad_args=tuple(name for name, take in zip(names, active) if take),
    )


def _full_precision_addmm_vjp(
    grad, bias, mat1, mat2, fast, *, active=(True, True, True)
):
    """Follow the training surrogate, which ignores the quantization step."""
    rows, width = grad.shape
    k = mat1.shape[-1]
    if not rows or not width:
        return tuple(
            torch.zeros_like(t) if need else None
            for t, need in ((bias, active[2]), (mat1, active[0]), (mat2, active[1]))
        )
    # Mat2 arrives as K x N. Address it by column first like the packed
    # operand, and give its shadow the same contiguous layout as mat2.
    a, b, c, dc = (t.float().contiguous() for t in (mat1, mat2, bias, grad))
    lhs, da = _bind_mm_input(a, active[0])
    rhs, db = _bind_mm_input(b, active[1])
    addend, dbias = _bind_mm_input(c, active[2])
    bm, bn, bk = 64, 64, 32
    tiles = triton.cdiv(rows, bm) * triton.cdiv(width, bn)
    sms = torch.cuda.get_device_properties(grad.device).multi_processor_count
    matrix = bias.ndim == 2
    _fp8_surrogate_vjp(active)[(min(tiles, sms),)](
        lhs,
        rhs,
        vtc.DuplicatedNoNeed.from_seed(dc),
        None,
        None,
        addend,
        rows,
        width,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        dc.stride(0),
        dc.stride(1),
        c.stride(0) if matrix else 0,
        c.stride(-1),
        NUM_SMS=sms,
        USE_INT64=max(a.numel(), b.numel(), dc.numel()) > 2**31 - 1,
        USE_1D_BIAS=not matrix,
        USE_2D_BIAS=matrix,
        FAST_ACCUM=fast,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=8,
        REPLAY_TILES=tiles,
        REPLAY_STEPS=triton.cdiv(k, bk),
        num_warps=4,
        num_stages=2,
    )
    return (
        dbias.to(bias.dtype) if dbias is not None else None,
        da.to(mat1.dtype) if da is not None else None,
        db.to(mat2.dtype) if db is not None else None,
    )


class _TritonFP8Addmm(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        input: torch.Tensor,
        mat1: torch.Tensor,
        mat2: torch.Tensor,
        mat1_fp8: torch.Tensor,
        mat2_fp8: torch.Tensor,
        mat1_scale: torch.Tensor,
        mat2_scale: torch.Tensor,
        out_dtype: torch.dtype,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(input, mat1, mat2)
        ctx.use_fast_accum = use_fast_accum
        return triton_fp8_rowwise_addmm_fwd(
            input=input,
            mat1_fp8=mat1_fp8,
            mat2_fp8=mat2_fp8,
            mat1_scale=mat1_scale,
            mat2_scale=mat2_scale,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(
        ctx,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        return (
            *_full_precision_addmm_vjp(
                grad_output, *ctx.saved_tensors, ctx.use_fast_accum
            ),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def triton_fp8_rowwise_addmm(
    input: torch.Tensor,
    mat1: Optional[torch.Tensor],
    mat2: Optional[torch.Tensor],
    mat1_fp8: torch.Tensor,
    mat2_fp8: torch.Tensor,
    mat1_scale: torch.Tensor,
    mat2_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    use_fast_accum: bool = True,
    is_inference: bool = False,
) -> torch.Tensor:
    """Run the Triton FP8 GEMM with a full-precision training backward."""
    if is_inference:
        return triton_fp8_rowwise_addmm_fwd(
            input,
            mat1_fp8,
            mat2_fp8,
            mat1_scale,
            mat2_scale,
            out_dtype,
            use_fast_accum,
        )
    if mat1 is None or mat2 is None:
        raise ValueError("training requires unquantized mat1 and mat2 tensors")
    return _TritonFP8Addmm.apply(
        input,
        mat1,
        mat2,
        mat1_fp8,
        mat2_fp8,
        mat1_scale,
        mat2_scale,
        out_dtype,
        use_fast_accum,
    )
