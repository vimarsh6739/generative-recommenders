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

# pyre-unsafe

#!/usr/bin/env python3


from typing import Optional, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
import vtc
from generative_recommenders.common import (
    switch_to_contiguous_if_needed,
    triton_autotune,
)
from generative_recommenders.ops.triton.vtc_packing import (
    _concat_input,
    _packed_split_block,
    _packed_split_rows,
    _split_seed,
    _split_sequence_rows,
    _split_warps,
)
from generative_recommenders.ops.utils import is_sm100_plus, maybe_register_custom_op


def _triton_concat_2D_jagged_internal(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    values_out: torch.Tensor,
    max_seq_len: int,
    B: int,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    D: int,
    n_prefix_from_B: int,
    is_dense_a: bool,
    is_dense_b: bool,
    BLOCK_D: int,
    skip_left: bool = False,
) -> None:
    if is_sm100_plus():

        def grid(meta):
            return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

        concat_2D_jagged_multirow[grid](
            ValuesA=values_a,
            ValuesB=values_b,
            OffsetsA=offsets_a,
            OffsetsB=offsets_b,
            MaxLenA=max_len_a,
            MaxLenB=max_len_b,
            Out=values_out,
            D=D,
            stride_ad=values_a.stride(-2),
            stride_bd=values_b.stride(-2),
            stride_od=values_out.stride(-2),
            n_prefix_from_B=n_prefix_from_B,
            IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
            IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
            BLOCK_D=BLOCK_D,  # pyre-ignore[6]
            SKIP_LEFT=skip_left,  # pyre-ignore[6]
        )
    else:
        # TODO: teach the single-row kernels SKIP_LEFT so callers stop having to
        # predict the dispatch; then this assert can go away.
        assert not skip_left, (
            "skip_left=True reached the single-row fallback, which has no "
            "SKIP_LEFT parameter and always loads seq_len_a rows from ValuesA. "
            "Callers must pass `skip_left and is_sm100_plus()`."
        )
        _concat_2D_jagged[(max_seq_len, B)](
            ValuesA=values_a,
            ValuesB=values_b,
            OffsetsA=offsets_a,
            OffsetsB=offsets_b,
            MaxLenA=max_len_a,
            MaxLenB=max_len_b,
            Out=values_out,
            D=D,
            stride_ad=values_a.stride(-2),
            stride_bd=values_b.stride(-2),
            stride_od=values_out.stride(-2),
            n_prefix_from_B=n_prefix_from_B,
            IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
            IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
            BLOCK_D=BLOCK_D,  # pyre-ignore[6]
        )


def _triton_split_2D_jagged_internal(
    jagged_in: torch.Tensor,
    max_seq_len: int,
    B: int,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    out_a: torch.Tensor,
    out_b: torch.Tensor,
    D: int,
    n_prefix_to_B: int,
    is_dense_a: bool,
    is_dense_b: bool,
    BLOCK_D: int,
    skip_left: bool = False,
) -> None:
    if is_sm100_plus():

        def grid(meta):
            return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

        split_2D_jagged_multirow[grid](
            JaggedIn=jagged_in,
            OffsetsA=offsets_a,
            OffsetsB=offsets_b,
            MaxLenA=max_len_a,
            MaxLenB=max_len_b,
            OutA=out_a,
            OutB=out_b,
            D=D,
            stride_id=jagged_in.stride(0),
            stride_ad=out_a.stride(0),
            stride_bd=out_b.stride(0),
            n_prefix_to_B=n_prefix_to_B,
            IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
            IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
            BLOCK_D=BLOCK_D,  # pyre-ignore[6]
            SKIP_LEFT=skip_left,  # pyre-ignore[6]
        )
    else:
        assert not skip_left, (
            "skip_left=True reached the single-row fallback, which has no "
            "SKIP_LEFT parameter and always stores seq_len_a rows into OutA. "
            "Callers must pass `skip_left and is_sm100_plus()`."
        )
        block_b = _packed_split_block(jagged_in.size(0), B)
        single_grid = (jagged_in.size(0),) if block_b else (max_seq_len, B)
        _split_2D_jagged[single_grid](
            JaggedIn=jagged_in,
            OffsetsA=offsets_a,
            OffsetsB=offsets_b,
            MaxLenA=max_len_a,
            MaxLenB=max_len_b,
            OutA=out_a,
            OutB=out_b,
            D=D,
            stride_id=jagged_in.stride(0),
            stride_ad=out_a.stride(0),
            stride_bd=out_b.stride(0),
            n_prefix_to_B=n_prefix_to_B,
            IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
            IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
            BLOCK_D=BLOCK_D,  # pyre-ignore[6]
            batches=B,
            BLOCK_B=block_b,
            num_warps=_split_warps(BLOCK_D) if block_b else 4,
        )


def _jagged_batch_size(
    total_len: int,
    offsets: Optional[torch.Tensor],
    max_len: Optional[int],
) -> int:
    if offsets is not None:
        return offsets.shape[0] - 1
    assert max_len is not None
    return total_len // max_len


@maybe_register_custom_op(
    "generative_recommenders::triton_concat_2D_jagged_fwd", mutates_args=()
)
def triton_concat_2D_jagged_fwd(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    n_prefix_from_B: int,
) -> torch.Tensor:
    values_a = switch_to_contiguous_if_needed(values_a)
    values_b = switch_to_contiguous_if_needed(values_b)
    total_len_a, D = values_a.shape
    total_len_b = values_b.shape[0]
    B = _jagged_batch_size(total_len_b, offsets_b, max_len_b)
    values_out = torch.empty(
        (total_len_a + total_len_b, D), device=values_a.device, dtype=values_a.dtype
    )
    _triton_concat_2D_jagged_internal(
        values_a=values_a,
        values_b=values_b,
        values_out=values_out,
        max_seq_len=max_seq_len,
        B=B,
        offsets_a=offsets_a,
        offsets_b=offsets_b,
        max_len_a=max_len_a,
        max_len_b=max_len_b,
        D=D,
        n_prefix_from_B=n_prefix_from_B,
        is_dense_a=offsets_a is None,
        is_dense_b=offsets_b is None,
        BLOCK_D=triton.next_power_of_2(D),
    )
    return values_out


@triton_concat_2D_jagged_fwd.register_fake
def _(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    n_prefix_from_B: int,
) -> torch.Tensor:
    return values_a.new_empty(
        (values_a.shape[0] + values_b.shape[0], values_a.shape[1])
    )


@maybe_register_custom_op(
    "generative_recommenders::triton_split_2D_jagged_fwd", mutates_args=()
)
def triton_split_2D_jagged_fwd(
    values: torch.Tensor,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    total_len_a: int,
    total_len_b: int,
    n_prefix_to_B: int,
    zero_init_a: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    values = switch_to_contiguous_if_needed(values)
    D = values.shape[1]
    B = (
        offsets_a.shape[0] - 1
        if offsets_a is not None
        else _jagged_batch_size(total_len_b, offsets_b, max_len_b)
    )
    alloc_a = torch.zeros if zero_init_a else torch.empty
    values_a = alloc_a((total_len_a, D), device=values.device, dtype=values.dtype)
    values_b = torch.empty((total_len_b, D), device=values.device, dtype=values.dtype)
    _triton_split_2D_jagged_internal(
        jagged_in=values,
        max_seq_len=max_seq_len,
        B=B,
        offsets_a=offsets_a,
        offsets_b=offsets_b,
        max_len_a=max_len_a,
        max_len_b=max_len_b,
        out_a=values_a,
        out_b=values_b,
        D=D,
        n_prefix_to_B=n_prefix_to_B,
        is_dense_a=offsets_a is None,
        is_dense_b=offsets_b is None,
        BLOCK_D=triton.next_power_of_2(D),
    )
    return values_a, values_b


@triton_split_2D_jagged_fwd.register_fake
def _(
    values: torch.Tensor,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    total_len_a: int,
    total_len_b: int,
    n_prefix_to_B: int,
    zero_init_a: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = values.shape[1]
    return values.new_empty((total_len_a, D)), values.new_empty((total_len_b, D))


def _get_concat_split_2d_jagged_multirow_configs():
    configs = []
    for BLOCK_N in [1, 2, 4, 8]:
        for num_warps in [1, 2, 4]:
            configs.append(
                triton.Config(
                    {"BLOCK_N": BLOCK_N},
                    num_warps=num_warps,
                )
            )
    return configs


@triton.jit
def _concat_2D_jagged_multirow(
    ValuesA,
    ValuesB,
    OffsetsA,
    OffsetsB,
    MaxLenA,
    MaxLenB,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_od,
    n_prefix_from_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    off_z = tl.program_id(1)
    block_n = tl.program_id(0)

    if IS_DENSE_A:
        seq_start_a = off_z * MaxLenA
        seq_len_a = MaxLenA
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
    if IS_DENSE_B:
        seq_start_b = off_z * MaxLenB
        seq_len_b = MaxLenB
    else:
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b
    seq_len = seq_len_a + seq_len_b

    start_n = block_n * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    valid_mask = offs_n < seq_len

    out_seq_start = seq_start_a + seq_start_b + offs_n
    out_ptrs = Out + out_seq_start[:, None].to(tl.int64) * stride_od + offs_d[None, :]

    from_prefix_b_mask = (offs_n < n_prefix_from_B) & valid_mask
    from_a_mask = (
        (offs_n >= n_prefix_from_B)
        & (offs_n < seq_len_a + n_prefix_from_B)
        & valid_mask
    )
    from_suffix_b_mask = (offs_n >= seq_len_a + n_prefix_from_B) & valid_mask

    in_b1_ptrs = (
        ValuesB
        + (offs_n[:, None] + seq_start_b).to(tl.int64) * stride_bd
        + offs_d[None, :]
    )
    v_b1 = tl.load(
        in_b1_ptrs, mask=from_prefix_b_mask[:, None] & (offs_d[None, :] < D), other=0.0
    )
    tl.store(out_ptrs, v_b1, mask=from_prefix_b_mask[:, None] & (offs_d[None, :] < D))

    if not SKIP_LEFT:
        off_a = offs_n - n_prefix_from_B
        in_a_ptrs = (
            ValuesA
            + (off_a[:, None] + seq_start_a).to(tl.int64) * stride_ad
            + offs_d[None, :]
        )
        v_a = tl.load(
            in_a_ptrs, mask=from_a_mask[:, None] & (offs_d[None, :] < D), other=0.0
        )
    else:
        # ValuesA is a 0-row placeholder, but Out spans both halves and the caller
        # still has to end up with a defined left region. These blocks are launched
        # either way, so zero-filling here replaces a caller-side memset over the
        # whole buffer with stores the grid was already going to pay for.
        v_a = tl.zeros([BLOCK_N, BLOCK_D], dtype=Out.dtype.element_ty)
    tl.store(out_ptrs, v_a, mask=from_a_mask[:, None] & (offs_d[None, :] < D))

    off_b = offs_n - seq_len_a
    in_b2_ptrs = (
        ValuesB
        + (off_b[:, None] + seq_start_b).to(tl.int64) * stride_bd
        + offs_d[None, :]
    )
    v_b2 = tl.load(
        in_b2_ptrs, mask=from_suffix_b_mask[:, None] & (offs_d[None, :] < D), other=0.0
    )
    tl.store(out_ptrs, v_b2, mask=from_suffix_b_mask[:, None] & (offs_d[None, :] < D))


@triton_autotune(
    configs=_get_concat_split_2d_jagged_multirow_configs(),
    key=["BLOCK_D"],
)
@triton.jit
def concat_2D_jagged_multirow(
    ValuesA,
    ValuesB,
    OffsetsA,
    OffsetsB,
    MaxLenA,
    MaxLenB,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_od,
    n_prefix_from_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    _concat_2D_jagged_multirow(
        ValuesA,
        ValuesB,
        OffsetsA,
        OffsetsB,
        MaxLenA,
        MaxLenB,
        Out,
        D,
        stride_ad,
        stride_bd,
        stride_od,
        n_prefix_from_B,
        IS_DENSE_A,
        IS_DENSE_B,
        BLOCK_D,
        BLOCK_N,
        SKIP_LEFT,
    )


@triton.jit
def _split_2D_jagged_multirow(
    JaggedIn,
    OffsetsA,
    OffsetsB,
    MaxLenA,
    MaxLenB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    off_z = tl.program_id(1)
    block_n = tl.program_id(0)

    if IS_DENSE_A:
        seq_start_a = off_z * MaxLenA
        seq_len_a = MaxLenA
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
    if IS_DENSE_B:
        seq_start_b = off_z * MaxLenB
        seq_len_b = MaxLenB
    else:
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b
    seq_len = seq_len_a + seq_len_b
    seq_start = seq_start_a + seq_start_b

    start_n = block_n * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)

    valid_mask = offs_n < seq_len

    in_ptrs = (
        JaggedIn
        + (seq_start + offs_n[:, None]).to(tl.int64) * stride_id
        + offs_d[None, :]
    )

    v = tl.load(in_ptrs, mask=valid_mask[:, None] & (offs_d[None, :] < D), other=0.0)

    to_prefix_b_mask = (offs_n < n_prefix_to_B) & valid_mask
    to_a_mask = (
        (offs_n >= n_prefix_to_B) & (offs_n < seq_len_a + n_prefix_to_B) & valid_mask
    )
    to_suffix_b_mask = (offs_n >= seq_len_a + n_prefix_to_B) & valid_mask

    out_b1_ptrs = (
        OutB
        + (offs_n[:, None] + seq_start_b).to(tl.int64) * stride_bd
        + offs_d[None, :]
    )
    tl.store(out_b1_ptrs, v, mask=to_prefix_b_mask[:, None] & (offs_d[None, :] < D))

    if not SKIP_LEFT:
        off_a = offs_n - n_prefix_to_B
        out_a_ptrs = (
            OutA
            + (off_a[:, None] + seq_start_a).to(tl.int64) * stride_ad
            + offs_d[None, :]
        )
        tl.store(out_a_ptrs, v, mask=to_a_mask[:, None] & (offs_d[None, :] < D))

    off_b = offs_n - seq_len_a
    out_b2_ptrs = (
        OutB + (off_b[:, None] + seq_start_b).to(tl.int64) * stride_bd + offs_d[None, :]
    )
    tl.store(out_b2_ptrs, v, mask=to_suffix_b_mask[:, None] & (offs_d[None, :] < D))


@triton_autotune(
    configs=_get_concat_split_2d_jagged_multirow_configs(),
    key=["BLOCK_D"],
)
@triton.jit
def split_2D_jagged_multirow(
    JaggedIn,
    OffsetsA,
    OffsetsB,
    MaxLenA,
    MaxLenB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    _split_2D_jagged_multirow(
        JaggedIn,
        OffsetsA,
        OffsetsB,
        MaxLenA,
        MaxLenB,
        OutA,
        OutB,
        D,
        stride_id,
        stride_ad,
        stride_bd,
        n_prefix_to_B,
        IS_DENSE_A,
        IS_DENSE_B,
        BLOCK_D,
        BLOCK_N,
        SKIP_LEFT,
    )


@triton.jit
def _concat_2D_jagged(
    ValuesA,
    ValuesB,
    OffsetsA,
    OffsetsB,
    MaxLenA,
    MaxLenB,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_od,
    n_prefix_from_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    off_z = tl.program_id(1)
    off_n = tl.program_id(0)
    if IS_DENSE_A:
        seq_start_a = off_z * MaxLenA
        seq_len_a = MaxLenA
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
    if IS_DENSE_B:
        seq_start_b = off_z * MaxLenB
        seq_len_b = MaxLenB
    else:
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b
    seq_len = seq_len_a + seq_len_b
    if off_n >= seq_len:
        return
    offs_d = tl.arange(0, BLOCK_D)
    out_seq_start = seq_start_a + seq_start_b + off_n
    out_ptrs = Out + out_seq_start.to(tl.int64) * stride_od + offs_d
    if off_n < n_prefix_from_B:
        in_ptrs = ValuesB + (off_n + seq_start_b).to(tl.int64) * stride_bd + offs_d
    elif off_n < seq_len_a + n_prefix_from_B:
        in_ptrs = (
            ValuesA
            + (off_n - n_prefix_from_B + seq_start_a).to(tl.int64) * stride_ad
            + offs_d
        )
    else:
        in_ptrs = (
            ValuesB
            + (off_n - seq_len_a + seq_start_b).to(tl.int64) * stride_bd
            + offs_d
        )
    v = tl.load(in_ptrs, mask=offs_d < D)
    tl.store(out_ptrs, v, mask=offs_d < D)


@triton.jit
def _split_2D_jagged(
    JaggedIn,
    OffsetsA,
    OffsetsB,
    MaxLenA,
    MaxLenB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    batches=0,
    BLOCK_B: tl.constexpr = 0,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    if BLOCK_B:
        row_a, row_b, use_a = _packed_split_rows(
            row,
            OffsetsA,
            OffsetsB,
            MaxLenA,
            MaxLenB,
            n_prefix_to_B,
            batches,
            BLOCK_B,
            IS_DENSE_A,
            IS_DENSE_B,
        )
    else:
        row, row_a, row_b, use_a, valid = _split_sequence_rows(
            row,
            MaxLenA,
            MaxLenB,
            OffsetsA,
            OffsetsB,
            n_prefix_to_B,
            IS_DENSE_A,
            IS_DENSE_B,
            False,
        )
        mask = mask & valid

    # Separate destinations make both incoming cotangents read-only in
    # the reverse, including when only the right output has a nonzero seed.
    v = tl.load(JaggedIn + row.to(tl.int64) * stride_id + cols, mask=mask)
    tl.store(OutA + row_a.to(tl.int64) * stride_ad + cols, v, mask=mask & use_a)
    tl.store(OutB + row_b.to(tl.int64) * stride_bd + cols, v, mask=mask & ~use_a)


def _multirow_config(tuner, width, *tensors):
    # Fake forwards do not tune. At execution, use the config belonging
    # to this forward, even if another shape ran before its backward.
    key = (
        triton.next_power_of_2(width),
        *(str(t.dtype) for t in tensors if t is not None),
    )
    tuned = tuner.cache.get(key)
    return (tuned if tuned is not None else tuner.configs[0]).all_kwargs()


_concat_single_vjp = vtc.autodiff(
    _concat_2D_jagged,
    fast_math=True,
    zeroed_grad_args=("ValuesA", "ValuesB"),
)
_concat_multi_vjp = vtc.autodiff(
    concat_2D_jagged_multirow.fn,
    fast_math=True,
    zeroed_grad_args=("ValuesA", "ValuesB"),
)


@maybe_register_custom_op(
    "generative_recommenders::vtc_concat_2D_jagged_bwd", mutates_args=()
)
def _vtc_concat_backward(
    dy: torch.Tensor,
    oa: Optional[torch.Tensor],
    ob: Optional[torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    prefix: int,
    multirow: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not dy.numel():
        return torch.zeros_like(a), torch.zeros_like(b)
    a, da, result_a = _concat_input(a)
    b, db, result_b = _concat_input(b)
    width = dy.size(1)
    batches = _jagged_batch_size(result_b.size(0), ob, max_len_b)
    if not multirow:
        kernel = _concat_single_vjp
        grid = (max_seq_len, batches)
        config = {}
    else:
        kernel = _concat_multi_vjp
        config = _multirow_config(concat_2D_jagged_multirow, width, a, b, oa, ob, dy)
        grid = (triton.cdiv(max_seq_len, config["BLOCK_N"]), batches)
    kernel[grid](
        ValuesA=vtc.Duplicated(a, da),
        ValuesB=vtc.Duplicated(b, db),
        OffsetsA=vtc.Const(oa),
        OffsetsB=vtc.Const(ob),
        MaxLenA=max_len_a,
        MaxLenB=max_len_b,
        Out=vtc.DuplicatedNoNeed.from_seed(dy),
        D=width,
        stride_ad=width,
        stride_bd=width,
        stride_od=width,
        n_prefix_from_B=prefix,
        IS_DENSE_A=oa is None,
        IS_DENSE_B=ob is None,
        BLOCK_D=triton.next_power_of_2(width),
        **config,
    )
    return result_a, result_b


@_vtc_concat_backward.register_fake
def _(
    dy: torch.Tensor,
    oa: Optional[torch.Tensor],
    ob: Optional[torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    prefix: int,
    multirow: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(a, memory_format=torch.contiguous_format),
        torch.empty_like(b, memory_format=torch.contiguous_format),
    )


def _concat_backward(ctx, dy):
    return _vtc_concat_backward(
        dy,
        *ctx.saved_tensors,
        ctx.max_seq_len,
        ctx.max_len_a,
        ctx.max_len_b,
        ctx.n_prefix_from_B,
        ctx.multirow,
    )


class _Concat2DJaggedFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        values_a: torch.Tensor,
        values_b: torch.Tensor,
        max_len_a: Optional[int],
        max_len_b: Optional[int],
        offsets_a: Optional[torch.Tensor],
        offsets_b: Optional[torch.Tensor],
        n_prefix_from_B: int,
    ):
        assert offsets_a is not None or max_len_a is not None
        assert offsets_b is not None or max_len_b is not None
        values_out = triton_concat_2D_jagged_fwd(
            values_a,
            values_b,
            offsets_a,
            offsets_b,
            max_seq_len,
            max_len_a,
            max_len_b,
            n_prefix_from_B,
        )
        ctx.save_for_backward(offsets_a, offsets_b, values_a, values_b)
        ctx.multirow = is_sm100_plus()
        ctx.max_seq_len = max_seq_len
        ctx.max_len_a = max_len_a
        ctx.max_len_b = max_len_b
        ctx.n_prefix_from_B = n_prefix_from_B
        return values_out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, d_out: torch.Tensor
    ) -> Tuple[None, torch.Tensor, torch.Tensor, None, None, None, None, None]:
        da, db = _concat_backward(ctx, d_out)
        return None, da, db, None, None, None, None, None


_split_single_vjp = vtc.autodiff(
    _split_2D_jagged,
    fast_math=True,
    zeroed_grad_args=("JaggedIn",),
)
_split_multi_vjp = vtc.autodiff(
    split_2D_jagged_multirow.fn, fast_math=True, zeroed_grad_args=("JaggedIn",)
)


@maybe_register_custom_op(
    "generative_recommenders::vtc_split_2D_jagged_bwd", mutates_args=()
)
def _vtc_split_backward(
    da: torch.Tensor,
    db: torch.Tensor,
    oa: Optional[torch.Tensor],
    ob: Optional[torch.Tensor],
    values: torch.Tensor,
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    prefix: int,
    multirow: bool,
    skip_left: bool,
) -> torch.Tensor:
    values = values.contiguous()
    dx = torch.zeros_like(values)
    if not dx.numel():
        return dx
    width = values.size(1)
    batches = (
        oa.size(0) - 1
        if oa is not None
        else _jagged_batch_size(db.size(0), ob, max_len_b)
    )
    if not multirow:
        kernel = _split_single_vjp
        block_b = _packed_split_block(values.size(0), batches)
        grid = (values.size(0),) if block_b else (max_seq_len, batches)
        config = dict(batches=batches, BLOCK_B=block_b)
        if block_b:
            config["num_warps"] = _split_warps(triton.next_power_of_2(width))
    else:
        kernel = _split_multi_vjp
        config = _multirow_config(
            split_2D_jagged_multirow, width, values, oa, ob, da, db
        )
        config["SKIP_LEFT"] = skip_left
        grid = (triton.cdiv(max_seq_len, config["BLOCK_N"]), batches)
    kernel[grid](
        JaggedIn=vtc.Duplicated(values, dx),
        OffsetsA=vtc.Const(oa),
        OffsetsB=vtc.Const(ob),
        MaxLenA=max_len_a,
        MaxLenB=max_len_b,
        OutA=_split_seed(da),
        OutB=_split_seed(db),
        D=width,
        stride_id=width,
        stride_ad=width,
        stride_bd=width,
        n_prefix_to_B=prefix,
        IS_DENSE_A=oa is None,
        IS_DENSE_B=ob is None,
        BLOCK_D=triton.next_power_of_2(width),
        **config,
    )
    return dx


@_vtc_split_backward.register_fake
def _(
    da: torch.Tensor,
    db: torch.Tensor,
    oa: Optional[torch.Tensor],
    ob: Optional[torch.Tensor],
    values: torch.Tensor,
    max_seq_len: int,
    max_len_a: Optional[int],
    max_len_b: Optional[int],
    prefix: int,
    multirow: bool,
    skip_left: bool,
) -> torch.Tensor:
    return torch.empty_like(values, memory_format=torch.contiguous_format)


def _split_backward(ctx, da, db):
    return _vtc_split_backward(
        da,
        db,
        *ctx.saved_tensors,
        ctx.max_seq_len,
        ctx.max_len_a,
        ctx.max_len_b,
        ctx.n_prefix_to_B,
        ctx.multirow,
        ctx.skip_left,
    )


class _Split2DJaggedFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        values: torch.Tensor,
        total_len_left: Optional[int],
        total_len_right: Optional[int],
        max_len_a: Optional[int],
        max_len_b: Optional[int],
        offsets_a: Optional[torch.Tensor],
        offsets_b: Optional[torch.Tensor],
        n_prefix_to_B: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        total_seq_len = values.shape[0]
        if offsets_a is None:
            assert offsets_b is not None and max_len_a is not None
            total_len_a = max_len_a * (offsets_b.shape[0] - 1)
            total_len_b = total_seq_len - total_len_a
        elif offsets_b is None:
            assert max_len_b is not None
            total_len_b = max_len_b * (offsets_a.shape[0] - 1)
            total_len_a = total_seq_len - total_len_b
        elif total_len_left is not None and total_len_right is not None:
            assert total_len_left + total_len_right == total_seq_len
            total_len_a = total_len_left
            total_len_b = total_len_right
        else:
            # Data-dependent; pass the totals to keep shapes static.
            total_len_a = int(offsets_a[-1].item())
            total_len_b = total_seq_len - total_len_a
        values_a, values_b = triton_split_2D_jagged_fwd(
            values,
            offsets_a,
            offsets_b,
            max_seq_len,
            max_len_a,
            max_len_b,
            total_len_a,
            total_len_b,
            n_prefix_to_B,
            False,
        )
        ctx.save_for_backward(offsets_a, offsets_b, values)
        ctx.multirow = is_sm100_plus()
        ctx.skip_left = False
        ctx.max_seq_len = max_seq_len
        ctx.max_len_a = max_len_a
        ctx.max_len_b = max_len_b
        ctx.n_prefix_to_B = n_prefix_to_B
        return values_a, values_b

    @staticmethod
    def backward(
        ctx, *d_values
    ) -> Tuple[None, torch.Tensor, None, None, None, None, None, None, None]:
        dx = _split_backward(ctx, *d_values)
        return None, dx, None, None, None, None, None, None, None


@torch.jit.unused
@torch.fx.wrap
def triton_concat_2D_jagged(
    max_seq_len: int,
    values_left: torch.Tensor,
    values_right: torch.Tensor,
    max_len_left: Optional[int],
    max_len_right: Optional[int],
    offsets_left: Optional[torch.Tensor],
    offsets_right: Optional[torch.Tensor],
    n_prefix_from_right: int = 0,
) -> torch.Tensor:
    return _Concat2DJaggedFunction.apply(
        max_seq_len,
        values_left,
        values_right,
        max_len_left,
        max_len_right,
        offsets_left,
        offsets_right,
        n_prefix_from_right,
    )


@torch.jit.unused
@torch.fx.wrap
def triton_split_2D_jagged(
    max_seq_len: int,
    values: torch.Tensor,
    total_len_left: Optional[int],
    total_len_right: Optional[int],
    max_len_left: Optional[int],
    max_len_right: Optional[int],
    offsets_left: Optional[torch.Tensor],
    offsets_right: Optional[torch.Tensor],
    n_prefix_to_right: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _Split2DJaggedFunction.apply(
        max_seq_len,
        values,
        total_len_left,
        total_len_right,
        max_len_left,
        max_len_right,
        offsets_left,
        offsets_right,
        n_prefix_to_right,
    )


class _Concat2DJaggedMultirowFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        values_left: torch.Tensor,
        values_right: torch.Tensor,
        max_len_left: Optional[int],
        max_len_right: Optional[int],
        offsets_left: Optional[torch.Tensor],
        offsets_right: Optional[torch.Tensor],
        n_prefix_from_right: int,
    ) -> torch.Tensor:
        values_left = switch_to_contiguous_if_needed(values_left)
        values_right = switch_to_contiguous_if_needed(values_right)
        is_dense_left = offsets_left is None
        is_dense_right = offsets_right is None
        total_len_left, D = values_left.shape
        total_len_right, _ = values_right.shape
        if is_dense_left:
            assert max_len_left is not None
            B = total_len_left // max_len_left
        else:
            assert offsets_left is not None
            B = offsets_left.shape[0] - 1
        if is_dense_right:
            assert max_len_right is not None
            B = total_len_right // max_len_right
        else:
            assert offsets_right is not None
            B = offsets_right.shape[0] - 1
        total_seq_len = total_len_left + total_len_right
        BLOCK_D = triton.next_power_of_2(D)
        values_out = torch.empty(
            (total_seq_len, D), device=values_left.device, dtype=values_left.dtype
        )

        def grid(meta):
            return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

        concat_2D_jagged_multirow[grid](
            ValuesA=values_left,
            ValuesB=values_right,
            OffsetsA=offsets_left,
            OffsetsB=offsets_right,
            MaxLenA=max_len_left,
            MaxLenB=max_len_right,
            Out=values_out,
            D=D,
            stride_ad=values_left.stride(-2),
            stride_bd=values_right.stride(-2),
            stride_od=values_out.stride(-2),
            n_prefix_from_B=n_prefix_from_right,
            IS_DENSE_A=is_dense_left,
            IS_DENSE_B=is_dense_right,
            BLOCK_D=BLOCK_D,
        )
        ctx.save_for_backward(offsets_left, offsets_right, values_left, values_right)
        ctx.multirow = True
        ctx.max_seq_len = max_seq_len
        ctx.max_len_a = max_len_left
        ctx.max_len_b = max_len_right
        ctx.n_prefix_from_B = n_prefix_from_right
        return values_out

    @staticmethod
    def backward(ctx, d_out):
        da, db = _concat_backward(ctx, d_out)
        return None, da, db, None, None, None, None, None


class _Split2DJaggedMultirowFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        values: torch.Tensor,
        total_len_left: Optional[int],
        total_len_right: Optional[int],
        max_len_left: Optional[int],
        max_len_right: Optional[int],
        offsets_left: Optional[torch.Tensor],
        offsets_right: Optional[torch.Tensor],
        skip_left: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        values = switch_to_contiguous_if_needed(values)
        is_dense_left: bool = offsets_left is None
        is_dense_right: bool = offsets_right is None
        total_seq_len, D = values.shape

        if is_dense_left:
            assert is_dense_right is False
            assert offsets_right is not None
            assert max_len_left is not None
            B = offsets_right.shape[0] - 1
            total_len_a = max_len_left * B
            total_len_b = total_seq_len - total_len_a
        elif is_dense_right:
            assert is_dense_left is False
            assert offsets_left is not None
            assert max_len_right is not None
            B = offsets_left.shape[0] - 1
            total_len_b = max_len_right * B
            total_len_a = total_seq_len - total_len_b
        else:
            assert offsets_left is not None and offsets_right is not None
            B = offsets_left.shape[0] - 1
            if total_len_left is not None and total_len_right is not None:
                assert total_len_left + total_len_right == total_seq_len
                total_len_a = total_len_left
                total_len_b = total_len_right
            else:
                total_len_a = int(offsets_left[-1].item())
                total_len_b = values.size(0) - total_len_a

        BLOCK_D = triton.next_power_of_2(D)
        if skip_left:
            # split_2D_jagged_multirow guards OutA and stride_ad behind
            # `if not SKIP_LEFT`, so the 0-row buffer is never dereferenced.
            values_a = torch.empty((0, D), device=values.device, dtype=values.dtype)
        else:
            values_a = torch.empty(
                (total_len_a, D), device=values.device, dtype=values.dtype
            )
        values_b = torch.empty(
            (total_len_b, D), device=values.device, dtype=values.dtype
        )

        def grid(meta):
            return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

        split_2D_jagged_multirow[grid](
            JaggedIn=values,
            OffsetsA=offsets_left,
            OffsetsB=offsets_right,
            MaxLenA=max_len_left,
            MaxLenB=max_len_right,
            OutA=values_a,
            OutB=values_b,
            D=D,
            stride_id=values.stride(-2),
            stride_ad=values_a.stride(-2),
            stride_bd=values_b.stride(-2),
            n_prefix_to_B=0,
            IS_DENSE_A=is_dense_left,
            IS_DENSE_B=is_dense_right,
            BLOCK_D=BLOCK_D,
            SKIP_LEFT=skip_left,
        )

        ctx.save_for_backward(offsets_left, offsets_right, values)
        ctx.multirow = True
        ctx.max_seq_len = max_seq_len
        ctx.max_len_a = max_len_left
        ctx.max_len_b = max_len_right
        ctx.n_prefix_to_B = 0
        ctx.skip_left = skip_left
        return values_a, values_b

    @staticmethod
    def backward(ctx, *d_values):
        dx = _split_backward(ctx, *d_values)
        return None, dx, None, None, None, None, None, None, None


@torch.jit.unused
@torch.fx.wrap
def triton_concat_2D_jagged_multirow(
    max_seq_len: int,
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    max_len_a: int,
    max_len_b: int,
) -> torch.Tensor:
    return _Concat2DJaggedMultirowFunction.apply(
        max_seq_len,
        values_a,
        values_b,
        max_len_a,
        max_len_b,
        offsets_a,
        offsets_b,
        0,
    )


@torch.jit.unused
@torch.fx.wrap
def triton_split_2D_jagged_multirow(
    max_seq_len: int,
    values: torch.Tensor,
    total_len_left: Optional[int] = None,
    total_len_right: Optional[int] = None,
    max_len_left: Optional[int] = None,
    max_len_right: Optional[int] = None,
    offsets_left: Optional[torch.Tensor] = None,
    offsets_right: Optional[torch.Tensor] = None,
    skip_left: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _Split2DJaggedMultirowFunction.apply(
        max_seq_len,
        values,
        total_len_left,
        total_len_right,
        max_len_left,
        max_len_right,
        offsets_left,
        offsets_right,
        skip_left,
    )
