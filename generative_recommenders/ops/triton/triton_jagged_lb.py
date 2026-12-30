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

"""Load-balanced Triton kernels for jagged+jagged concat and split.

Tile packed rows and search offsets to find each row's batch. The split
primal also serves as the original concat backward. With skip_left, split
returns an empty A and zeros A's rows in the input gradient.
With is_replace, concat instead writes A's rows with the last len(B[z]) rows
of each A[z] taken from B[z]; each B[z] must fit in its A[z].

Offsets must start at zero, be nondecreasing, and fit the logical row layout.
Trailing rows beyond the offsets are zero-filled. Outputs must be contiguous.
"""

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
import vtc
from generative_recommenders.ops.triton.vtc_packing import (
    _packed_split_block,
    _packed_split_rows,
    _packed_split_tile,
    _split_seed,
)

_NUM_WARPS = 2


@triton.jit
def _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, idx, ADD_B: tl.constexpr):
    key = tl.load(OffsetsA + idx * stride_oa)
    if ADD_B:
        key += tl.load(OffsetsB + idx * stride_ob)
    return key


@triton.jit
def _lb_find_batch_bounds(
    OffsetsA,
    stride_oa,
    OffsetsB,
    stride_ob,
    first_row,
    last_row,
    NUM_BATCH,
    SEARCH_STEPS: tl.constexpr,
    ADD_B: tl.constexpr,
):
    lo_first = tl.full([], 0, tl.int32)
    hi_first = tl.full([], 0, tl.int32) + NUM_BATCH
    lo_last = tl.full([], 0, tl.int32)
    hi_last = tl.full([], 0, tl.int32) + NUM_BATCH
    for _ in tl.range(SEARCH_STEPS):
        active = lo_first < hi_first
        mid = (lo_first + hi_first) >> 1
        advance = active & (
            _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, mid, ADD_B)
            <= first_row
        )
        lo_first = tl.where(advance, mid + 1, lo_first)
        hi_first = tl.where(active & ~advance, mid, hi_first)
        active = lo_last < hi_last
        mid = (lo_last + hi_last) >> 1
        advance = active & (
            _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, mid, ADD_B)
            <= last_row
        )
        lo_last = tl.where(advance, mid + 1, lo_last)
        hi_last = tl.where(active & ~advance, mid, hi_last)
    return lo_first, lo_last


@triton.jit
def _lb_narrow_batches(
    OffsetsA,
    stride_oa,
    OffsetsB,
    stride_ob,
    rows,
    lo_first,
    lo_last,
    ADD_B: tl.constexpr,
):
    lo = tl.zeros_like(rows) + lo_first
    hi = tl.zeros_like(rows) + lo_last
    span = lo_last - lo_first
    while span > 0:
        active = lo < hi
        mid = (lo + hi) >> 1
        advance = active & (
            _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, mid, ADD_B)
            <= rows
        )
        lo = tl.where(advance, mid + 1, lo)
        hi = tl.where(active & ~advance, mid, hi)
        span = span >> 1
    return lo - 1


# Triton TR001: fixed launch configuration, no autotuning.
@triton.jit
def _concat_2D_jagged_jagged_lb_fwd(  # noqa: TR001
    ValuesA,
    ValuesB,
    OffsetsA,
    OffsetsB,
    Out,
    NOUT,
    NUM_BATCH,
    stride_oa,
    stride_ob,
    stride_ar,
    stride_ac,
    stride_br,
    stride_bc,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,
    IS_REPLACE: tl.constexpr = False,
    ROW_ALIGN: tl.constexpr = 1,
    TILE_SEARCH: tl.constexpr = False,
):
    first_row = tl.program_id(0) * BLOCK_N
    rows = first_row + tl.arange(0, BLOCK_N)
    valid = rows < NOUT
    # Largest z with offsets_a[z] + offsets_b[z] <= row, or offsets_a[z] <= row
    # with IS_REPLACE.
    if TILE_SEARCH:
        lo_first, lo_last = _lb_find_batch_bounds(
            OffsetsA,
            stride_oa,
            OffsetsB,
            stride_ob,
            first_row,
            tl.minimum(first_row + BLOCK_N, NOUT) - 1,
            NUM_BATCH,
            SEARCH_STEPS,
            not IS_REPLACE,
        )
        if lo_first == lo_last:
            z0 = lo_first - 1
            end_a = tl.zeros_like(rows) + tl.load(OffsetsA + (z0 + 1) * stride_oa)
            start_b = tl.zeros_like(rows) + tl.load(OffsetsB + z0 * stride_ob)
            end_b = tl.zeros_like(rows) + tl.load(OffsetsB + (z0 + 1) * stride_ob)
            if not IS_REPLACE:
                start_a = tl.zeros_like(rows) + tl.load(OffsetsA + z0 * stride_oa)
        else:
            z = _lb_narrow_batches(
                OffsetsA,
                stride_oa,
                OffsetsB,
                stride_ob,
                rows,
                lo_first,
                lo_last,
                not IS_REPLACE,
            )
            end_a = tl.load(OffsetsA + (z + 1) * stride_oa)
            start_b = tl.load(OffsetsB + z * stride_ob)
            end_b = tl.load(OffsetsB + (z + 1) * stride_ob)
            if not IS_REPLACE:
                start_a = tl.load(OffsetsA + z * stride_oa)
    else:
        lo = tl.zeros([BLOCK_N], tl.int32)
        hi = tl.zeros([BLOCK_N], tl.int32) + NUM_BATCH
        for _ in tl.range(SEARCH_STEPS):
            active = lo < hi
            mid = (lo + hi) >> 1
            boundary = tl.load(OffsetsA + mid * stride_oa)
            if not IS_REPLACE:
                boundary += tl.load(OffsetsB + mid * stride_ob)
            advance = active & (boundary <= rows)
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(active & ~advance, mid, hi)
        z = lo - 1
        end_a = tl.load(OffsetsA + (z + 1) * stride_oa)
        start_b = tl.load(OffsetsB + z * stride_ob)
        end_b = tl.load(OffsetsB + (z + 1) * stride_ob)
        if not IS_REPLACE:
            start_a = tl.load(OffsetsA + z * stride_oa)
    if IS_REPLACE:
        # Output row r of A[z] comes from B row r - end_a + end_b once it is
        # within len(B[z]) of end_a.
        from_a = rows < end_a - (end_b - start_b)
        mapped = valid & (rows < end_a)
        row_a = rows.to(tl.int64) * stride_ar
        row_b = (rows - end_a + end_b).to(tl.int64) * stride_br
    else:
        from_a = rows < end_a + start_b
        mapped = valid & (rows >= start_a + start_b) & (rows < end_a + end_b)
        if SKIP_LEFT:
            # A rows are stored as zeros without being loaded.
            mapped = mapped & ~from_a
        row_a = (rows - start_b).to(tl.int64) * stride_ar
        row_b = (rows - end_a).to(tl.int64) * stride_br
    row_a = tl.multiple_of(row_a, ROW_ALIGN)
    row_b = tl.multiple_of(row_b, ROW_ALIGN)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols[None, :] < D
    load_mask = mapped[:, None] & col_mask
    store_mask = valid[:, None] & col_mask
    ptr_a = ValuesA + row_a[:, None] + cols[None, :] * stride_ac
    ptr_b = ValuesB + row_b[:, None] + cols[None, :] * stride_bc
    # One gather load per row from the side that owns it.
    values = tl.load(tl.where(from_a[:, None], ptr_a, ptr_b), load_mask, other=0)
    out_rows = rows.to(tl.int64)[:, None] * D + cols[None, :]
    tl.store(Out + out_rows, values, store_mask)


@triton.jit
def _concat_2D_jagged_jagged_lb_bwd_side(
    Grad,
    OffsetsOwn,
    stride_own,
    OffsetsOther,
    stride_other,
    Dst,
    N,
    pid,
    NUM_BATCH,
    stride_gr,
    stride_gc,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_A: tl.constexpr,
    IS_REPLACE: tl.constexpr,
    ROW_ALIGN: tl.constexpr,
    TILE_SEARCH: tl.constexpr,
):
    first_row = pid * BLOCK_N
    rows = first_row + tl.arange(0, BLOCK_N)
    valid = rows < N
    # Largest z with offsets_own[z] <= row.
    if TILE_SEARCH:
        lo_first, lo_last = _lb_find_batch_bounds(
            OffsetsOwn,
            stride_own,
            OffsetsOwn,
            stride_own,
            first_row,
            tl.minimum(first_row + BLOCK_N, N) - 1,
            NUM_BATCH,
            SEARCH_STEPS,
            False,
        )
        if lo_first == lo_last:
            z0 = lo_first - 1
            end_own = tl.zeros_like(rows) + tl.load(OffsetsOwn + (z0 + 1) * stride_own)
            other_start = tl.zeros_like(rows) + tl.load(
                OffsetsOther + z0 * stride_other
            )
            other_end = tl.zeros_like(rows) + tl.load(
                OffsetsOther + (z0 + 1) * stride_other
            )
        else:
            z = _lb_narrow_batches(
                OffsetsOwn,
                stride_own,
                OffsetsOwn,
                stride_own,
                rows,
                lo_first,
                lo_last,
                False,
            )
            end_own = tl.load(OffsetsOwn + (z + 1) * stride_own)
            other_start = tl.load(OffsetsOther + z * stride_other)
            other_end = tl.load(OffsetsOther + (z + 1) * stride_other)
    else:
        lo = tl.zeros([BLOCK_N], tl.int32)
        hi = tl.zeros([BLOCK_N], tl.int32) + NUM_BATCH
        for _ in tl.range(SEARCH_STEPS):
            active = lo < hi
            mid = (lo + hi) >> 1
            advance = active & (tl.load(OffsetsOwn + mid * stride_own) <= rows)
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(active & ~advance, mid, hi)
        z = lo - 1
        end_own = tl.load(OffsetsOwn + (z + 1) * stride_own)
        other_start = tl.load(OffsetsOther + z * stride_other)
        other_end = tl.load(OffsetsOther + (z + 1) * stride_other)
    # A row a comes from output row a + offsets_b[z]; B row b comes from
    # output row b + offsets_a[z + 1]. With IS_REPLACE, A row a comes from
    # output row a unless B[z] replaced it, and B row b comes from output row
    # b + offsets_a[z + 1] - offsets_b[z + 1].
    end_mapped = end_own
    if IS_A and IS_REPLACE:
        end_mapped -= other_end - other_start
        src_idx = rows
    elif IS_A:
        src_idx = rows + other_start
    else:
        shift = other_end - end_own if IS_REPLACE else other_end
        src_idx = rows + shift
    mapped = valid & (rows < end_mapped)
    if not IS_A and IS_REPLACE:
        mapped = mapped & (src_idx >= other_start)
    src_rows = tl.multiple_of(src_idx.to(tl.int64) * stride_gr, ROW_ALIGN)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols[None, :] < D
    load_mask = mapped[:, None] & col_mask
    store_mask = valid[:, None] & col_mask
    grad = tl.load(
        Grad + src_rows[:, None] + cols[None, :] * stride_gc, load_mask, other=0
    )
    dst_rows = rows.to(tl.int64)[:, None] * D + cols[None, :]
    tl.store(Dst + dst_rows, grad, store_mask)


# Triton TR001: fixed launch configuration, no autotuning.
@triton.jit
def _concat_2D_jagged_jagged_lb_bwd(  # noqa: TR001
    Grad,
    OffsetsA,
    OffsetsB,
    GradA,
    GradB,
    NA,
    NB,
    NUM_BATCH,
    stride_oa,
    stride_ob,
    stride_gr,
    stride_gc,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_REPLACE: tl.constexpr = False,
    ROW_ALIGN: tl.constexpr = 1,
    TILE_SEARCH_A: tl.constexpr = False,
    TILE_SEARCH_B: tl.constexpr = False,
    num_rows=0,
    PACKED: tl.constexpr = False,
    BLOCK_B: tl.constexpr = 0,
    SKIP_LEFT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    blocks_a = tl.cdiv(NA, BLOCK_N)
    if PACKED:
        # Own an input tile, including any A rows omitted by skip_left.
        # The grid remains proportional to the packed length, and VTC can
        # prove that reverse programs never update the same address.
        first = pid * BLOCK_N
        rows = first + tl.arange(0, BLOCK_N)
        if TILE_SEARCH_A or TILE_SEARCH_B or not BLOCK_B:
            # Search the combined boundaries once for the whole tile and
            # refine only the range of sequences intersecting that tile.
            lo, hi = _lb_find_batch_bounds(
                OffsetsA,
                stride_oa,
                OffsetsB,
                stride_ob,
                first,
                tl.minimum(first + BLOCK_N, num_rows) - 1,
                NUM_BATCH,
                SEARCH_STEPS,
                True,
            )
            z = _lb_narrow_batches(
                OffsetsA, stride_oa, OffsetsB, stride_ob, rows, lo, hi, True
            )
            end_a = tl.load(OffsetsA + (z + 1) * stride_oa)
            start_b = tl.load(OffsetsB + z * stride_ob)
            use_a = rows < end_a + start_b
            row_a = rows - start_b
            row_b = rows - end_a
        else:
            row_a, row_b, use_a = _packed_split_rows(
                rows,
                OffsetsA,
                OffsetsB,
                0,
                0,
                0,
                NUM_BATCH,
                BLOCK_B,
                False,
                False,
                stride_oa,
                stride_ob,
            )

        cols = tl.arange(0, BLOCK_D)
        mask = (rows[:, None] < num_rows) & (cols[None, :] < D)
        if SKIP_LEFT:
            mask = mask & ~use_a[:, None]
        ptrs = Grad + rows[:, None].to(tl.int64) * stride_gr + cols[None, :] * stride_gc
        v = tl.load(ptrs, mask=mask, other=0.0)
        if not SKIP_LEFT:
            out_a = GradA + row_a[:, None].to(tl.int64) * D + cols[None, :]
            tl.store(out_a, v, mask=mask & use_a[:, None])
        out_b = GradB + row_b[:, None].to(tl.int64) * D + cols[None, :]
        tl.store(out_b, v, mask=mask & ~use_a[:, None])
    elif pid < blocks_a:
        # The original output-side layout also handles replacement.
        _concat_2D_jagged_jagged_lb_bwd_side(
            Grad,
            OffsetsA,
            stride_oa,
            OffsetsB,
            stride_ob,
            GradA,
            NA,
            pid,
            NUM_BATCH,
            stride_gr,
            stride_gc,
            D,
            SEARCH_STEPS,
            BLOCK_N,
            BLOCK_D,
            True,
            IS_REPLACE,
            ROW_ALIGN,
            TILE_SEARCH_A,
        )
    else:
        _concat_2D_jagged_jagged_lb_bwd_side(
            Grad,
            OffsetsB,
            stride_ob,
            OffsetsA,
            stride_oa,
            GradB,
            NB,
            pid - blocks_a,
            NUM_BATCH,
            stride_gr,
            stride_gc,
            D,
            SEARCH_STEPS,
            BLOCK_N,
            BLOCK_D,
            False,
            IS_REPLACE,
            ROW_ALIGN,
            TILE_SEARCH_B,
        )


# The launch helpers use plain integer math because they run on every call.
def triton_concat_2D_jagged_jagged_lb_fwd(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    values_out: torch.Tensor,
    skip_left: bool = False,
    is_replace: bool = False,
) -> None:
    """Fill contiguous values_out [Na + Nb, D] with A[z] followed by B[z].

    With skip_left, values_a is not read and the A rows are stored as zeros.
    With is_replace, values_out is [Na, D] and holds A[z] with its last
    len(B[z]) rows replaced by B[z].
    """
    n, d = values_out.shape
    if n == 0 or d == 0:
        return
    num_batch = offsets_a.size(0) - 1
    if num_batch == 0:
        values_out.zero_()
        return
    _launch_concat(
        values_a, values_b, offsets_a, offsets_b, values_out, skip_left, is_replace
    )


_concat_lb_vjp = vtc.autodiff(
    _concat_2D_jagged_jagged_lb_fwd,
    fast_math=True,
    zeroed_grad_args=("ValuesA", "ValuesB"),
)


def triton_concat_lb_vjp(a, b, oa, ob, dy, da, db, is_replace):
    if dy.numel() and oa.numel() > 1:
        _launch_concat(a, b, oa, ob, dy, False, is_replace, (da, db))


def _launch_concat(
    values_a, values_b, offsets_a, offsets_b, values_out, skip_left, is_replace, grads=None
):
    n, d = values_out.shape
    num_batch = offsets_a.size(0) - 1
    block_d = 1 << (d - 1).bit_length()
    if block_d <= 64 and not torch.compiler.is_compiling():
        cand_n = min(512, 8192 // block_d)
        tile_search = n >= 4 * cand_n * num_batch
        block_n = cand_n if tile_search else 16
    else:
        block_n = 16
        tile_search = False
    num_warps = 4 if (tile_search and block_n * block_d > 4096) else _NUM_WARPS
    stride_ar = values_a.stride(0)
    stride_br = values_b.stride(0)
    # Largest power-of-two factor (<= 16) dividing both row strides so
    # tl.multiple_of is valid for any input stride.
    align_mask = int(stride_ar) | int(stride_br) | 16
    if grads is None:
        kernel = _concat_2D_jagged_jagged_lb_fwd
        args = values_a, values_b, offsets_a, offsets_b, values_out
    else:
        kernel = _concat_lb_vjp
        args = (
            vtc.Duplicated(values_a, grads[0]),
            vtc.Duplicated(values_b, grads[1]),
            vtc.Const(offsets_a),
            vtc.Const(offsets_b),
            vtc.DuplicatedNoNeed.from_seed(values_out),
        )
    kernel[((n + block_n - 1) // block_n,)](
        *args,
        n,
        num_batch,
        offsets_a.stride(0),
        offsets_b.stride(0),
        stride_ar,
        values_a.stride(1),
        stride_br,
        values_b.stride(1),
        D=d,
        SEARCH_STEPS=num_batch.bit_length(),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        SKIP_LEFT=skip_left,
        IS_REPLACE=is_replace,
        ROW_ALIGN=align_mask & -align_mask,
        TILE_SEARCH=tile_search,
        num_warps=num_warps,
    )


def triton_concat_2D_jagged_jagged_lb_bwd(
    d_out: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    d_values_a: torch.Tensor,
    d_values_b: torch.Tensor,
    is_replace: bool = False,
) -> None:
    """Split d_out [Na + Nb, D] into contiguous d_values_a [Na, D] and d_values_b [Nb, D].

    A 0-row d_values_a skips the A side, so only d_values_b is written. With
    is_replace, d_out is [Na, D] and the replaced A rows get zero gradient.
    """
    _launch_split(d_out, offsets_a, offsets_b, d_values_a, d_values_b, is_replace)


_split_lb_vjp = vtc.autodiff(
    _concat_2D_jagged_jagged_lb_bwd,
    fast_math=True,
    zeroed_grad_args=("Grad",),
)


def triton_split_lb_vjp(x, oa, ob, da, db):
    x = x.contiguous()
    dx = torch.zeros_like(x)
    _launch_split(x, oa, ob, da, db, False, dx, packed=True)
    return dx


def _launch_split(
    d_out,
    offsets_a,
    offsets_b,
    d_values_a,
    d_values_b,
    is_replace,
    dx=None,
    *,
    packed=False,
):
    na, d = d_values_a.shape
    nb = d_values_b.size(0)
    if (na == 0 and nb == 0) or d == 0:
        return
    num_batch = offsets_a.size(0) - 1
    if num_batch == 0:
        if dx is None:
            d_values_a.zero_()
            d_values_b.zero_()
        return
    num_rows = d_out.size(0)
    packed = packed and 0 < num_rows < 2**30
    block_b = _packed_split_block(num_rows, num_batch) if packed else 0
    # Above the scan limit, the original side-specific search is cheaper
    # for aligned widths. Keep input ownership for scalar half atomics.
    if not block_b and d % 16 == 0:
        packed = False
    block_d = 1 << (d - 1).bit_length()
    if block_d <= 64 and not torch.compiler.is_compiling():
        cand_n = min(512, 8192 // block_d)
        tile_a = na >= 4 * cand_n * num_batch
        tile_b = nb >= 4 * cand_n * num_batch
        block_n = cand_n if (tile_a or tile_b) else 16
    else:
        block_n = 16
        tile_a = False
        tile_b = False
    num_warps = 4 if ((tile_a or tile_b) and block_n * block_d > 4096) else _NUM_WARPS
    stride_gr = d_out.stride(0)
    # Largest power-of-two factor (<= 16) dividing stride_gr so
    # tl.multiple_of is valid for any input stride.
    align_mask = int(stride_gr) | 16
    if packed:
        block_n, num_warps = _packed_split_tile(num_rows, block_d)
        grid = (triton.cdiv(num_rows, block_n),)
    else:
        grid = (triton.cdiv(na, block_n) + triton.cdiv(nb, block_n),)
    if dx is None:
        kernel = _concat_2D_jagged_jagged_lb_bwd
        args = d_out, offsets_a, offsets_b, d_values_a, d_values_b
    else:
        kernel = _split_lb_vjp
        args = (
            vtc.Duplicated(d_out, dx),
            vtc.Const(offsets_a),
            vtc.Const(offsets_b),
            vtc.Const(0) if packed and na == 0 else _split_seed(d_values_a),
            _split_seed(d_values_b),
        )
    kernel[grid](
        *args,
        na,
        nb,
        num_batch,
        offsets_a.stride(0),
        offsets_b.stride(0),
        stride_gr,
        d_out.stride(1),
        D=d,
        SEARCH_STEPS=num_batch.bit_length(),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        IS_REPLACE=is_replace,
        ROW_ALIGN=align_mask & -align_mask,
        TILE_SEARCH_A=tile_a,
        TILE_SEARCH_B=tile_b,
        num_rows=num_rows,
        PACKED=packed,
        BLOCK_B=block_b,
        SKIP_LEFT=packed and na == 0,
        num_warps=num_warps,
    )


def triton_split_2D_jagged_jagged_lb_fwd(
    values: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    values_a: torch.Tensor,
    values_b: torch.Tensor,
) -> None:
    """Split values [Na + Nb, D] into contiguous values_a and values_b.

    Pass a 0-row values_a for skip_left; only values_b is written then.
    """
    _launch_split(values, offsets_a, offsets_b, values_a, values_b, False, packed=True)


def triton_split_2D_jagged_jagged_lb_bwd(
    d_values_a: torch.Tensor,
    d_values_b: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    d_values: torch.Tensor,
    skip_left: bool,
) -> None:
    """Fill contiguous d_values [Na + Nb, D] from d_values_a and d_values_b.

    With skip_left, d_values_a is not read and the A rows get zero gradient.
    """
    triton_concat_2D_jagged_jagged_lb_fwd(
        d_values_a, d_values_b, offsets_a, offsets_b, d_values, skip_left
    )
