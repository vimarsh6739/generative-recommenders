"""Shared storage and indexing for jagged packing."""

import torch
import triton
import triton.language as tl
import vtc


def _concat_input(x):
    # Give even an entirely empty side valid storage for VTC's disjointness
    # checks. No row selects that side. Return the original gradient shape.
    if not x.numel():
        dummy = x.new_empty((1, x.size(-1)))
        grad = torch.zeros_like(dummy)
        return dummy, grad, grad[:0].view_as(x)
    x = x.contiguous()
    grad = torch.zeros_like(x)
    return x, grad, grad


def _split_seed(seed):
    # VTC checks storage ranges for all pointer arguments. An empty side has
    # no valid rows, but still needs a non-null address for masked stores.
    if not seed.numel():
        seed = seed.new_zeros(1)
    return vtc.DuplicatedNoNeed.from_seed(seed)


def _packed_split_block(rows, batches):
    # The rank calculation uses signed 32-bit half-row coordinates. Bound
    # both its range and the number of offset pairs scanned per input row.
    if 0 < rows < 2**30 and 0 < batches <= 128:
        return triton.next_power_of_2(batches)
    return 0


def _split_warps(elements):
    return min(8, max(1, elements // 128))


def _packed_split_tile(rows, cols):
    # Leave hundreds of programs for short sequences. On longer inputs,
    # amortize the offset loads over at most 16 rows / 1024 padded elements.
    tile = max(1, min(16, 1024 // cols, triton.next_power_of_2(rows) // 512))
    return tile, _split_warps(tile * cols)


@triton.jit
def _packed_split_rows(
    row,
    OffsetsA,
    OffsetsB,
    DenseA,
    DenseB,
    prefix,
    batches,
    BLOCK_B: tl.constexpr,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    stride_oa=1,
    stride_ob=1,
):
    # Sequence z consists of B's prefix, A, then the rest of B. At any
    # position in its A interval, subtracting the preceding B rows gives
    # the absolute A index. Cap that ramp at the end of this A interval.
    # Earlier intervals have smaller caps and later ones subtract more B,
    # so the max of the ramps counts all preceding A rows, even across gaps.
    z = tl.arange(0, BLOCK_B)
    if IS_DENSE_A:
        a_end = tl.where(z < batches, (z + 1) * DenseA, 0)
    else:
        a_end = tl.load(OffsetsA + (z + 1) * stride_oa, z < batches, 0).to(tl.int32)
    if IS_DENSE_B:
        b_start = tl.where(z < batches, z * DenseB, 0)
    else:
        b_start = tl.load(OffsetsB + z * stride_ob, z < batches, 0).to(tl.int32)

    # Evaluate at row + 1/2 in doubled units. Only a row inside an A
    # interval contributes a half, so the low bit also identifies its side.
    progress = 2 * (tl.expand_dims(row, -1) - b_start - prefix) + 1
    rank = tl.maximum(tl.max(tl.minimum(progress, 2 * a_end), axis=-1), 0)
    row_a = rank >> 1
    return row_a, row - row_a, (rank & 1) != 0
