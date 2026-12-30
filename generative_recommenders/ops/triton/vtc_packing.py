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


def _split_scan_width(values, batches, max_len):
    # A short FP32 grid already fits in a few waves. Its native atomic
    # adds are cheaper than scanning the offsets at every input row.
    if values.dtype == torch.float32 and (max_len <= 8 or batches * max_len <= 256):
        return 0
    return _packed_split_block(values.size(0), batches)


def _split_warps(elements):
    return min(8, max(1, elements // 128))


def _packed_split_tile(rows, cols):
    # Group narrow rows to amortize the lookup. Keep enough programs
    # for small inputs and bound tile intermediates on long inputs.
    count = triton.next_power_of_2(rows)
    target = max(128 // cols, count // 512)
    tile = max(1, min(16, 1024 // cols, count // 128, target))
    # Extra warps replicate the offset reduction across a multirow tile.
    warps = _split_warps(tile * cols)
    return tile, min(warps, 4) if tile > 1 else warps


def _split_reverse_tile(dtype, padded_rows, cols, rows, warps):
    # Several FP16/BF16 atomic updates per lane can serialize on small
    # grids. Aim for one element per lane with at most four warps.
    # Keep the forward grouping for longer or very sparse batches.
    if dtype in (torch.bfloat16, torch.float16) and padded_rows <= 2048:
        rows = min(rows, max(1, 128 // cols))
        warps = max(warps, min(4, triton.cdiv(rows * cols, 32)))
    return rows, warps


def _multirow_split_grid(values, batches, max_len, block_b, config):
    """Specialize a copy of the forward configuration for the reverse."""
    n, width = values.shape
    cols = triton.next_power_of_2(width)
    if block_b:
        tile, warps = _packed_split_tile(n, cols)
        grid = (triton.cdiv(n, tile),)
    else:
        padded = batches * max_len
        # A forward tuned for a short batch can leave one program per
        # padded row. Group the FP32 and vectorizable narrow updates while
        # keeping scalar half-precision atomics on the original schedule.
        if padded > 2048 and (values.dtype == torch.float32 or width % 16 == 0):
            tile, warps = _packed_split_tile(padded, cols)
            tile = min(tile, triton.next_power_of_2(max_len))
        else:
            tile, warps = _split_reverse_tile(
                values.dtype, padded, cols, config["BLOCK_N"], config["num_warps"]
            )
        grid = (triton.cdiv(max_len, tile), batches)
    config.update(num_rows=n, BLOCK_N=tile, num_warps=warps)
    return grid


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


@triton.jit
def _split_sequence_rows(
    off_n,
    DenseA,
    DenseB,
    OffsetsA,
    OffsetsB,
    n_prefix_to_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    IS_REPLACE: tl.constexpr,
):
    off_z = tl.program_id(1)
    if IS_DENSE_A:
        seq_start_a = off_z * DenseA
        seq_len_a = DenseA
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_len_a = tl.load(OffsetsA + off_z + 1) - seq_start_a
    if IS_DENSE_B:
        seq_start_b = off_z * DenseB
        seq_len_b = DenseB
    else:
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_len_b = tl.load(OffsetsB + off_z + 1) - seq_start_b
    if IS_REPLACE:
        seq_len = seq_len_a
        seq_start = seq_start_a
        out_seq_b_start = seq_len_a - seq_len_b
    else:
        seq_len = seq_len_a + seq_len_b
        seq_start = seq_start_a + seq_start_b
        out_seq_b_start = seq_len_a + n_prefix_to_B

    use_a = (off_n < out_seq_b_start) & (off_n >= n_prefix_to_B)
    off_b = tl.where(
        off_n < n_prefix_to_B, off_n, off_n - out_seq_b_start + n_prefix_to_B
    )
    return (
        seq_start + off_n,
        seq_start_a + off_n - n_prefix_to_B,
        seq_start_b + off_b,
        use_a,
        off_n < seq_len,
    )
