"""Storage helpers for VTC's jagged packing pullbacks."""

import torch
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
