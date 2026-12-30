"""Group small PyTorch fills and casts around a VTC launch."""

import torch


# A multi-tensor kernel can put each small tensor in a single CTA.
# Keep ordinary full-grid operations for large matrices.
_SMALL_ELEMENTS = 16 * 1024


def zeroed_like(tensors, dtype=None):
    # Each gradient must own its entire allocation for zeroed_grad_args.
    if any(t.numel() > _SMALL_ELEMENTS for t in tensors):
        return tuple(torch.zeros_like(t, dtype=dtype) for t in tensors)
    outputs = tuple(torch.empty_like(t, dtype=dtype) for t in tensors)
    torch._foreach_zero_(outputs)
    return outputs


def cast_tensors(tensors, dtypes):
    # Skip copies for unchanged dtypes. A grouped conversion needs one
    # common source type and one common destination type.
    src, dst = tensors[0].dtype, dtypes[0]
    if (
        src != dst
        and all(dt == dst for dt in dtypes)
        and all(t.dtype == src and t.numel() <= _SMALL_ELEMENTS for t in tensors)
    ):
        outputs = tuple(torch.empty_like(t, dtype=dst) for t in tensors)
        torch._foreach_copy_(outputs, tensors)
        return outputs
    return tuple(t.to(dt) for t, dt in zip(tensors, dtypes, strict=True))
