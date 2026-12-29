"""Check the segmented gather and its generated VJP."""

import itertools
import unittest

import torch
from generative_recommenders.ops.triton.triton_jagged_reverse import (
    triton_jagged_reverse,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ReverseTest(unittest.TestCase):
    def test_segmented_gather(self):
        for n, d, ends, dtype, out in [
            (19, 33, [0, 5, 5, 17], torch.float32, torch.float32),
            (800, 65, [0, 300, 800], torch.bfloat16, torch.float32),
            (257, 267, [0, 253], torch.float32, torch.float16),
            (0, 12, [0, 0], torch.float32, None),
            (8, 12, [0], torch.bfloat16, None),
        ]:
            with self.subTest(n=n, d=d):
                x = torch.randn(d, n, device="cuda", dtype=dtype).t().requires_grad_()
                offsets = torch.tensor(ends, device="cuda")
                y = triton_jagged_reverse(x, offsets, out)
                ref = torch.cat(
                    [x[a:b].flip(0) for a, b in itertools.pairwise(ends)]
                    + [x[ends[-1] :] * 0]
                ).to(out or dtype)
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
                for seed in (torch.randn_like(y), torch.zeros_like(y)):
                    old = seed.clone()
                    (dx,) = torch.autograd.grad(y, x, seed, retain_graph=True)
                    (expected,) = torch.autograd.grad(ref, x, seed, retain_graph=True)
                    torch.testing.assert_close(dx, expected, atol=0, rtol=0)
                    torch.testing.assert_close(seed, old, atol=0, rtol=0)
