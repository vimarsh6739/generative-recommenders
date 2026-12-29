"""Table gradients must accumulate repeats, including the final partial tile."""

import unittest
from math import log, sqrt

import torch
from generative_recommenders.ops.triton.triton_position import (
    triton_add_timestamp_positional_embeddings,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PositionTest(unittest.TestCase):
    def test_vjp(self):
        for fn, interleave, has_targets in [
            ("sqrt", False, False),
            ("log", False, True),
            ("sqrt", True, True),
        ]:
            lengths = torch.tensor([49, 0, 7, 20], device="cuda")
            offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            targets = lengths.new_tensor([5, 0, 3, 0]) if has_targets else None
            times = torch.arange(76, device="cuda") * 97
            x, p, t = [
                torch.randn(n, 79, device="cuda", requires_grad=True)
                for n in (76, 27, 9)
            ]
            actual = triton_add_timestamp_positional_embeddings(
                x, offsets, p, t, times, 49, 2, lengths, targets, interleave, fn
            )
            pos, buckets = [], []
            for size, count in zip([49, 0, 7, 20], [5, 0, 3, 0], strict=True):
                high = size - (count * (2 if interleave else 1) if has_targets else 0)
                for j in range(size):
                    pos.append(j if j < 2 else min(26, max(0, high - j) + 2))
                    seconds = max(1e-6, 97 * (size - 1 - j))
                    index = (log if fn == "log" else sqrt)(seconds / 60)
                    buckets.append(min(8, max(0, int(index))))
            want = x.double() + (p.double()[pos] + t.double()[buckets])
            torch.testing.assert_close(actual, want.float())
            for dy in (torch.randn_like(actual), torch.zeros_like(actual)):
                original = dy.clone()
                got = torch.autograd.grad(actual, (x, p, t), dy, retain_graph=True)
                expected = torch.autograd.grad(
                    want, (x, p, t), dy.double(), retain_graph=True
                )
                torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(dy, original, rtol=0, atol=0)
