"""Check jagged broadcast with gaps, shared rows and empty segments."""

import unittest

import torch
from generative_recommenders.ops.triton.triton_jagged import (
    triton_jagged_dense_broadcast_add,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class BroadcastTest(unittest.TestCase):
    def test_broadcast(self):
        for width, dtype in [(79, torch.float32), (32, torch.bfloat16)]:
            lengths = torch.tensor([7, 0, 71, 3], device="cuda")
            ends = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
            x = torch.randn(81, width + 3, device="cuda", dtype=dtype)
            x = x[:, :width].requires_grad_()
            b = torch.randn(4, width, device="cuda", dtype=dtype, requires_grad=True)
            y = triton_jagged_dense_broadcast_add(71, ends, x, b)
            ref = x.double() + b.double().repeat_interleave(lengths, dim=0)
            torch.testing.assert_close(y, ref.to(dtype), rtol=0, atol=0)
            for dy in [torch.randn_like(y), torch.zeros_like(y)]:
                saved = dy.clone()
                dx, db = torch.autograd.grad(y, (x, b), dy, retain_graph=True)
                gx, gb = torch.autograd.grad(
                    ref, (x, b), dy.double(), retain_graph=True
                )
                torch.testing.assert_close(dx, gx, rtol=0, atol=0)
                torch.testing.assert_close(db, gb)
                torch.testing.assert_close(dy, saved, rtol=0, atol=0)
