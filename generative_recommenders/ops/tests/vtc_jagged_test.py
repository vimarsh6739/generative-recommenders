"""Exercise each jagged packing launch through its public autograd function."""

import unittest
from unittest.mock import patch

import torch
from generative_recommenders.ops.triton import triton_jagged as ops
from generative_recommenders.ops.triton import triton_jagged_tensors as tensor


def check_vjp(outputs, expected, inputs):
    for actual, ref in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    for zero in (False, True):
        seeds = [torch.zeros_like(x) if zero else torch.randn_like(x) for x in outputs]
        saved = [x.clone() for x in seeds]
        got = torch.autograd.grad(outputs, inputs, seeds, retain_graph=True)
        want = torch.autograd.grad(expected, inputs, seeds, retain_graph=True)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        torch.testing.assert_close(seeds, saved, rtol=0, atol=0)


def offsets(lengths):
    return torch.tensor([0, *lengths], device="cuda").cumsum(0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class JaggedTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(ops.set_split_concat_2d_jagged_multirow_kernel, None)
        self.addCleanup(ops.set_split_concat_2d_jagged_lb_kernel, False)

    def concat(self, multi=False, prefix=0, lb=False):
        ops.set_split_concat_2d_jagged_multirow_kernel(multi)
        ops.set_split_concat_2d_jagged_lb_kernel(lb)
        for dtype in (torch.float32, torch.bfloat16):
            for kind in (
                ["jagged"]
                if prefix
                else (["jagged", "replace"] if lb else ["jagged", "replace", "dense"])
            ):
                left = [8, 0, 11, 17] if kind != "dense" else [12] * 4
                right = [4, 0, 3, 16] if not prefix else [4, 3, 3, 16]
                a = torch.randn(
                    sum(left), 35, dtype=dtype, device="cuda", requires_grad=True
                )
                b = torch.randn(
                    sum(right), 35, dtype=dtype, device="cuda", requires_grad=True
                )
                dense = kind == "dense"
                replace = kind == "replace"
                y = ops.triton_concat_2D_jagged(
                    33,
                    a.view(4, 12, 35) if dense else a,
                    b,
                    None if dense else offsets(left),
                    offsets(right),
                    replace,
                    prefix,
                )
                parts = []
                for x, z in zip(a.split(left), b.split(right), strict=True):
                    if replace:
                        parts.extend((x[: len(x) - len(z)], z))
                    else:
                        parts.extend((z[:prefix], x, z[prefix:]))
                check_vjp((y,), (torch.cat(parts),), (a, b))

    def test_concat(self):
        self.concat()

    def test_concat_prefix(self):
        self.concat(prefix=2)

    def test_concat_multi(self):
        self.concat(multi=True)

    def test_concat_prefix_multi(self):
        self.concat(multi=True, prefix=2)

    def test_concat_lb(self):
        self.concat(lb=True)

    def test_helion_concat(self):
        for multi in (False, True):
            ops.set_split_concat_2d_jagged_multirow_kernel(multi)
            a = torch.randn(12, 13, device="cuda", requires_grad=True)
            b = torch.randn(4, 13, device="cuda", requires_grad=True)
            y = ops.helion_concat_2D_jagged(10, a, b, offsets([8, 4]), offsets([2, 2]))
            expected = torch.cat((a[:8], b[:2], a[8:], b[2:]))
            check_vjp((y,), (expected,), (a, b))

    def split(self, multi=False, prefix=0, lb=False, helion=False):
        ops.set_split_concat_2d_jagged_multirow_kernel(multi)
        ops.set_split_concat_2d_jagged_lb_kernel(lb)
        for dtype in (torch.float32, torch.bfloat16):
            for mode in (
                ["jagged", "skip"]
                if prefix or lb or helion
                else ["jagged", "skip", "dense"]
            ):
                left = [8, 0, 11, 17]
                right = [4, 2, 3, 16] if mode != "dense" else [12] * len(left)
                x = torch.randn(
                    sum(left) + sum(right),
                    35,
                    dtype=dtype,
                    device="cuda",
                    requires_grad=True,
                )
                a, b = [], []
                for row, n in zip(x.split([l + r for l, r in zip(left, right)]), left):
                    a.append(row[prefix : prefix + n])
                    b.extend([row[:prefix], row[prefix + n :]])
                a, b = torch.cat(a), torch.cat(b)
                skip = mode == "skip"
                dense = mode == "dense"
                inputs = (
                    x,
                    33,
                    offsets(left),
                    None if dense else offsets(right),
                    12 if dense else 0,
                )
                if helion:
                    actual = ops.helion_split_2D_jagged(*inputs, skip_left=skip)
                else:
                    actual = ops.triton_split_2D_jagged(
                        *inputs, prefix, len(a), len(b), skip_left=skip
                    )
                expected = (a[:0] if skip else a, b.view(4, 12, 35) if dense else b)
                check_vjp(actual, expected, (x,))

    def check_sparse_split(self, multi, dtype=torch.float32):
        ops.set_split_concat_2d_jagged_multirow_kernel(multi)
        ops.set_split_concat_2d_jagged_lb_kernel(False)
        # Almost all programs are outside their sequence. Some sequences
        # consist entirely of the prefix, and some can be empty.
        left = [0, 3, 0, 0, 0, 0, 6, 0]
        for prefix in (0, 2):
            right = [prefix + n for n in (0, 0, 5, 0, 1, 0, 2, 0)]
            na, nb = sum(left), sum(right)
            x = torch.randn(
                na + nb, 67, device="cuda", dtype=dtype, requires_grad=True
            )
            a, b = [], []
            parts = x.split([n + m for n, m in zip(left, right, strict=True)])
            for part, n in zip(parts, left, strict=True):
                a.append(part[prefix : prefix + n])
                b.extend((part[:prefix], part[prefix + n :]))
            for skip in (False, True):
                actual = ops.triton_split_2D_jagged(
                    x,
                    129,
                    offsets(left),
                    offsets(right),
                    0,
                    prefix,
                    na,
                    nb,
                    skip_left=skip,
                )
                expected = (x[:0] if skip else torch.cat(a), torch.cat(b))
                check_vjp(actual, expected, (x,))
                # Two incoming views of one allocation must stay intact.
                seeds = torch.randn_like(x)
                before = seeds.clone()
                pair = (seeds[:0] if skip else seeds[:na], seeds[na:])
                got = torch.autograd.grad(actual, x, pair)
                want = torch.autograd.grad(expected, x, pair)
                torch.testing.assert_close(got, want, rtol=0, atol=0)
                torch.testing.assert_close(seeds, before, rtol=0, atol=0)

    def test_sparse_split(self):
        self.check_sparse_split(multi=False)

    def check_split_boundaries(self, launch, prefix=0):
        # Exercise repeated offsets, partial reduction tiles and both sides
        # of the packed-grid cutoff. The first two have an entire side empty
        # when there is no prefix. Include a gapped input and int32 offsets.
        for batches in (1, 5, 128, 129):
            left = [0 if batches == 5 else (3 * i + 1) % 9 for i in range(batches)]
            right = [prefix + (i * 7) % 4 for i in range(batches)]
            n, m = sum(left), sum(right)
            values = torch.randn(n + m, 39, device="cuda", dtype=torch.bfloat16)
            x = values[:, 1:36].requires_grad_()
            original = values.clone()
            parts = x.split([a + b for a, b in zip(left, right, strict=True)])
            a, b = [], []
            for part, size in zip(parts, left, strict=True):
                a.append(part[prefix : prefix + size])
                b.extend((part[:prefix], part[prefix + size :]))
            actual = launch(x, offsets(left).int(), offsets(right).int(), n, m)
            check_vjp(actual, (torch.cat(a), torch.cat(b)), (x,))
            torch.testing.assert_close(values, original, rtol=0, atol=0)

    def test_split_boundaries(self):
        ops.set_split_concat_2d_jagged_multirow_kernel(False)
        ops.set_split_concat_2d_jagged_lb_kernel(False)
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: ops.triton_split_2D_jagged(
                x, 16, oa, ob, 0, 0, n, m
            )
        )
        # The batch scan must never overflow its doubled row coordinates.
        self.assertEqual(ops._packed_split_block(2**30 - 1, 5), 8)
        self.assertEqual(ops._packed_split_block(2**30, 5), 0)
        tiny = torch.empty(59, 16, device="cuda")
        self.assertEqual(ops._split_scan_width(tiny, 64, 2), 0)
        self.assertEqual(ops._split_scan_width(tiny.half(), 64, 2), 64)

    def test_split(self):
        self.split()

    def test_concat_empty_side(self):
        for multi, lb in ((False, False), (True, False), (False, True)):
            ops.set_split_concat_2d_jagged_multirow_kernel(multi)
            ops.set_split_concat_2d_jagged_lb_kernel(lb)
            for na, nb in ((0, 3), (5, 0), (0, 0)):
                a = torch.randn(na, 7, device="cuda", requires_grad=True)
                b = torch.randn(nb, 7, device="cuda", requires_grad=True)
                y = ops.triton_concat_2D_jagged(5, a, b, offsets([na]), offsets([nb]))
                check_vjp((y,), (torch.cat((a, b)),), (a, b))

    def test_split_prefix_boundaries(self):
        ops.set_split_concat_2d_jagged_multirow_kernel(False)
        ops.set_split_concat_2d_jagged_lb_kernel(False)
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: ops.triton_split_2D_jagged(
                x, 16, oa, ob, 0, 2, n, m
            ),
            prefix=2,
        )

    def test_split_prefix(self):
        self.split(prefix=2)

    def test_sparse_split_multi(self):
        self.check_sparse_split(multi=True)

    def test_narrow_split_multi(self):
        for dtype in (torch.bfloat16, torch.float16):
            self.check_sparse_split(multi=True, dtype=dtype)
            # Check both sides of the padded-grid bound independently
            # of the forward autotuner's choice on this GPU.
            tile = ops._split_reverse_tile
            self.assertEqual(tile(dtype, 2048, 128, 4, 4), (1, 4))
            self.assertEqual(tile(dtype, 2049, 128, 4, 4), (4, 4))
            self.assertEqual(tile(dtype, 1024, 64, 1, 1), (1, 2))
            self.assertEqual(tile(dtype, 1024, 32, 8, 4), (4, 4))

    def test_split_multi_boundaries(self):
        ops.set_split_concat_2d_jagged_multirow_kernel(True)
        ops.set_split_concat_2d_jagged_lb_kernel(False)
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: ops.triton_split_2D_jagged(
                x, 16, oa, ob, 0, 0, n, m
            )
        )
        # A packed tile can span several sequences and end in a partial row block.
        self.assertEqual(ops._packed_split_tile(368, 128), (1, 1))
        self.assertEqual(ops._packed_split_tile(7506, 32), (16, 4))
        self.assertEqual(ops._packed_split_tile(7782, 128), (8, 4))
        # The large-batch path can group aligned rows independently of
        # the forward tuner. The final padded tile still needs its mask.
        x = torch.empty(3827, 32, device="cuda")
        config = dict(BLOCK_N=1, num_warps=2)
        grid = ops._multirow_split_grid(x, 257, 30, 0, config)
        self.assertEqual((grid, config["BLOCK_N"]), ((2, 257), 16))

    def test_split_multi(self):
        self.split(multi=True)

    def test_split_prefix_multi_boundaries(self):
        ops.set_split_concat_2d_jagged_multirow_kernel(True)
        ops.set_split_concat_2d_jagged_lb_kernel(False)
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: ops.triton_split_2D_jagged(
                x, 16, oa, ob, 0, 2, n, m
            ),
            prefix=2,
        )

    def test_split_prefix_multi(self):
        self.split(multi=True, prefix=2)

    def test_split_lb_boundaries(self):
        ops.set_split_concat_2d_jagged_multirow_kernel(False)
        ops.set_split_concat_2d_jagged_lb_kernel(True)
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: ops.triton_split_2D_jagged(
                x, 16, oa, ob, 0, 0, n, m
            )
        )
        # Hit the tile search with strided offsets, a repeated boundary,
        # a partial tile and an inactive left destination.
        for width in (32, 67):
            x = torch.randn(
                6149, width, device="cuda", dtype=torch.float16, requires_grad=True
            )
            both = torch.stack((offsets([2049, 0, 2048]), offsets([3, 0, 2049])), dim=1)
            for skip in (False, True):
                actual = ops.triton_split_2D_jagged(
                    x, 4097, both[:, 0], both[:, 1], 0, 0, 4097, 2052, skip_left=skip
                )
                a = torch.cat((x[:2049], x[2052:4100]))
                b = torch.cat((x[2049:2052], x[4100:]))
                check_vjp(actual, (x[:0] if skip else a, b), (x,))

    def test_split_lb_aligned_large_batch(self):
        # Large batches with aligned rows retain the output-side grid.
        ops.set_split_concat_2d_jagged_lb_kernel(True)
        n = 129
        x = torch.randn(
            4 * n, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        parts = x.view(n, 4, 32)
        a = parts[:, :3].reshape(-1, 32)
        b = parts[:, 3]
        for skip in (False, True):
            actual = ops.triton_split_2D_jagged(
                x, 4, offsets([3] * n), offsets([1] * n), 0, 0, 3 * n, n, skip_left=skip
            )
            check_vjp(actual, (a[:0] if skip else a, b), (x,))

    def test_split_lb(self):
        self.split(lb=True)

    def test_helion_split(self):
        self.split(helion=True)

    def test_helion_split_packed_boundaries(self):
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: ops.helion_split_2D_jagged(x, 16, oa, ob)
        )
        x = torch.randn(13, 35, device="cuda", requires_grad=True)
        outputs = ops.helion_split_2D_jagged(x, 12, offsets([4]), offsets([8]))
        check_vjp(outputs, (x[:4], x[4:12]), (x,))

    def test_helion_split_tile_boundaries(self):
        # Cross a row tile, an empty sequence and the feature-loop bound.
        # Also pass two views of a single cotangent allocation.
        for width, dtype in (
            (67, torch.float32),
            (67, torch.float16),
            (35, torch.bfloat16),
            (129, torch.bfloat16),
            (1025, torch.float32),
            (2049, torch.float32),
        ):
            x = torch.randn(12, width, device="cuda", dtype=dtype, requires_grad=True)
            oa, ob = offsets([3, 0, 0, 3]), offsets([2, 0, 4, 0])
            for skip in (False, True):
                actual = ops.helion_split_2D_jagged(x, 5, oa, ob, skip_left=skip)
                left = torch.cat((x[:3], x[9:]))
                expected = (left[:0] if skip else left, x[3:9])
                check_vjp(actual, expected, (x,))
                seeds = torch.randn_like(x)
                saved = seeds.clone()
                pair = (seeds[:0] if skip else seeds[:6], seeds[6:])
                got = torch.autograd.grad(actual, x, pair)
                want = torch.autograd.grad(expected, x, pair)
                torch.testing.assert_close(got, want, rtol=0, atol=0)
                torch.testing.assert_close(seeds, saved, rtol=0, atol=0)

    def tensor_concat(self, multi):
        for dense, prefix in ((True, 0), (False, 2)):
            lengths = [8, 8, 8] if dense else [8, 0, 11]
            right = [4, 3, 17]
            a = torch.randn(sum(lengths), 35, device="cuda", requires_grad=True)
            b = torch.randn(sum(right), 35, device="cuda", requires_grad=True)
            oa, ma = (None, 8) if dense else (offsets(lengths), None)
            ob = offsets(right)
            parts = []
            for x, y in zip(a.split(lengths), b.split(right), strict=True):
                parts.extend((y[:prefix], x, y[prefix:]))
            expected = torch.cat(parts)
            # Exercise the public dispatch on any GPU as well as the direct API.
            with patch.object(tensor, "is_sm100_plus", return_value=multi):
                actual = tensor.triton_concat_2D_jagged(
                    28, a, b, ma, None, oa, ob, prefix
                )
                check_vjp((actual,), (expected,), (a, b))
            if multi and not prefix:
                actual = tensor.triton_concat_2D_jagged_multirow(
                    28, a, b, oa, ob, ma, None
                )
                check_vjp((actual,), (expected,), (a, b))

    def test_tensor_concat_multi(self):
        self.tensor_concat(True)

    def test_tensor_concat(self):
        self.tensor_concat(False)

    def tensor_split(self, multi):
        for dense, prefix in ((True, 0), (False, 2)):
            lengths = [8, 8, 8] if dense else [8, 0, 11]
            right = [4, 3, 17]
            n, m = sum(lengths), sum(right)
            x = torch.randn(n + m, 35, device="cuda", requires_grad=True)
            oa, ma = (None, 8) if dense else (offsets(lengths), None)
            ob = offsets(right)
            a, b = [], []
            pos = 0
            for left, r in zip(lengths, right, strict=True):
                end = pos + left + r
                a.append(x[pos + prefix : pos + prefix + left])
                b.extend((x[pos : pos + prefix], x[pos + prefix + left : end]))
                pos = end
            a, b = torch.cat(a), torch.cat(b)
            args = (28, x, n, m, ma, None, oa, ob)
            with patch.object(tensor, "is_sm100_plus", return_value=multi):
                actual = tensor.triton_split_2D_jagged(*args, prefix)
                check_vjp(actual, (a, b), (x,))
            if multi and not prefix:
                actual = tensor.triton_split_2D_jagged_multirow(*args)
                check_vjp(actual, (a, b), (x,))
            if multi and not dense:
                actual = tensor.triton_split_2D_jagged_multirow(*args, True)
                keep = []
                pos = 0
                for left, r in zip(lengths, right, strict=True):
                    keep.append(x[pos + left : pos + left + r])
                    pos += left + r
                check_vjp(actual, (a[:0], torch.cat(keep)), (x,))

    def test_tensor_split_boundaries(self):
        with patch.object(tensor, "is_sm100_plus", return_value=False):
            self.check_split_boundaries(
                lambda x, oa, ob, n, m: tensor.triton_split_2D_jagged(
                    16, x, n, m, None, None, oa, ob, 2
                ),
                prefix=2,
            )
            # Dense right. Use negative, overlapping views as cotangents.
            x = torch.randn(15, 35, device="cuda", requires_grad=True)
            actual = tensor.triton_split_2D_jagged(
                10, x, 6, 9, None, 3, offsets([2, 4, 0]), None
            )
            expected = (torch.cat((x[:2], x[5:9])), torch.cat((x[2:5], x[9:])))
            check_vjp(actual, expected, (x,))
            buf = torch.randn_like(x)
            saved = buf.clone()
            pair = (torch._neg_view(buf[:6]), buf[3:12])
            got = torch.autograd.grad(actual, x, pair)
            want = torch.autograd.grad(expected, x, pair)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            torch.testing.assert_close(buf, saved, rtol=0, atol=0)

    def test_tensor_split_multi_boundaries(self):
        self.check_split_boundaries(
            lambda x, oa, ob, n, m: tensor.triton_split_2D_jagged_multirow(
                16, x, n, m, None, None, oa, ob
            )
        )
        with patch.object(tensor, "is_sm100_plus", return_value=True):
            self.check_split_boundaries(
                lambda x, oa, ob, n, m: tensor.triton_split_2D_jagged(
                    16, x, n, m, None, None, oa, ob, 2
                ),
                prefix=2,
            )

    def test_tensor_split_multi(self):
        self.tensor_split(True)

    def test_tensor_split(self):
        self.tensor_split(False)

    def test_tensor_split_trace(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def step(x, oa, ob, da, db):
            x = x.detach().requires_grad_()
            outs = tensor.triton_split_2D_jagged(5, x, 3, 4, None, None, oa, ob)
            return torch.autograd.grad(outs, x, (da, db))[0]

        x = torch.randn(7, 17, device="cuda")
        da, db = torch.randn_like(x[:3]), torch.randn_like(x[:4])
        args = x, offsets([1, 2]), offsets([1, 3]), da, db
        expected = torch.cat((da[:1], db[:1], da[1:], db[1:]))
        for multi in (False, True):
            with patch.object(tensor, "is_sm100_plus", return_value=multi):
                traced = make_fx(step, tracing_mode="fake")(*args)
                torch.testing.assert_close(traced(*args), expected, atol=0, rtol=0)

    def test_tensor_concat_trace(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def step(a, b, oa, ob, dy):
            a = a.detach().requires_grad_()
            b = b.detach().requires_grad_()
            out = tensor.triton_concat_2D_jagged(5, a, b, None, None, oa, ob)
            return torch.autograd.grad(out, (a, b), dy)

        dy = torch.randn(7, 19, device="cuda")
        a, b = torch.randn_like(dy[:3]), torch.randn_like(dy[:4])
        args = a, b, offsets([1, 2]), offsets([1, 3]), dy
        expected = dy[[0, 2, 3]], dy[[1, 4, 5, 6]]
        for multi in (False, True):
            with patch.object(tensor, "is_sm100_plus", return_value=multi):
                traced = make_fx(step, tracing_mode="fake")(*args)
                torch.testing.assert_close(traced(*args), expected, atol=0, rtol=0)
