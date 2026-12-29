"""Numerical and aliasing regressions for the HSTU attention pullback."""

import unittest

import torch

from generative_recommenders.ops.triton import triton_hstu_attention as attention


def reference(q, k, v, n, lengths, targets, context, window, full):
    parts = []
    for size, nt, a, b, c in zip(
        lengths, targets, q.split(lengths), k.split(lengths), v.split(lengths)
    ):
        if not size:
            continue
        # History, targets and context share time stamps within each
        # group. Diagonal entries are always visible.
        history = size - nt - context + 1
        t = (torch.arange(size, device=q.device) - context + 1).clamp(0, history)
        distance = t[:, None] - t[None, :]
        visible = torch.eye(size, device=q.device, dtype=torch.bool) | (distance > 0)
        if window:
            visible &= (distance <= window) | (
                t[:, None] >= history - full if full else False
            )
        visible |= (t[:, None] == 0) & (t[None, :] < history)
        logits = a.transpose(0, 1) @ b.permute(1, 2, 0) / q.size(-1) ** 0.5
        weights = torch.nn.functional.silu(logits) * visible / n
        parts.append((weights @ c.transpose(0, 1)).transpose(0, 1))
    return torch.cat(parts)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        previous = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous)
        torch.backends.cuda.matmul.allow_tf32 = False

    def check_attention(self, full, value_only):
        lengths, targets = [73, 0, 13, 128], [38, 0, 6, 80]
        count, n, heads = sum(lengths), 135, 2
        context, window, dim, dv = 3, 11, 32, 16
        alpha = dim**-0.5
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        nt = torch.tensor(targets, device="cuda")
        packed = torch.randn(count, heads, 2 * dim + dv, device="cuda")
        before = packed.clone()
        q, k, v = packed.split([dim, dim, dv], -1)
        seed = torch.randn(count, heads, dv * 2, device="cuda")[..., ::2]
        seed_before = seed.clone()
        oracle_inputs = [a.double().requires_grad_() for a in (q, k, v)]
        expected = reference(*oracle_inputs, n, lengths, targets, context, window, full)
        grads = torch.autograd.grad(expected, oracle_inputs, seed.double())
        if value_only:
            v.requires_grad_()
        y = attention.triton_hstu_mha(
            n, alpha, q, k, v, offsets, nt, window, context, full, sort_by_length=True
        )
        torch.testing.assert_close(y.double(), expected, atol=2e-6, rtol=1e-5)
        if value_only:
            (actual,) = torch.autograd.grad(y, v, seed)
            torch.testing.assert_close(actual.double(), grads[-1], atol=2e-6, rtol=1e-5)
        else:
            output = torch.full((count, heads, 2 * dim + dv + 2), 321.0, device="cuda")
            dest = output[..., 1:-1].split([dim, dim, dv], -1)
            order = (offsets[1:] - offsets[:-1]).argsort(descending=True)
            for factor in [1.0, 0.0, -1.0]:
                attention.triton_hstu_attention_bwd(
                    seed if factor == 1 else seed * factor,
                    q,
                    k,
                    v,
                    *dest,
                    offsets,
                    nt,
                    n,
                    alpha,
                    window,
                    context,
                    order,
                    False,
                    0,
                    full,
                )
                for actual, ref in zip(dest, grads):
                    torch.testing.assert_close(
                        actual.double(), ref * factor, atol=2e-6, rtol=1e-5
                    )
                self.assertTrue((output[..., [0, -1]] == 321.0).all())
        torch.testing.assert_close(packed, before, atol=0, rtol=0)
        torch.testing.assert_close(seed, seed_before, atol=0, rtol=0)

    def test_packed_inputs_and_destinations(self):
        self.check_attention(full=0, value_only=False)

    def test_min_full_value_only(self):
        self.check_attention(full=9, value_only=True)

    def test_one_input_shared_by_qkv_and_seed(self):
        # The caller can bind the same contiguous allocation four times.
        # The autograd node must add all three input gradients exactly once.
        lengths, targets = [32, 11, 58], [6, 3, 9]
        n, heads, dim = 64, 2, 16
        q = torch.randn(sum(lengths), heads, dim, device="cuda", requires_grad=True)
        seed = q.detach()
        before = seed.clone()
        oracle = before.double().requires_grad_()
        ref = reference(oracle, oracle, oracle, n, lengths, targets, 3, 11, 0)
        (expected,) = torch.autograd.grad(ref, oracle, before.double())
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        nt = torch.tensor(targets, device="cuda")
        out = attention.triton_hstu_mha(n, dim**-0.5, q, q, q, offsets, nt, 11, 3, 0)
        torch.testing.assert_close(out.double(), ref, atol=2e-6, rtol=1e-5)
        for _ in range(2):
            (actual,) = torch.autograd.grad(out, q, seed, retain_graph=True)
            torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(q, before, atol=0, rtol=0)

    def test_target_diagonal_wide_key_tile(self):
        # A history window [37, 48) must not load the first five keys
        # of query block [96, 128) again in the diagonal sweep.
        n, d = 128, 16
        x = torch.ones(n, 1, d, device="cuda")
        out = torch.empty_like(x)
        offsets = torch.tensor([0, n], device="cuda")
        targets = torch.tensor([80], device="cuda")
        attention._hstu_attn_fwd.fn[(4, 1)](
            Q=x,
            K=x,
            V=x,
            workspace_ptr=None,
            sort_by_length_indices=None,
            seq_offsets=offsets,
            num_targets=targets,
            Out=out,
            stride_qm=d,
            stride_qh=d,
            stride_kn=d,
            stride_kh=d,
            stride_vn=d,
            stride_vh=d,
            stride_om=d,
            stride_oh=d,
            alpha=1.0 / d,
            Z=1,
            AUTOTUNE_Z=1,
            H=1,
            MAX_SEQ_LEN=n,
            AUTOTUNE_MAX_SEQ_LEN=n,
            DimQ=d,
            DimV=d,
            DeltaSize=0,
            contextual_seq_len=0,
            max_attn_len=11,
            HAS_MULTIPLE_TARGETS=True,
            IS_DELTA_Q=False,
            ALLOW_TF32=False,
            BLOCK_D_Q=d,
            BLOCK_D_V=d,
            BLOCK_M=32,
            BLOCK_N=64,
            USE_TLX=False,
            NUM_BUFFERS=1,
            NUM_MMA_WARPS_PER_GROUP=1,
            NUM_MMA_GROUPS=1,
            HAS_CONTEXTUAL_SEQ_LEN=False,
            HAS_MAX_ATTN_LEN=True,
            HAS_SORT_BY_LENGTH_INDICES=False,
            ENABLE_TMA=False,
            TMA_DESC_SIZE=128,
            min_full_attn_seq_len=0,
            HAS_MIN_FULL_ATTN_SEQ_LEN=False,
            num_warps=4,
            num_stages=2,
        )
        count = torch.arange(1, n + 1, device="cuda").clamp_max(12)
        expected = (
            count * torch.nn.functional.silu(torch.tensor(1.0, device="cuda")) / n
        )
        torch.testing.assert_close(out, expected[:, None, None].expand_as(out))

    def test_packed_tma_and_delta(self):
        if (
            not attention.tensor_descriptor_tma
            or torch.version.cuda is None
            or torch.cuda.get_device_capability()[0] < 9
        ):
            self.skipTest("TMA required")
        # Exercise the fused UVQK projection layout, including the row
        # pitch of the query view when computing just the last 16 outputs.
        n, heads, dim, dv, delta = 92, 2, 32, 16, 16
        lengths = [57, 42, 16, 85]
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        sizes = [heads * width for width in (dv, dv, dim, dim)]
        packed = torch.randn(sum(lengths), sum(sizes), device="cuda")
        before = packed.clone()
        _, v, q, k = packed.split(sizes, -1)
        inputs = [
            a.view(-1, heads, d).requires_grad_()
            for a, d in zip((q, k, v), (dim, dim, dv))
        ]
        oracle = [x.detach().double().requires_grad_() for x in inputs]
        ref = reference(*oracle, n, lengths, [0] * len(lengths), 0, 0, 0)
        out = attention.triton_hstu_mha(n, dim**-0.5, *inputs, offsets, enable_tma=True)
        torch.testing.assert_close(out.double(), ref, atol=2e-6, rtol=1e-5)
        seed = torch.randn_like(out)
        for actual, expected in zip(
            torch.autograd.grad(out, inputs, seed),
            torch.autograd.grad(ref, oracle, seed.double()),
            strict=True,
        ):
            torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=1e-5)

        def tail(x):
            return torch.cat([seq[-delta:] for seq in x.split(lengths)])

        delta_q = tail(packed).split(sizes, -1)[2].view(-1, heads, dim)
        cached = attention.triton_cached_hstu_mha(
            n, dim**-0.5, delta_q, inputs[1], inputs[2], offsets, enable_tma=True
        )
        torch.testing.assert_close(cached.double(), tail(ref), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(packed, before, atol=0, rtol=0)

    def test_no_rows(self):
        args = tuple(
            torch.empty(0, 2, dim, device="cuda", requires_grad=True)
            for dim in (32, 32, 16)
        )
        offsets = torch.zeros(3, device="cuda", dtype=torch.long)
        out = attention.triton_hstu_mha(64, 32**-0.5, *args, offsets, None, 0, 0, 0)
        self.assertEqual(out.shape, args[-1].shape)
        for x, g in zip(args, torch.autograd.grad(out.sum(), args), strict=True):
            self.assertEqual(g.shape, x.shape)

    def test_persistent_partial_wave(self):
        # Use the real reverse grid. Pad the batch with empty sequences
        # until five query blocks per head just exceed two full SM waves.
        # The descending traversal visits the first real sequences last.
        n, heads, dim, dv = 76, 2, 32, 16
        sms = torch.cuda.get_device_properties("cuda").multi_processor_count
        tiles_per_batch = ((n + 15) // 16) * heads
        batches = max(3, (2 * sms) // tiles_per_batch + 1)
        lengths = [73, 13, 51] + [0] * (batches - 3)
        targets = [45, 4, 12] + [0] * (batches - 3)
        context, window = 3, 11
        alpha = dim**-0.5
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        nt = torch.tensor(targets, device="cuda")
        q, k, v = inputs = tuple(
            torch.randn(sum(lengths), heads, d, device="cuda") for d in (dim, dim, dv)
        )
        oracle_inputs = [a.double().requires_grad_() for a in inputs]
        expected = reference(*oracle_inputs, n, lengths, targets, context, window, 0)
        dy = torch.randn_like(v)
        grads = torch.autograd.grad(expected, oracle_inputs, dy.double())
        y = torch.empty_like(v)
        attention._hstu_attn_fwd_persistent.fn[(sms,)](
            q,
            k,
            v,
            None,
            None,
            offsets,
            nt,
            y,
            *q.stride()[:2],
            *k.stride()[:2],
            *v.stride()[:2],
            *y.stride()[:2],
            alpha,
            len(lengths),
            attention.prev_power_of_2(len(lengths)),
            heads,
            n,
            64,
            dim,
            dv,
            0,
            context,
            window,
            HAS_MULTIPLE_TARGETS=True,
            IS_DELTA_Q=False,
            ALLOW_TF32=False,
            BLOCK_D_Q=dim,
            BLOCK_D_V=dv,
            BLOCK_M=16,
            BLOCK_N=16,
            USE_TLX=False,
            NUM_BUFFERS=1,
            NUM_MMA_WARPS_PER_GROUP=1,
            NUM_MMA_GROUPS=1,
            HAS_CONTEXTUAL_SEQ_LEN=True,
            HAS_MAX_ATTN_LEN=True,
            HAS_SORT_BY_LENGTH_INDICES=False,
            ENABLE_TMA=False,
            TMA_DESC_SIZE=128,
            min_full_attn_seq_len=0,
            HAS_MIN_FULL_ATTN_SEQ_LEN=False,
            num_warps=4,
            num_stages=1,
        )
        torch.testing.assert_close(y.double(), expected, atol=2e-6, rtol=1e-5)
        dest = [torch.full_like(a, 42.0) for a in inputs]
        attention._attention_backward(
            attention._persistent_attention_vjp,
            dy,
            q,
            k,
            v,
            *dest,
            offsets,
            nt,
            n,
            alpha,
            window,
            context,
            None,
            0,
        )
        for actual, ref in zip(dest, grads):
            torch.testing.assert_close(actual.double(), ref, atol=2e-6, rtol=1e-5)
