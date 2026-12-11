"""Day 21: tiled FlashAttention forward (engine/kernels/flash_attention.py) against scaled_dot_product_attention.

The reference is SDPA in float32 with an explicit mask (bottom-right causal, so T < S works) and K/V heads repeated
for GQA. Two tests check the tiling itself, not just the numbers: no op may produce a tensor the size of the full
score matrix, and causal attention must skip the key tiles that lie entirely in the future.
"""
import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from engine.kernels.flash_attention import flash_attention
from engine.model import attend


def make(T, S, heads, kv_heads, d, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, heads, d, generator=g).to(dtype)
    k = torch.randn(S, kv_heads, d, generator=g).to(dtype)
    v = torch.randn(S, kv_heads, d, generator=g).to(dtype)
    return q, k, v


def mask(T, S, causal):
    if not causal:
        return torch.ones(T, S, dtype=torch.bool)
    return torch.arange(S)[None, :] <= torch.arange(S - T, S)[:, None]


def reference(q, k, v, causal):
    """(out, lse) in float32."""
    q, k, v = (x.float().transpose(0, 1) for x in (q, k, v))                   # heads first
    group = q.shape[0] // k.shape[0]
    k, v = k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)
    m = mask(q.shape[1], k.shape[1], causal)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=q.shape[-1] ** -0.5)
    scores = (q @ k.transpose(-2, -1) * q.shape[-1] ** -0.5).masked_fill(~m, float("-inf"))
    return out.transpose(0, 1), torch.logsumexp(scores, -1)


SHAPES = [  # T, S, heads, kv_heads, head_dim
    (1, 1, 2, 2, 8),
    (1, 50, 4, 2, 16),           # one decode-like query over a history
    (100, 100, 4, 4, 16),        # T, S not multiples of the tiles
    (37, 200, 8, 2, 32),         # a prefill chunk after a cached prefix, GQA 4:1
    (256, 256, 4, 1, 64),        # MQA
]
BLOCKS = [(16, 16), (64, 32), (32, 8), (8, 64), (512, 512)]


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("block_q,block_k", BLOCKS)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_sdpa(shape, block_q, block_k, causal):
    q, k, v = make(*shape)
    out, lse = flash_attention(q, k, v, causal=causal, block_q=block_q, block_k=block_k, return_lse=True)
    ref_out, ref_lse = reference(q, k, v, causal)
    assert out.shape == q.shape and lse.shape == (shape[2], shape[0])
    assert not out.isnan().any()
    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lse, ref_lse, atol=1e-5, rtol=1e-5)


def test_tiles_of_one():
    q, k, v = make(7, 11, 2, 1, 4)
    out = flash_attention(q, k, v, causal=True, block_q=1, block_k=1)
    torch.testing.assert_close(out, reference(q, k, v, True)[0], atol=1e-5, rtol=1e-5)


def test_returns_out_only_by_default():
    q, k, v = make(5, 5, 2, 2, 4)
    assert isinstance(flash_attention(q, k, v), torch.Tensor)


@pytest.mark.parametrize("causal", [True, False])
def test_bf16(causal):
    """bf16 in, bf16 out; the running max, sum and accumulator stay in float32."""
    q, k, v = make(130, 300, 4, 2, 64, dtype=torch.bfloat16)
    out, lse = flash_attention(q, k, v, causal=causal, block_q=32, block_k=64, return_lse=True)
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    ref_out, ref_lse = reference(q, k, v, causal)
    torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)


def test_matches_attend():
    """Drop-in for the engine's prefill path: same result as `attend` with the chunk's positions."""
    q, k, v = make(24, 90, 4, 2, 16)
    expected = attend(q, k, v, torch.arange(90 - 24, 90), torch.arange(90))
    torch.testing.assert_close(flash_attention(q, k, v, block_q=16, block_k=16), expected, atol=1e-5, rtol=1e-5)


class Watch(TorchDispatchMode):
    """Records the largest tensor any op produces, and counts matmuls."""

    def __init__(self):
        super().__init__()
        self.largest, self.matmuls = 0, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(t, torch.Tensor):
                self.largest = max(self.largest, t.numel())
        if func.overloadpacket in (torch.ops.aten.mm, torch.ops.aten.bmm, torch.ops.aten.baddbmm,
                                   torch.ops.aten.addmm):
            self.matmuls += 1
        return out


@pytest.mark.parametrize("causal", [True, False])
def test_never_builds_the_score_matrix(causal):
    T = S = 512
    heads, d, block = 4, 16, 32
    q, k, v = make(T, S, heads, heads, d)
    with Watch() as w:
        flash_attention(q, k, v, causal=causal, block_q=block, block_k=block)
    # Anything up to the size of q (T * heads * d) is fine; the full scores are 32x bigger.
    assert w.largest <= T * heads * d, f"an op produced {w.largest} elements; the score matrix is {heads * T * S}"


def test_causal_skips_future_tiles():
    """4 query tiles x 4 key tiles: non-causal visits 16 pairs, causal only the 10 on or below the diagonal."""
    q, k, v = make(128, 128, 2, 2, 8)
    counts = {}
    for causal in (False, True):
        with Watch() as w:
            flash_attention(q, k, v, causal=causal, block_q=32, block_k=32)
        counts[causal] = w.matmuls
    assert counts[False] > 0
    assert counts[True] * 16 == counts[False] * 10, counts
