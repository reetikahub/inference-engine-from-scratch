"""Paged decode attention that reads the cache in place (engine/kernels/paged_attention.py).

Both parts are checked against the gather in engine.model.paged_decode_attention, the reference:
    - ragged contexts: 1 token, a full block, one past a block, many blocks, mixed in one batch
    - block tables that are scattered (blocks not in order in the cache) and padded past the row's last block
    - GQA groups of 1, 2 and 4, as in Qwen3-8B (32 query heads on 8 kv heads)
    - stale values in the cache (the tail of a row's last block, the padding blocks): must not reach the output
    - bf16 inputs
    - the engine, end to end: the same tokens with DECODE_ATTENTION set to the new path

Part A (paged_decode_online) runs here. Part B (the Triton kernel) needs CUDA and Triton: its tests skip on the M1
and run on the pod, including one at Qwen3-8B's shapes and one inside torch.compile with CUDA graphs.
"""
import functools

import pytest
import torch
from torch._dynamo.utils import counters

import engine.model as M
from engine.engine import Engine
from engine.kernels.paged_attention import (HAVE_TRITON, paged_decode_online, paged_decode_triton,
                                            paged_decode_triton_v2)
from engine.model import Config, Qwen3, paged_decode_attention

CUDA = torch.cuda.is_available() and HAVE_TRITON
needs_cuda = pytest.mark.skipif(not CUDA, reason="the Triton kernel needs CUDA and Triton (run on the pod)")
# v1, and v2 at its defaults and at the edges of what the microbenchmark tries
TRITON_KERNELS = {
    "v1": paged_decode_triton,
    "v2": paged_decode_triton_v2,
    "v2-tile16": functools.partial(paged_decode_triton_v2, tile=16, num_stages=1),
    "v2-tile128-w8-s3": functools.partial(paged_decode_triton_v2, tile=128, num_warps=8, num_stages=3),
}
kernels = pytest.mark.parametrize("kernel", list(TRITON_KERNELS))
STALE = 1e4             # what a recycled block can hold: finite, large. Masked after the max, it would take over


def make_case(ctxs, kv_heads=2, group=2, head_dim=16, block_size=4, extra_cols=2, dtype=torch.float32,
              device="cpu", seed=0):
    """Random q and caches; each row gets ceil(ctx / block_size) distinct blocks at shuffled places in the cache,
    and the block table is padded with block 0 (plus `extra_cols` more columns, as a wider bucket would be).
    Returns the inputs and `poison(k, v)`, which writes STALE into every cache slot no row may read."""
    g = torch.Generator().manual_seed(seed)
    B, heads = len(ctxs), kv_heads * group
    needed = [-(-c // block_size) for c in ctxs]
    num_blocks = sum(needed) + 1                                    # block 0 is the padding block
    order = (torch.randperm(num_blocks - 1, generator=g) + 1).tolist()
    width = max(needed) + extra_cols
    table, used = [], []
    for n in needed:
        row, order = order[:n], order[n:]
        used.append(row)
        table.append(row + [0] * (width - n))
    q = torch.randn(B, heads, head_dim, generator=g)
    k = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=g)
    v = torch.randn(num_blocks, block_size, kv_heads, head_dim, generator=g)
    to = dict(dtype=dtype, device=device)
    inputs = (q.to(**to), k.to(**to), v.to(**to), torch.tensor(table, device=device),
              torch.tensor(ctxs, device=device))

    def poison(k, v):
        visible = torch.zeros(num_blocks * block_size, dtype=torch.bool)
        for row, c in zip(used, ctxs):
            slots = torch.tensor(row)[:, None] * block_size + torch.arange(block_size)
            visible[slots.flatten()[:c]] = True
        for t in (k, v):
            t.view(num_blocks * block_size, kv_heads, head_dim)[~visible.to(t.device)] = STALE
    return inputs, poison


CASES = {
    "one token": [1],
    "one full block": [4],
    "one past a block": [5],
    "ragged": [1, 4, 5, 13, 32, 2],
    "long": [70, 3, 41],
}


def reference(q, k, v, table, ctx):
    return paged_decode_attention(q, k, v, table, ctx)


# ---- part A: paged_decode_online (PyTorch) ----

@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("group", [1, 2, 4])
def test_online_matches_gather(case, group):
    inputs, _ = make_case(CASES[case], group=group)
    torch.testing.assert_close(paged_decode_online(*inputs), reference(*inputs), atol=1e-5, rtol=1e-5)


def test_online_shape_and_dtype():
    inputs, _ = make_case([3, 9], dtype=torch.bfloat16)
    out = paged_decode_online(*inputs)
    assert out.shape == inputs[0].shape and out.dtype == torch.bfloat16


@pytest.mark.parametrize("case", ["one past a block", "ragged", "long"])
def test_online_ignores_stale_cache_values(case):
    """The tail of each row's last block and every padding block hold STALE: same output as with a clean cache.
    Masking after the max (or not masking the tail) lets the stale scores in."""
    inputs, poison = make_case(CASES[case])
    expected = reference(*inputs)
    q, k, v, table, ctx = inputs
    poison(k, v)
    torch.testing.assert_close(paged_decode_online(q, k, v, table, ctx), expected, atol=1e-5, rtol=1e-5)


def test_online_bf16_close_to_gather():
    inputs, _ = make_case(CASES["ragged"], group=4, head_dim=32, dtype=torch.bfloat16)
    expected = reference(*(t.float() if t.is_floating_point() else t for t in inputs))
    torch.testing.assert_close(paged_decode_online(*inputs).float(), expected, atol=2e-2, rtol=2e-2)


def test_online_does_not_gather_the_whole_table(monkeypatch):
    """Part A gathers one block column at a time: no (B, W, block_size, ...) copy of the whole table."""
    inputs, _ = make_case([70, 3, 41], extra_cols=0)
    B, W = inputs[3].shape
    seen = []
    original = torch.Tensor.__getitem__

    def spy(self, idx):
        if isinstance(idx, torch.Tensor) and idx.dtype == torch.long and idx.dim() == 2 and idx.shape == (B, W):
            seen.append(idx.shape)
        return original(self, idx)
    monkeypatch.setattr(torch.Tensor, "__getitem__", spy)
    paged_decode_online(*inputs)
    assert not seen, "indexed the cache with the whole (B, W) block table: that is the gather again"


# ---- the engine with the new path: same tokens ----

BLOCK_SIZE = 4
CFG = Config(vocab=97, d=64, layers=2, heads=8, kv_heads=2, head_dim=16, ffn=128, rope_base=10_000.0, max_pos=512,
             eps=1e-6, tie=False)                                     # group 4, as in Qwen3-8B
QUEUE = dict(max_num_tokens=12, chunked_prefill=True)
MAX_TOKENS = [5, 30, 12, 8, 25, 3, 18, 9, 22, 14]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3(CFG).eval()


@pytest.fixture(autouse=True)
def fresh_dynamo():
    torch._dynamo.reset()
    counters.clear()
    yield
    torch._dynamo.reset()


def prompts(n, seed=0, lo=3, hi=20):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, CFG.vocab, (int(torch.randint(lo, hi, (1,), generator=g)),), generator=g).tolist()
            for _ in range(n)]


def run_engine(model, compile_decode, device="cpu"):
    engine = Engine(model.to(device), num_blocks=64, block_size=BLOCK_SIZE, max_num_seqs=4, max_blocks_per_seq=16,
                    compile_decode=compile_decode, **QUEUE)
    if compile_decode:
        engine.warmup()
    return engine.generate(prompts(10), MAX_TOKENS), engine


@pytest.mark.parametrize("compile_decode", [False, True])
def test_engine_online_same_tokens(model, monkeypatch, compile_decode):
    expected, _ = run_engine(model, False)
    monkeypatch.setattr(M, "DECODE_ATTENTION", "online")
    torch._dynamo.reset()
    got, engine = run_engine(model, compile_decode)
    assert got == expected
    if compile_decode:
        assert engine.step_kinds["graphed"] > 0


# ---- part B: the Triton kernel (CUDA only) ----

def test_auto_picks_the_gather_without_cuda(monkeypatch):
    """On the M1 (no CUDA, no Triton) the default must stay the gather."""
    inputs, _ = make_case(CASES["ragged"])
    monkeypatch.setattr(M, "DECODE_ATTENTION", "auto")
    calls = []
    monkeypatch.setattr(M, "paged_decode_attention", lambda *a: calls.append(1) or reference(*a))
    M.decode_attention(*inputs)
    assert calls == [1]


def test_triton_launcher_without_triton_says_so():
    if HAVE_TRITON:
        pytest.skip("Triton is installed")
    inputs, _ = make_case([3])
    for fn in (paged_decode_triton, paged_decode_triton_v2):
        with pytest.raises(RuntimeError, match="Triton"):
            fn(*inputs)


@needs_cuda
@kernels
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("group", [1, 2, 4])
def test_triton_matches_gather(kernel, case, group):
    inputs, _ = make_case(CASES[case], group=group, device="cuda")
    torch.testing.assert_close(TRITON_KERNELS[kernel](*inputs), reference(*inputs), atol=1e-4, rtol=1e-4)


@needs_cuda
@kernels
@pytest.mark.parametrize("case", ["one past a block", "ragged", "long"])
def test_triton_ignores_stale_cache_values(kernel, case):
    inputs, poison = make_case(CASES[case], device="cuda")
    expected = reference(*inputs)
    q, k, v, table, ctx = inputs
    poison(k, v)
    torch.testing.assert_close(TRITON_KERNELS[kernel](q, k, v, table, ctx), expected, atol=1e-4, rtol=1e-4)


@needs_cuda
@kernels
def test_triton_at_qwen3_8b_shapes(kernel):
    """32 query heads on 8 kv heads, head_dim 128, blocks of 16, 64 rows of ragged context up to 2,048, bf16."""
    g = torch.Generator().manual_seed(1)
    ctxs = torch.randint(1, 2049, (64,), generator=g).tolist()
    inputs, _ = make_case(ctxs, kv_heads=8, group=4, head_dim=128, block_size=16, dtype=torch.bfloat16,
                          device="cuda")
    expected = reference(*(t.float() if t.is_floating_point() else t for t in inputs))
    torch.testing.assert_close(TRITON_KERNELS[kernel](*inputs).float(), expected, atol=2e-2, rtol=2e-2)


@needs_cuda
@pytest.mark.parametrize("kernel", ["v1", "v2"])
def test_triton_inside_compile_with_cuda_graphs(kernel):
    """The engine calls the kernel inside torch.compile(mode="reduce-overhead"): no graph break, right answer,
    and replays (the second call with new values) still right."""
    inputs, _ = make_case(CASES["ragged"], group=4, head_dim=32, device="cuda")
    q, k, v, table, ctx = inputs
    fn = torch.compile(TRITON_KERNELS[kernel], mode="reduce-overhead", fullgraph=True)
    for _ in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        out = fn(q, k, v, table, ctx).clone()
    torch.testing.assert_close(out, reference(*inputs), atol=1e-4, rtol=1e-4)
    q.copy_(torch.randn_like(q))                                  # new values in the same buffers
    torch.compiler.cudagraph_mark_step_begin()
    torch.testing.assert_close(fn(q, k, v, table, ctx), reference(q, k, v, table, ctx), atol=1e-4, rtol=1e-4)
    assert counters["graph_break"] == {} or sum(counters["graph_break"].values()) == 0


@needs_cuda
@pytest.mark.parametrize("attention", ["triton", "triton2"])
@pytest.mark.parametrize("compile_decode", [False, True])
def test_engine_triton_same_tokens(model, monkeypatch, compile_decode, attention):
    monkeypatch.setattr(M, "DECODE_ATTENTION", "gather")              # the reference ("auto" is triton2 on CUDA)
    expected, _ = run_engine(model, False, device="cuda")
    monkeypatch.setattr(M, "DECODE_ATTENTION", attention)
    torch._dynamo.reset()
    got, _ = run_engine(model, compile_decode, device="cuda")
    assert got == expected
