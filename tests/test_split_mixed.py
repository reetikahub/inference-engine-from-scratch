"""Split mixed steps (engine/engine.py, split_mixed=True) and SDPA prefill attention (engine/model.py, part B).

Part A, the split: a step with both decodes and prefill chunks runs the decode rows through the graph and the
prefill rows as their own eager forward. What must hold:
    - the same tokens as the eager engine, through queueing, chunked prefill, preemption, prefix hits and the
      fall-back to a fully eager step when the decode rows are past the widest bucket
    - split steps actually happen (step_kinds["split"]), and split_mixed=False turns them off
    - no compile and no graph break after warmup: the graphed half reuses the pure-decode graphs

Part B, prefill_attention: the same rows as `attend` for every (T, S) a prefill chunk can have, and the same tokens
from the engine with PREFILL_SDPA on.

Same setup as test_graphed_decode: a small random model, aot_eager off CUDA, outputs compared against the same
engine run eager.
"""
import pytest
import torch
from torch._dynamo.utils import counters

import engine.model as M
from engine.engine import Engine, decode_buckets
from engine.model import Config, Qwen3, attend, prefill_attention

BLOCK_SIZE = 4
CFG = Config(vocab=97, d=64, layers=2, heads=4, kv_heads=2, head_dim=16, ffn=128, rope_base=10_000.0, max_pos=512,
             eps=1e-6, tie=False)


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


def make(model, compile_decode, **kw):
    args = dict(num_blocks=64, block_size=BLOCK_SIZE, max_num_seqs=4, max_num_tokens=64, max_blocks_per_seq=16)
    args.update(kw)
    engine = Engine(model, compile_decode=compile_decode, **args)
    if compile_decode:
        engine.warmup()
    return engine


def both(model, ps, max_tokens, **kw):
    eager = make(model, False, **kw).generate(ps, max_tokens)
    graphed = make(model, True, **kw)
    return eager, graphed.generate(ps, max_tokens), graphed


# 10 requests, 4 at a time, a small token budget: new prompts are admitted (and chunked) next to running decodes
QUEUE = dict(max_num_tokens=12, chunked_prefill=True)
MAX_TOKENS = [5, 30, 12, 8, 25, 3, 18, 9, 22, 14]


# ---- part A: the split ----

def test_max_num_seqs_256_buckets():
    """Session 5 raises max_num_seqs from 64 to 256: two more batch buckets."""
    assert decode_buckets(256) == [1, 2, 4, 8, 16, 32, 64, 128, 256]


def test_split_same_tokens_as_eager(model):
    eager, graphed, engine = both(model, prompts(10), MAX_TOKENS, **QUEUE)
    assert graphed == eager
    assert engine.step_kinds["split"] > 0, dict(engine.step_kinds)
    assert engine.step_kinds["graphed"] > 0


def test_split_off_runs_mixed_steps_eager(model):
    eager, graphed, engine = both(model, prompts(10), MAX_TOKENS, split_mixed=False, **QUEUE)
    assert graphed == eager
    assert engine.step_kinds["split"] == 0 and engine.step_kinds["eager"] > 0, dict(engine.step_kinds)


def test_split_with_preemption_and_prefix_hits(model):
    """A small cache forces preemption (recompute re-prefills next to decodes); a shared prefix gives cache hits."""
    shared = prompts(1, seed=2, lo=12, hi=13)[0]
    ps = [shared + p for p in prompts(8, seed=3, lo=2, hi=10)]
    kw = dict(num_blocks=24, max_num_tokens=10, chunked_prefill=True, preemption=True)
    eager, graphed, engine = both(model, ps, 20, **kw)
    assert graphed == eager
    assert engine.step_kinds["split"] > 0, dict(engine.step_kinds)


def test_decode_rows_past_the_widest_bucket_run_eager(model):
    """max_blocks_per_seq=4 is 16 tokens: a mixed step whose decode rows are longer than that runs fully eager."""
    eager, graphed, engine = both(model, prompts(8, seed=4, lo=4, hi=10), 25, max_blocks_per_seq=4, **QUEUE)
    assert graphed == eager
    assert engine.step_kinds["split"] > 0 and engine.step_kinds["eager"] > 0, dict(engine.step_kinds)


def test_no_compile_after_warmup_with_split_steps(model):
    engine = make(model, True, **QUEUE)
    graphs = counters["stats"]["unique_graphs"]
    engine.generate(prompts(10, seed=5), MAX_TOKENS)
    assert engine.step_kinds["split"] > 0
    assert counters["stats"]["unique_graphs"] == graphs, "a split step compiled a new graph: a guard failed"
    assert not counters["graph_break"], dict(counters["graph_break"])


def test_sampled_rows_in_split_steps(model):
    engine = make(model, True, **QUEUE)
    seqs = [engine.add_request(p, 10, temperature=0.8 if i % 2 else 0.0, top_p=0.9)
            for i, p in enumerate(prompts(8, seed=6))]
    while engine.scheduler.has_work():
        engine.step()
    assert all(len(s.output) == 10 and all(0 <= t < CFG.vocab for t in s.output) for s in seqs)
    assert engine.step_kinds["split"] > 0


# ---- part B: prefill_attention ----

@pytest.mark.parametrize("T,S", [(1, 1), (5, 5), (16, 16), (3, 10), (7, 40), (1, 23)])
def test_prefill_attention_matches_attend(T, S):
    """T queries at the last T positions of S keys: a whole prompt (T == S) or a chunk after a cached prefix."""
    g = torch.Generator().manual_seed(T * 100 + S)
    heads, kv_heads, hd = 8, 2, 16
    q = torch.randn(T, heads, hd, generator=g)
    k, v = torch.randn(S, kv_heads, hd, generator=g), torch.randn(S, kv_heads, hd, generator=g)
    q_pos, k_pos = torch.arange(S - T, S), torch.arange(S)
    out = prefill_attention(q, k, v, q_pos, k_pos)
    assert out.shape == (T, heads, hd) and out.dtype == q.dtype
    torch.testing.assert_close(out, attend(q, k, v, q_pos, k_pos), atol=1e-5, rtol=1e-5)


def test_prefill_attention_bf16_close_to_attend():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(9, 8, 16, generator=g).bfloat16()
    k, v = torch.randn(30, 2, 16, generator=g).bfloat16(), torch.randn(30, 2, 16, generator=g).bfloat16()
    q_pos, k_pos = torch.arange(21, 30), torch.arange(30)
    out = prefill_attention(q, k, v, q_pos, k_pos)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), attend(q, k, v, q_pos, k_pos).float(), atol=3e-2, rtol=3e-2)


def test_engine_with_sdpa_prefill_same_tokens(model, monkeypatch):
    """The eager engine with `attend` against the split engine with SDPA prefill."""
    eager = make(model, False, **QUEUE).generate(prompts(10), MAX_TOKENS)
    monkeypatch.setattr(M, "PREFILL_SDPA", True)
    engine = make(model, True, **QUEUE)
    assert engine.generate(prompts(10), MAX_TOKENS) == eager
    assert engine.step_kinds["split"] > 0
