"""Graphed decode (engine/engine.py, compile_decode=True): pure-decode steps go through the compiled model, padded to a
(batch, width) bucket; every other step runs eager as before.

What must hold:
    - pad_decode: real rows unchanged (tables cut to the blocks their context uses), padding rows point only at the
      scratch block, shapes are exactly the bucket.
    - The engine with compile_decode gives the same tokens as without, through queueing, chunked prefill,
      preemption, prefix caching and the eager fallback, and graphs most of the steps.
    - warmup() compiles everything up front: serving afterwards triggers no new compile and no graph break.
    - Padding writes land only in the scratch block, never in a block the block manager owns.

Off CUDA the compiled model uses backend="aot_eager": no Inductor, no CUDA graphs, but the same Dynamo tracing,
guards and recompiles, which is what can go wrong here. A small random model keeps compiling fast; outputs are
compared against the same engine run eager, not against Hugging Face (test_engine does that).
"""
import pytest
import torch
from torch._dynamo.utils import counters

from engine.engine import Engine, decode_buckets, pad_decode, pick_bucket, width_buckets
from engine.model import Config, Qwen3

BLOCK_SIZE = 4
CFG = Config(vocab=97, d=64, layers=2, heads=4, kv_heads=2, head_dim=16, ffn=128, rope_base=10_000.0, max_pos=512,
             eps=1e-6, tie=False)


# ---- buckets (given) ----

def test_decode_buckets():
    assert decode_buckets(64) == [1, 2, 4, 8, 16, 32, 64]
    assert decode_buckets(48) == [1, 2, 4, 8, 16, 32, 48]
    assert decode_buckets(1) == [1]


def test_width_buckets():
    assert width_buckets(256) == [4, 8, 16, 32, 64, 128, 256]
    assert width_buckets(20) == [4, 8, 16, 20]
    assert width_buckets(16) == [4, 8, 16]


def test_pick_bucket():
    assert pick_bucket(3, [1, 2, 4, 8]) == 4
    assert pick_bucket(4, [1, 2, 4, 8]) == 4
    assert pick_bucket(9, [1, 2, 4, 8]) is None


# ---- pad_decode ----

PAD = 50        # the scratch block's id in these tests


def padded(n_real=2, batch=4, width=4):
    tokens, positions, slots = [11, 22][:n_real], [5, 9][:n_real], [7 * 4 + 1, 3 * 4 + 1][:n_real]
    block_tables = [[6, 7, 8], [2, 3, 4, 5]][:n_real]      # row 0 holds one block more than its 6 tokens need
    context_lens = [6, 10][:n_real]
    return pad_decode(tokens, positions, slots, block_tables, context_lens, batch, width, PAD, BLOCK_SIZE)


def test_pad_decode_shapes_and_dtypes():
    out = padded()
    assert [tuple(t.shape) for t in out] == [(4,), (4,), (4,), (4, 4), (4,)]
    assert all(t.dtype == torch.long for t in out)


def test_pad_decode_real_rows():
    tokens, positions, slots, table, ctx = padded()
    assert tokens[:2].tolist() == [11, 22]
    assert positions[:2].tolist() == [5, 9]
    assert slots[:2].tolist() == [29, 13]
    assert ctx[:2].tolist() == [6, 10]
    assert table[0].tolist() == [6, 7, PAD, PAD]       # ceil(6 / 4) = 2 blocks used; block 8 is cut
    assert table[1].tolist() == [2, 3, 4, PAD]         # ceil(10 / 4) = 3


def test_pad_decode_padding_rows():
    tokens, positions, slots, table, ctx = padded()
    assert tokens[2:].tolist() == [0, 0]
    assert positions[2:].tolist() == [0, 0]
    assert slots[2:].tolist() == [PAD * BLOCK_SIZE] * 2
    assert (table[2:] == PAD).all()
    assert ctx[2:].tolist() == [1, 1]


def test_pad_decode_all_padding():
    """Warmup calls it with no real rows."""
    tokens, positions, slots, table, ctx = padded(n_real=0, batch=2, width=8)
    assert tuple(table.shape) == (2, 8) and (table == PAD).all()
    assert slots.tolist() == [PAD * BLOCK_SIZE] * 2 and ctx.tolist() == [1, 1]


def test_pad_decode_rejects_what_doesnt_fit():
    with pytest.raises(ValueError):
        padded(n_real=2, batch=1)
    with pytest.raises(ValueError):
        padded(width=2)                                # row 1 needs 3 blocks


# ---- the engine ----

@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3(CFG).eval()


@pytest.fixture(autouse=True)
def fresh_dynamo():
    """Each engine compiles from scratch, so compile counts belong to one test."""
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
    """Outputs of the eager engine and the graphed one, plus the graphed engine."""
    eager = make(model, False, **kw).generate(ps, max_tokens)
    graphed = make(model, True, **kw)
    return eager, graphed.generate(ps, max_tokens), graphed


def test_warmup_covers_every_bucket(model):
    engine = make(model, True)
    assert engine.batch_buckets == [1, 2, 4] and engine.width_buckets == [4, 8, 16]
    torch._dynamo.reset()
    counters.clear()
    assert engine.warmup() == 9
    assert not counters["graph_break"], dict(counters["graph_break"])


def test_warmup_writes_only_the_scratch_block(model):
    engine = make(model, True)                         # warmup ran in make()
    for t in engine.cache.tensors():
        assert t.shape[0] == 65                        # 64 blocks + the scratch block
        assert (t[:64] == 0).all(), "padding wrote into a block the block manager owns"
        assert (t[64] != 0).any(), "padding rows should write their K/V into the scratch block"


def test_same_tokens_as_eager_while_queueing(model):
    """10 requests, 4 at a time: the batch moves through buckets 4, 2 and 1 as requests finish and new ones join."""
    ps = prompts(10)
    max_tokens = [5, 30, 12, 8, 25, 3, 18, 9, 22, 14]
    eager, graphed, engine = both(model, ps, max_tokens)
    assert graphed == eager
    assert engine.step_kinds["graphed"] > engine.step_kinds["eager"] > 0, dict(engine.step_kinds)


def test_same_tokens_with_chunked_prefill_and_preemption(model):
    """A small cache forces preemption; a small token budget forces prefill chunks next to decodes."""
    ps = prompts(8, seed=1, lo=10, hi=30)
    kw = dict(num_blocks=24, max_num_tokens=16, chunked_prefill=True, preemption=True)
    eager, graphed, engine = both(model, ps, 20, **kw)
    assert graphed == eager
    assert engine.step_kinds["graphed"] > 0


def test_same_tokens_with_prefix_hits(model):
    shared = prompts(1, seed=2, lo=12, hi=13)[0]
    ps = [shared + p for p in prompts(6, seed=3, lo=2, hi=6)]
    eager, graphed, _ = both(model, ps, 15)
    assert graphed == eager


def test_long_sequences_fall_back_to_eager(model):
    """max_blocks_per_seq=4 is 16 tokens: once a sequence's context passes that, its decode steps run eager."""
    ps = prompts(3, seed=4, lo=4, hi=8)
    eager, graphed, engine = both(model, ps, 25, max_blocks_per_seq=4)
    assert graphed == eager
    assert engine.step_kinds["graphed"] > 0 and engine.step_kinds["eager"] > 1


def test_no_compile_after_warmup(model):
    engine = make(model, True)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs > 0
    engine.generate(prompts(10, seed=5), [5, 30, 12, 8, 25, 3, 18, 9, 22, 14])
    assert counters["stats"]["unique_graphs"] == graphs, "serving compiled a new graph: a guard failed"
    assert not counters["graph_break"], dict(counters["graph_break"])


def test_sampled_rows_in_graphed_steps(model):
    engine = make(model, True)
    seqs = [engine.add_request(p, 10, temperature=0.8, top_p=0.9) for p in prompts(4, seed=6)]
    while engine.scheduler.has_work():
        engine.step()
    assert all(len(s.output) == 10 and all(0 <= t < CFG.vocab for t in s.output) for s in seqs)
    assert engine.step_kinds["graphed"] > 0
