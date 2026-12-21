"""Day 19: split each step into decodes and prefills, so one prefill no longer sends every sequence through the loop.

Session 2 showed why. Under real traffic almost every step holds a prefill chunk, and `Attention.forward` took the
per-sequence loop for the whole step whenever one did, so the engine ran at Day 9's loop speed (~110 tok/s).

The rule (engine/model.py, `Attention.forward`):
    - sequences with exactly one new row (meta.decode_rows, decode_block_table, decode_context_lens) all go
      through ONE decode_attention call (gather, online or Triton)
    - the others (meta.prefill_seqs) go through the existing loop, one `attend` call each
    - either group may be empty

The reference: each sequence run alone, which takes paths already tested (one decode, or the loop over one
sequence). A split step must give the same rows for every sequence, whatever mix it holds.
"""
import pytest
import torch

import engine.model as M
from engine.model import Attention, AttentionMetadata, Config, rope_tables

BLOCK_SIZE, NUM_BLOCKS = 4, 64
CFG = Config(vocab=0, d=32, layers=1, heads=4, kv_heads=2, head_dim=8, ffn=0, rope_base=10_000.0, max_pos=256,
             eps=1e-6, tie=False)


@pytest.fixture
def layer():
    torch.manual_seed(0)
    attn = Attention(CFG)
    for p in attn.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return attn


def make_cache(seed=1):
    g = torch.Generator().manual_seed(seed)
    shape = (NUM_BLOCKS, BLOCK_SIZE, CFG.kv_heads, CFG.head_dim)
    return torch.randn(shape, generator=g), torch.randn(shape, generator=g)     # random "already cached" K/V


def plan(specs, seed=2):
    """specs: (cached, new) per sequence. Each gets its own shuffled blocks. Returns x, positions, and the
    per-sequence pieces needed to build metadata for any subset."""
    g = torch.Generator().manual_seed(seed)
    free = (torch.randperm(NUM_BLOCKS - 1, generator=g) + 1).tolist()      # block 0 stays free: it's the padding
    seqs = []
    for cached, new in specs:
        n = cached + new
        table = [free.pop() for _ in range(-(-n // BLOCK_SIZE))]
        slots = [table[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE for p in range(cached, n)]
        seqs.append(dict(positions=list(range(cached, n)), slots=slots, context=n, table=table))
    total = sum(new for _, new in specs)
    x = torch.randn(total, CFG.d, generator=g)
    return x, seqs


def run(layer, x, seqs, cache):
    query_start, positions, slots = [0], [], []
    for s in seqs:
        positions += s["positions"]
        slots += s["slots"]
        query_start.append(len(positions))
    meta = AttentionMetadata.build(slots, query_start, [s["context"] for s in seqs], [s["table"] for s in seqs])
    rope = rope_tables(CFG.head_dim, CFG.max_pos, CFG.rope_base)
    with torch.no_grad():
        return layer(x, torch.tensor(positions), rope, cache, meta)


def alone(layer, x, seqs):
    """Each sequence on its own, in a fresh copy of the cache."""
    out, row = [], 0
    for s in seqs:
        n = len(s["positions"])
        out.append(run(layer, x[row:row + n], [s], make_cache()))
        row += n
    return torch.cat(out)


MIXES = {
    "all decodes": [(9, 1), (3, 1), (17, 1)],
    "all prefills": [(0, 5), (0, 3)],
    "one prefill among decodes": [(9, 1), (0, 6), (3, 1), (14, 1)],
    "a chunk continuing a cached prompt": [(8, 1), (12, 5), (2, 1)],
    "a 1-token prompt (a decode with one key)": [(0, 1), (0, 4), (6, 1)],
    "decodes after the prefills": [(0, 7), (5, 3), (10, 1), (1, 1)],
}


@pytest.mark.parametrize("specs", MIXES.values(), ids=MIXES.keys())
def test_split_step_matches_each_sequence_alone(layer, specs):
    x, seqs = plan(specs)
    want = alone(layer, x, seqs)
    got = run(layer, x, seqs, make_cache())
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_one_batched_call_for_the_decodes_and_one_loop_call_per_prefill(layer, monkeypatch):
    """The point of the split: 4 decodes and 2 prefills take 1 batched call and 2 prefill calls, not 6 loops.
    A prefill call is `attend`, or `prefill_attention` with PREFILL_SDPA on."""
    calls = {"attend": 0, "paged": 0}
    attend, prefill, paged = M.attend, M.prefill_attention, M.decode_attention

    def counted_attend(*a, **k):
        calls["attend"] += 1
        return attend(*a, **k)

    def counted_prefill(*a, **k):
        calls["attend"] += 1
        return prefill(*a, **k)

    def counted_paged(q, *a, **k):
        calls["paged"] += 1
        assert q.shape[0] == 4, "every decode in the step should go in the one batched call"
        return paged(q, *a, **k)

    monkeypatch.setattr(M, "attend", counted_attend)
    monkeypatch.setattr(M, "prefill_attention", counted_prefill)
    monkeypatch.setattr(M, "decode_attention", counted_paged)
    x, seqs = plan([(9, 1), (0, 6), (3, 1), (14, 1), (4, 3), (2, 1)])
    run(layer, x, seqs, make_cache())
    assert calls == {"attend": 2, "paged": 1}


def test_metadata_example_from_the_docstring():
    meta = AttentionMetadata.build([20, 21, 22, 1], [0, 3, 4], [3, 10], [[5], [2, 7, 0]])
    assert meta.decode_rows.tolist() == [3]
    assert meta.decode_block_table.tolist() == [[2, 7, 0]]
    assert meta.decode_context_lens.tolist() == [10]
    assert meta.prefill_seqs == [0]


def test_metadata_with_no_decodes():
    meta = AttentionMetadata.build([0, 1, 2], [0, 3], [3], [[0]])
    assert meta.decode_rows.shape == (0,) and meta.decode_block_table.shape[0] == 0
    assert meta.prefill_seqs == [0]
