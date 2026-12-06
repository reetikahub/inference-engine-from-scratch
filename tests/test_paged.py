"""The paged KV cache must not change any result: sequences packed into shared forward passes, with their keys
and values scattered over random blocks, must produce the same logits and tokens as each sequence run alone
with no cache.

Blocks are handed out here by a fixed table per sequence (shuffled, non-contiguous). Choosing blocks on demand
is the block manager's job, tested separately in test_block_manager.py.
"""
import random
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from engine.model import AttentionMetadata, KVCache, load

WEIGHTS = Path(__file__).parent.parent / "weights" / "Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="download Qwen3-0.6B into weights/ first")

PROMPTS = ["The key idea behind paged attention is",
           "def fibonacci(n):",
           "In 1969, the first humans to walk on the Moon were"]
BLOCK_SIZE, NUM_BLOCKS, NEW_TOKENS = 4, 64, 12


@pytest.fixture(scope="module")
def model():
    return load(WEIGHTS, torch.float32)


@pytest.fixture(scope="module")
def prompts():
    tok = AutoTokenizer.from_pretrained(WEIGHTS)
    return [tok(p).input_ids for p in PROMPTS]


class Seq:
    def __init__(self, tokens, table):
        self.tokens, self.table, self.cached = list(tokens), table, 0   # cached: tokens already in the KV cache


def step(model, cache, seqs):
    """One forward pass over every listed sequence's uncached tokens. Appends each one's greedy next token
    and returns each one's last-row logits."""
    tokens, positions, slots, query_start = [], [], [], [0]
    for s in seqs:
        for p in range(s.cached, len(s.tokens)):
            tokens.append(s.tokens[p])
            positions.append(p)
            slots.append(s.table[p // BLOCK_SIZE] * BLOCK_SIZE + p % BLOCK_SIZE)
        query_start.append(len(tokens))
    lens, tables = [len(s.tokens) for s in seqs], [s.table for s in seqs]
    width = max(len(t) for t in tables)
    meta = AttentionMetadata(slot_mapping=torch.tensor(slots), query_start=query_start,
                             context_lens=lens, block_tables=tables,
                             block_table=torch.tensor([t + [0] * (width - len(t)) for t in tables]),
                             context_lens_t=torch.tensor(lens))
    with torch.no_grad():
        logits = model(torch.tensor(tokens), torch.tensor(positions), cache, meta)
    last = logits[torch.tensor(query_start[1:]) - 1]                          # each sequence's final row
    for s, row in zip(seqs, last):
        s.cached = len(s.tokens)
        s.tokens.append(row.argmax().item())
    return last


def uncached(model, tokens, n):
    """Greedy generation rerunning the full sequence each step, with no cache. Returns tokens and first logits."""
    tokens, first = list(tokens), None
    with torch.no_grad():
        for _ in range(n):
            row = model(torch.tensor(tokens), torch.arange(len(tokens)))[-1]
            first = row if first is None else first
            tokens.append(row.argmax().item())
    return tokens, first


def test_paged_matches_uncached(model, prompts):
    blocks = list(range(NUM_BLOCKS))
    random.Random(0).shuffle(blocks)                    # scattered, out-of-order physical blocks
    per_seq = NUM_BLOCKS // len(prompts)
    seqs = [Seq(p, blocks[i * per_seq:(i + 1) * per_seq]) for i, p in enumerate(prompts)]
    cache = KVCache(model.cfg, NUM_BLOCKS, BLOCK_SIZE, torch.float32)
    refs = [uncached(model, p, NEW_TOKENS) for p in prompts]

    first = step(model, cache, seqs[:2])                # step 1: prefill sequences 0 and 1 together
    for i in range(2):
        torch.testing.assert_close(first[i], refs[i][1], rtol=1e-4, atol=1e-4)
    second = step(model, cache, seqs)                   # step 2: 0 and 1 decode while 2 prefills (mixed batch)
    torch.testing.assert_close(second[2], refs[2][1], rtol=1e-4, atol=1e-4)
    while any(len(s.tokens) < len(p) + NEW_TOKENS for s, p in zip(seqs, prompts)):
        step(model, cache, [s for s, p in zip(seqs, prompts) if len(s.tokens) < len(p) + NEW_TOKENS])

    for s, (ref, _) in zip(seqs, refs):
        assert s.tokens == ref
