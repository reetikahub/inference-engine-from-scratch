"""Day 11: batched decode attention must give the same output as attending one sequence at a time.

The reference is today's path: gather each sequence's blocks into a contiguous copy and call `attend`. The new
function, `paged_decode_attention`, does every decode sequence at once with a fixed number of operations,
whatever the batch size.

Interface (engine/model.py):

    paged_decode_attention(q, k_cache, v_cache, block_table, context_lens) -> (B, heads, head_dim)

        q             (B, heads, head_dim)                       one new query per sequence
        k_cache       (num_blocks, block_size, kv_heads, head_dim)   v_cache the same
        block_table   (B, max_blocks) long                       sequence b's blocks in order; padded past its end
        context_lens  (B,) long                                  keys sequence b attends to (cached + the new one)

Each query attends to keys 0 .. context_lens[b] - 1 of its own sequence. A decode query is the newest token,
so every key it can see is at or before it: the only mask needed is "past the end of this sequence".
"""
import pytest
import torch

from engine.model import attend, paged_decode_attention

HEADS, KV_HEADS, HEAD_DIM, BLOCK_SIZE, NUM_BLOCKS = 8, 2, 16, 4, 64


def reference(q, k_cache, v_cache, tables, lens):
    """Today's path, one sequence at a time."""
    out = []
    for b, (table, n) in enumerate(zip(tables, lens)):
        blocks = table[: -(-n // BLOCK_SIZE)]
        ks = k_cache[blocks].flatten(0, 1)[:n]
        vs = v_cache[blocks].flatten(0, 1)[:n]
        out.append(attend(q[b:b + 1], ks, vs, torch.tensor([n - 1]), torch.arange(n))[0])
    return torch.stack(out)


def make(lens, seed=0, pad=0):
    """Random queries and caches; each sequence gets its own shuffled, non-contiguous blocks. Block 0 is never
    handed out, so it's free to use as padding."""
    g = torch.Generator().manual_seed(seed)
    k_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, KV_HEADS, HEAD_DIM, generator=g)
    v_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, KV_HEADS, HEAD_DIM, generator=g)
    q = torch.randn(len(lens), HEADS, HEAD_DIM, generator=g)
    free = (torch.randperm(NUM_BLOCKS - 1, generator=g) + 1).tolist()
    tables = []
    for n in lens:
        need = -(-n // BLOCK_SIZE)
        tables.append([free.pop() for _ in range(need)])
    width = max(len(t) for t in tables) + pad
    block_table = torch.tensor([t + [0] * (width - len(t)) for t in tables])
    return q, k_cache, v_cache, tables, block_table


@pytest.mark.parametrize("lens", [
    [1],                        # a single key: the query attends only to itself
    [4],                        # exactly one full block
    [5, 5, 5],                  # same length: no padding needed
    [1, 9, 16, 30],             # different lengths: short sequences are padded up to the longest
    [37, 2, 13, 4, 21, 8],
])
def test_matches_one_sequence_at_a_time(lens):
    q, k_cache, v_cache, tables, block_table = make(lens)
    want = reference(q, k_cache, v_cache, tables, lens)
    got = paged_decode_attention(q, k_cache, v_cache, block_table, torch.tensor(lens))
    assert got.shape == (len(lens), HEADS, HEAD_DIM)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_padding_is_never_attended():
    """Extra columns in the block table point at block 0, which holds other data: the result must not change."""
    lens = [3, 10, 6]
    q, k_cache, v_cache, tables, block_table = make(lens, pad=3)
    want = reference(q, k_cache, v_cache, tables, lens)
    k_cache[0], v_cache[0] = 1e4, 1e4                   # poison the padding block: no sequence owns it
    got = paged_decode_attention(q, k_cache, v_cache, block_table, torch.tensor(lens))
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_order_of_the_batch_does_not_matter():
    lens = [7, 2, 19]
    q, k_cache, v_cache, tables, block_table = make(lens)
    got = paged_decode_attention(q, k_cache, v_cache, block_table, torch.tensor(lens))
    perm = torch.tensor([2, 0, 1])
    got_perm = paged_decode_attention(q[perm], k_cache, v_cache, block_table[perm], torch.tensor(lens)[perm])
    torch.testing.assert_close(got_perm, got[perm], atol=1e-5, rtol=1e-5)
