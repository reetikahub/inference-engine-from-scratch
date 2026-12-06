"""The spec for engine/block_manager.py. Each test names the behaviour it checks; check_invariants() is the
docstring's three invariants written as code."""
import math
import random

import pytest

from engine.block_manager import BlockManager


def check_invariants(bm, live, num_blocks, block_size):
    """live: the sequence ids the test believes exist."""
    owned = [b for s in live for b in bm.block_table(s)]
    assert len(owned) == len(set(owned)), "a block is owned twice"
    assert all(0 <= b < num_blocks for b in owned), "block id out of range"
    assert bm.num_free_blocks == num_blocks - len(owned), "free + owned != all blocks"
    for s in live:
        assert len(bm.block_table(s)) == math.ceil(bm.num_tokens(s) / block_size), f"seq {s}: wrong block count"


def slots_from_table(table, start, n, block_size):
    return [table[p // block_size] * block_size + p % block_size for p in range(start, start + n)]


def test_new_sequence():
    bm = BlockManager(8, 4)
    assert bm.num_free_blocks == 8
    assert bm.num_tokens(1) == 0                        # unknown sequences count as empty
    slots = bm.append(1, 6)                             # 6 tokens need 2 blocks of 4
    assert len(slots) == 6
    assert bm.num_tokens(1) == 6
    assert len(bm.block_table(1)) == 2
    assert bm.num_free_blocks == 6
    assert slots == slots_from_table(bm.block_table(1), 0, 6, 4)


def test_partly_filled_block_is_used_first():
    bm = BlockManager(8, 4)
    bm.append(1, 3)
    assert bm.blocks_needed(1, 1) == 0                  # position 3 still fits in the first block
    assert len(bm.append(1, 1)) == 1
    assert bm.num_free_blocks == 7
    assert bm.blocks_needed(1, 1) == 1                  # first block now full
    assert bm.blocks_needed(1, 0) == 0
    assert bm.blocks_needed(1, 9) == 3


def test_decode_one_token_at_a_time():
    bm = BlockManager(8, 4)
    all_slots = []
    for _ in range(9):                                  # like 9 decode steps
        all_slots += bm.append(1, 1)
    assert len(bm.block_table(1)) == 3
    assert all_slots == slots_from_table(bm.block_table(1), 0, 9, 4)


def test_append_zero_tokens():
    bm = BlockManager(8, 4)
    assert bm.append(1, 0) == []
    assert bm.num_free_blocks == 8


def test_free_returns_blocks_for_reuse():
    bm = BlockManager(4, 4)
    bm.append(1, 16)                                    # takes every block
    assert bm.num_free_blocks == 0
    bm.free(1)
    assert bm.num_free_blocks == 4
    with pytest.raises(KeyError):
        bm.block_table(1)                               # forgotten
    bm.append(2, 16)                                    # the same blocks, now owned by sequence 2
    assert sorted(bm.block_table(2)) == [0, 1, 2, 3]


def test_unknown_sequence_errors():
    bm = BlockManager(4, 4)
    with pytest.raises(KeyError):
        bm.free(99)
    with pytest.raises(KeyError):
        bm.block_table(99)


def test_failed_append_changes_nothing():
    bm = BlockManager(3, 4)
    bm.append(1, 5)                                     # 2 blocks, 1 left
    assert not bm.can_append(2, 5)                      # would need 2
    with pytest.raises(MemoryError):
        bm.append(2, 5)
    assert bm.num_free_blocks == 1                      # the free block was not taken
    with pytest.raises(KeyError):
        bm.block_table(2)                               # and sequence 2 was not created
    with pytest.raises(MemoryError):
        bm.append(1, 8)                                 # an existing sequence can't grow past the pool either
    assert bm.num_tokens(1) == 5
    assert len(bm.block_table(1)) == 2
    assert bm.can_append(1, 7)                          # 3 left in its block + 4 in the free one
    bm.append(1, 7)
    assert bm.num_free_blocks == 0


def test_slots_are_unique_across_sequences():
    bm = BlockManager(16, 4)
    seen = []
    for seq in range(4):
        seen += bm.append(seq, 7)
    for seq in range(4):
        seen += bm.append(seq, 1)
    assert len(seen) == len(set(seen)) == 32


def test_random_operations_keep_invariants():
    """Many sequences growing, finishing and failing in random order, like a busy server."""
    rng = random.Random(0)
    num_blocks, block_size = 32, 4
    bm, live, next_id, tokens = BlockManager(num_blocks, block_size), [], 0, {}
    for _ in range(2000):
        if live and rng.random() < 0.15:                # a request finishes
            seq = live.pop(rng.randrange(len(live)))
            bm.free(seq)
            del tokens[seq]
        else:
            if live and rng.random() < 0.7:
                seq = rng.choice(live)                  # decode or a chunk of prefill
            else:
                seq, next_id = next_id, next_id + 1     # a new request
            n = rng.choice([1, 1, 1, 3, 9])
            ok = bm.can_append(seq, n)
            try:
                slots = bm.append(seq, n)
                assert ok, "can_append said no, but append succeeded"
                start = tokens.get(seq, 0)
                assert slots == slots_from_table(bm.block_table(seq), start, n, block_size)
                tokens[seq] = start + n
                if seq not in live:
                    live.append(seq)
            except MemoryError:
                assert not ok, "can_append said yes, but append failed"
        check_invariants(bm, live, num_blocks, block_size)
        assert all(bm.num_tokens(s) == t for s, t in tokens.items())


# ---- prefix caching (Day 13) ----
# Block size 4 throughout. Prompts are lists of ints standing in for token ids; P is a 12-token "system prompt".

from collections import Counter                         # noqa: E402

P = list(range(100, 112))


def run_prompt(bm, seq_id, tokens):
    """What the engine will do for a new request: share what's cached, reserve the rest, run the model (here:
    nothing), then register the full blocks. Returns how many tokens were shared."""
    cached = bm.share_prefix(seq_id, tokens)
    bm.append(seq_id, len(tokens) - cached)
    bm.cache_full_blocks(seq_id, tokens)
    return cached


def test_second_request_shares_the_prefix_blocks():
    bm = BlockManager(16, 4)
    run_prompt(bm, 1, P + [7, 7])                       # 14 tokens: 3 full blocks + 2 tokens
    assert bm.num_free_blocks == 12
    cached = run_prompt(bm, 2, P + [8, 8, 8])          # same 12-token prefix, then its own tokens
    assert cached == 12
    a, b = bm.block_table(1), bm.block_table(2)
    assert b[:3] == a[:3] and b[3] != a[3]              # the 3 prefix blocks are the same physical blocks
    assert [bm.ref_count(x) for x in a] == [2, 2, 2, 1]
    assert bm.num_tokens(2) == 15
    assert bm.num_free_blocks == 11                     # sequence 2 took only 1 new block


def test_partly_filled_block_is_never_shared():
    bm = BlockManager(16, 4)
    run_prompt(bm, 1, P[:6])                            # blocks: [100..103] full, [104, 105] partial
    assert run_prompt(bm, 2, P[:6] + [9, 9]) == 4       # only the full block matches
    assert bm.ref_count(bm.block_table(1)[1]) == 1


def test_hashes_chain_through_the_prefix():
    """Block 2 of sequence 2 has the same 4 tokens as sequence 1's block 2, but after a different block 1: its K/V
    differ, so it must not match. Matching also stops at the first miss."""
    bm = BlockManager(16, 4)
    run_prompt(bm, 1, P + [0])
    assert run_prompt(bm, 2, P[:4] + [0, 0, 0, 0] + P[8:] + [0]) == 4


def test_the_last_prompt_token_is_always_computed():
    """A prompt that is entirely cached still recomputes its last token: the model needs its logits."""
    bm = BlockManager(16, 4)
    run_prompt(bm, 1, P + [0])
    assert bm.share_prefix(2, P[:8]) == 4               # 8 tokens = 2 full blocks cached, but only 1 used
    assert bm.share_prefix(3, P[:9]) == 8


def test_blocks_are_not_shared_before_their_kv_is_computed():
    bm = BlockManager(16, 4)
    bm.share_prefix(1, P + [0])
    bm.append(1, 13)                                    # reserved, but the forward pass hasn't run
    assert bm.share_prefix(2, P + [0]) == 0
    bm.cache_full_blocks(1, P + [0])                    # now it has
    assert bm.share_prefix(3, P + [0]) == 12


def test_no_match_creates_an_empty_sequence():
    bm = BlockManager(16, 4)
    assert bm.share_prefix(1, P) == 0
    assert bm.num_tokens(1) == 0 and bm.block_table(1) == [] and bm.num_free_blocks == 16
    with pytest.raises(ValueError):
        bm.share_prefix(1, P)                           # only for new sequences


def test_duplicate_computation_keeps_the_first_block():
    """Two identical prompts admitted in the same step: both compute their blocks, the first to register wins,
    and the second's copies stay private. Later requests share the winner's."""
    bm = BlockManager(16, 4)
    for s in (1, 2):
        bm.share_prefix(s, P + [0])
        bm.append(s, 13)
    bm.cache_full_blocks(1, P + [0])
    bm.cache_full_blocks(2, P + [0])
    bm.cache_full_blocks(1, P + [0])                    # registering again changes nothing
    run_prompt(bm, 3, P + [1])
    assert bm.block_table(3)[:3] == bm.block_table(1)[:3]
    assert [bm.ref_count(x) for x in bm.block_table(2)] == [1, 1, 1, 1]
    bm.free(2)
    assert bm.num_free_blocks == 16 - 4 - 1             # sequence 1's 4 blocks + sequence 3's 1 private block


def test_decoded_tokens_fill_shareable_blocks_too():
    """A block filled during decode is registered like a prompt block: a chat's next turn reuses the reply."""
    bm = BlockManager(16, 4)
    tokens = P[:6]
    run_prompt(bm, 1, tokens)
    for t in (50, 51, 52):                              # decode 3 tokens: block 2 fills at position 7
        bm.append(1, 1)
        tokens = tokens + [t]
        bm.cache_full_blocks(1, tokens)
    assert run_prompt(bm, 2, tokens + [60]) == 8


def test_free_keeps_blocks_another_sequence_still_uses():
    bm = BlockManager(16, 4)
    run_prompt(bm, 1, P + [0])
    run_prompt(bm, 2, P + [1])
    shared = bm.block_table(2)[:3]
    bm.free(1)
    assert [bm.ref_count(x) for x in shared] == [1, 1, 1]
    assert bm.num_free_blocks == 16 - 4                 # sequence 1's private block came back; the shared ones didn't
    assert run_prompt(bm, 3, P + [2]) == 12             # still matchable through sequence 2
    bm.free(2)
    bm.free(3)
    assert bm.num_free_blocks == 16 and all(bm.ref_count(x) == 0 for x in range(16))


def test_a_reused_block_never_matches_its_old_contents():
    """After a block is freed and handed to a sequence with other tokens, its old hash must not find it: that would
    give the new request someone else's K/V, a silent wrong answer."""
    bm = BlockManager(4, 4)
    run_prompt(bm, 1, P + [0])                          # all 4 blocks
    bm.free(1)
    run_prompt(bm, 2, list(range(500, 515)))            # all 4 blocks again, different tokens
    assert bm.share_prefix(3, P + [0]) == 0


def test_random_sharing_reads_back_the_right_tokens():
    """Requests built from 3 shared prefixes arrive, decode and finish at random. A fake KV cache stores the token
    written at each slot; reading any sequence back through its block table must give exactly its own tokens."""
    rng = random.Random(0)
    num_blocks, bs = 48, 4
    bm = BlockManager(num_blocks, bs)
    memory = [None] * (num_blocks * bs)
    prefixes = [[rng.randrange(1000) for _ in range(12)] for _ in range(3)]
    seqs, next_id, shared_total = {}, 0, 0

    def write(seq_id, slots, toks):
        for slot, t in zip(slots, toks):
            memory[slot] = t

    for _ in range(3000):
        r = rng.random()
        if seqs and r < 0.15:                           # a request finishes
            s = rng.choice(list(seqs))
            bm.free(s)
            del seqs[s]
        elif seqs and r < 0.7:                          # a decode step
            s = rng.choice(list(seqs))
            if bm.can_append(s, 1):
                tok = rng.randrange(1000)
                write(s, bm.append(s, 1), [tok])
                seqs[s].append(tok)
                bm.cache_full_blocks(s, seqs[s])
        else:                                           # a new request
            s, next_id = next_id, next_id + 1
            prompt = rng.choice(prefixes)[: rng.choice([3, 4, 8, 11, 12])] + [rng.randrange(1000)
                                                                             for _ in range(rng.randrange(4))]
            cached = bm.share_prefix(s, prompt)
            assert cached % bs == 0 and cached <= len(prompt) - 1
            if bm.can_append(s, len(prompt) - cached):
                write(s, bm.append(s, len(prompt) - cached), prompt[cached:])
                bm.cache_full_blocks(s, prompt)
                seqs[s] = prompt
                shared_total += cached
            else:
                bm.free(s)                              # no room: give back the shared blocks

        owners = Counter(b for s in seqs for b in bm.block_table(s))
        assert all(bm.ref_count(b) == owners[b] for b in range(num_blocks))
        assert bm.num_free_blocks == num_blocks - len(owners)
        for s, toks in seqs.items():
            assert bm.num_tokens(s) == len(toks)
            assert len(bm.block_table(s)) == math.ceil(len(toks) / bs)
            assert [memory[x] for x in slots_from_table(bm.block_table(s), 0, len(toks), bs)] == toks
    assert shared_total > 1000                          # sharing really happened


# ---- freed blocks stay cached, evicted LRU (Day 15) ----

PA, PB = list(range(200, 208)), list(range(300, 308))     # two 8-token prefixes: 2 full blocks each


def test_freed_blocks_stay_cached():
    """The system prompt survives a moment with no request running."""
    bm = BlockManager(16, 4)
    run_prompt(bm, 1, P + [0])
    first = bm.block_table(1)[:3]
    bm.free(1)
    assert bm.num_free_blocks == 16 and all(bm.ref_count(b) == 0 for b in range(16))
    assert run_prompt(bm, 2, P + [1]) == 12
    assert bm.block_table(2)[:3] == first                # the same physical blocks, K/V still in them
    assert bm.num_free_blocks == 12                     # 3 matched back out of the free list + 1 new block


def test_eviction_takes_the_least_recently_freed():
    """8 blocks: A's prompt is freed, then B's. A new request needing 5 blocks takes the 2 never-used ones and
    then A's (freed longer ago); B's prefix survives."""
    bm = BlockManager(8, 4)
    run_prompt(bm, 1, PA + [0])
    bm.free(1)
    run_prompt(bm, 2, PB + [0])
    bm.free(2)
    run_prompt(bm, 3, list(range(400, 419)))            # 19 tokens: 5 blocks
    assert bm.share_prefix(4, PA + [0]) == 0
    assert bm.share_prefix(5, PB + [0]) == 8


def test_a_prompt_is_evicted_from_its_end():
    """Free releases last block first, so eviction eats a prompt from its end: what's left still matches. (Freed
    start-first, the first block would go first and break the chain for every block after it.)"""
    bm = BlockManager(4, 4)
    run_prompt(bm, 1, P + [0])                          # 3 full blocks + 1 partial: every block
    bm.free(1)
    run_prompt(bm, 2, list(range(600, 605)))            # needs 2 blocks: the partial one and P's third
    assert bm.share_prefix(3, P + [0]) == 8             # P's first two blocks are intact


def test_a_matched_block_leaves_the_free_list():
    """A cached block matched by a new request is in use again: append must never hand it to someone else."""
    bm = BlockManager(8, 4)
    run_prompt(bm, 1, P + [0])
    bm.free(1)
    assert bm.share_prefix(2, P + [1]) == 12
    assert bm.num_free_blocks == 5 and all(bm.ref_count(b) == 1 for b in bm.block_table(2))
    bm.append(2, 1)
    bm.append(3, 16)                                    # takes every block left
    assert bm.num_free_blocks == 0
    assert set(bm.block_table(3)).isdisjoint(bm.block_table(2))


def test_reuse_moves_a_block_to_the_recent_end():
    """A freed before B, but C reuses A's prefix and frees it again: now B's blocks are the older ones, and
    they're evicted first."""
    bm = BlockManager(8, 4)
    run_prompt(bm, 1, PA + [0])
    bm.free(1)
    run_prompt(bm, 2, PB + [0])
    bm.free(2)
    assert run_prompt(bm, 3, PA + [1]) == 8
    bm.free(3)
    run_prompt(bm, 4, list(range(400, 419)))            # 5 blocks
    assert bm.share_prefix(5, PA + [2]) == 8
    assert bm.share_prefix(6, PB + [2]) == 0
