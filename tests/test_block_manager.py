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
