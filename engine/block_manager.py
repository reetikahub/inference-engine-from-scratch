"""Which KV-cache blocks each sequence owns. Pure bookkeeping: ints and lists only, no tensors.

The model's KVCache holds num_blocks physical blocks of block_size tokens per layer. The block manager decides
which of them each sequence uses, and turns that into slot ids the model can write to:

    slot = block_table[p // block_size] * block_size + p % block_size      for the token at position p

A sequence's block table lists its physical blocks in order: entry j holds positions j*block_size to
j*block_size + block_size - 1. Blocks are allocated only when a sequence needs a new one, from one shared free list.

Invariants (checked by tests/test_block_manager.py after every operation):
    1. Every block id in range(num_blocks) is in exactly one place: the free list, or one sequence's table.
    2. A sequence holding n tokens has exactly ceil(n / block_size) blocks: no spare blocks, none missing.
    3. A failed append changes nothing: no blocks taken, no tokens added, no new sequence created.

A sequence id the manager hasn't seen counts as an empty sequence, so the first append creates it.
"""


class BlockManager:
    def __init__(self, num_blocks, block_size):
        raise NotImplementedError

    @property
    def num_free_blocks(self):
        """How many blocks are on the free list."""
        raise NotImplementedError

    def num_tokens(self, seq_id):
        """How many tokens seq_id has slots for (0 for an unknown sequence)."""
        raise NotImplementedError

    def block_table(self, seq_id):
        """seq_id's physical block ids, in order. Raises KeyError for an unknown sequence."""
        raise NotImplementedError

    def blocks_needed(self, seq_id, n):
        """How many new blocks seq_id needs to hold n more tokens. A partly filled last block is used up first."""
        raise NotImplementedError

    def can_append(self, seq_id, n):
        """True if there are enough free blocks for seq_id to hold n more tokens."""
        raise NotImplementedError

    def append(self, seq_id, n):
        """Reserve slots for seq_id's next n tokens, allocating blocks as needed. Returns their n slot ids, in order.

        Raises MemoryError if there aren't enough free blocks; in that case nothing changes (invariant 3).
        """
        raise NotImplementedError

    def free(self, seq_id):
        """Return all of seq_id's blocks to the free list and forget the sequence. Raises KeyError if unknown."""
        raise NotImplementedError
