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
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_list = list(range(num_blocks)) 
        self.tables = {}
        self.total_tokens = {}
        
    @property
    def num_free_blocks(self):
        """How many blocks are on the free list."""
        return len(self.free_list)

    def num_tokens(self, seq_id):
        """How many tokens seq_id has slots for (0 for an unknown sequence)."""
        return self.total_tokens.get(seq_id, 0)
    
    def block_table(self, seq_id):
        """seq_id's physical block ids, in order. Raises KeyError for an unknown sequence."""
        return self.tables[seq_id]

    def blocks_needed(self, seq_id, n):
        """How many new blocks seq_id needs to hold n more tokens. A partly filled last block is used up first."""
        empty_slots = len(self.tables.get(seq_id, []))*self.block_size - self.num_tokens(seq_id)
        if n <= empty_slots:
            return 0
        else:
            return -(-(n - empty_slots) // self.block_size)

    def can_append(self, seq_id, n):
        """True if there are enough free blocks for seq_id to hold n more tokens."""
        if self.blocks_needed(seq_id,n) <= len(self.free_list):
            return True
        return False
    
    def append(self, seq_id, n):
        """Reserve slots for seq_id's next n tokens, allocating blocks as needed. Returns their n slot ids, in order.

        Raises MemoryError if there aren't enough free blocks; in that case nothing changes (invariant 3).
        """
        if n == 0: return []
        num_blocks = self.blocks_needed(seq_id, n)
        start = self.num_tokens(seq_id)
        if num_blocks>0:
            if self.can_append(seq_id,n):
                if seq_id in self.tables:
                    self.tables[seq_id].extend(self.free_list[:num_blocks])
                else:
                    self.tables[seq_id] = self.free_list[:num_blocks]
                self.free_list = self.free_list[num_blocks:]
            else:
                raise MemoryError
        self.total_tokens[seq_id] = start+n
        slots = []
        for p in range(start,start+n):
            slots.append((self.tables[seq_id][p//self.block_size])*self.block_size + p%self.block_size)
        return slots
    
    def free(self, seq_id):
        """Return all of seq_id's blocks to the free list and forget the sequence. Raises KeyError if unknown."""
        self.free_list.extend(self.tables[seq_id])
        del self.tables[seq_id]
        del self.total_tokens[seq_id]