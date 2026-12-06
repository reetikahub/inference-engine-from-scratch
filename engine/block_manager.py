"""Which KV-cache blocks each sequence owns. Pure bookkeeping: ints and lists only, no tensors.

The model's KVCache holds num_blocks physical blocks of block_size tokens per layer. The block manager decides
which of them each sequence uses, and turns that into slot ids the model can write to:

    slot = block_table[p // block_size] * block_size + p % block_size      for the token at position p

A sequence's block table lists its physical blocks in order: entry j holds positions j*block_size to
j*block_size + block_size - 1. Blocks are allocated only when a sequence needs a new one, from one shared free list.

Invariants (checked by tests/test_block_manager.py after every operation):
    1. Every block id in range(num_blocks) is either on the free list, or in one or more sequences' tables, never
       both. Its reference count is the number of tables it's in (0 on the free list).
    2. A sequence holding n tokens has exactly ceil(n / block_size) blocks: no spare blocks, none missing.
    3. A failed append changes nothing: no blocks taken, no tokens added, no new sequence created.

A sequence id the manager hasn't seen counts as an empty sequence, so the first append creates it.

Prefix caching (A2). Requests often start with the same tokens (a system prompt, a few-shot preamble, earlier
turns of a chat). Their K/V are the same too, so a new request can point its block table at blocks another
sequence already computed, and skip that part of its prefill.

    - Only FULL blocks are shared. A full block is never written again (new tokens go into later blocks), so
      sharing needs no copy-on-write. A partly filled last block always stays private.
    - A block is identified by hash_block(parent's hash, its tokens): a chain, so the hash stands for every token
      from position 0 to the block's end. Two blocks with the same 16 tokens after different prefixes hold
      different K/V (every layer mixes in all earlier tokens), so they must not match.
    - A block becomes shareable only once its K/V are in the cache: cache_full_blocks() is called after the
      forward pass that wrote them, not when the slots were reserved. Two identical prompts admitted in the same
      step both compute their blocks; the second registration finds the hash already taken and keeps its
      block private.
    - Reference counts: a block shared by k sequences has count k. free() decrements; a block goes back to the
      free list only when its count reaches 0.

Freed blocks stay cached (Day 15). A block at count 0 is free (any append may take it) but keeps its K/V and its
hash, so a later request can still match it: the system prompt survives between requests even when no request is
running. Only when append hands the block out again does it leave the hash table, because its slots are about to
be overwritten. That's eviction, and it's lazy: nothing is evicted until the memory is actually needed.

    - The free list is in LRU order: append takes the least recently freed block first (blocks never used at all
      count as the oldest), and free puts blocks at the most recent end. A block that's matched again and freed
      again moves to the most recent end.
    - free() releases a sequence's blocks in REVERSE order, last block first. Its last blocks are evicted first
      and its first blocks last: the start of a prompt is the part most likely to be shared, and a block whose
      parent was evicted can never match again (the chain is broken there), so the start must outlive the end.
    - share_prefix() can match a block at count 0: it leaves the free list and goes back to count 1.
    - The free list needs O(1) "remove this block from the middle" (a match) and "take the oldest" (append). A
      dict does both: it keeps insertion order, `del d[b]` removes any key, and next(iter(d)) is the oldest.
      (vLLM uses a doubly linked list, for the same reasons.)
"""


def hash_block(parent_hash, tokens):
    """The hash of a full block: its parent's hash (None for the first block) chained with its tokens.

    Python's hash() of a tuple of ints is deterministic and 64-bit; collisions are possible but vanishingly rare
    at this scale (vLLM offers SHA-256 for when they mustn't happen at all).
    """
    return hash((parent_hash, tuple(tokens))) 


class BlockManager:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        # self.free_list = list(range(num_blocks)) 
        self.free_list = dict.fromkeys(range(num_blocks)) 
        self.tables = {}
        self.total_tokens = {}
        self.ref_counts = [0] * num_blocks
        self.hash_to_block = {}
        self.block_to_hash = {}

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
        Newly allocated blocks start with a reference count of 1. Blocks come off the free list oldest first; one
        that's still in the hash table is evicted from it as it's taken.
        """
        if n == 0: return []
        num_blocks = self.blocks_needed(seq_id, n)
        start = self.num_tokens(seq_id)
        if num_blocks>0:
            if self.can_append(seq_id,n):
                new_blocks = []
                for _ in range(num_blocks):
                    b = next(iter(self.free_list))
                    del(self.free_list[b])
                    h = self.block_to_hash.pop(b, None)
                    if h is not None:
                        del self.hash_to_block[h]
                    self.ref_counts[b] = 1
                    new_blocks.append(b)
                if seq_id in self.tables:
                    self.tables[seq_id].extend(new_blocks)
                else:
                    self.tables[seq_id] = new_blocks
            else:
                raise MemoryError
        self.total_tokens[seq_id] = start+n
        slots = []
        for p in range(start,start+n):
            slots.append((self.tables[seq_id][p//self.block_size])*self.block_size + p%self.block_size)
        return slots
    
    def free(self, seq_id):
        """Forget the sequence and drop its hold on each of its blocks, last block first: the reference count goes
        down by 1, and a block whose count reaches 0 goes to the most recent end of the free list, still cached
        (it keeps its hash). A block still shared with another sequence stays where it is. Raises KeyError if
        unknown."""
        free_blocks = self.tables[seq_id]
        del self.tables[seq_id]
        del self.total_tokens[seq_id]
        for b in reversed(free_blocks):
            self.ref_counts[b] -= 1
            if self.ref_counts[b]==0:
                self.free_list[b] = None

    # ---- prefix caching ----

    def ref_count(self, block):
        """How many sequences' tables hold this block (0 if it's free)."""
        return self.ref_counts[block]


    def share_prefix(self, seq_id, tokens):
        """Start a NEW sequence on the cached blocks that match the start of its prompt. Returns how many tokens are
        covered (a multiple of block_size), and the caller then appends the rest of the prompt as usual.

        Matching walks the prompt's full blocks in order, following the hash chain, and stops at the first block
        that isn't cached. It covers at most (len(tokens) - 1) // block_size blocks: the last prompt token is
        always computed, because its logits give the first output token. Matched blocks go into seq_id's table
        and their reference counts go up by 1; a matched block at count 0 leaves the free list. With no match, the sequence is created with 0 tokens and no
        blocks. Raises ValueError if seq_id already exists.
        """
        if seq_id in self.tables:
            raise ValueError(f"sequence {seq_id} already exists")
        max_iter = (len(tokens) - 1) // self.block_size
        assigned_blocks = []
        parent_hash = None
        for i in range(max_iter):
            new_hash = hash_block(parent_hash, tokens[i*self.block_size:(i+1)*self.block_size])
            parent_hash = new_hash
            if new_hash in self.hash_to_block:
                new_block = self.hash_to_block[new_hash]
                if self.ref_counts[new_block] == 0:
                    del self.free_list[new_block]
                assigned_blocks.append(new_block)
                self.ref_counts[new_block] += 1
            else: 
                break 
        self.tables[seq_id] = assigned_blocks
        self.total_tokens[seq_id] = len(assigned_blocks)*self.block_size
        return len(assigned_blocks)*self.block_size


    def cache_full_blocks(self, seq_id, tokens):
        """Make seq_id's full blocks shareable, once the forward pass has written their K/V. tokens: every token
        of the sequence whose K/V is in the cache (prompt, then outputs), so len(tokens) == num_tokens(seq_id).

        Each full block whose hash isn't in the table yet is added under that hash. A hash already in the table
        (another sequence computed the same prefix) keeps its block; this sequence's copy stays private. Calling
        it again for the same sequence, or for blocks it shares, changes nothing.
        """
        max_iter = len(tokens) // self.block_size
        parent_hash = None
        for i in range(max_iter):
            new_hash = hash_block(parent_hash, tokens[i*self.block_size:(i+1)*self.block_size])
            parent_hash = new_hash
            if new_hash in self.hash_to_block:
                continue
            else:
                self.hash_to_block[new_hash] = self.tables[seq_id][i]
                self.block_to_hash[self.tables[seq_id][i]] = new_hash
                
