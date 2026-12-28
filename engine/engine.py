"""The step loop: requests in, tokens out, with continuous batching.

Each step:
    1. the scheduler picks the sequences and reserves slots for their new tokens (block_manager.append)
    2. the engine packs every sequence's new tokens into one flat batch and builds the AttentionMetadata
    3. one forward pass; each sequence's last row of logits gives its next token (greedy or top-p)
    4. the scheduler records the tokens, finishes sequences that are done, and frees their blocks

This is the job test_paged.py's step() did by hand, with the block manager choosing the blocks.

Graphed decode (compile_decode=True, after session 3)
-----------------------------------------------------
Session 3 measured the 8B decode step at ~31 ms eager and ~8 ms under torch.compile(mode="reduce-overhead"): about
4,400 kernel launches from Python, against one CUDA-graph replay of fused kernels. Until now only
experiments/decode_speed.py used compile; the serving loop ran eager. This turns it on in step().

A CUDA graph replays fixed kernels on fixed shapes, and step() changes shape every step. vLLM's answer, used here:
    - Only pure-decode steps (every sequence has num_scheduled == 1) are graphed. A step with any prefill rows
      runs eager, as before. (vLLM also graphs those, piecewise around attention. Not done here.)
    - Batch buckets: the batch is padded up to the next of decode_buckets(max_num_seqs), e.g. 1, 2, 4, ... 64.
    - Width buckets: the block table is padded to the next of width_buckets(max_blocks_per_seq), e.g. 4, 8, ...
      256 blocks. Width matters because paged_decode_attention gathers every column: one fixed width of 256
      would gather 4,096 tokens of K/V for a 300-token sequence. Power-of-two widths cap the waste at 2x. A paged
      kernel that stops at context_len (option b) would make one width enough.
      A step whose batch or width is past the last bucket runs eager.
    - One compile, many graphs: the compiled model is traced once with the batch and width dims dynamic
      (torch._dynamo.maybe_mark_dynamic), and reduce-overhead records one CUDA graph per distinct shape. With
      dynamic=False every bucket would be a full Inductor compile, tens of seconds each on 8B.
    - warmup() runs every (batch, width) bucket once at startup, so no compile or graph capture happens while
      serving. test_graphed_decode checks that serving after warmup triggers no new compile.

Padding (pad_decode). A padded row is a fake sequence; its logits are thrown away, but its K/V write still
happens. So it writes into a scratch block: KVCache gets one extra block, index num_blocks, which the
BlockManager never hands out (it only knows num_blocks). Padded rows: token 0, position 0, slot
pad_block * block_size, a block table of pad_block only, context_len 1 (one key, so the softmax isn't all -inf).
A real row's table is cut to the ceil(context_len / block_size) blocks it uses, then padded with pad_block; the
mask in paged_decode_attention hides every column past context_len.

Graph outputs live in the graph's memory pool and are overwritten by the next replay. step() reads logits
(argmax, .cpu() for sampled rows) before the next call, so that's safe; don't keep a reference across steps.

Split mixed steps (split_mixed=True, after session 4)
-----------------------------------------------------
Session 4: under traffic almost every arrival brings a prefill, and a step with any prefill row ran fully eager,
its decode rows included. At saturation those steps were ~40% of steps and ~80% of GPU time (~150 ms each against
~13-20 ms for a graphed batch-64 step). So a mixed step is now run as two forwards:
    - the decode rows (num_scheduled == 1) through the graph, padded to their (batch, width) bucket, as in a
      pure-decode step;
    - the prefill rows (every other sequence) as one eager forward of their own, as before.
The price: the weights are read twice in a mixed step (~5 ms on 8B), against ~150 ms of eager decode rows saved.
The two forwards are independent: each sequence writes only its own new slots and reads only its own blocks
(blocks shared through the prefix cache are full, so read-only), so it doesn't matter which runs first.
If the decode rows don't fit a bucket, the whole step runs eager as before. step_kinds counts "graphed", "split"
and "eager" steps.

Thread: the server runs step() on its engine thread. CUDA-graph trees and grad mode are per thread, so warmup()
must run on the same thread, under torch.no_grad (AsyncEngine does this).
"""
from collections import Counter

import torch

from engine.block_manager import BlockManager
import engine.model as model_module
from engine.model import AttentionMetadata, KVCache
from engine.scheduler import Scheduler, Sequence


def sample(logits, temperature, top_p, generator=None):
    """One token per row. logits: (S, vocab); temperature, top_p: (S,) floats. Temperature 0 is greedy.

    Top-p keeps the smallest set of most likely tokens whose probability adds up to at least top_p, and samples
    from those in proportion to their probability.
    """
    logits = logits.float()
    greedy = logits.argmax(-1)
    probs = (logits / temperature.clamp(min=1e-5)[:, None]).softmax(-1)
    probs, order = probs.sort(-1, descending=True)
    beyond = probs.cumsum(-1) - probs >= top_p[:, None]       # top_p already reached before this token
    probs = probs.masked_fill(beyond, 0)                      # multinomial renormalizes what's left
    sampled = order.gather(-1, torch.multinomial(probs, 1, generator=generator))[:, 0]
    return torch.where(temperature == 0, greedy, sampled)


def decode_buckets(max_num_seqs):
    """Batch sizes that get a graph: powers of two below max_num_seqs, then max_num_seqs. 64 -> [1, 2, 4, ... 64]."""
    sizes = [b for b in (1 << i for i in range(max_num_seqs.bit_length())) if b < max_num_seqs]
    return sizes + [max_num_seqs]


def width_buckets(max_blocks_per_seq, smallest=4):
    """Block-table widths that get a graph: powers of two from `smallest` below the max, then the max.
    256 -> [4, 8, 16, 32, 64, 128, 256]. Never 1, so Dynamo doesn't specialize the width dim to a constant."""
    sizes = [w for w in (1 << i for i in range(max_blocks_per_seq.bit_length())) if smallest <= w < max_blocks_per_seq]
    return sizes + [max(max_blocks_per_seq, 2)]


def pick_bucket(n, buckets):
    """The smallest bucket >= n, or None when n is past the last one."""
    return next((b for b in buckets if b >= n), None)


def pad_decode(tokens, positions, slots, block_tables, context_lens, batch, width, pad_block, block_size,
               device="cpu"):
    """Pad one pure-decode step to a (batch, width) bucket.

    In: n = len(tokens) <= batch real sequences, one row each. tokens, positions, slots, context_lens: n ints each;
    block_tables: n lists of block ids (a list may be longer than the blocks its context uses). n may be 0 (warmup).

    Out: (tokens, positions, slot_mapping, block_table, context_lens), torch.long tensors on `device`, shapes
    (batch,), (batch,), (batch,), (batch, width), (batch,):
        - rows 0..n-1: the real values, in order. block_table row i is block_tables[i][:ceil(context_lens[i] /
          block_size)] followed by pad_block up to `width`.
        - rows n..batch-1, padding: token 0, position 0, slot pad_block * block_size, a block_table row of pad_block
          only, context_len 1.
    Raise ValueError if n > batch, or if a real row needs more than `width` blocks.
    """
    n = len(tokens)
    k = batch - n                                   # padding rows
    if k < 0:
        raise ValueError(f"{n} sequences don't fit batch bucket {batch}")
    table = []                                      # built as lists: one host-to-device copy per tensor, not per row
    for row, c in zip(block_tables, context_lens):
        used = row[: -(-c // block_size)]           # ceil(c / block_size) blocks hold c tokens
        if len(used) > width:
            raise ValueError(f"a sequence needs {len(used)} blocks, width bucket is {width}")
        table.append(used + [pad_block] * (width - len(used)))
    table += [[pad_block] * width] * k

    def as_tensor(xs):
        return torch.tensor(xs, dtype=torch.long, device=device)

    return (as_tensor(list(tokens) + [0] * k),
            as_tensor(list(positions) + [0] * k),
            as_tensor(list(slots) + [pad_block * block_size] * k),       # the scratch block's first slot
            as_tensor(table).view(batch, width),                         # view: with batch 0 rows it'd be (0,)
            as_tensor(list(context_lens) + [1] * k))                     # one key, so the softmax isn't all -inf

class Engine:
    def __init__(self, model, num_blocks, block_size=16, max_num_seqs=32, max_num_tokens=2048,
                 eos_token_ids=(), seed=0, static=False, prefix_caching=True, chunked_prefill=False,
                 preemption=False, compile_decode=False, max_blocks_per_seq=256, split_mixed=True):
        if compile_decode and model_module.DECODE_ATTENTION == "loop":
            raise ValueError('DECODE_ATTENTION "loop" is eager only: it cannot run inside a CUDA graph')
        self.model = model
        param = next(model.parameters())
        self.device = param.device
        self.compile_decode = compile_decode
        self.split_mixed = compile_decode and split_mixed      # only means something with graphs to split into
        # graphed decode pads into one scratch block past the ones the block manager owns (see the module doc)
        self.cache = KVCache(model.cfg, num_blocks + compile_decode, block_size, param.dtype, self.device)
        self.blocks = BlockManager(num_blocks, block_size)
        self.scheduler = Scheduler(self.blocks, max_num_seqs, max_num_tokens, eos_token_ids, static=static,
                                   prefix_caching=prefix_caching, chunked_prefill=chunked_prefill,
                                   preemption=preemption)
        self.generator = torch.Generator().manual_seed(seed)          # sampling runs on the CPU
        self.next_id = 0
        self.step_kinds = Counter()                 # "graphed" / "split" / "eager" steps, for tests and logs
        if compile_decode:
            self.pad_block, self.block_size = num_blocks, block_size
            self.batch_buckets = decode_buckets(max_num_seqs)
            self.width_buckets = width_buckets(max_blocks_per_seq)
            self.cuda = self.device.type == "cuda"
            for t in self.cache.tensors():          # written in place every step: the graphs must not copy them
                torch._dynamo.mark_static_address(t)
            # one dynamic compile, plus a specialized one per size-1 dim; the default limit (8) is close
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 32)
            # Off CUDA, aot_eager checks the tracing (no graph breaks, no recompiles) without Inductor or graphs.
            self.compiled = (torch.compile(model, mode="reduce-overhead") if self.cuda
                             else torch.compile(model, backend="aot_eager"))

    def add_request(self, prompt, max_tokens, temperature=0.0, top_p=1.0, ignore_eos=False, stop_after=0):
        seq = Sequence(self.next_id, list(prompt), max_tokens, temperature, top_p, ignore_eos=ignore_eos,
                       stop_after=stop_after or 0)
        self.next_id += 1
        self.scheduler.add(seq)
        return seq

    def _bucket(self, context_lens):
        """(batch, width) bucket for decode rows with these context lengths, or None past the last bucket."""
        batch = pick_bucket(len(context_lens), self.batch_buckets)
        width = pick_bucket(max(-(-n // self.block_size) for n in context_lens), self.width_buckets)
        return None if batch is None or width is None else (batch, width)

    def _plan(self, batch):
        """How to run this step: ("graphed", bucket), ("split", bucket) or ("eager", None).

        graphed: every sequence decodes and they fit a bucket. split: some decode, some prefill, split_mixed is on,
        and the decode rows fit a bucket. eager: everything else (no compile_decode, a decode row past the widest
        bucket, or no decode rows at all)."""
        if not self.compile_decode:
            return "eager", None
        decode = [seq.num_cached + 1 for seq, _ in batch if seq.num_scheduled == 1]    # their context lengths
        if not decode:
            return "eager", None
        bucket = self._bucket(decode)
        if bucket is None:
            return "eager", None
        if len(decode) == len(batch):
            return "graphed", bucket
        return ("split", bucket) if self.split_mixed else ("eager", None)

    def _pack(self, batch):
        """Flatten [(seq, slots), ...] into one forward's inputs, as plain lists:
        (seqs, tokens, positions, slots, query_start, context_lens, block_tables)."""
        tokens, positions, slots, query_start = [], [], [], [0]
        for seq, seq_slots in batch:
            end = seq.num_cached + seq.num_scheduled    # a prefill chunk may stop short of the prompt's end
            tokens += seq.tokens[seq.num_cached:end]
            positions += range(seq.num_cached, end)
            slots += seq_slots
            query_start.append(len(tokens))
        seqs = [seq for seq, _ in batch]
        context_lens = [seq.num_cached + seq.num_scheduled for seq in seqs]
        block_tables = [self.blocks.block_table(seq.seq_id) for seq in seqs]
        return seqs, tokens, positions, slots, query_start, context_lens, block_tables

    def _eager_forward(self, batch):
        """The uncompiled model over these [(seq, slots), ...]: each sequence's last row of logits, (len(batch), vocab)."""
        _, tokens, positions, slots, query_start, context_lens, block_tables = self._pack(batch)
        meta = AttentionMetadata.build(slots, query_start, context_lens, block_tables, self.device)
        logits = self.model(torch.tensor(tokens, device=self.device),
                            torch.tensor(positions, device=self.device), self.cache, meta)
        return logits[torch.tensor(query_start[1:], device=self.device) - 1]

    def _decode_forward(self, batch, bucket):
        """The graphed model over these [(seq, slots), ...], all one-row decodes: logits (len(batch), vocab)."""
        _, tokens, positions, slots, _, context_lens, block_tables = self._pack(batch)
        return self._graphed_forward(tokens, positions, slots, block_tables, context_lens, *bucket)

    def _split_forward(self, batch, bucket):
        """A mixed step as two forwards.

        batch: [(seq, slots), ...] as schedule() returned it, with some one-row decodes (seq.num_scheduled == 1)
        and some prefill chunks. bucket: the (batch, width) bucket for the decode rows (_plan worked it out).
        Returns last: (len(batch), vocab) logits, row i for batch[i], in batch order, exactly what one eager
        forward over the whole batch would give (up to rounding).
            1. Split the indices: decode rows (num_scheduled == 1) and prefill rows (the rest). Keep each list in
               batch order.
            2. _decode_forward on the decode entries, _eager_forward on the prefill entries.
            3. Put both into one (len(batch), vocab) tensor on self.device, each row at its sequence's index.
               Copy the graphed logits out before anything else replays a graph: they live in the graph's pool.
        """
        decode_indices = [i for i, (seq, _) in enumerate(batch) if seq.num_scheduled == 1]
        prefill_indices = [i for i, (seq, _) in enumerate(batch) if seq.num_scheduled != 1]
        decode_out = self._decode_forward([batch[i] for i in decode_indices], bucket)
        prefill_out = self._eager_forward([batch[i] for i in prefill_indices])
        out = decode_out.new_empty((len(batch), decode_out.shape[1]))   # every row is written below
        out[decode_indices] = decode_out                                # copies out of the graph's pool
        out[prefill_indices] = prefill_out
        return out

    def _graphed_forward(self, tokens, positions, slots, block_tables, context_lens, batch, width):
        """One pure-decode forward through the compiled model.

        Returns logits (n, vocab) for the n = len(tokens) real rows (n may be 0: warmup).
            1. pad_decode(...) to the (batch, width) bucket, on self.device.
            2. An AttentionMetadata for a pure-decode step: slot_mapping, decode_block_table and decode_context_lens
               from the padded tensors, prefill_seqs=[] (so Attention takes the one-call path). Leave the lists
               the decode path never reads (query_start, context_lens, block_tables) as None: Dynamo guards on
               whatever the compiled code reads, and a list of per-step ints would recompile every step.
            3. torch._dynamo.maybe_mark_dynamic on dim 0 of every padded tensor and dim 1 of the block table.
            4. On CUDA, torch.compiler.cudagraph_mark_step_begin() before the call: it tells the graph trees that
               the last replay's outputs are dead, so their memory can be reused.
            5. self.compiled(tokens, positions, self.cache, meta), then keep the first n rows.
        """
        n = len(tokens)
        tokens_pad, positions_pad, slots_pad, block_table_pad, context_lens_pad = pad_decode(tokens, positions, slots, block_tables, 
                                                                                             context_lens, batch, width, self.pad_block, 
                                                                                             self.block_size, self.device)
        prefill_seqs = []
        query_start, context_lens, block_tables, decode_rows = None, None, None, None
        meta = AttentionMetadata(slot_mapping = slots_pad, 
                                 query_start = query_start, 
                                 context_lens = context_lens, 
                                 block_tables = block_tables, 
                                 decode_rows = decode_rows,
                                 decode_block_table = block_table_pad,
                                 decode_context_lens = context_lens_pad,
                                 prefill_seqs = prefill_seqs)
        torch._dynamo.maybe_mark_dynamic(tokens_pad, 0)
        torch._dynamo.maybe_mark_dynamic(positions_pad, 0)
        torch._dynamo.maybe_mark_dynamic(slots_pad, 0)
        torch._dynamo.maybe_mark_dynamic(block_table_pad, 0)
        torch._dynamo.maybe_mark_dynamic(block_table_pad, 1)
        torch._dynamo.maybe_mark_dynamic(context_lens_pad, 0)
        if self.cuda:
            torch.compiler.cudagraph_mark_step_begin()
        logits = self.compiled(tokens_pad, positions_pad, self.cache, meta)
        return logits[:n]
    
    @torch.no_grad()
    def warmup(self):
        """Compile and capture every (batch, width) bucket before serving.

        For each pair, largest batch and width first (so the first trace sees sizes > 1 and compiles them dynamic):
        call _graphed_forward with no real rows (empty lists), so every row is padding and writes only the scratch
        block. reduce-overhead runs a new shape eagerly once, records the graph on the next call, and replays after
        that: call each bucket 3 times. Returns the number of buckets warmed.
        """
        count = 0
        for batch in reversed(self.batch_buckets):
            for width in reversed(self.width_buckets):
                for _ in range(3):
                    self._graphed_forward([], [], [], [], [], batch, width)
                count += 1
        return count

    @torch.no_grad()
    def step(self):
        """Run one step: one forward, or two for a split mixed step. Returns the sequences that finished in it."""
        batch = self.scheduler.schedule()
        self.last_batch_size = len(batch)               # for experiments: how full each step was
        self.last_batch_tokens = sum(len(slots) for _, slots in batch)   # tokens run this step (prefill + decode)
        if not batch:
            return []
        seqs = [seq for seq, _ in batch]
        kind, bucket = self._plan(batch)
        if kind == "graphed":                           # pure decode: one row per sequence, already its last row
            last = self._decode_forward(batch, bucket)
        elif kind == "split":
            last = self._split_forward(batch, bucket)
        else:
            last = self._eager_forward(batch)
        self.step_kinds[kind] += 1
        # Greedy rows take an argmax on the device. Only rows that sample go to the CPU: sample() sorts the whole
        # 152k vocabulary per row, about 10 ms a row on the CPU, more than a decode step costs on an H100 (Day 19).
        next_tokens = last.argmax(-1).tolist()
        hot = [i for i, seq in enumerate(seqs) if seq.temperature > 0]
        if hot:
            sampled = sample(last[hot].cpu(), torch.tensor([seqs[i].temperature for i in hot]),
                             torch.tensor([seqs[i].top_p for i in hot]), self.generator)
            for i, token in zip(hot, sampled.tolist()):
                next_tokens[i] = token
        return self.scheduler.postprocess(seqs, next_tokens)

    def generate(self, prompts, max_tokens, temperature=0.0, top_p=1.0):
        """Run every prompt to completion. prompts: lists of token ids; max_tokens: an int or one per prompt.
        Returns the output token ids, in prompt order."""
        if isinstance(max_tokens, int):
            max_tokens = [max_tokens] * len(prompts)
        seqs = [self.add_request(p, m, temperature, top_p) for p, m in zip(prompts, max_tokens)]
        while self.scheduler.has_work():
            self.step()
        return [seq.output for seq in seqs]
