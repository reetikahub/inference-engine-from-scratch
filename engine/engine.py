"""The step loop: requests in, tokens out, with continuous batching.

Each step:
    1. the scheduler picks the sequences and reserves slots for their new tokens (block_manager.append)
    2. the engine packs every sequence's new tokens into one flat batch and builds the AttentionMetadata
    3. one forward pass; each sequence's last row of logits gives its next token (greedy or top-p)
    4. the scheduler records the tokens, finishes sequences that are done, and frees their blocks

This is the job test_paged.py's step() did by hand, with the block manager choosing the blocks.
"""
import torch

from engine.block_manager import BlockManager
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


class Engine:
    def __init__(self, model, num_blocks, block_size=16, max_num_seqs=32, max_num_tokens=2048,
                 eos_token_ids=(), seed=0, static=False, prefix_caching=True, chunked_prefill=False,
                 preemption=False):
        self.model = model
        param = next(model.parameters())
        self.device = param.device
        self.cache = KVCache(model.cfg, num_blocks, block_size, param.dtype, self.device)
        self.blocks = BlockManager(num_blocks, block_size)
        self.scheduler = Scheduler(self.blocks, max_num_seqs, max_num_tokens, eos_token_ids, static=static,
                                   prefix_caching=prefix_caching, chunked_prefill=chunked_prefill,
                                   preemption=preemption)
        self.generator = torch.Generator().manual_seed(seed)          # sampling runs on the CPU
        self.next_id = 0

    def add_request(self, prompt, max_tokens, temperature=0.0, top_p=1.0, ignore_eos=False):
        seq = Sequence(self.next_id, list(prompt), max_tokens, temperature, top_p, ignore_eos=ignore_eos)
        self.next_id += 1
        self.scheduler.add(seq)
        return seq

    @torch.no_grad()
    def step(self):
        """Run one forward pass. Returns the sequences that finished in it."""
        batch = self.scheduler.schedule()
        self.last_batch_size = len(batch)               # for experiments: how full each step was
        if not batch:
            return []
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
        width = max(len(t) for t in block_tables)                       # pad every table to the longest
        meta = AttentionMetadata(
            slot_mapping=torch.tensor(slots, device=self.device),
            query_start=query_start,
            context_lens=context_lens,
            block_tables=block_tables,
            # the same two, as tensors for the batched decode path: built once per step, shared by every layer
            block_table=torch.tensor([t + [0] * (width - len(t)) for t in block_tables], device=self.device),
            context_lens_t=torch.tensor(context_lens, device=self.device),
        )
        logits = self.model(torch.tensor(tokens, device=self.device),
                            torch.tensor(positions, device=self.device), self.cache, meta)
        last = logits[torch.tensor(query_start[1:], device=self.device) - 1].cpu()   # each sequence's final row
        next_tokens = sample(last, torch.tensor([seq.temperature for seq in seqs]),
                             torch.tensor([seq.top_p for seq in seqs]), self.generator)
        return self.scheduler.postprocess(seqs, next_tokens.tolist())

    def generate(self, prompts, max_tokens, temperature=0.0, top_p=1.0):
        """Run every prompt to completion. prompts: lists of token ids; max_tokens: an int or one per prompt.
        Returns the output token ids, in prompt order."""
        if isinstance(max_tokens, int):
            max_tokens = [max_tokens] * len(prompts)
        seqs = [self.add_request(p, m, temperature, top_p) for p, m in zip(prompts, max_tokens)]
        while self.scheduler.has_work():
            self.step()
        return [seq.output for seq in seqs]

