"""Which sequences run in each step, and each sequence's life: waiting -> running -> finished.

The engine calls two methods every step:

    batch = scheduler.schedule()            # [(seq, slots), ...]: who runs, and where their new tokens' K/V go
    ...                                     # the engine runs the model and samples one token per sequence
    scheduler.postprocess(seqs, tokens)     # record the tokens; finish and free the sequences that are done

One step mixes decodes (running sequences, 1 new token each) with prefills (newly admitted sequences, their whole
prompt). That's continuous batching: when a sequence finishes, its place is refilled at the next step, not when
the whole batch is done.

Policy for A0 (no chunked prefill and no preemption; both come in A2):
    1. Every running sequence decodes one token.
    2. Then waiting sequences are admitted in arrival order while all three limits hold:
         - at most max_num_seqs sequences running
         - at most max_num_tokens new tokens in the step (a decode counts 1, a prefill its prompt length)
         - reserved blocks <= the block manager's num_blocks, where each running sequence reserves its worst case,
           ceil((len(prompt) + max_tokens) / block_size) blocks
       The first waiting sequence that doesn't fit stops admission for this step: no skipping ahead (FCFS).

Reserving the worst case means a running sequence can never run out of blocks halfway through, so A0 needs no
preemption. The price is memory: most requests stop before max_tokens, so reserved blocks sit unused, and fewer
requests run at once than the cache could hold. A2 drops the reservation and preempts instead.

Prefix caching (A2, Day 15; only when prefix_caching=True):
    - Admission: a waiting sequence that passes the max_num_seqs and block checks first calls
      block_manager.share_prefix(seq_id, seq.prompt). The tokens it returns are already in the cache: set
      seq.num_cached (and seq.cached_prompt_tokens) to it, so seq.num_new and the token-budget check count only the
      rest, and append slots for just those. If the token budget then doesn't fit, undo the share
      (block_manager.free, num_cached back to 0): the sequence stays first in waiting and tries again next step.
    - postprocess: after a sequence's tokens are recorded, block_manager.cache_full_blocks(seq_id,
      seq.tokens[:seq.num_cached]) registers the blocks that are now full. The token just sampled isn't included:
      its K/V are computed in the next step. Register BEFORE freeing a finished sequence, so its blocks (its reply
      too) stay cached for the next request: a chat's next turn starts with this whole conversation.
    - The worst-case reservation still counts every block a sequence's table could reach, shared ones included.
      Shared blocks are counted once per sharer: safe, just conservative. Day 17 replaces the reservation anyway.
"""
from dataclasses import dataclass, field
from enum import Enum
import math

class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    """One request. tokens = prompt + output; the first num_cached of them have their K/V in the cache."""
    seq_id: int
    prompt: list
    max_tokens: int                 # stop after this many output tokens
    temperature: float = 0.0        # 0 means greedy
    top_p: float = 1.0
    output: list = field(default_factory=list)
    status: Status = Status.WAITING
    num_cached: int = 0
    finish_reason: str = None       # "stop" (a stop token) or "length" (max_tokens)
    ignore_eos: bool = False        # benchmarks: always generate exactly max_tokens
    cached_prompt_tokens: int = 0   # prompt tokens found in the prefix cache at admission (not recomputed)

    @property
    def tokens(self):
        return self.prompt + self.output

    @property
    def num_new(self):
        """Tokens to run through the model this step: the whole prompt at first, then 1 (the last sampled token)."""
        return len(self.prompt) + len(self.output) - self.num_cached


class Scheduler:
    """Attributes the tests read: waiting (list, arrival order) and running (list)."""

    def __init__(self, block_manager, max_num_seqs, max_num_tokens, eos_token_ids=(), static=False,
                 prefix_caching=False):
        """Raises ValueError if max_num_tokens < max_num_seqs (every running sequence's decode must fit in a step)."""
        self.prefix_caching = prefix_caching
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_tokens = max_num_tokens
        self.static = static
        self.waiting = []
        self.running = []
        self.eos_token_ids = set(eos_token_ids)
        if max_num_tokens < max_num_seqs:
            raise ValueError
        
    def _worst_case_blocks(self, seq):
        return math.ceil((len(seq.prompt) + seq.max_tokens) / self.block_manager.block_size)

    def add(self, seq):
        """Queue a new request at the back of waiting.

        Raises ValueError for a request that could never run: max_tokens < 1, a prompt longer than max_num_tokens,
        or a worst case needing more blocks than the cache has.
        """
        if seq.max_tokens<1 or len(seq.prompt) > self.max_num_tokens or self._worst_case_blocks(seq)>self.block_manager.num_blocks:
            raise ValueError
        else: 
            self.waiting.append(seq)
            seq.status =  Status.WAITING

    def abort(self, seq):
        """Drop a request whose client went away: out of waiting or running, its blocks freed, reason "abort".
        A sequence that already finished is left as it is."""
        if seq.status == Status.FINISHED:
            return
        if seq.status == Status.RUNNING:
            self.running.remove(seq)
            self.block_manager.free(seq.seq_id)
        else:
            self.waiting.remove(seq)
        seq.status = Status.FINISHED
        seq.finish_reason = "abort"

    def has_work(self):
        """True while anything is waiting or running."""
        if len(self.waiting)>0 or len(self.running)>0:
            return True
        return False

    def schedule(self):
        """Choose this step's sequences and reserve slots for their new tokens with block_manager.append.

        Returns [(seq, slots), ...]: running sequences first, then newly admitted ones, each in order. slots has
        seq.num_new entries. Admitted sequences move from waiting to running. Returns [] when nothing can run.
        """
        allocated = []
        max_tokens_this_step = 0
        max_seqs_this_step = 0
        reserved_blocks = 0
        for seq in self.running:
            slots = self.block_manager.append(seq.seq_id, 1)
            allocated.append((seq, slots))
            max_tokens_this_step += 1
            max_seqs_this_step += 1
            reserved_blocks += self._worst_case_blocks(seq)

        if self.static==True and len(self.running)>0:
            return allocated
        
        while self.waiting:
            seq = self.waiting[0]
            blocks_left = self.block_manager.num_blocks - reserved_blocks
            if max_seqs_this_step<self.max_num_seqs and self._worst_case_blocks(seq)<=blocks_left:
                cached = self.block_manager.share_prefix(seq.seq_id, seq.prompt)
                seq.num_cached = cached
                if max_tokens_this_step+seq.num_new<= self.max_num_tokens:
                    slots = self.block_manager.append(seq.seq_id, seq.num_new)
                    allocated.append((seq, slots))
                    seq.status = Status.RUNNING
                    self.running.append(seq)
                    self.waiting.pop(0)
                    max_seqs_this_step += 1
                    max_tokens_this_step += seq.num_new
                    reserved_blocks += self._worst_case_blocks(seq)
                    seq.cached_prompt_tokens = cached
                else: 
                    self.block_manager.free(seq.seq_id)
                    seq.num_cached = 0
                    break
            else: 
                break       
        return allocated

    def postprocess(self, seqs, tokens):
        """Record one sampled token per scheduled sequence (in schedule()'s order). Returns the sequences that
        finished this step.

        For each sequence: everything it ran this step is now cached; the token joins its output. It finishes
        with reason "stop" if the token is a stop token, else "length" if it has max_tokens outputs. A finished
        sequence leaves running and its blocks are freed.
        """
        finished_sequences = []
        for seq,token in zip(seqs, tokens):
            seq.num_cached = seq.num_cached + seq.num_new
            seq.output.append(token)
            if self.prefix_caching:
                self.block_manager.cache_full_blocks(seq.seq_id, seq.tokens[:seq.num_cached])

            if token in self.eos_token_ids and not seq.ignore_eos:
                seq.finish_reason = "stop"

            elif len(seq.output) >= seq.max_tokens:
                seq.finish_reason = "length"

            if seq.finish_reason:
                self.running.remove(seq)
                self.block_manager.free(seq.seq_id)
                seq.status = Status.FINISHED
                finished_sequences.append(seq)

        return finished_sequences