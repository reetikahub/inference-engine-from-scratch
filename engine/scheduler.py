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

Chunked prefill (A2, Day 16; only when chunked_prefill=True). Without it, a 2000-token prompt is prefilled in one
step, and every running sequence waits for that step: one long prefill freezes every stream (the stall in
test_bench's test_a_stall_shows_in_itl_not_tpot). With it, max_num_tokens caps every step, so it caps how long a
step takes, and a prompt longer than the budget is prefilled over several steps, a chunk at a time, next to the
decodes (SARATHI; vLLM V1 and SGLang do it by default).

    - seq.num_scheduled is how many tokens a sequence runs this step: schedule() sets it for every sequence it
      returns, and len(slots) == seq.num_scheduled. Without chunking it's always seq.num_new. With chunking it's
      min(seq.num_new, budget left), so a sequence can be RUNNING with part of its prompt not yet computed.
    - The order a step is filled in:
        1. running sequences, in running order, min(seq.num_new, budget left) tokens each: 1 for a decode, the
           next chunk for one still in prefill. Only the most recently admitted sequence can be mid-prefill (its
           chunk took all the budget that was left, so nothing was admitted after it), so it's last in running:
           the decodes come first, and at most max_num_seqs - 1 of them leave it at least 1 token, because
           max_num_tokens >= max_num_seqs. So every running sequence runs every step.
        2. waiting sequences, admitted as before (max_num_seqs, the reservation, FCFS), while budget is left; a
           new one's first chunk is min(num_new, budget left), after any prefix-cache share. A sequence is never
           admitted with 0 tokens: with no budget left, admission stops.
    - postprocess: num_cached goes up by num_scheduled. A sequence whose prompt isn't finished yet (num_cached <
      len(prompt)) gets no token: the sampled one is thrown away (its logits came from the middle of the
      prompt), it can't finish, and a stop token there means nothing. Its full blocks are still registered.
    - add(): a prompt longer than max_num_tokens is fine now; the worst-case-blocks check still applies.

Preemption by recompute (A2, Day 17; only when preemption=True). The worst-case reservation wastes memory: most
requests stop long before max_tokens, so reserved blocks sit empty and fewer requests run at once than the cache
could hold. With preemption there's no reservation: blocks are allocated as tokens arrive, and when the cache runs
out, the newest running sequence is thrown out and recomputed later. vLLM and SGLang both work this way.

    - Admission: no reservation check. A waiting sequence is admitted if there's a seat and budget, and the
      block manager can_append its first chunk (after the prefix-cache share; if it can't, undo the share as
      for the budget, and stop admitting). Admission never preempts anything, and a step that preempted admits
      nothing (vLLM does the same): the blocks just freed belong to the sequences already running, and handing
      them to a new or recomputing sequence would only get it preempted again next step (thrashing).
    - Running sequences, in running order (oldest first): if the block manager can't append this sequence's n
      tokens, preempt the newest running sequence (the last in running) and try again, until it fits. If the
      newest is this sequence itself, preempt it and stop: it doesn't run this step. The victims are always later
      in running than the sequence being scheduled, so none of them is already in this step's batch.
    - Preempting a sequence: take it out of running, free its blocks, num_cached = 0, status WAITING, and put it
      at the FRONT of waiting (it arrived before everything still waiting). Its output so far is kept, and
      num_preemptions goes up by 1.
    - Recompute: when it's admitted again, everything it had, prompt and output, is prefilled again: num_new is
      len(tokens) - num_cached, which already counts the output. So the prefix-cache share at admission must use
      seq.tokens, not seq.prompt: its freed blocks, reply included, are still cached unless they were evicted,
      and then the recompute is mostly free.
    - postprocess: a sequence gets its token only once ALL its tokens are computed (num_cached == len(tokens)),
      not just its prompt: a recompute chunked into several steps is mid-"prefill" while past its prompt.
    - add(): the worst-case-blocks check stays (a sequence must fit in the cache alone, or preempting everyone
      else wouldn't be enough). Without chunked prefill, prompt + max_tokens must also fit in max_num_tokens: a
      recompute has to run in one step.
    - Progress is guaranteed: the oldest running sequence fits alone, so preempting everything newer always makes
      room for it.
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
    stop_after: int = 0             # benchmarks: finish ("stop") after this many outputs, while max_tokens is still
                                    # what admission reserves. Stands in for a stop token at a known position.
    num_scheduled: int = 0          # tokens it runs in the current step (set by schedule(); <= num_new)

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
                 prefix_caching=False, chunked_prefill=False, preemption=False):
        """Raises ValueError if max_num_tokens < max_num_seqs (every running sequence's decode must fit in a step)."""
        self.prefix_caching = prefix_caching
        self.chunked_prefill = chunked_prefill
        self.preemption = preemption
        self.num_preemptions = 0        # how many times a sequence was preempted, for tests and benchmarks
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
    
    def _preempt(self, seq):
        self.waiting = [seq] + self.waiting
        self.block_manager.free(seq.seq_id)
        seq.status = Status.WAITING
        seq.num_cached = 0
        self.num_preemptions += 1

    def add(self, seq):
        """Queue a new request at the back of waiting.

        Raises ValueError for a request that could never run: max_tokens < 1, a prompt longer than max_num_tokens,
        or a worst case needing more blocks than the cache has.
        """
        if seq.max_tokens<1 or self._worst_case_blocks(seq)>self.block_manager.num_blocks:
            raise ValueError
        if len(seq.prompt) > self.max_num_tokens and not self.chunked_prefill:
            raise ValueError
        if self.preemption and not self.chunked_prefill and len(seq.prompt) + seq.max_tokens > self.max_num_tokens:
            raise ValueError                            # a recompute must fit in one step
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
        max_seqs_this_step = 0
        reserved_blocks = 0
        budget_left = self.max_num_tokens
        idx = 0
        preempt_this_step = 0
        while idx<len(self.running):
            seq = self.running[idx]
            if self.chunked_prefill:
                n = min(seq.num_new, budget_left)
            else: 
                n = 1
            seq.num_scheduled = n
            victim = None
            while self.preemption and not self.block_manager.can_append(seq.seq_id, n):
                victim = self.running.pop()
                self._preempt(victim)
                preempt_this_step = 1
                if victim is seq:
                    break
            if victim is seq:                           # it was the newest: it preempted itself, nothing to run
                break
            slots = self.block_manager.append(seq.seq_id, n)
            allocated.append((seq, slots))
            budget_left = budget_left - n
            max_seqs_this_step += 1
            reserved_blocks += self._worst_case_blocks(seq)
            idx = idx+1

        if self.static==True and len(self.running)>0:
            return allocated
        
        while self.waiting and preempt_this_step==0:
            seq = self.waiting[0]
            blocks_left = self.block_manager.num_blocks - reserved_blocks
            if max_seqs_this_step<self.max_num_seqs:
                cached = self.block_manager.share_prefix(seq.seq_id, seq.tokens)
                seq.num_cached = cached
                n = 0
                if self.chunked_prefill and seq.num_new>0 and budget_left>0:
                    n = min(seq.num_new, budget_left)
                if self.chunked_prefill==False and seq.num_new<= budget_left: 
                    n = seq.num_new
                if (self.preemption and self.block_manager.can_append(seq.seq_id, n)) or (not self.preemption and blocks_left>= self._worst_case_blocks(seq)):
                    if n>0:
                        seq.num_scheduled = n
                        slots = self.block_manager.append(seq.seq_id, n)
                        allocated.append((seq, slots))
                        seq.status = Status.RUNNING
                        self.running.append(seq)
                        self.waiting.pop(0)
                        max_seqs_this_step += 1
                        budget_left = budget_left - n
                        reserved_blocks += self._worst_case_blocks(seq)
                        seq.cached_prompt_tokens = cached
                    else: 
                        self.block_manager.free(seq.seq_id)
                        seq.num_cached = 0
                        break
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
            seq.num_cached = seq.num_cached + seq.num_scheduled
            if self.prefix_caching:
                self.block_manager.cache_full_blocks(seq.seq_id, seq.tokens[:seq.num_cached])
            
            if seq.num_cached < len(seq.tokens):
                continue
            
            seq.output.append(token)
            if token in self.eos_token_ids and not seq.ignore_eos:
                seq.finish_reason = "stop"

            elif seq.stop_after and len(seq.output) >= seq.stop_after:
                seq.finish_reason = "stop"

            elif len(seq.output) >= seq.max_tokens:
                seq.finish_reason = "length"

            if seq.finish_reason:
                self.running.remove(seq)
                self.block_manager.free(seq.seq_id)
                seq.status = Status.FINISHED
                finished_sequences.append(seq)

        return finished_sequences