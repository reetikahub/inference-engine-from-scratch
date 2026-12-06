"""The spec for engine/scheduler.py. No model here: tests feed fake tokens to postprocess (7 is an ordinary token,
0 is the stop token)."""
import math
import random

import pytest

from engine.block_manager import BlockManager
from engine.scheduler import Scheduler, Sequence, Status

TOKEN, EOS = 7, 0


def make(num_blocks=64, block_size=4, max_num_seqs=8, max_num_tokens=64):
    bm = BlockManager(num_blocks, block_size)
    return bm, Scheduler(bm, max_num_seqs, max_num_tokens, eos_token_ids=(EOS,))


def request(seq_id, prompt_len, max_tokens):
    return Sequence(seq_id, list(range(100, 100 + prompt_len)), max_tokens)


def run_step(sched, token=TOKEN):
    batch = sched.schedule()
    finished = sched.postprocess([s for s, _ in batch], [token] * len(batch))
    return batch, finished


def slots_from_table(table, start, n, block_size):
    return [table[p // block_size] * block_size + p % block_size for p in range(start, start + n)]


def test_prefill_then_decode_then_finish():
    bm, sched = make()
    seq = request(0, 6, 3)
    sched.add(seq)
    assert seq.status == Status.WAITING and sched.has_work()

    batch, finished = run_step(sched)                   # step 1: prefill the whole prompt
    assert [s for s, _ in batch] == [seq] and finished == []
    assert batch[0][1] == slots_from_table(bm.block_table(0), 0, 6, 4)
    assert seq.status == Status.RUNNING and seq.num_cached == 6 and seq.output == [TOKEN]

    batch, _ = run_step(sched)                          # step 2: decode the sampled token, at position 6
    assert batch[0][1] == slots_from_table(bm.block_table(0), 6, 1, 4)
    assert seq.num_cached == 7

    _, finished = run_step(sched)                       # step 3: third output token reaches max_tokens
    assert finished == [seq] and seq.status == Status.FINISHED and seq.finish_reason == "length"
    assert seq.output == [TOKEN] * 3
    assert bm.num_free_blocks == 64 and sched.running == []
    assert not sched.has_work() and sched.schedule() == []


def test_stop_token_finishes_early():
    bm, sched = make()
    seq = request(0, 5, 100)
    sched.add(seq)
    run_step(sched)
    _, finished = run_step(sched, token=EOS)
    assert finished == [seq] and seq.finish_reason == "stop" and seq.output == [TOKEN, EOS]
    assert bm.num_free_blocks == 64


def test_ignore_eos_runs_to_max_tokens():
    bm, sched = make()
    seq = request(0, 5, 3)
    seq.ignore_eos = True
    sched.add(seq)
    for _ in range(3):
        _, finished = run_step(sched, token=EOS)
    assert finished == [seq] and seq.finish_reason == "length" and seq.output == [EOS] * 3


def test_abort_frees_running_and_drops_waiting():
    """A client disconnects: its request leaves the scheduler wherever it is, and its blocks come back."""
    bm, sched = make(max_num_seqs=1)
    running, waiting = request(0, 6, 10), request(1, 3, 10)
    sched.add(running)
    sched.add(waiting)
    run_step(sched)
    assert running.status == Status.RUNNING and waiting.status == Status.WAITING
    sched.abort(running)
    sched.abort(waiting)
    assert running.finish_reason == waiting.finish_reason == "abort"
    assert sched.running == [] and sched.waiting == [] and not sched.has_work()
    assert bm.num_free_blocks == 64
    sched.abort(running)                                # aborting twice does nothing


def test_finished_place_refilled_next_step():
    """Continuous batching: sequence 0 finishes after step 1, and sequence 2 takes its place in step 2."""
    _, sched = make(max_num_seqs=2)
    seqs = [request(0, 3, 1), request(1, 3, 5), request(2, 4, 5)]
    for s in seqs:
        sched.add(s)
    batch, finished = run_step(sched)
    assert [s for s, _ in batch] == seqs[:2] and finished == [seqs[0]]
    batch, _ = run_step(sched)
    assert [(s, len(slots)) for s, slots in batch] == [(seqs[1], 1), (seqs[2], 4)]    # a decode and a prefill


def test_static_mode_waits_for_the_whole_batch():
    """Static batching: same setup as the test above, but sequence 2 must wait until the batch of 0 and 1 has
    completely finished, even though sequence 0's place is free from step 2 on."""
    bm = BlockManager(64, 4)
    sched = Scheduler(bm, max_num_seqs=2, max_num_tokens=64, eos_token_ids=(EOS,), static=True)
    seqs = [request(0, 3, 1), request(1, 3, 3), request(2, 4, 5)]
    for s in seqs:
        sched.add(s)
    batch, finished = run_step(sched)
    assert [s for s, _ in batch] == seqs[:2] and finished == [seqs[0]]
    batch, _ = run_step(sched)
    assert [s for s, _ in batch] == [seqs[1]]           # continuous mode would admit sequence 2 here
    batch, finished = run_step(sched)
    assert [s for s, _ in batch] == [seqs[1]] and finished == [seqs[1]]
    batch, _ = run_step(sched)
    assert [(s, len(slots)) for s, slots in batch] == [(seqs[2], 4)]   # the next batch starts only now


def test_max_num_seqs():
    _, sched = make(max_num_seqs=3)
    for i in range(5):
        sched.add(request(i, 2, 4))
    batch, _ = run_step(sched)
    assert [s.seq_id for s, _ in batch] == [0, 1, 2]
    assert [s.seq_id for s in sched.waiting] == [3, 4]


def test_token_budget_and_no_skipping_ahead():
    """Budget 10. Step 1: sequence 1 (8 tokens) doesn't fit next to sequence 0 (4), and sequence 2 (2 tokens)
    would fit but mustn't jump the queue. Step 2: 1 decode + 8 fits; sequence 2 still waits (11 > 10)."""
    _, sched = make(max_num_tokens=10)
    seqs = [request(0, 4, 5), request(1, 8, 5), request(2, 2, 5)]
    for s in seqs:
        sched.add(s)
    batch, _ = run_step(sched)
    assert [s for s, _ in batch] == [seqs[0]]
    batch, _ = run_step(sched)
    assert [s for s, _ in batch] == seqs[:2]
    assert sched.waiting == [seqs[2]]


def test_reservation_limits_admission():
    """8 blocks of 4. Sequences 0 and 1 each reserve ceil((4 + 12) / 4) = 4 blocks, so sequence 2 must wait,
    even though only 4 blocks are actually in use: the cost of reserving the worst case."""
    bm, sched = make(num_blocks=8)
    seqs = [request(0, 4, 12), request(1, 4, 12), request(2, 1, 3)]
    for s in seqs:
        sched.add(s)
    for _ in range(4):
        batch, _ = run_step(sched)
        assert seqs[2] not in [s for s, _ in batch]
    assert bm.num_free_blocks == 4                      # half the cache is free, and still nothing can be admitted
    while seqs[0].status != Status.FINISHED:
        run_step(sched)
    batch, _ = run_step(sched)
    assert [s for s, _ in batch] == [seqs[2]]


def test_add_rejects_requests_that_could_never_run():
    _, sched = make(num_blocks=4, max_num_tokens=10)
    with pytest.raises(ValueError):
        sched.add(request(0, 11, 1))                    # prompt longer than a step's token budget
    with pytest.raises(ValueError):
        sched.add(request(1, 4, 13))                    # ceil(17 / 4) = 5 blocks > 4
    with pytest.raises(ValueError):
        sched.add(request(2, 4, 0))
    sched.add(request(3, 4, 12))                        # exactly 4 blocks: fine
    with pytest.raises(ValueError):
        Scheduler(BlockManager(4, 4), max_num_seqs=8, max_num_tokens=4)


def test_random_workload():
    """A busy server: random prompt and output lengths, random stop tokens. Checks the limits every step, and
    that every request finishes, in arrival order of admission, with all blocks returned at the end."""
    rng = random.Random(0)
    num_blocks, bs, max_seqs, budget = 24, 4, 6, 32
    bm, sched = make(num_blocks, bs, max_seqs, budget)
    seqs = [request(i, rng.randint(1, 20), rng.randint(1, 15)) for i in range(60)]
    for s in seqs:
        sched.add(s)
    admitted = []
    for _ in range(10_000):
        if not sched.has_work():
            break
        batch = sched.schedule()
        assert batch, "work is waiting but nothing was scheduled"
        assert len(sched.running) <= max_seqs
        assert sum(len(slots) for _, slots in batch) <= budget
        assert sum(math.ceil((len(s.prompt) + s.max_tokens) / bs) for s in sched.running) <= num_blocks
        all_slots = [x for _, slots in batch for x in slots]
        assert len(all_slots) == len(set(all_slots))
        for s, slots in batch:
            assert s.status == Status.RUNNING
            assert len(slots) == s.num_new and bm.num_tokens(s.seq_id) == len(s.tokens)
            assert slots == slots_from_table(bm.block_table(s.seq_id), s.num_cached, s.num_new, bs)
            if s.num_cached == 0:
                admitted.append(s.seq_id)
        tokens = [EOS if rng.random() < 0.05 else TOKEN for _ in batch]
        for s in sched.postprocess([s for s, _ in batch], tokens):
            assert s.status == Status.FINISHED and s not in sched.running
            with pytest.raises(KeyError):
                bm.block_table(s.seq_id)
    else:
        pytest.fail("never finished")
    assert admitted == list(range(60))
    assert bm.num_free_blocks == num_blocks
    for s in seqs:
        assert s.status == Status.FINISHED
        assert len(s.output) == s.max_tokens or s.output[-1] == EOS
        assert s.finish_reason == ("stop" if s.output[-1] == EOS else "length")


# ---- prefix caching in the scheduler (Day 15) ----

S = list(range(200, 212))       # a 12-token "system prompt": 3 full blocks of 4


def make_cached(**kw):
    bm = BlockManager(kw.pop("num_blocks", 64), 4)
    return bm, Scheduler(bm, kw.pop("max_num_seqs", 8), kw.pop("max_num_tokens", 64), eos_token_ids=(EOS,),
                         prefix_caching=True)


def test_cached_prompt_tokens_are_skipped():
    bm, sched = make_cached()
    sched.add(Sequence(0, S + [1], 1))
    run_step(sched)                                     # prefills, finishes, and its blocks stay cached
    seq = Sequence(1, S + [2], 3)
    sched.add(seq)
    [(got, slots)] = sched.schedule()
    assert got is seq and len(slots) == 1               # only the 13th token runs through the model
    assert slots == slots_from_table(bm.block_table(1), 12, 1, 4)
    assert seq.num_cached == 12 and seq.num_new == 1 and seq.cached_prompt_tokens == 12


def test_shares_with_a_running_sequence():
    bm, sched = make_cached()
    sched.add(Sequence(0, S + [1], 10))
    run_step(sched)
    sched.add(Sequence(1, S + [2], 10))
    batch, _ = run_step(sched)
    assert [len(slots) for _, slots in batch] == [1, 1]  # a decode, and a 1-token prefill
    assert bm.block_table(1)[:3] == bm.block_table(0)[:3]
    assert [bm.ref_count(b) for b in bm.block_table(0)[:3]] == [2, 2, 2]


def test_cached_tokens_free_up_the_token_budget():
    """Budget 16: two 13-token prompts can't both prefill in one step (26 tokens), but with 12 of each cached
    they need 1 token each."""
    _, sched = make_cached(max_num_tokens=16)
    sched.add(Sequence(0, S + [1], 1))
    run_step(sched)
    sched.add(Sequence(1, S + [2], 1))
    sched.add(Sequence(2, S + [3], 1))
    batch, _ = run_step(sched)
    assert [(s.seq_id, len(slots)) for s, slots in batch] == [(1, 1), (2, 1)]


def test_failed_admission_undoes_the_share():
    """B matches 1 cached block but still needs 9 tokens, and A's 14-token prefill leaves 2 in the budget: B
    waits. Its share must be undone (no table, the cached block still free), and next step it's admitted."""
    bm, sched = make_cached(max_num_tokens=16)
    sched.add(Sequence(0, S[:4] + [1], 1))              # caches S's first block
    run_step(sched)
    a, b = Sequence(1, list(range(500, 514)), 5), Sequence(2, S + [2], 5)
    sched.add(a)
    sched.add(b)
    batch, _ = run_step(sched)
    assert [s for s, _ in batch] == [a]
    assert b.status == Status.WAITING and b.num_cached == 0 and sched.waiting == [b]
    with pytest.raises(KeyError):
        bm.block_table(2)
    assert bm.num_free_blocks == 64 - 4                 # only A's 4 blocks are in use
    batch, _ = run_step(sched)
    assert [(s, len(slots)) for s, slots in batch] == [(a, 1), (b, 9)]
    assert b.cached_prompt_tokens == 4


def test_a_finished_reply_is_cached_for_the_next_turn():
    """6 prompt tokens + 3 outputs: the K/V of the first 8 are in the cache when it finishes (the last output was
    sampled but never run). The next turn sends the whole conversation back and reuses both blocks."""
    _, sched = make_cached()
    first = Sequence(0, S[:6], 3)
    sched.add(first)
    for _ in range(3):
        run_step(sched)
    assert first.status == Status.FINISHED
    nxt = Sequence(1, first.tokens + [9], 2)            # S[:6] + 3 replies + the user's next message
    sched.add(nxt)
    batch, _ = run_step(sched)
    assert len(batch[0][1]) == 2 and nxt.cached_prompt_tokens == 8


def test_prefix_caching_is_off_by_default():
    _, sched = make()
    sched.add(Sequence(0, S + [1], 1))
    run_step(sched)
    seq = Sequence(1, S + [2], 1)
    sched.add(seq)
    batch, _ = run_step(sched)
    assert len(batch[0][1]) == 13 and seq.cached_prompt_tokens == 0
