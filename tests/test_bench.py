"""engine/bench.py. Two halves:

    - summarize(): the spec for the function you write. Hand-made timestamps, so every expected number can be
      worked out on paper; do that before reading each assert.
    - the plumbing (workload, Poisson sending, streaming client), run against the real server.
"""
import asyncio

import httpx
import pytest

from engine.bench import RequestResult, make_shared_prefix_workload, make_workload, run, send, summarize
from tests.conftest import WEIGHTS

approx = lambda x: pytest.approx(x, rel=1e-6, abs=1e-9)    # noqa: E731


def req(start, chunks, end, output_tokens, prompt_tokens=10, error=None):
    return RequestResult(prompt_tokens, output_tokens, start, chunks[0] if chunks else None, end, output_tokens,
                         list(chunks), error)


def stats(mean, p50, p99):
    return {"mean": approx(mean), "p50": approx(p50), "p99": approx(p99)}


NONE = {"mean": None, "p50": None, "p99": None}


# ---- summarize: the spec ----

def test_one_request():
    """Sent at 0, first token at 0.5, then a token every 0.1 s: 4 tokens, done at 0.8."""
    s = summarize([req(0.0, [0.5, 0.6, 0.7, 0.8], 0.8, 4)], duration=1.0)
    assert s["completed"] == 1 and s["failed"] == 0 and s["duration"] == 1.0
    assert s["ttft"] == stats(0.5, 0.5, 0.5)
    assert s["e2e"] == stats(0.8, 0.8, 0.8)
    assert s["tpot"] == stats(0.1, 0.1, 0.1)                # (0.8 - 0.5) / (4 - 1)
    assert s["itl"] == stats(0.1, 0.1, 0.1)                 # three gaps of 0.1
    assert s["request_throughput"] == approx(1.0)
    assert s["output_throughput"] == approx(4.0)
    assert s["total_token_throughput"] == approx(14.0)      # 10 prompt + 4 output tokens in 1 s


def test_single_token_request_has_no_tpot_or_itl():
    s = summarize([req(0.0, [0.3], 0.3, 1)], duration=0.3)
    assert s["ttft"] == stats(0.3, 0.3, 0.3) and s["e2e"] == stats(0.3, 0.3, 0.3)
    assert s["tpot"] == NONE and s["itl"] == NONE


def test_tpot_counts_tokens_itl_counts_chunks():
    """5 tokens arrive in 3 chunks (the detokenizer held back partial characters, or the server batched its
    output). TPOT divides by tokens; ITL is the gaps the client actually saw."""
    s = summarize([req(0.0, [0.2, 0.4, 0.6], 0.6, 5)], duration=1.0)
    assert s["tpot"] == stats(0.1, 0.1, 0.1)                # (0.6 - 0.2) / (5 - 1)
    assert s["itl"] == stats(0.2, 0.2, 0.2)


def test_itl_pools_requests_of_different_lengths():
    """Real runs mix output lengths: 3 gaps from one request and 1 from another make 4 ITL samples."""
    s = summarize([req(0.0, [0.1, 0.2, 0.3, 0.4], 0.4, 4), req(0.0, [0.1, 0.5], 0.5, 2)], duration=1.0)
    assert s["itl"] == stats(0.175, 0.1, 0.391)            # gaps 0.1, 0.1, 0.1, 0.4


def test_failed_requests_are_counted_but_not_measured():
    ok = req(0.0, [0.5, 0.6, 0.7, 0.8], 0.8, 4)
    bad = req(0.0, [], None, 1000, prompt_tokens=1000, error="HTTP 500")
    s = summarize([ok, bad], duration=2.0)
    assert s["completed"] == 1 and s["failed"] == 1
    assert s["ttft"] == stats(0.5, 0.5, 0.5)
    assert s["request_throughput"] == approx(0.5)
    assert s["output_throughput"] == approx(2.0)
    assert s["total_token_throughput"] == approx(7.0)


def test_nothing_completed():
    s = summarize([req(0.0, [], None, 0, error="refused")] * 2, duration=1.0)
    assert s["completed"] == 0 and s["failed"] == 2
    assert s["ttft"] == s["tpot"] == s["itl"] == s["e2e"] == NONE
    assert s["request_throughput"] == s["output_throughput"] == s["total_token_throughput"] == 0


def test_percentiles_interpolate():
    """100 requests with TTFT 1, 2, ..., 100 s. Sorted, p is at index p/100 * (n - 1): p50 -> 49.5, between the
    50th and 51st values; p99 -> 98.01, just past the 99th."""
    results = [req(0.0, [t, t + 1.0], t + 1.0, 2) for t in range(1, 101)]
    s = summarize(results, duration=101.0)
    assert s["ttft"] == stats(50.5, 50.5, 99.01)
    assert s["e2e"] == stats(51.5, 51.5, 100.01)
    assert s["tpot"] == stats(1.0, 1.0, 1.0)


def test_a_stall_shows_in_itl_not_tpot():
    """10 streams decode together, a token every 10 ms, and a long prefill joins the batch: every stream freezes
    for 0.5 s at the same step. TPOT averages the freeze into each request (all 59 ms: "6x slower"); ITL keeps
    it as its own sample, so p50 stays 10 ms and p99 shows the 0.5 s freeze a user would see. Same mean."""
    gaps = [0.01] * 4 + [0.5] + [0.01] * 5
    chunks = [0.1]
    for g in gaps:
        chunks.append(chunks[-1] + g)
    results = [req(0.0, chunks, chunks[-1], 11) for _ in range(10)]
    s = summarize(results, duration=1.0)
    assert s["tpot"] == stats(0.059, 0.059, 0.059)          # (9 x 0.01 + 0.5) / 10 for every request
    assert s["itl"] == stats(0.059, 0.01, 0.5)              # 90 gaps of 10 ms, 10 of 0.5 s


# ---- the plumbing, against the real server ----

def test_workload_lengths():
    w = make_workload(2000, prompt_mean=100, output_mean=50, seed=1, max_len=400)
    assert w == make_workload(2000, prompt_mean=100, output_mean=50, seed=1, max_len=400)     # reproducible
    prompts = [len(p) for p, _ in w]
    outputs = [m for _, m in w]
    assert min(prompts + outputs) >= 4 and max(prompts + outputs) <= 400
    assert abs(sum(prompts) / len(w) - 100) < 10 and abs(sum(outputs) / len(w) - 50) < 5
    assert sorted(prompts)[len(w) // 2] < 100              # long-tailed: the median is below the mean


def test_shared_prefix_workload():
    w = make_shared_prefix_workload(50, prefix_len=100, suffix_mean=20, output_mean=10, seed=3, max_len=60)
    prefix = w[0][0][:100]
    assert all(p[:100] == prefix and 4 <= len(p) - 100 <= 60 for p, _ in w)
    assert len({tuple(p[100:]) for p, _ in w}) == 50                   # each request's own question
    assert w == make_shared_prefix_workload(50, prefix_len=100, suffix_mean=20, output_mean=10, seed=3, max_len=60)


needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="download Qwen3-0.6B into weights/ first")


@needs_weights
def test_run_against_the_server(server):
    _, url = server
    workload = make_workload(6, prompt_mean=16, output_mean=8, seed=0, max_len=32)
    results, duration = asyncio.run(run(url, "Qwen3-0.6B", workload, rate=20.0))
    assert duration > 0
    for r, (prompt, max_tokens) in zip(results, workload):
        assert r.error is None
        assert r.prompt_tokens == len(prompt)
        assert r.output_tokens == max_tokens                # ignore_eos: exactly max_tokens every time
        assert r.start < r.first_token <= r.end
        assert r.chunk_times == sorted(r.chunk_times) and r.chunk_times[0] == r.first_token
    starts = sorted(r.start for r in results)
    assert starts[-1] - starts[0] > 0.01                    # sent over time, not all at once


@needs_weights
def test_errors_are_recorded_not_raised(server):
    _, url = server

    async def go():
        async with httpx.AsyncClient() as client:
            bad = await send(client, url, "Qwen3-0.6B", [1000, 1001], 0)                   # max_tokens 0: a 400
            gone = await send(client, "http://127.0.0.1:9", "Qwen3-0.6B", [1000], 4)      # nothing listening
        return bad, gone

    bad, gone = asyncio.run(go())
    assert bad.error.startswith("HTTP 400")
    assert gone.error and gone.end is None
