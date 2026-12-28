"""Benchmark an OpenAI-compatible server over HTTP: your engine, vLLM or SGLang, with the same tool.

    1. make_workload: n requests with ShareGPT-like lengths (long-tailed: most are short, a few are long). Prompts are
       random token ids, so the exact prompt length is known and no tokenizer or dataset is needed. Day 18 adds the
       real workloads.
    2. run: send them with Poisson arrivals at `rate` requests/s: the gaps between arrivals are random (exponential),
       like independent users. Each request streams with ignore_eos, so it generates exactly max_tokens.
    3. For every request, record when it was sent, when each text chunk arrived, and when it ended.
    4. summarize turns those timestamps into TTFT, TPOT, ITL, end-to-end latency and throughput.

Scheduler workloads (the scheduler post):
    multiturn      conversations start at Poisson times (--rate is conversations/s). Each has --turns turns; a turn
                   sends the whole conversation so far plus a new user message, waits for the reply, then the user
                   "thinks" (exponential, mean --think-time s) before the next turn. The history holds a synthetic
                   assistant reply of the turn's output length, not the model's actual reply: both engines then see
                   exactly the same prompts, and the reusable prefix is the previous turn's *prompt*. Requests are
                   labelled turn1, turn2, ...
    mixed          ShareGPT-like chat plus a --long-frac share of --long-len-token prompts; classes chat and long.
    --reserve-max-tokens R (any workload; this engine only): every request asks for max_tokens R, which admission
                   reserves, but stops after its sampled output length (the server's stop_after_tokens), like a
                   request whose stop token arrives early. With ignore_eos alone the reservation is always exact.
The JSON also gets a summary per class and the server's counters before and after the run (/stats here, /metrics
on vLLM).

Every request is sent at its arrival time whether or not earlier ones have finished (an open loop). A closed loop,
"wait for a reply, then send the next", hides overload: the client slows down with the server, so the queue never
grows. At a rate the server can't sustain, an open loop shows TTFT climbing without limit, which is the point.

Usage (start a server first):
    uv run python -m engine.bench --rate 1 --num-requests 16 --prompt-mean 64 --output-mean 32      # M1, 0.6B
    uv run python -m engine.bench --url http://localhost:8000 --rate 8 --num-requests 200 --out results/raw/x.json
"""
import argparse
import asyncio
import contextlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
import numpy as np

import httpx


@dataclass
class RequestResult:
    """What one request did. Times are time.perf_counter() seconds; only differences between them mean anything."""
    prompt_tokens: int
    max_tokens: int
    start: float = None                 # when the request was sent
    first_token: float = None           # when the first chunk with text arrived
    end: float = None                   # when the stream finished
    output_tokens: int = 0              # from the server's usage chunk
    chunk_times: list = field(default_factory=list)     # arrival time of every chunk with text, in order
    error: str = None                   # None if it succeeded
    cls: str = "chat"                   # request class, for per-class summaries (chat, long, turn1, turn2, ...)


def make_workload(n, prompt_mean, output_mean, seed=0, sigma=0.8, max_len=None):
    """n (prompt_ids, max_tokens) pairs. Lengths are lognormal with the given means, at least 4 and at most max_len.

    Lognormal because real chat lengths are long-tailed: ShareGPT's median prompt is far below its mean.
    """
    rng = random.Random(seed)

    def length(mean):
        mu = math.log(mean) - sigma ** 2 / 2          # a lognormal's mean is exp(mu + sigma^2 / 2)
        x = max(4, round(rng.lognormvariate(mu, sigma)))
        return min(x, max_len) if max_len else x

    workload = []
    for _ in range(n):
        prompt = [rng.randrange(1000, 100_000) for _ in range(length(prompt_mean))]   # ordinary tokens only
        workload.append((prompt, length(output_mean)))
    return workload


def make_shared_prefix_workload(n, prefix_len, suffix_mean, output_mean, seed=0, sigma=0.8, max_len=None):
    """Like make_workload, but every prompt starts with the same prefix_len tokens: a long system prompt shared by
    every request, then each request's own question (lognormal, mean suffix_mean). With prefix caching only the
    first request prefills the prefix; the rest skip it, so TTFT drops."""
    rng = random.Random(seed)
    prefix = [rng.randrange(1000, 100_000) for _ in range(prefix_len)]
    return [(prefix + p, m) for p, m in make_workload(n, suffix_mean, output_mean, seed + 1, sigma, max_len)]


def make_mixed_workload(n, prompt_mean, output_mean, long_frac, long_len, seed=0, sigma=0.8, max_len=None):
    """ShareGPT-like chat requests, each replaced with probability long_frac by a long_len-token prompt (with a
    chat-like output). Items are (prompt, max_tokens, cls)."""
    rng = random.Random(seed + 7)
    out = []
    for prompt, max_tokens in make_workload(n, prompt_mean, output_mean, seed, sigma, max_len):
        if rng.random() < long_frac:
            out.append(([rng.randrange(1000, 100_000) for _ in range(long_len)], max_tokens, "long"))
        else:
            out.append((prompt, max_tokens, "chat"))
    return out


def make_conversations(n, turns, first_mean, msg_mean, output_mean, seed=0, sigma=0.8, max_len=None):
    """n conversations of `turns` turns: [(user_ids, output_len, synthetic_reply_ids), ...] each. The first user
    message has mean length first_mean (it plays the system prompt and opening question), later ones msg_mean."""
    rng = random.Random(seed)

    def length(mean):
        mu = math.log(mean) - sigma ** 2 / 2
        x = max(4, round(rng.lognormvariate(mu, sigma)))
        return min(x, max_len) if max_len else x

    ids = lambda k: [rng.randrange(1000, 100_000) for _ in range(k)]      # noqa: E731
    convs = []
    for _ in range(n):
        conv = []
        for t in range(turns):
            out_len = length(output_mean)
            conv.append((ids(length(first_mean if t == 0 else msg_mean)), out_len, ids(out_len)))
        convs.append(conv)
    return convs


def with_reservation(workload, reserve):
    """Ask every request for `reserve` max_tokens, but stop it after its own output length."""
    return [(p, reserve, cls, {"stop_after_tokens": m}) for p, m, cls, *_ in workload]


async def send(client, url, model, prompt, max_tokens, cls="chat", extra=None):
    """One streaming request. Never raises: failures are recorded in the result's error."""
    r = RequestResult(len(prompt), max_tokens, cls=cls)
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
               "stream": True, "stream_options": {"include_usage": True}, **(extra or {})}
    r.start = time.perf_counter()
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=payload) as resp:
            if resp.status_code != 200:
                r.error = f"HTTP {resp.status_code}: {(await resp.aread()).decode()[:200]}"
                return r
            async for line in resp.aiter_lines():
                now = time.perf_counter()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line.removeprefix("data: "))
                if "error" in chunk:
                    r.error = str(chunk["error"])
                    return r
                if chunk.get("usage"):
                    r.output_tokens = chunk["usage"]["completion_tokens"]
                if chunk.get("choices") and chunk["choices"][0]["text"]:
                    r.chunk_times.append(now)
        r.end = time.perf_counter()
        r.first_token = r.chunk_times[0] if r.chunk_times else None
        if r.first_token is None:
            r.error = "no text received"
    except Exception as e:                              # connection refused, reset, timeout ...
        r.error = repr(e)
    return r


async def run(url, model, workload, rate, seed=0):
    """Send every request at its Poisson arrival time. Returns (results in workload order, duration in seconds).

    workload items: (prompt, max_tokens), optionally followed by a class and extra payload fields."""
    rng = random.Random(seed + 1)
    arrivals, t = [], 0.0
    for _ in workload:
        arrivals.append(t)
        t += rng.expovariate(rate) if rate != math.inf else 0.0

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0 = time.perf_counter()

        async def at(arrival, prompt, max_tokens, cls="chat", extra=None):
            await asyncio.sleep(max(0.0, t0 + arrival - time.perf_counter()))   # absolute times: no drift
            return await send(client, url, model, prompt, max_tokens, cls, extra)

        results = await asyncio.gather(*(at(a, *item) for a, item in zip(arrivals, workload)))
    ends = [r.end for r in results if r.end is not None]
    duration = (max(ends) if ends else time.perf_counter()) - t0
    return list(results), duration


async def run_conversations(url, model, convs, rate, think_time, seed=0, extra=None):
    """Start each conversation at its Poisson time; within one, each turn waits for the previous reply plus a think
    time. Returns (results, conversation by conversation and turn by turn, duration in seconds)."""
    rng = random.Random(seed + 1)
    starts, t = [], 0.0
    for _ in convs:
        starts.append(t)
        t += rng.expovariate(rate) if rate != math.inf else 0.0
    thinks = [[rng.expovariate(1 / think_time) if think_time > 0 else 0.0 for _ in conv] for conv in convs]

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0 = time.perf_counter()

        async def conversation(start, conv, pauses):
            await asyncio.sleep(max(0.0, t0 + start - time.perf_counter()))
            history, out = [], []
            for k, ((user, out_len, reply), pause) in enumerate(zip(conv, pauses)):
                prompt = history + user
                r = await send(client, url, model, prompt, out_len, f"turn{k + 1}", extra)
                out.append(r)
                if r.error:
                    break                       # a failed turn ends its conversation
                history = prompt + reply
                if k + 1 < len(conv):
                    await asyncio.sleep(pause)
            return out

        per_conv = await asyncio.gather(*(conversation(s, c, p) for s, c, p in zip(starts, convs, thinks)))
    results = [r for conv in per_conv for r in conv]
    ends = [r.end for r in results if r.end is not None]
    duration = (max(ends) if ends else time.perf_counter()) - t0
    return results, duration


def parse_metrics(text):
    """vLLM's Prometheus text -> {name: value}, summed over label sets (e.g. per model, per finish reason).

    Histograms keep only their _sum and _count: _bucket lines are cumulative counts per upper bound (le), so a sum
    over buckets means nothing. *_created lines (creation timestamps) are dropped too. So the step-size histogram
    gives vllm:iteration_tokens_total_sum / _count = mean tokens per engine step (names checked against the
    server's own dump, which the client saves next to its JSON)."""
    stats = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name, _, value = line.rpartition(" ")
        name = name.split("{")[0]
        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        with contextlib.suppress(ValueError):
            stats[name] = stats.get(name, 0.0) + float(value)
    return stats


async def server_stats(url, raw_path=None):
    """The server's counters: our /stats (JSON), else vLLM's Prometheus /metrics (see parse_metrics). With
    raw_path, vLLM's raw /metrics text is also written there."""
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(f"{url}/stats")
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        try:
            resp = await client.get(f"{url}/metrics")
        except Exception:
            return {}
    if raw_path:
        with contextlib.suppress(OSError):
            Path(raw_path).write_text(resp.text)
    return parse_metrics(resp.text)


def stats_diff(before, after):
    return {k: after[k] - before.get(k, 0) for k in after if isinstance(after[k], (int, float))}


def summarize_by_class(results, duration):
    classes = sorted({r.cls for r in results})
    return {c: summarize([r for r in results if r.cls == c], duration) for c in classes}


def summarize(results, duration):
    """Turn per-request timestamps into the benchmark's metrics. The spec is tests/test_bench.py.

    Only requests without an error count towards latencies and throughput; failed ones are just counted.

    Returns a dict:
        completed, failed           numbers of requests
        duration                    the duration passed in (seconds)
        request_throughput          completed requests / duration
        output_throughput           output tokens of completed requests / duration
        total_token_throughput      prompt + output tokens of completed requests / duration
        ttft, tpot, itl, e2e        each {"mean": ..., "p50": ..., "p99": ...} in seconds, or all three None when
                                    there are no values

    Per request (each value is one sample, except ITL):
        TTFT  time to first token       first_token - start
        E2E   end-to-end latency        end - start
        TPOT  time per output token     (end - first_token) / (output_tokens - 1): the average gap after the first
                                        token. Only requests with at least 2 output tokens have one.
        ITL   inter-token latency       every gap between consecutive chunk_times, all requests pooled together.
                                        One sample per gap, not per request: TPOT averages a stall (a long prefill
                                        landing in the batch freezes every stream for one step) into each request,
                                        while ITL keeps it as its own sample, so ITL's p99 shows how long the
                                        freeze a user sees is.

    Percentiles interpolate linearly between the two nearest samples (numpy.percentile's default).
    """
    ok = [r for r in results if r.error is None]
    ttft = [r.first_token - r.start for r in ok]
    e2e = [r.end - r.start for r in ok]
    tpot = [(r.end - r.first_token) / (r.output_tokens - 1) for r in ok if r.output_tokens > 1]
    itl = [b - a for r in ok for a, b in zip(r.chunk_times, r.chunk_times[1:])]     # every gap, all pooled

    def stats(xs):
        if not xs:
            return {"mean": None, "p50": None, "p99": None}
        return {"mean": float(np.mean(xs)), "p50": float(np.percentile(xs, 50)),
                "p99": float(np.percentile(xs, 99))}

    output_tokens = sum(r.output_tokens for r in ok)
    prompt_tokens = sum(r.prompt_tokens for r in ok)
    return {
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "duration": duration,
        "request_throughput": len(ok) / duration,
        "output_throughput": output_tokens / duration,
        "total_token_throughput": (prompt_tokens + output_tokens) / duration,
        "ttft": stats(ttft),
        "tpot": stats(tpot),
        "itl": stats(itl),
        "e2e": stats(e2e),
    }


def print_summary(s, label=""):
    """A table to read, plus one row to paste into results.md."""
    ms = lambda v: "-" if v is None else f"{v * 1e3:.1f}"   # noqa: E731
    print(f"\n{label}completed {s['completed']}, failed {s['failed']}, in {s['duration']:.1f} s")
    print(f"throughput: {s['request_throughput']:.2f} req/s, {s['output_throughput']:.1f} output tok/s, "
          f"{s['total_token_throughput']:.1f} total tok/s\n")
    print("| Metric (ms) | Mean | p50 | p99 |")
    print("|---|---|---|---|")
    for name in ("ttft", "tpot", "itl", "e2e"):
        m = s[name]
        print(f"| {name.upper()} | {ms(m['mean'])} | {ms(m['p50'])} | {ms(m['p99'])} |")
    print("\nresults.md row (req/s | output tok/s | p50, p99 TTFT | p50, p99 TPOT, ms):")
    print(f"| {s['request_throughput']:.2f} | {s['output_throughput']:.1f} | {ms(s['ttft']['p50'])}, "
          f"{ms(s['ttft']['p99'])} | {ms(s['tpot']['p50'])}, {ms(s['tpot']['p99'])} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None, help="the name to send; default: the server's first /v1/models entry")
    ap.add_argument("--rate", type=float, default=math.inf, help="requests per second (default: all at once)")
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--workload", default="sharegpt", choices=["sharegpt", "shared-prefix", "multiturn", "mixed"],
                    help="sharegpt: ShareGPT-like lengths; shared-prefix: a --prefix-len system prompt + the same; "
                         "multiturn and mixed: see the module docstring")
    ap.add_argument("--turns", type=int, default=6, help="multiturn: turns per conversation")
    ap.add_argument("--msg-mean", type=int, default=128, help="multiturn: mean length of user messages after the first")
    ap.add_argument("--think-time", type=float, default=1.0, help="multiturn: mean pause between turns, seconds")
    ap.add_argument("--long-frac", type=float, default=0.1, help="mixed: share of long prompts")
    ap.add_argument("--long-len", type=int, default=8000, help="mixed: length of a long prompt")
    ap.add_argument("--reserve-max-tokens", type=int, default=0,
                    help="ask for this max_tokens but stop at the sampled length (this engine only; see docstring)")
    ap.add_argument("--prefix-len", type=int, default=1024, help="shared-prefix: the system prompt's length")
    ap.add_argument("--prompt-mean", type=int, default=256, help="the prompt's (shared-prefix: the suffix's) mean")
    ap.add_argument("--output-mean", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=2048, help="cap on any one prompt or output length")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="save every request's timings and the summary as JSON")
    args = ap.parse_args()

    model = args.model or httpx.get(f"{args.url}/v1/models").json()["data"][0]["id"]
    before = asyncio.run(server_stats(args.url, args.out and args.out.removesuffix(".json") + ".metrics-before.txt"))
    if args.workload == "multiturn":
        convs = make_conversations(args.num_requests, args.turns, args.prompt_mean, args.msg_mean, args.output_mean,
                                   args.seed, max_len=args.max_len)
        extra = None
        if args.reserve_max_tokens:
            raise SystemExit("--reserve-max-tokens isn't supported with multiturn")
        print(f"{model} at {args.url}: {args.num_requests} conversations of {args.turns} turns at {args.rate} "
              f"conversations/s, first message {args.prompt_mean}, later {args.msg_mean}, replies {args.output_mean} "
              f"tokens, think time {args.think_time} s")
        results, duration = asyncio.run(run_conversations(args.url, model, convs, args.rate, args.think_time,
                                                          args.seed, extra))
        finish(args, model, results, duration, before)
        return
    if args.workload == "mixed":
        workload = make_mixed_workload(args.num_requests, args.prompt_mean, args.output_mean, args.long_frac,
                                       args.long_len, args.seed, max_len=args.max_len)
        print(f"{model} at {args.url}: {args.num_requests} mixed requests at {args.rate} req/s, chat prompt mean "
              f"{args.prompt_mean}, {args.long_frac:.0%} long prompts of {args.long_len} tokens, output "
              f"{args.output_mean}")
        if args.reserve_max_tokens:
            workload = with_reservation(workload, args.reserve_max_tokens)
        results, duration = asyncio.run(run(args.url, model, workload, args.rate, args.seed))
        finish(args, model, results, duration, before)
        return
    if args.workload == "shared-prefix":
        workload = make_shared_prefix_workload(args.num_requests, args.prefix_len, args.prompt_mean, args.output_mean,
                                               args.seed, max_len=args.max_len)
    else:
        workload = make_workload(args.num_requests, args.prompt_mean, args.output_mean, args.seed, max_len=args.max_len)
    print(f"{model} at {args.url}: {args.num_requests} {args.workload} requests at {args.rate} req/s, "
          f"mean prompt {args.prompt_mean}{f' after a {args.prefix_len}-token prefix' if args.workload == 'shared-prefix' else ''}"
          f" and output {args.output_mean} tokens")
    if args.reserve_max_tokens:
        workload = with_reservation([(p, m, "chat") for p, m in workload], args.reserve_max_tokens)
        print(f"(each asks for max_tokens {args.reserve_max_tokens} and stops at its own length)")
    results, duration = asyncio.run(run(args.url, model, workload, args.rate, args.seed))
    finish(args, model, results, duration, before)


def finish(args, model, results, duration, before):
    summary = summarize(results, duration)
    by_class = summarize_by_class(results, duration)
    stats = stats_diff(before, asyncio.run(server_stats(
        args.url, args.out and args.out.removesuffix(".json") + ".metrics-after.txt")))
    print_summary(summary)
    if len(by_class) > 1:
        for cls, s in by_class.items():
            ms = lambda v: "-" if v is None else f"{v * 1e3:.1f}"   # noqa: E731
            print(f"  {cls:>6}: {s['completed']} done, TTFT p50 {ms(s['ttft']['p50'])} p99 {ms(s['ttft']['p99'])} ms, "
                  f"ITL p99 {ms(s['itl']['p99'])} ms")
    if stats:
        keys = [k for k in stats if "prefix" in k or "preempt" in k or "iteration_tokens" in k or k in
                ("steps", "seqs_per_step_sum", "tokens_per_step_sum", "prompt_tokens", "cached_prompt_tokens")]
        print("server counters during the run: " + ", ".join(f"{k} {stats[k]:g}" for k in keys))
    for r in results:
        if r.error:
            print(f"first error: {r.error}")
            break
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "model": model, "summary": summary, "by_class": by_class,
                       "server_stats": stats, "requests": [asdict(r) for r in results]}, f, indent=1)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
