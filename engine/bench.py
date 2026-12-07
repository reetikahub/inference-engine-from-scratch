"""Benchmark an OpenAI-compatible server over HTTP: your engine, vLLM or SGLang, with the same tool.

    1. make_workload: n requests with ShareGPT-like lengths (long-tailed: most are short, a few are long). Prompts are
       random token ids, so the exact prompt length is known and no tokenizer or dataset is needed. Day 18 adds the
       real workloads.
    2. run: send them with Poisson arrivals at `rate` requests/s: the gaps between arrivals are random (exponential),
       like independent users. Each request streams with ignore_eos, so it generates exactly max_tokens.
    3. For every request, record when it was sent, when each text chunk arrived, and when it ended.
    4. summarize turns those timestamps into TTFT, TPOT, ITL, end-to-end latency and throughput.

Every request is sent at its arrival time whether or not earlier ones have finished (an open loop). A closed loop,
"wait for a reply, then send the next", hides overload: the client slows down with the server, so the queue never
grows. At a rate the server can't sustain, an open loop shows TTFT climbing without limit, which is the point.

Usage (start a server first):
    uv run python -m engine.bench --rate 1 --num-requests 16 --prompt-mean 64 --output-mean 32      # M1, 0.6B
    uv run python -m engine.bench --url http://localhost:8000 --rate 8 --num-requests 200 --out results/raw/x.json
"""
import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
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


async def send(client, url, model, prompt, max_tokens):
    """One streaming request. Never raises: failures are recorded in the result's error."""
    r = RequestResult(len(prompt), max_tokens)
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True,
               "stream": True, "stream_options": {"include_usage": True}}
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
    """Send every request at its Poisson arrival time. Returns (results in workload order, duration in seconds)."""
    rng = random.Random(seed + 1)
    arrivals, t = [], 0.0
    for _ in workload:
        arrivals.append(t)
        t += rng.expovariate(rate) if rate != math.inf else 0.0

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        t0 = time.perf_counter()

        async def at(arrival, prompt, max_tokens):
            await asyncio.sleep(max(0.0, t0 + arrival - time.perf_counter()))   # absolute times: no drift
            return await send(client, url, model, prompt, max_tokens)

        results = await asyncio.gather(*(at(a, p, m) for a, (p, m) in zip(arrivals, workload)))
    ends = [r.end for r in results if r.end is not None]
    duration = (max(ends) if ends else time.perf_counter()) - t0
    return list(results), duration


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
    ap.add_argument("--workload", default="sharegpt", choices=["sharegpt", "shared-prefix"],
                    help="sharegpt: ShareGPT-like lengths; shared-prefix: a --prefix-len system prompt + the same")
    ap.add_argument("--prefix-len", type=int, default=1024, help="shared-prefix: the system prompt's length")
    ap.add_argument("--prompt-mean", type=int, default=256, help="the prompt's (shared-prefix: the suffix's) mean")
    ap.add_argument("--output-mean", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=2048, help="cap on any one prompt or output length")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="save every request's timings and the summary as JSON")
    args = ap.parse_args()

    model = args.model or httpx.get(f"{args.url}/v1/models").json()["data"][0]["id"]
    if args.workload == "shared-prefix":
        workload = make_shared_prefix_workload(args.num_requests, args.prefix_len, args.prompt_mean, args.output_mean,
                                               args.seed, max_len=args.max_len)
    else:
        workload = make_workload(args.num_requests, args.prompt_mean, args.output_mean, args.seed, max_len=args.max_len)
    print(f"{model} at {args.url}: {args.num_requests} {args.workload} requests at {args.rate} req/s, "
          f"mean prompt {args.prompt_mean}{f' after a {args.prefix_len}-token prefix' if args.workload == 'shared-prefix' else ''}"
          f" and output {args.output_mean} tokens")
    results, duration = asyncio.run(run(args.url, model, workload, args.rate, args.seed))
    summary = summarize(results, duration)
    print_summary(summary)
    for r in results:
        if r.error:
            print(f"first error: {r.error}")
            break
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "model": model, "summary": summary,
                       "requests": [asdict(r) for r in results]}, f, indent=1)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
