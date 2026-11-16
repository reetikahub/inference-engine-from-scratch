"""A0 experiment: continuous vs static batching on the M1, with Qwen3-0.6B.

All requests arrive at once, with prompt lengths 16-128 and output lengths 8-128 tokens (uniform, seeded). There
are no stop tokens, so every request generates exactly its max_tokens and both modes do the same total work.
Both modes run the same engine with the same limits; static mode only admits a new batch once the previous one
has completely finished.

The cache is sized so that max_num_seqs is the only limit that binds: every running request's worst case fits.
That isolates the one thing being compared, when a finished request's place gets refilled.

Usage:
    uv run python experiments/batching.py                   # 64 requests, both modes, a few minutes on the CPU
    uv run python experiments/batching.py --requests 8      # quick check
"""
import argparse
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.engine import Engine        # noqa: E402
from engine.model import load           # noqa: E402

WEIGHTS = Path(__file__).parent.parent / "weights" / "Qwen3-0.6B"
BLOCK_SIZE, MAX_PROMPT, MAX_OUTPUT = 16, 128, 128


def workload(n, seed=0):
    """n (prompt, max_tokens) pairs. Prompts are random token ids: timing doesn't depend on what the text says."""
    rng = random.Random(seed)
    return [([rng.randrange(1000, 100_000) for _ in range(rng.randint(16, MAX_PROMPT))], rng.randint(8, MAX_OUTPUT))
            for _ in range(n)]


def run(model, requests, static, max_num_seqs):
    worst_case = -(-(MAX_PROMPT + MAX_OUTPUT) // BLOCK_SIZE)
    engine = Engine(model, num_blocks=max_num_seqs * worst_case, block_size=BLOCK_SIZE,
                    max_num_seqs=max_num_seqs, max_num_tokens=max_num_seqs * MAX_PROMPT, static=static)
    seqs = [engine.add_request(p, m) for p, m in requests]
    latency, batch_sizes = {}, []
    start = time.perf_counter()
    while engine.scheduler.has_work():
        finished = engine.step()
        batch_sizes.append(engine.last_batch_size)
        now = time.perf_counter() - start
        for seq in finished:
            latency[seq.seq_id] = now               # every request arrived at t = 0
    total = time.perf_counter() - start
    lat = sorted(latency.values())
    return {
        "mode": "static" if static else "continuous",
        "total_s": total,
        "steps": len(batch_sizes),
        "mean_batch": statistics.mean(batch_sizes),
        "tok_per_s": sum(m for _, m in requests) / total,
        "mean_latency_s": statistics.mean(lat),
        "p50_latency_s": lat[len(lat) // 2],
        "max_latency_s": lat[-1],
        "outputs": [seq.output for seq in seqs],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = load(WEIGHTS, torch.float32, args.device)     # fp32 is the fastest option on the M1's CPU
    requests = workload(args.requests)
    Engine(model, num_blocks=8, block_size=BLOCK_SIZE).generate([requests[0][0][:16]], 2)   # warm-up, not timed
    print(f"{args.requests} requests, max_num_seqs {args.max_num_seqs}, {sum(m for _, m in requests)} output tokens")

    results = []
    for static in (True, False):
        r = run(model, requests, static, args.max_num_seqs)
        results.append(r)
        print(f"{r['mode']:>10}: {r['total_s']:6.1f} s, {r['steps']} steps, mean batch {r['mean_batch']:.1f}, "
              f"{r['tok_per_s']:.1f} tok/s, latency mean {r['mean_latency_s']:.1f} s / "
              f"p50 {r['p50_latency_s']:.1f} s / max {r['max_latency_s']:.1f} s")

    static, cont = results
    same = sum(a == b for a, b in zip(static["outputs"], cont["outputs"]))
    print(f"\nspeedup (total time): {static['total_s'] / cont['total_s']:.2f}x, "
          f"mean latency: {static['mean_latency_s'] / cont['mean_latency_s']:.2f}x lower; "
          f"identical outputs in both modes: {same}/{len(requests)}")
    print("\nRows for results.md:")
    for r in results:
        print(f"| M1 CPU | Qwen3-0.6B fp32 | {args.requests} | {r['mode']} | (your prediction) | "
              f"{r['total_s']:.1f} s | {r['mean_latency_s']:.1f} s | {r['steps']} steps, mean batch "
              f"{r['mean_batch']:.1f}, {r['tok_per_s']:.1f} tok/s |")


if __name__ == "__main__":
    main()
