"""Decode attention alone, one layer of Qwen3-8B: the gather (eager and compiled) against the Triton kernel.

Same inputs for every method: B rows with ragged contexts drawn like the serving workload (prompt mean 512, output
mean 128, a random point in the output), each row's blocks scattered through the cache, the block table padded to
the power-of-two width the engine's bucket would use. Per method: median time per call (one layer), that times 36
(the attention share of one decode step), and the effective bandwidth on the KV bytes the rows actually need,
sum(context) * kv_heads * head_dim * 2 bytes * 2 (K and V). The H100's HBM peak is ~3.35 TB/s.

Session 5's profile: the compiled gather was ~3.3 ms per layer at batch 256 (~118 ms of a ~166 ms step).

Usage (GPU):
    uv run python experiments/bench_decode_attention.py                       # batches 1, 64, 256
    uv run python experiments/bench_decode_attention.py --batch 256 --out results/raw/session6/bench-attn.json
"""
import argparse
import functools
import json
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.bench import make_workload                                           # noqa: E402
from engine.kernels.paged_attention import HAVE_TRITON, paged_decode_triton, paged_decode_triton_v2  # noqa: E402
from engine.model import paged_decode_attention                                  # noqa: E402

KV_HEADS, GROUP, HEAD_DIM, BLOCK_SIZE, LAYERS = 8, 4, 128, 16, 36


def contexts(batch, seed):
    """Context lengths as in the sweep: a prompt plus a random part of its output, capped at 2,048."""
    rng = random.Random(seed)
    return [min(2048, len(p) + rng.randint(1, m)) for p, m in make_workload(batch, 512, 128, seed=seed, max_len=1024)]


def inputs(ctxs, device, dtype):
    needed = [-(-c // BLOCK_SIZE) for c in ctxs]
    width = 4
    while width < max(needed):
        width *= 2                                       # the engine's power-of-two width bucket
    num_blocks = sum(needed) + 1
    perm = (torch.randperm(num_blocks - 1) + 1).tolist()
    table = []
    for n in needed:
        row, perm = perm[:n], perm[n:]
        table.append(row + [0] * (width - n))
    kw = dict(device=device, dtype=dtype)
    q = torch.randn(len(ctxs), KV_HEADS * GROUP, HEAD_DIM, **kw)
    k = torch.randn(num_blocks, BLOCK_SIZE, KV_HEADS, HEAD_DIM, **kw)
    v = torch.randn(num_blocks, BLOCK_SIZE, KV_HEADS, HEAD_DIM, **kw)
    return (q, k, v, torch.tensor(table, device=device), torch.tensor(ctxs, device=device)), width


def time_ms(fn, args, warmup=5, repeat=50):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 64, 256])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiles", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--warps", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "a GPU benchmark"
    torch.manual_seed(args.seed)
    methods = {"gather eager": paged_decode_attention,
               "gather compiled": torch.compile(paged_decode_attention, dynamic=False)}
    if HAVE_TRITON:
        methods["triton"] = paged_decode_triton
        # v2's launch options: tokens per loop iteration, warps per program, pipeline stages
        for tile in args.tiles:
            for warps in args.warps:
                for stages in args.stages:
                    methods[f"v2 t{tile} w{warps} s{stages}"] = functools.partial(
                        paged_decode_triton_v2, tile=tile, num_warps=warps, num_stages=stages)
    rows = []
    print(f"{torch.cuda.get_device_name()}, one layer of Qwen3-8B decode attention, bf16")
    print(f"{'batch':>5} {'width':>5} {'mean ctx':>8} {'method':18} {'ms/layer':>9} {'x36 ms':>7} {'GB/s':>7} "
          f"{'max err':>8}")
    for batch in args.batch:
        ctxs = contexts(batch, args.seed)
        (q, k, v, table, ctx), width = inputs(ctxs, "cuda", torch.bfloat16)
        needed_bytes = sum(ctxs) * KV_HEADS * HEAD_DIM * 2 * 2
        expected = paged_decode_attention(q.float(), k.float(), v.float(), table, ctx)
        for name, fn in methods.items():
            err = (fn(q, k, v, table, ctx).float() - expected).abs().max().item()
            ms = time_ms(fn, (q, k, v, table, ctx))
            row = {"batch": batch, "width": width, "mean_ctx": statistics.mean(ctxs), "method": name,
                   "ms": ms, "step_ms": ms * LAYERS, "gb_s": needed_bytes / ms / 1e6, "max_err": err}
            rows.append(row)
            print(f"{batch:5d} {width:5d} {row['mean_ctx']:8.0f} {name:18} {ms:9.3f} {ms * LAYERS:7.1f} "
                  f"{row['gb_s']:7.0f} {err:8.1e}", flush=True)
    print("\nfastest per batch:")
    for batch in args.batch:
        best = min((r for r in rows if r["batch"] == batch), key=lambda r: r["ms"])
        v1 = next((r for r in rows if r["batch"] == batch and r["method"] == "triton"), None)
        vs = f", {v1['ms'] / best['ms']:.2f}x v1" if v1 else ""
        print(f"  batch {batch}: {best['method']} {best['ms']:.3f} ms, {best['gb_s']:.0f} GB/s{vs}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
