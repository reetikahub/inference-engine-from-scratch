"""Graphed decode on the real model: does the compiled engine give the eager engine's tokens, and how much faster is it?

tests/test_graphed_decode.py checks the logic on a tiny random model with aot_eager (no Inductor, no CUDA graphs).
This runs the real thing: Inductor's fused kernels and CUDA-graph replay, in bf16, on 8B. Two things to report:

    1. Agreement. Greedy outputs of the eager and the compiled engine for the same requests. In fp32 they'd match
       exactly; in bf16, Inductor fuses and reorders reductions, so logits differ in the last bits, and a near-tie
       can flip a token, after which the two continuations differ. Expect most sequences identical and the rest
       to agree for a long prefix. Token 0 comes from the prefill, eager in both; token 1 is the first graphed
       decode. A bug (wrong padding, a stale graph input) shows up as divergence at token 1, or as garbage.
       --drift-seqs N adds a control: the eager engine again, with at most N sequences per step. Same code, same
       kernels, only the batch composition changes, which changes the matmul shapes and so the bf16 rounding. If
       eager-vs-eager disagrees about as often as eager-vs-compiled, the differences are rounding, not a bug.
    2. Speed, offline: every request added at once, run to completion; warmup time, graphed vs eager steps, and
       output tok/s for each engine. No server, no arrivals: the serving comparison is session 4's sweep.

Usage:
    uv run python experiments/graphed_check.py --model Qwen3-8B                         # on the GPU
    uv run python experiments/graphed_check.py --model Qwen3-0.6B --quick               # M1: tracing check only
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.engine import Engine                      # noqa: E402
import engine.model as model_module                   # noqa: E402
from engine.model import load                         # noqa: E402
from experiments.common import DTYPES, ROOT, default_device, sync     # noqa: E402

PROMPTS = [
    "The key idea behind paged attention is",
    "def fibonacci(n):",
    "In 1969, the first humans to walk on the Moon were",
    "Explain why the sky is blue in two sentences.",
    "The three primary colors are red,",
    "Water boils at a temperature of",
    "Write a haiku about a GPU running out of memory.",
    "The difference between a process and a thread is",
    "Translate to French: The cat is sleeping on the warm windowsill.",
    "A short history of the printing press:",
    "List five prime numbers greater than 100:",
    "The main causes of the French Revolution were",
    "import numpy as np\n\ndef softmax(x):",
    "Q: What is the capital of Australia?\nA:",
    "Once upon a time, in a city built on the back of a giant turtle,",
    "The mitochondria is",
]


def run(model, requests, compile_decode, args, max_num_seqs=None):
    # the eager engines are the reference and keep the gather; the compiled one uses --decode-attention
    model_module.DECODE_ATTENTION = args.decode_attention if compile_decode else "gather"
    engine = Engine(model, args.num_blocks, max_num_seqs=max_num_seqs or args.max_num_seqs, max_num_tokens=2048,
                    compile_decode=compile_decode, max_blocks_per_seq=args.max_blocks_per_seq)
    warmup_s = 0.0
    if compile_decode:
        start = time.perf_counter()
        buckets = engine.warmup()
        sync(engine.device)
        warmup_s = time.perf_counter() - start
        print(f"  warmup: {buckets} buckets in {warmup_s:.0f} s", flush=True)
    else:
        engine.generate([requests[0][0]], 4)            # CUDA init and kernel selection, outside the timing
    engine.step_kinds.clear()
    sync(engine.device)
    start = time.perf_counter()
    outputs = engine.generate([p for p, _ in requests], [m for _, m in requests])
    sync(engine.device)
    seconds = time.perf_counter() - start
    stats = {"seconds": seconds, "tok_s": sum(map(len, outputs)) / seconds, "warmup_s": warmup_s,
             "steps": dict(engine.step_kinds)}
    name = 'compiled' if compile_decode else f"eager, max {max_num_seqs} seqs" if max_num_seqs else 'eager'
    print(f"  {name}: {stats['tok_s']:.0f} tok/s, {seconds:.1f} s, "
          f"steps {stats['steps']}", flush=True)
    del engine                                          # free its KV cache before the next engine allocates one
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs, stats


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-8B")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--max-blocks-per-seq", type=int, default=128)
    ap.add_argument("--drift-seqs", type=int, default=0,
                    help="also run the eager engine with at most this many sequences per step (0: skip)")
    ap.add_argument("--decode-attention", default="gather", choices=["gather", "online", "triton", "triton2"],
                    help="decode attention of the compiled engine (the eager reference always uses the gather)")
    ap.add_argument("--quick", action="store_true", help="M1 dry run: 8 requests, 8 tokens, small buckets")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.quick:
        args.num_requests, args.max_tokens, args.max_num_seqs, args.num_blocks, args.max_blocks_per_seq = 8, 8, 4, 128, 8

    path = Path(args.model) if Path(args.model).exists() else ROOT / "weights" / args.model
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]
    model = load(path, dtype, args.device)
    tok = AutoTokenizer.from_pretrained(path)
    # varied lengths, so the batch shrinks through the buckets as requests finish
    requests = [(tok(PROMPTS[i % len(PROMPTS)]).input_ids, args.max_tokens // 2 + (i * 7) % (args.max_tokens // 2 + 1))
                for i in range(args.num_requests)]
    print(f"{path.name} {dtype} on {args.device}: {len(requests)} requests, up to {args.max_tokens} tokens, "
          f"max {args.max_num_seqs} at once", flush=True)

    eager, eager_stats = run(model, requests, False, args)
    graphed, graphed_stats = run(model, requests, True, args)

    same = sum(a == b for a, b in zip(eager, graphed))
    prefixes = [common_prefix(a, b) for a, b in zip(eager, graphed)]
    early = sum(p <= 1 for p in prefixes)          # differ by token 1, the first graphed decode
    print(f"\nidentical outputs: {same}/{len(requests)}; mean common prefix {sum(prefixes) / len(prefixes):.1f} of "
          f"{sum(map(len, eager)) / len(eager):.1f} tokens; differ by token 1: {early}")
    print(f"speedup (offline, all requests at once): {graphed_stats['tok_s'] / eager_stats['tok_s']:.2f}x")
    drift = None
    if args.drift_seqs:
        control, _ = run(model, requests, False, args, max_num_seqs=args.drift_seqs)
        drift_prefixes = [common_prefix(a, b) for a, b in zip(eager, control)]
        drift = {"max_num_seqs": args.drift_seqs, "identical": sum(a == b for a, b in zip(eager, control)),
                 "common_prefix": drift_prefixes}
        print(f"control, eager vs eager at max {args.drift_seqs} seqs: identical {drift['identical']}/{len(requests)}; "
              f"mean common prefix {sum(drift_prefixes) / len(drift_prefixes):.1f}")
    if early:
        print("WARNING: outputs differ by the first graphed token, which bf16 near-ties rarely explain: look for a bug")
    if args.out:
        Path(args.out).write_text(json.dumps({"decode_attention": args.decode_attention, "eager": eager_stats, "compiled": graphed_stats, "identical": same,
                                              "n": len(requests), "common_prefix": prefixes, "drift": drift},
                                             indent=2))


if __name__ == "__main__":
    main()
