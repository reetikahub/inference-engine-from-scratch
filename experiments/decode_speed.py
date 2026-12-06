"""Day 11: decode step time and operations per step, before and after batched attention.

For each batch size: the median time of one decode step, and the number of PyTorch operations it dispatches
(each one is roughly one kernel launch on a GPU: the count is what CUDA launch overhead scales with). Counted
with a dispatch hook, so it's exact and the same on any device. Built on experiments/common.py's decode inputs:
every sequence has `context` tokens cached.

Usage:
    uv run python experiments/decode_speed.py                          # M1: 0.6B fp32 on the CPU
    uv run python experiments/decode_speed.py --model Qwen3-8B         # on the GPU (bf16)
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.model import load                                                       # noqa: E402
from experiments.common import DTYPES, ROOT, decode_inputs, default_device, timed   # noqa: E402


class CountOps(TorchDispatchMode):
    """Counts every operation that reaches PyTorch's dispatcher (views included, so a slight overcount)."""

    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[func.overloadpacket.__name__] += 1
        return func(*args, **(kwargs or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 8, 32])
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--top", type=int, default=0, help="also print the N most frequent ops at the largest batch")
    args = ap.parse_args()
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]
    model = load(ROOT / "weights" / args.model, dtype, args.device)
    print(f"{args.model} {dtype} on {args.device}, decode with {args.context} tokens of context\n")
    print("| Batch | Step time | tok/s | Ops per step | Ops per sequence |")
    print("|---|---|---|---|---|")
    for b in args.batch:
        tokens, positions, cache, meta = decode_inputs(model, b, args.context)
        step = torch.no_grad()(lambda: model(tokens, positions, cache, meta))
        seconds = timed(step, args.device, warmup=2, repeat=5)
        with CountOps() as counter:
            step()
        n = sum(counter.ops.values())
        print(f"| {b} | {seconds * 1e3:.1f} ms | {b / seconds:,.0f} | {n:,} | {n / b:,.0f} |")
    if args.top:
        print(f"\nmost frequent ops at batch {args.batch[-1]}:")
        for name, count in counter.ops.most_common(args.top):
            print(f"  {name:28} {count:7,}")


if __name__ == "__main__":
    main()
