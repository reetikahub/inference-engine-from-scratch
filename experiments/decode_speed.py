"""Decode step time: Day 11 (operations per step), Day 24 (CUDA graphs and int8 weights).

For each batch size: the median time of one decode step, and for eager runs the number of PyTorch operations it
dispatches (each one is roughly one kernel launch on a GPU: the count is what CUDA launch overhead scales with).
Counted with a dispatch hook, so it's exact and the same on any device. Built on experiments/common.py's decode
inputs: every sequence has `context` tokens cached.

--mode picks how the step runs (several at once are fine):
    eager     model(...) as the engine runs it today: Python dispatches ~3,000 kernels one by one
    compile   torch.compile(mode="reduce-overhead"): Inductor fuses what it can, then records the step as a CUDA
              graph and replays it with one launch. Off CUDA: backend="aot_eager", a tracing check only
    graph     torch.cuda.CUDAGraph by hand, no compiler: capture one step, replay it. The same kernels as eager,
              launched as one graph, so (eager - graph) is the launch overhead alone. CUDA only
--int8 swaps every decoder Linear for engine/quant.py's Int8Linear first.

Why a decode step can be captured at all: with every sequence decoding, the step has no CPU work that depends on
the data (no .item(), no Python branch on tensor values), and the shapes are fixed for a given batch and context.
A graph replays the recorded kernels on the same memory addresses, so the inputs must stay in the same tensors:
here they do, because the same inputs are reused for every call.

Usage:
    uv run python experiments/decode_speed.py                                   # M1: 0.6B fp32 on the CPU
    uv run python experiments/decode_speed.py --model Qwen3-8B --mode eager compile graph
    uv run python experiments/decode_speed.py --model Qwen3-8B --int8 --mode eager compile
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.model import load                                                       # noqa: E402
from engine.quant import quantize_model, weight_bytes                               # noqa: E402
from experiments.common import DTYPES, ROOT, decode_inputs, default_device, timed   # noqa: E402


class CountOps(TorchDispatchMode):
    """Counts every operation that reaches PyTorch's dispatcher (views included, so a slight overcount)."""

    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[func.overloadpacket.__name__] += 1
        return func(*args, **(kwargs or {}))


def graphed(model, tokens, positions, cache, meta):
    """Capture one decode step as a CUDA graph; return a function that replays it."""
    stream = torch.cuda.Stream()                   # warm up on a side stream, as the CUDA graph docs require:
    stream.wait_stream(torch.cuda.current_stream())   # lazy init and allocator growth must not be captured
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(tokens, positions, cache, meta)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model(tokens, positions, cache, meta)
    return graph.replay


def make_step(mode, model, tokens, positions, cache, meta, cuda):
    if mode == "eager":
        return lambda: model(tokens, positions, cache, meta)
    if mode == "graph":
        return graphed(model, tokens, positions, cache, meta)
    # compile: the KV cache is written in place every step. Marking it static tells the CUDA-graph wrapper the
    # tensor never moves, so a mutated input doesn't make it skip the graph.
    # (KVCache keeps one tensor per layer: a slice of one shared tensor made compile copy the whole cache, see there)
    for t in cache.tensors():
        torch._dynamo.mark_static_address(t)
    # Off CUDA (the M1 has no C++ compiler for Inductor's CPU code) aot_eager still checks the hard part: that
    # Dynamo traces the whole step, in-place cache writes included, without graph breaks. No speedup expected.
    compiled = torch.compile(model, mode="reduce-overhead") if cuda else torch.compile(model, backend="aot_eager")
    step = lambda: compiled(tokens, positions, cache, meta)                                   # noqa: E731
    for _ in range(3):                             # compile, then record the graph (first calls after compiling)
        step()
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 8, 32])
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--mode", nargs="+", default=["eager"], choices=["eager", "compile", "graph"])
    ap.add_argument("--int8", action="store_true", help="int8 weights (engine/quant.py) in every decoder Linear")
    ap.add_argument("--top", type=int, default=0, help="also print the N most frequent ops at the largest batch")
    args = ap.parse_args()
    cuda = args.device.startswith("cuda")
    if not cuda and "graph" in args.mode:
        sys.exit("--mode graph needs CUDA")
    dtype = DTYPES[args.dtype or ("bf16" if cuda else "fp32")]
    model = load(ROOT / "weights" / args.model, dtype, args.device)
    if args.int8:
        quantize_model(model)
    weights = f"int8 + {dtype}" if args.int8 else str(dtype)
    print(f"{args.model} {weights} on {args.device}, decode with {args.context} tokens of context")
    print(f"weights: {weight_bytes(model) / 1e9:.2f} GB" +
          (f", GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB" if cuda else "") + "\n")
    print("| Mode | Batch | Step time | tok/s | Ops per step (eager) / checks (compile) |")
    print("|---|---|---|---|---|")
    counter = None
    for mode in args.mode:
        for b in args.batch:
            torch._dynamo.reset()                  # each (mode, batch) compiles and captures from scratch
            tokens, positions, cache, meta = decode_inputs(model, b, args.context)
            with torch.no_grad():
                step = make_step(mode, model, tokens, positions, cache, meta, cuda)
                seconds = timed(step, args.device, warmup=3, repeat=20)
                ops = "–"
                if mode == "eager":
                    with CountOps() as counter:
                        step()
                    ops = f"{sum(counter.ops.values()):,}"
                elif mode.startswith("compile"):            # both must be 0, or the step isn't one graph
                    from torch._dynamo.utils import counters
                    ops = (f"graph breaks {sum(counters['graph_break'].values())}, "
                           f"cudagraph skips {counters['inductor']['cudagraph_skips']}")
            print(f"| {mode} | {b} | {seconds * 1e3:.2f} ms | {b / seconds:,.0f} | {ops} |", flush=True)
            del step, cache
    if cuda:
        print(f"\npeak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    if args.top and counter is not None:
        print(f"\nmost frequent ops (last eager run):")
        for name, count in counter.ops.most_common(args.top):
            print(f"  {name:28} {count:7,}")


if __name__ == "__main__":
    main()
