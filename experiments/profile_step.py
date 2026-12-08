"""A1 profiling: one decode step of your engine under torch.profiler.

Prints:
    - the top 10 operations by GPU time (CPU time when there's no GPU)
    - per step: wall time, GPU busy time (the sum of kernel times), GPU idle time (wall - busy), and the number of
      kernel launches. Idle time is the GPU waiting for Python to launch the next kernel: launch overhead.
And saves a trace to traces/ (gitignored): open it at https://ui.perfetto.dev to see the gaps between kernels.

What to expect: the per-sequence attention loop in engine/model.py launches about 10 small kernels per sequence
per layer, so at batch 64 on 36 layers that's tens of thousands of launches per step, each costing a few
microseconds of CPU time. The matmuls are few and large. CUDA graphs and a paged-attention kernel (A3) are the fixes.

Usage:
    uv run python experiments/profile_step.py --model Qwen3-8B --batch 8          # on the GPU (Day 9)
    uv run python experiments/profile_step.py --batch 4 --context 256             # M1 smoke test with 0.6B
    uv run python experiments/profile_step.py --model Qwen3-8B --batch 63 --prefill 512   # a mixed step (Day 19)
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.model import load                                                  # noqa: E402
from experiments.common import DTYPES, ROOT, decode_inputs, default_device, sync, timed   # noqa: E402

LAUNCHES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--prefill", type=int, default=0, help="also prefill one sequence of this many tokens in the step")
    ap.add_argument("--steps", type=int, default=3, help="steps profiled, after 3 warm-up steps")
    args = ap.parse_args()
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]
    gpu = args.device.startswith("cuda")

    model = load(ROOT / "weights" / args.model, dtype, args.device)
    tokens, positions, cache, meta = decode_inputs(model, args.batch, args.context, prefill=args.prefill)
    step = torch.no_grad()(lambda: model(tokens, positions, cache, meta))
    untraced = timed(step, args.device, warmup=3, repeat=5)     # the profiler adds overhead: time it bare first

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if gpu else [])
    with profile(activities=activities, record_shapes=True) as prof:
        start = time.perf_counter()
        for _ in range(args.steps):
            with record_function("decode_step"):
                step()
        sync(args.device)
        wall = (time.perf_counter() - start) / args.steps

    mixed = f" + one {args.prefill}-token prefill" if args.prefill else ""
    print(f"{args.model} {dtype} on {torch.cuda.get_device_name() if gpu else args.device}: decode, batch "
          f"{args.batch}, context {args.context}{mixed}, {args.steps} steps profiled\n")
    events = prof.key_averages()
    sort = "self_cuda_time_total" if gpu else "self_cpu_time_total"
    print(events.table(sort_by=sort, row_limit=10, max_name_column_width=50))

    print(f"wall time per step       {untraced * 1e3:8.2f} ms without the profiler, {wall * 1e3:.2f} ms with it")
    if gpu:
        # kernel rows only: the "decode_step" annotation also reports device time (whole steps), so leave it out
        kernels = [e for e in events if e.device_type == DeviceType.CUDA and e.key != "decode_step"]
        busy = sum(e.self_device_time_total for e in kernels) / args.steps / 1e6       # microseconds -> seconds
        launches = sum(e.count for e in events if e.key in LAUNCHES) / args.steps
        print(f"GPU busy (kernel time)   {busy * 1e3:8.2f} ms  ({busy / wall:.0%} of wall)")
        print(f"GPU idle                 {(wall - busy) * 1e3:8.2f} ms  (waiting on Python and kernel launches)")
        print(f"kernel launches per step {launches:8.0f}  ({(wall - busy) / max(launches, 1) * 1e6:.1f} us idle each)")
    else:
        print("(no GPU: the table shows CPU time; GPU busy/idle and launch counts are measured on cuda only)")

    trace = ROOT / "traces" / f"decode-{args.model}-b{args.batch}-c{args.context}-p{args.prefill}-{args.device}.json"
    trace.parent.mkdir(exist_ok=True)
    prof.export_chrome_trace(str(trace))
    print(f"trace: {trace.relative_to(ROOT)} (open at https://ui.perfetto.dev)")


if __name__ == "__main__":
    main()
