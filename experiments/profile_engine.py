"""Where does a step of the serving engine spend its time? torch.profiler on the real engine, under steady load.

experiments/profile_step.py profiles one bare model forward on synthetic inputs. This profiles Engine.step() as the
server runs it: scheduling, packing the inputs, the graphed and eager forwards, sampling, postprocess. The load is
held steady: whenever fewer than --concurrency requests are in flight, new ones are added (ShareGPT-like lengths, the
sweep's workload), so the steps are the usual mix of pure decodes and decodes plus a newcomer's prefill chunks.

Two parts:
    1. Step times, no profiler: --timed-steps steps, each timed and labelled by kind (graphed, split, eager), with
       its batch size and prefill tokens. The table gives each kind's share of the steps and of the time.
    2. Profiler: --steps steps under torch.profiler. Each phase of step() is labelled (record_function), so the
       table shows CPU time per phase per step; the GPU side gives kernel busy time, idle time and launches per
       step. Idle = the GPU waiting on Python. Saves a trace for https://ui.perfetto.dev.

--nvtx also marks the phases as NVTX ranges, for Nsight Systems later:
    nsys profile -t cuda,nvtx -o traces/engine uv run python experiments/profile_engine.py --nvtx --steps 0

Usage:
    uv run python experiments/profile_engine.py --model Qwen3-8B --max-num-seqs 256 --concurrency 256   # GPU
    uv run python experiments/profile_engine.py --model Qwen3-8B ... --no-split-mixed     # mixed steps eager
    uv run python experiments/profile_engine.py --quick                                   # M1 dry run, 0.6B
"""
import argparse
import contextlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.bench import make_workload                                        # noqa: E402
from engine.engine import Engine                                              # noqa: E402
import engine.model as model_module                                           # noqa: E402
from engine.model import load                                                 # noqa: E402
from experiments.common import DTYPES, ROOT, default_device, sync             # noqa: E402
from experiments import ladder                                                # noqa: E402

LAUNCHES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx", "cudaGraphLaunch")
# (object attribute holder, method name, label): each becomes a labelled range in the profile
PHASES = [("scheduler", "schedule", "schedule"), ("engine", "_pack", "pack"),
          ("engine", "_decode_forward", "decode_forward (graph)"), ("engine", "_eager_forward", "eager_forward"),
          ("scheduler", "postprocess", "postprocess")]


def label_phases(engine, nvtx):
    """Wrap each phase in record_function (and an NVTX range with --nvtx). Wrapping instance attributes leaves the
    engine's code untouched; record_function costs about a microsecond when no profiler is running."""
    owners = {"engine": engine, "scheduler": engine.scheduler}
    for owner, name, label in PHASES:
        obj = owners[owner]
        fn = getattr(obj, name)

        def wrapped(*args, _fn=fn, _label=label, **kwargs):
            with record_function(_label), (torch.cuda.nvtx.range(_label) if nvtx else contextlib.nullcontext()):
                return _fn(*args, **kwargs)
        setattr(obj, name, wrapped)


class Load:
    """Keeps `concurrency` requests in flight, drawing from an endless ShareGPT-like workload."""

    def __init__(self, engine, concurrency, prompt_mean, output_mean, max_len, seed=0):
        self.engine, self.concurrency = engine, concurrency
        self.args = (prompt_mean, output_mean, seed, 0.8, max_len)
        self.pool, self.in_flight = [], 0

    def top_up(self):
        while self.in_flight < self.concurrency:
            if not self.pool:
                prompt_mean, output_mean, seed, sigma, max_len = self.args
                self.pool = make_workload(1000, prompt_mean, output_mean, seed, sigma, max_len)
                self.args = (prompt_mean, output_mean, seed + 1, sigma, max_len)
            prompt, max_tokens = self.pool.pop()
            self.engine.add_request(prompt, max_tokens, ignore_eos=True)
            self.in_flight += 1

    def step(self):
        """One engine step with the load topped up first. Returns (kind, batch size)."""
        self.top_up()
        before = Counter(self.engine.step_kinds)
        finished = self.engine.step()
        self.in_flight -= len(finished)
        kind = next(iter(self.engine.step_kinds - before), "empty")
        return kind, self.engine.last_batch_size


def run_timed(load, steps, device):
    """Part 1: time each step without the profiler. Returns rows of (kind, batch, prefill_tokens, seconds)."""
    rows = []
    schedule = load.engine.scheduler.schedule
    last = {}

    def spy():                          # remember how many prefill tokens the step scheduled
        batch = schedule()
        last["prefill"] = sum(seq.num_scheduled for seq, _ in batch if seq.num_scheduled > 1)
        return batch
    load.engine.scheduler.schedule = spy
    for _ in range(steps):
        sync(device)
        start = time.perf_counter()
        kind, batch = load.step()
        sync(device)
        rows.append((kind, batch, last.get("prefill", 0), time.perf_counter() - start))
    load.engine.scheduler.schedule = schedule
    return rows


def summarize_timed(rows):
    total = sum(r[3] for r in rows)
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r[0]].append(r)
    print(f"{'kind':8} {'steps':>6} {'share':>6} {'time share':>10} {'mean ms':>8} {'p50 ms':>7} {'p90 ms':>7} "
          f"{'mean batch':>10} {'mean prefill tok':>16}")
    summary = {}
    for kind, rs in sorted(by_kind.items()):
        ms = sorted(r[3] * 1e3 for r in rs)
        s = {"steps": len(rs), "time_s": sum(r[3] for r in rs), "mean_ms": statistics.mean(ms),
             "p50_ms": ms[len(ms) // 2], "p90_ms": ms[int(len(ms) * 0.9)],
             "mean_batch": statistics.mean(r[1] for r in rs), "mean_prefill": statistics.mean(r[2] for r in rs)}
        summary[kind] = s
        print(f"{kind:8} {s['steps']:6d} {s['steps'] / len(rows):6.0%} {s['time_s'] / total:10.0%} "
              f"{s['mean_ms']:8.1f} {s['p50_ms']:7.1f} {s['p90_ms']:7.1f} {s['mean_batch']:10.1f} "
              f"{s['mean_prefill']:16.0f}")
    decoded = sum(r[1] for r in rows)       # one token per sequence per step (a prefill's last chunk included)
    print(f"{len(rows)} steps in {total:.1f} s: {len(rows) / total:.1f} steps/s, ~{decoded / total:.0f} tok/s")
    pure = [r for r in rows if r[2] == 0]   # steps with no prefill tokens: pure decode, whatever path ran them
    overall = {"steps": len(rows), "time_s": total, "tok_s": decoded / total,
               "decode_ms": statistics.mean(r[3] for r in pure) * 1e3 if pure else None,
               "decode_batch": statistics.mean(r[1] for r in pure) if pure else None}
    if pure:
        print(f"pure-decode steps: {len(pure)}, mean {overall['decode_ms']:.1f} ms at mean batch "
              f"{overall['decode_batch']:.0f}")
    return summary, overall


def run_profiled(load, steps, device, gpu, trace):
    """Part 2: `steps` steps under torch.profiler. Prints the phase table and GPU busy/idle; saves the trace."""
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if gpu else [])
    kinds = Counter()
    with profile(activities=activities) as prof:
        sync(device)
        start = time.perf_counter()
        for _ in range(steps):
            with record_function("step"):
                kinds[load.step()[0]] += 1
        sync(device)
        wall = (time.perf_counter() - start) / steps
    events = prof.key_averages()
    labels = ["step"] + [label for _, _, label in PHASES]
    print(f"{steps} steps profiled: {dict(kinds)}")
    print(f"{'phase':24} {'calls/step':>10} {'CPU ms/step':>12}")
    phases = {}
    for e in events:
        if e.key in labels:
            phases[e.key] = e.cpu_time_total / steps / 1e3
            print(f"{e.key:24} {e.count / steps:10.2f} {phases[e.key]:12.2f}")
    out = {"wall_ms": wall * 1e3, "kinds": dict(kinds), "phases_cpu_ms": phases}
    print(f"wall per step            {wall * 1e3:8.2f} ms (with the profiler on)")
    if gpu:
        kernels = [e for e in events if e.device_type == DeviceType.CUDA and e.key not in labels]
        busy = sum(e.self_device_time_total for e in kernels) / steps / 1e6
        launches = sum(e.count for e in events if e.key in LAUNCHES) / steps
        out.update(gpu_busy_ms=busy * 1e3, launches=launches)
        print(f"GPU busy (kernel time)   {busy * 1e3:8.2f} ms  ({busy / wall:.0%} of wall)")
        print(f"GPU idle                 {(wall - busy) * 1e3:8.2f} ms  (waiting on Python, launches, syncs)")
        print(f"launches per step        {launches:8.0f}  (a graph replay counts as one)")
        print(events.table(sort_by="self_cuda_time_total", row_limit=15, max_name_column_width=60))
    else:
        print(events.table(sort_by="self_cpu_time_total", row_limit=15, max_name_column_width=60))
    trace.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace))
    print(f"trace: {trace} (open at https://ui.perfetto.dev)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-8B")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--num-blocks", type=int, default=20000)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-tokens", type=int, default=2048)
    ap.add_argument("--max-blocks-per-seq", type=int, default=128)
    ap.add_argument("--no-split-mixed", action="store_true")
    ap.add_argument("--prefill-attention", default="sdpa", choices=["sdpa", "attend"],
                    help="prefill attention per chunk: one SDPA call (default), or the HF-style attend (blog ladder)")
    ap.add_argument("--decode-attention", default="auto", choices=["auto", "loop", "gather", "online", "triton", "triton2"],
                    help="decode attention: auto (Triton v2 on CUDA, else the gather), the gather, part A in PyTorch, Triton v1 or v2")
    ap.add_argument("--concurrency", type=int, default=256, help="requests kept in flight")
    ap.add_argument("--prompt-mean", type=int, default=512)
    ap.add_argument("--output-mean", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--settle-steps", type=int, default=300, help="steps run first, so the batch reaches steady state")
    ap.add_argument("--timed-steps", type=int, default=500)
    ap.add_argument("--steps", type=int, default=20, help="steps under the profiler (0: skip it)")
    ap.add_argument("--nvtx", action="store_true", help="also mark the phases as NVTX ranges (Nsight Systems)")
    ap.add_argument("--quick", action="store_true", help="M1 dry run: 0.6B, small engine, few steps")
    ap.add_argument("--rung", default=None, help="a rung of experiments/ladder.py: overrides the attention, "
                    "split and compile settings (and max-num-seqs for the naive rung)")
    ap.add_argument("--name", default=None, help="name of the trace and JSON (default: from the settings)")
    ap.add_argument("--out", default=None, help="folder for the JSON summary and the trace (default traces/)")
    args = ap.parse_args()
    if args.quick:
        args.model, args.num_blocks, args.max_num_seqs = "Qwen3-0.6B", 512, 8
        args.max_num_tokens = 64 if args.max_num_tokens == 2048 else args.max_num_tokens   # keep an explicit one
        args.max_blocks_per_seq, args.concurrency, args.prompt_mean, args.output_mean, args.max_len = 8, 8, 32, 8, 64
        args.settle_steps, args.timed_steps, args.steps = 10, 20, 3

    model_module.DECODE_ATTENTION = args.decode_attention
    model_module.PREFILL_SDPA = args.prefill_attention == "sdpa"
    compile_decode = True
    if args.rung:
        rung = ladder.apply(args.rung, max_num_seqs=args.max_num_seqs)     # sets both switches
        args.decode_attention = ladder.RUNGS[args.rung].decode_attention
        args.prefill_attention = ladder.RUNGS[args.rung].prefill_attention
        args.max_num_seqs, compile_decode = rung["max_num_seqs"], rung["compile_decode"]
        args.no_split_mixed = not rung["split_mixed"]
        if args.decode_attention.startswith("triton") and not args.device.startswith("cuda"):
            print(f"(no CUDA: rung {args.rung} runs part A's PyTorch version instead of Triton)")
            args.decode_attention = model_module.DECODE_ATTENTION = "online"
    path = Path(args.model) if Path(args.model).exists() else ROOT / "weights" / args.model
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]
    gpu = args.device.startswith("cuda")
    model = load(path, dtype, args.device)
    engine = Engine(model, args.num_blocks, max_num_seqs=args.max_num_seqs, max_num_tokens=args.max_num_tokens,
                    chunked_prefill=True, compile_decode=compile_decode, max_blocks_per_seq=args.max_blocks_per_seq,
                    split_mixed=not args.no_split_mixed)
    start = time.perf_counter()
    buckets = engine.warmup() if compile_decode else 0
    sync(engine.device)
    print(f"{path.name} {dtype} on {torch.cuda.get_device_name() if gpu else args.device}: max {args.max_num_seqs} "
          f"seqs, {args.max_num_tokens}-token budget, split {'off' if args.no_split_mixed else 'on'}, "
          f"{args.concurrency} in flight; warmup {buckets} buckets in {time.perf_counter() - start:.0f} s", flush=True)

    label_phases(engine, args.nvtx)
    traffic = Load(engine, args.concurrency, args.prompt_mean, args.output_mean, args.max_len)
    for _ in range(args.settle_steps):
        traffic.step()
    print(f"\n== step times, no profiler ({args.timed_steps} steps)")
    timed, overall = summarize_timed(run_timed(traffic, args.timed_steps, args.device))

    name = args.name or (f"rung-{args.rung}" if args.rung else None) or (f"engine-{path.name}-s{args.max_num_seqs}-t{args.max_num_tokens}-"
                         f"{'nosplit' if args.no_split_mixed else 'split'}-{args.decode_attention}")
    out = Path(args.out) if args.out else ROOT / "traces"
    profiled = None
    if args.steps:
        print(f"\n== torch.profiler ({args.steps} steps)")
        profiled = run_profiled(traffic, args.steps, args.device, gpu, out / "traces" / f"{name}.json")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"args": vars(args), "timed": timed, "overall": overall,
                                                  "profiled": profiled},
                                                 indent=2))
    print(f"summary: {out / f'{name}.json'}")


if __name__ == "__main__":
    main()
