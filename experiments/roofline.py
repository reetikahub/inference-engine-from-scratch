"""A1 roofline sweep: time prefill and decode forward passes, for your engine and for Hugging Face transformers.

    prefill   one prompt of each length, empty cache
    decode    one step for a batch of sequences, each with `context` tokens already cached

For each point it prints the time, the achieved FLOP/s and bytes/s from the Day 6 formulas (experiments/common.py),
and the arithmetic intensity. Given the GPU's peaks, it also prints MFU (achieved FLOP/s / peak) and MBU
(achieved bytes/s / peak bandwidth). Raw results go to results/raw/ as JSON, for the Day 10 plot.

Only the forward pass is timed: no scheduler, no sampling. The engine's decode inputs are built directly
(experiments/common.py), and Hugging Face's cache is filled with zeros the same way, so no prefill is needed.

Usage:
    uv run python experiments/roofline.py --model Qwen3-8B                         # the GPU sweep (Day 9)
    uv run python experiments/roofline.py --quick                                  # M1 smoke test with 0.6B
    uv run python experiments/roofline.py --model Qwen3-8B --impl engine --batch 1 8 16 32 64 128
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.model import load                                                          # noqa: E402
from experiments.common import (DTYPES, ROOT, Cost, decode_inputs, default_device,     # noqa: E402
                                prefill_inputs, sync, timed)

PEAKS = {"H100": (989e12, 3.35e12), "A100": (312e12, 2.0e12)}     # dense bf16 FLOP/s, HBM bytes/s (SXM)


def engine_runner(model):
    # no_grad must wrap the timed call itself, not the function that builds it: otherwise every forward pass
    # records a backward graph and keeps all activations alive (81 GB at prefill 4096 on the first GPU run)
    def prefill(length):
        tokens, positions, cache, meta = prefill_inputs(model, length)
        return torch.no_grad()(lambda: model(tokens, positions, cache, meta))

    def decode(batch, context):
        tokens, positions, cache, meta = decode_inputs(model, batch, context)
        return torch.no_grad()(lambda: model(tokens, positions, cache, meta))

    return prefill, decode


def hf_runner(hf):
    from transformers import DynamicCache
    cfg, device, dtype = hf.config, hf.device, hf.dtype

    def prefill(length):
        ids = torch.randint(1000, 100_000, (1, length), device=device)
        return torch.no_grad()(lambda: hf(ids, use_cache=True))    # all logits, as the engine computes them

    def decode(batch, context):
        cache = DynamicCache(config=cfg)
        shape = (batch, cfg.num_key_value_heads, context, cfg.head_dim)
        for layer in range(cfg.num_hidden_layers):
            cache.update(torch.zeros(shape, dtype=dtype, device=device),
                         torch.zeros(shape, dtype=dtype, device=device), layer)
        ids = torch.randint(1000, 100_000, (batch, 1), device=device)
        pos = torch.full((batch, 1), context, device=device)

        @torch.no_grad()
        def step():
            hf(ids, position_ids=pos, past_key_values=cache, use_cache=True)
            cache.crop(-1)                          # drop the token just appended, so every call is the same
        return step

    return prefill, decode


def measure(name, run, cost, args, peaks):
    prefill, decode = run
    points = [("prefill", n, 1, cost.prefill(n), prefill, (n,)) for n in args.prompt] + \
             [("decode", args.context, b, cost.decode(b, args.context), decode, (b, args.context))
              for b in args.batch]
    rows = []
    for phase, length, batch, (flops, nbytes), make, make_args in points:
        try:
            seconds = timed(make(*make_args), args.device, args.warmup, args.repeat)
        except torch.OutOfMemoryError as e:
            held = torch.cuda.memory_allocated() / 1e9 if args.device.startswith("cuda") else 0
            print(f"{name:>8} {phase:>7} len {length:5} batch {batch:3}: out of memory ({held:.1f} GB allocated) "
                  f"{str(e).splitlines()[0][:160]}")
            del e
            gc.collect(); torch.cuda.empty_cache()
            continue
        row = dict(impl=name, phase=phase, length=length, batch=batch, seconds=seconds, flops=flops, bytes=nbytes,
                   tflops=flops / seconds / 1e12, gbs=nbytes / seconds / 1e9, intensity=flops / nbytes,
                   tok_s=(length if phase == "prefill" else batch) / seconds)
        extra = ""
        if peaks:
            row["mfu"], row["mbu"] = row["tflops"] * 1e12 / peaks[0], row["gbs"] * 1e9 / peaks[1]
            extra = f"  MFU {row['mfu']:6.1%}  MBU {row['mbu']:6.1%}"
        print(f"{name:>8} {phase:>7} len {length:5} batch {batch:3}: {seconds * 1e3:8.2f} ms  "
              f"{row['tflops']:7.2f} TFLOP/s  {row['gbs']:7.1f} GB/s  intensity {row['intensity']:6.1f}  "
              f"{row['tok_s']:9.0f} tok/s{extra}")
        rows.append(row)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()                # each point's cache is freed before the next is allocated
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B", help="a folder in weights/")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--impl", nargs="+", default=["engine", "hf"], choices=["engine", "hf"])
    ap.add_argument("--prompt", nargs="+", type=int, default=[512, 4096])
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 8, 64])
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--hf-attn", default="sdpa", help="transformers attn_implementation: sdpa or eager")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="small sizes for the M1: prompts 128/256, batch 1/4, context 256")
    args = ap.parse_args()
    if args.quick:
        args.prompt, args.batch, args.context, args.repeat = [128, 256], [1, 4], 256, 3
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]

    gpu = torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device
    peaks = next((p for key, p in PEAKS.items() if key in gpu), None)
    print(f"{args.model} {dtype} on {gpu}" + (f" (peaks {peaks[0] / 1e12:.0f} TFLOP/s, {peaks[1] / 1e12:.2f} TB/s)"
                                             if peaks else ""))
    path = ROOT / "weights" / args.model
    cost = Cost.from_pretrained(path, dtype)        # same shapes for both implementations
    print(f"matmul weights {cost.weight_bytes / 1e9:.2f} GB, KV cache {cost.kv_per_token:,} B per token")
    rows = []
    for name in args.impl:
        if name == "engine":
            model = load(path, dtype, args.device)
            rows += measure(name, engine_runner(model), cost, args, peaks)
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=args.hf_attn)
            model = model.to(args.device).eval()
            rows += measure(f"hf-{args.hf_attn}", hf_runner(model), cost, args, peaks)
        del model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        sync(args.device)

    out = ROOT / "results" / "raw" / f"roofline-{gpu.replace(' ', '_')}-{args.model}-{dtype}.json".replace("torch.", "")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(gpu=gpu, model=args.model, dtype=str(dtype), peaks=peaks, args=vars(args),
                                   rows=rows), indent=1))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
