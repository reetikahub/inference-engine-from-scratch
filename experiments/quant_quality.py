"""Day 22: how much does weight-only int8 cost in quality? Qwen3-0.6B on WikiText-2 (test split), on the M1.

The checkpoint is stored in bf16, so loading it in fp32 runs exactly the bf16 weights with fp32 arithmetic. That
isolates what Day 22 is about, the weights:
    bf16          the checkpoint's weights, fp32 compute: the reference
    int8          the same weights quantized per channel (engine/quant.py), fp32 compute
    bf16-compute  (--bf16-compute) the checkpoint run with bf16 activations too: the noise floor, i.e. how far
                  ordinary bf16 inference already sits from the reference. Slow on the M1 CPU (~18x fp32)

Reported:
    perplexity                 exp(mean next-token cross-entropy), each window scored on its own (no carry-over)
    KL(bf16 || x), per token   how much the whole next-token distribution moved, in nats
    top-1 agreement            fraction of positions where x picks the same next token as the reference
    weight bytes               the state dict, the tied embedding counted once (fp32 rows hold 4-byte floats)

Usage:
    uv run python experiments/quant_quality.py                        # 16k tokens, a few minutes on the M1
    uv run python experiments/quant_quality.py --bf16-compute --tokens 2048
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.model import load
from engine.quant import quantize_model, weight_bytes

ROOT = Path(__file__).parent.parent
TEXT = ROOT / "data" / "wikitext2-test.txt"


def wikitext2():
    if not TEXT.exists():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet",
                               repo_type="dataset")
        TEXT.parent.mkdir(exist_ok=True)
        TEXT.write_text("".join(pq.read_table(path).column("text").to_pylist()))
    return TEXT.read_text()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen3-0.6B")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tokens", type=int, default=16384)
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--bf16-compute", action="store_true")
    p.add_argument("--out", default=str(ROOT / "results" / "raw" / "day22-quant.json"))
    args = p.parse_args()

    path = ROOT / "weights" / args.model
    tokens = torch.tensor(AutoTokenizer.from_pretrained(path)(wikitext2()).input_ids[: args.tokens])
    windows = tokens.split(args.window)

    models = {"bf16": load(path, torch.float32, args.device),
              "int8": quantize_model(load(path, torch.float32, args.device))}
    if args.bf16_compute:
        models["bf16-compute"] = load(path, torch.bfloat16, args.device)
    nll = {name: 0.0 for name in models}
    kl = {name: 0.0 for name in models}
    agree = {name: 0 for name in models}
    seconds = {name: 0.0 for name in models}
    scored = 0
    for i, window in enumerate(windows):
        window = window.to(args.device)
        positions = torch.arange(len(window), device=args.device)
        logp = {}
        for name, model in models.items():
            start = time.perf_counter()
            with torch.no_grad():
                logits = model(window, positions)[:-1].float()
            seconds[name] += time.perf_counter() - start
            logp[name] = logits.log_softmax(-1)
            nll[name] += F.nll_loss(logp[name], window[1:], reduction="sum").item()
        ref = logp["bf16"]
        for name in models:
            kl[name] += F.kl_div(logp[name], ref, log_target=True, reduction="sum").item()   # KL(ref || name)
            agree[name] += (logp[name].argmax(-1) == ref.argmax(-1)).sum().item()
        scored += len(window) - 1
        print(f"window {i + 1}/{len(windows)}: " +
              ", ".join(f"{n} ppl {math.exp(nll[n] / scored):.3f}" for n in models), flush=True)

    rows = {name: {"perplexity": math.exp(nll[name] / scored),
                   "kl_vs_bf16": kl[name] / scored,
                   "top1_agree_vs_bf16": agree[name] / scored,
                   "weight_bytes": weight_bytes(model),
                   "seconds": seconds[name]}
            for name, model in models.items()}
    print(f"\n{args.model}, WikiText-2 test, {scored} tokens scored in windows of {args.window}, {args.device}\n")
    print(f"{'':12} {'ppl':>8} {'KL vs bf16':>11} {'top-1 = bf16':>13} {'weights':>9} {'time':>7}")
    for name, r in rows.items():
        print(f"{name:12} {r['perplexity']:8.3f} {r['kl_vs_bf16']:11.5f} {100 * r['top1_agree_vs_bf16']:12.2f}% "
              f"{r['weight_bytes'] / 2**20:7.0f}MB {r['seconds']:6.1f}s")
    Path(args.out).write_text(json.dumps({"model": args.model, "tokens": scored, "window": args.window,
                                          "device": args.device, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
