"""Day 9's first check: does your engine match Hugging Face transformers on this device, at this size?

On the M1, tests/test_model.py demands bit-identical bf16 logits. On a GPU that's not expected: the matmul
kernels pick tiling and summation orders by shape, so the same math rounds differently in the last bits. The
check here is with a tolerance, plus the two things that matter in practice:
    1. logits: max |difference| and whether the top-1 token agrees at every position of each prompt
    2. generation: your Engine (paged cache, continuous batching, greedy) against HF's generate(), token by token.
       Greedy outputs can split after a near-tie in the logits; a split late in the output is rounding, not a bug.

Usage:
    uv run python experiments/check_hf.py --model Qwen3-8B          # on the GPU
    uv run python experiments/check_hf.py                           # M1, 0.6B in fp32
"""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.engine import Engine                                        # noqa: E402
from engine.model import load                                           # noqa: E402
from experiments.common import DTYPES, ROOT, default_device             # noqa: E402

PROMPTS = ["The key idea behind paged attention is",
           "def fibonacci(n):",
           "In 1969, the first humans to walk on the Moon were",
           "The three primary colors are"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default=None, choices=DTYPES, help="default: bf16 on cuda, fp32 elsewhere")
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args()
    dtype = DTYPES[args.dtype or ("bf16" if args.device.startswith("cuda") else "fp32")]
    path = ROOT / "weights" / args.model
    tok = AutoTokenizer.from_pretrained(path)
    prompts = [tok(p).input_ids for p in PROMPTS]

    ours = load(path, dtype, args.device)
    theirs = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
    theirs = theirs.to(args.device).eval()
    print(f"{args.model} {dtype} on {args.device}\n")

    print("1. Logits, each prompt alone (no cache)")
    with torch.no_grad():
        for text, ids in zip(PROMPTS, prompts):
            t = torch.tensor(ids, device=args.device)
            a = ours(t, torch.arange(len(ids), device=args.device)).float()
            b = theirs(t[None]).logits[0].float()
            agree = (a.argmax(-1) == b.argmax(-1)).float().mean()
            print(f"   max |diff| {(a - b).abs().max():8.4f}   top-1 agrees at {agree:5.0%} of positions   {text!r}")

    print(f"\n2. Greedy generation, {args.max_tokens} tokens: Engine (all prompts batched) vs HF generate (one at a time)")
    engine = Engine(ours, num_blocks=len(prompts) * 8, block_size=16)
    outputs = engine.generate(prompts, args.max_tokens)
    with torch.no_grad():
        for text, ids, out in zip(PROMPTS, prompts, outputs):
            ref = theirs.generate(torch.tensor([ids], device=args.device), max_new_tokens=args.max_tokens,
                                  do_sample=False)[0, len(ids):].tolist()
            same = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), len(out))
            status = "identical" if same == len(out) else f"first difference at token {same}"
            print(f"   {status:32} {text!r}\n      ours: {tok.decode(out)!r}")
            if same < len(out):
                print(f"      hf:   {tok.decode(ref)!r}")


if __name__ == "__main__":
    main()
