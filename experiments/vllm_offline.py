"""Day 24: vLLM offline on Qwen3-8B. Quantization (bf16 vs FP8 vs AWQ int4) and EAGLE-3 speculative decoding.

Runs in vLLM's own venv (scripts/session3.sh), so it imports nothing from engine/. One model load per call does:
    1. perplexity on WikiText-2 test: the same 16k tokens in windows of 1,024 as experiments/quant_quality.py,
       read from vLLM's prompt logprobs (skipped with --no-ppl, and always with speculative decoding)
    2. decode speed at fixed batch sizes: B chat requests submitted at once (a summary of a WikiText paragraph,
       thinking off, greedy, at most 256 new tokens), so the batch is B for the whole run. Reports output tok/s for
       the batch and per sequence. Prefill is in the time too: under 1% at batch 1, but at batch 128 (~38k prompt
       tokens, compute-bound) roughly a quarter of it
    3. with --speculative: EAGLE's acceptance from vLLM's counters. Mean acceptance length = 1 + accepted / drafts:
       tokens produced per target-model forward pass, the number speculative decoding's speedup is built on

Weight memory is in vLLM's log ("Model loading took X GiB"); scripts/session3.sh greps it.

Usage (on the pod):
    $VLLM_VENV/bin/python experiments/vllm_offline.py --name bf16 --model weights/Qwen3-8B
    $VLLM_VENV/bin/python experiments/vllm_offline.py --name fp8 --model weights/Qwen3-8B --quantization fp8
    $VLLM_VENV/bin/python experiments/vllm_offline.py --name awq --model Qwen/Qwen3-8B-AWQ
    $VLLM_VENV/bin/python experiments/vllm_offline.py --name eagle3 --model weights/Qwen3-8B --no-ppl \
        --speculative '{"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3}'
"""
import argparse
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
TEXT = ROOT / "data" / "wikitext2-test.txt"           # written by experiments/quant_quality.py on the M1


def paragraphs(n, min_chars=600, max_chars=1500):
    """n WikiText paragraphs of a moderate length, in order; reused cyclically if there are fewer."""
    found = [p.strip() for p in TEXT.read_text().split("\n") if min_chars <= len(p.strip()) <= max_chars]
    return [found[i % len(found)] for i in range(n)]


def spec_counters(llm):
    """vLLM's cumulative speculative-decoding counters, by name (empty without speculative decoding)."""
    try:
        return {m.name: m.value for m in llm.get_metrics()      # skips the per-position Vector, which has .values
                if m.name.startswith("vllm:spec_decode_num") and hasattr(m, "value")}
    except Exception as e:                              # the metrics API has moved between versions
        print(f"(no metrics: {e})")
        return {}


def perplexity(llm, tokenizer, tokens, window):
    from vllm import SamplingParams

    ids = tokenizer(TEXT.read_text()).input_ids[:tokens]
    windows = [ids[i:i + window] for i in range(0, len(ids), window)]
    params = SamplingParams(max_tokens=1, prompt_logprobs=1)
    outs = llm.generate([{"prompt_token_ids": w} for w in windows], params)
    nll, scored = 0.0, 0
    for w, out in zip(windows, outs):
        for token, logprobs in zip(w[1:], out.prompt_logprobs[1:]):    # position 0 has nothing before it
            nll -= logprobs[token].logprob
            scored += 1
    return math.exp(nll / scored), scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True, help="a local folder or a Hugging Face repo id")
    ap.add_argument("--quantization", default=None, help='e.g. "fp8" (weights and activations, from bf16 on load)')
    ap.add_argument("--speculative", default=None, help="speculative_config as JSON")
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 8, 32, 128])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--ppl-tokens", type=int, default=16384)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "session3"))
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    spec = json.loads(args.speculative) if args.speculative else None
    llm = LLM(model=args.model, quantization=args.quantization, speculative_config=spec, max_model_len=4096,
              max_num_seqs=max(args.batch), enable_prefix_caching=False, seed=0, disable_log_stats=False)
    tokenizer = llm.get_tokenizer()
    row = {"name": args.name, "model": args.model, "quantization": args.quantization, "speculative": spec}

    if not args.no_ppl and spec is None:
        start = time.perf_counter()
        row["perplexity"], row["ppl_tokens"] = perplexity(llm, tokenizer, args.ppl_tokens, args.window)
        print(f"{args.name}: perplexity {row['perplexity']:.3f} on {row['ppl_tokens']} tokens "
              f"({time.perf_counter() - start:.0f} s)", flush=True)

    params = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    prompts = [[{"role": "user", "content": f"Summarize this paragraph in a few sentences:\n\n{p}"}]
               for p in paragraphs(max(args.batch))]
    llm.chat(prompts[:2], params, chat_template_kwargs={"enable_thinking": False})        # warm-up
    row["speed"] = []
    print(f"\n| {args.name} | Batch | Output tokens | Time | tok/s (batch) | tok/s per sequence | Acceptance length |")
    print("|---|---|---|---|---|---|---|")
    for b in args.batch:
        before = spec_counters(llm)
        start = time.perf_counter()
        outs = llm.chat(prompts[:b], params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        seconds = time.perf_counter() - start
        after = spec_counters(llm)
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        r = {"batch": b, "output_tokens": n, "seconds": seconds, "tok_s": n / seconds, "tok_s_per_seq": n / seconds / b}
        drafts = after.get("vllm:spec_decode_num_drafts", 0) - before.get("vllm:spec_decode_num_drafts", 0)
        if drafts:
            accepted = (after["vllm:spec_decode_num_accepted_tokens"]
                        - before.get("vllm:spec_decode_num_accepted_tokens", 0))
            r["acceptance_length"] = 1 + accepted / drafts
        row["speed"].append(r)
        acc = f"{r['acceptance_length']:.2f}" if "acceptance_length" in r else "–"
        print(f"| {args.name} | {b} | {n:,} | {seconds:.1f} s | {r['tok_s']:,.0f} | {r['tok_s_per_seq']:.1f} | {acc} |",
              flush=True)
    row["sample_output"] = outs[0].outputs[0].text[:500]           # to eyeball that the output is sensible

    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path(args.out, f"vllm-{args.name}.json").write_text(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
