# Results

Every measurement adds a row: the GPU, model, precision, batch or request rate, the predicted value, and the measured value.

## A0: Continuous vs static batching (M1)

| Device | Model | Requests | Batching | Predicted | Total time | Mean latency | Notes |
|---|---|---|---|---|---|---|---|
| M1 CPU | Qwen3-0.6B fp32 | 64 | static | 512 steps, mean batch 16 | 169.5 s | 89.1 s | 497 steps, mean batch 8.3, 24.4 tok/s |
| M1 CPU | Qwen3-0.6B fp32 | 64 | continuous | 272 steps, mean batch 32, ~2× faster | 140.7 s | 71.3 s | 324 steps, mean batch 12.8, 29.4 tok/s |

Continuous batching: 1.20× faster in total, 1.25× lower mean latency; all 64 outputs identical in both modes.
`experiments/simulate.py` reproduces the step counts exactly from the output lengths alone.

- **Steps × mean batch = output tokens** (4,132) in both modes. Static's batch is 8.3, not 16: a request that
  finishes early leaves its place empty until the batch's longest one is done (batch maxima 121, 126, 127, 123).
- **Decode step time vs batch** (measured directly, contexts about 75 tokens, M1 CPU fp32):
  97, 197, 211, 222, 244, 258, 259, 254 ms at batch 1, 2, 3, 4, 6, 8, 12, 16. Linear layers are 70–80% of a step,
  but the step barely grows past batch 4 and not at all past 8: extra sequences are nearly free. The jump from
  batch 1 to 2 is probably the BLAS library switching from a matrix-vector to a matrix-matrix routine (unverified).
- **Why 1.53× fewer steps gave only 1.2–1.26× less time:** with the measured step times, decode is 114 s (static)
  vs 79 s (continuous), only 1.44×, because static's extra steps are its cheap, nearly empty tail steps. Prefill is
  4 s in both. Both runs then take about 40 s longer than this predicts, by a similar amount in both modes, and
  time that's the same in both dilutes the speedup: (118 + 40) / (83 + 40) ≈ 1.28×. The 40 s is unexplained:
  attention over longer contexts (up to about 250 tokens in the run vs 75 in the measurement), or the CPU slowing
  under minutes of load. To check with `torch.profiler` in A1.
- An earlier version of this note fitted "170 ms + 21 ms per sequence" through the two runs' average step times.
  That was wrong: each average mixes full batches with nearly empty tail steps.
- Run to run variation is about 10%: a second run took 157.6 s (static) and 125.4 s (continuous), 1.26×.

## A0: Admission order (simulated, continuous batching, same 64 requests, batch 16)

| Order | Steps | Mean latency (steps) | p90 | Notes |
|---|---|---|---|---|
| Arrival order (FCFS) | 324 | 155 | 266 | what the engine does |
| Shortest output first | 306 | 124 | 280 | best mean latency; long requests wait longest. Needs the output length, unknown in advance |
| Longest output first | 262 | 199 | 259 | best total time (bound: 258); no long tail. Worst mean latency |
| Shortest prompt first | 326 | 154 | 261 | no effect: prompt and output lengths are unrelated in this workload |

## A1: Roofline, H100 SXM, Qwen3-8B bf16

Forward pass only (no scheduler or sampling), median of 5 after 2 warm-ups; decode with 2,048 tokens of context
per sequence. The full Day 9 tables (predictions, MBU, the profiler breakdown) are in `results/raw/README.md`.
Correctness on the GPU: logits identical to transformers, and all four 32-token greedy outputs identical.

**Prefill** (one sequence, so the attention change doesn't touch it; Day 9):

| Prompt | Engine | transformers sdpa | Engine MFU | sdpa MFU |
|---|---|---|---|---|
| 512 | 37.2 ms | 26.6 ms | 21.3% | 29.7% |
| 4096 | 424.6 ms | 141.6 ms | 15.9% | 47.8% |

**Decode**, tok/s (step time). The engine's attention went from a Python loop over sequences (Day 9) to one
batched gather and attention call (`paged_decode_attention`, Day 11); session 2 measures it on the GPU.

| Batch | Engine, loop (Day 9) | Engine, batched (session 2) | Same, re-run host (Day 19) | transformers sdpa (Day 9) |
|---|---|---|---|---|
| 1 | 25 (40.1 ms) | 27 (36.7 ms) | 38 (26.0 ms) | 39 (25.6 ms) |
| 8 | 79 (101.4 ms) | 205 (39.0 ms) | 297 (27.0 ms) | 319 (25.0 ms) |
| 64 | 107 (598.8 ms) | 733 (87.4 ms) | 732 (87.5 ms) | 841 (76.1 ms) |

Same code in the last two engine columns, on two different H100 hosts (EUR-IS-3, then US-MO-1). Batch 1 and 8 are
launch-bound, so they move with the host CPU; batch 64 is GPU-bound and doesn't.

**Engine decode step, profiled** (`torch.profiler`; profiled wall time is about 2x the real one, so use it for
the breakdown only):

| Batch | Attention | Kernel launches | GPU idle | Top ops by GPU time |
|---|---|---|---|---|
| 1 | loop | 3,106 | 83% | `aten::mm` 47%, `copy_` 18% |
| 8 | loop | 6,634 | 82% | `copy_` 40%, `bmm` 19%, `mm` 16% |
| 64 | loop | 34,786 | 83% | `copy_` 50%, `bmm` 25%, `index` 8% |
| 1 | batched | 3,034 | 87% | `aten::mm` 57%, `mul` 11%, `copy_` 6% |
| 8 | batched | 3,106 | 74% | `copy_` 35%, `mm` 31%, `index` 10% |
| 64 | batched | 3,034 | 6% | `copy_` 61%, `index` 16%, `bmm` 9% |
| 63 + one 512-token prefill | split (Day 19) | 3,538 | 29% | `copy_` 54%, `index` 14%, `mm` 12% |

Day 9's finding: the loop engine is launch-bound (the GPU idles 83% of every decode step, at every batch), and
the gather copies (`copy_`) are the largest GPU cost from batch 8 up.

Session 2: batched attention makes launches flat at ~3,000 per step whatever the batch. Batch 1 and 8 are still
launch-bound (74–87% idle: CUDA graphs are the fix); batch 64 is now GPU-bound (6% idle), and 77% of its GPU
time is the block gather (`index`) plus the copies that make the gathered K/V contiguous (`copy_`). A paged
kernel that reads blocks in place (A3) removes both. The mixed step (Day 19 split) costs 107 ms unprofiled:
the batched decode step plus one prefill.

## A1 follow-up: batched decode attention (M1)

`paged_decode_attention` replaces the Python loop over sequences for decode steps: one gather of every sequence's
blocks, one mask from `context_lens`, and GQA by viewing q as (B, kv_heads, group, head_dim) instead of
`repeat_interleave`. Measured with `experiments/decode_speed.py` (ops = operations dispatched per decode step).

| Device | Model | Context | Batch | Ops before | Ops after | tok/s before | tok/s after |
|---|---|---|---|---|---|---|---|
| M1 CPU | Qwen3-0.6B fp32 | 512 | 1 | 3,453 | 3,033 | 5 | 9 |
| M1 CPU | Qwen3-0.6B fp32 | 512 | 8 | 12,245 | 3,033 | 13 | 18 |
| M1 CPU | Qwen3-0.6B fp32 | 512 | 32 | 42,485 | 3,033 | 10 | 29 |
| M1 CPU | Qwen3-0.6B fp32 | 512 | 64 | (not run) | 3,033 | (not run) | 13 |

Ops per step no longer grow with the batch. Batch 64 is probably limited by memory on the 16 GB M1 (a 7.5 GB fp32
KV cache plus 2.4 GB of weights; not confirmed). The GPU gain should be larger: there each op costs about 15 us of
launch time (Day 10). To be measured in the next GPU session.

## A2/A4: GPU session 2, your engine vs vLLM (H100, Qwen3-8B bf16)

Workloads (`scripts/session2.sh`): ShareGPT-like lengths (prompt mean 512, output mean 128, capped at 1024), and
a shared-prefix one (the same 1024-token system prompt, then a question of mean 128 tokens). Random token ids,
`ignore_eos`, Poisson arrivals. Engine ablations at 1 req/s, vLLM ablations at 8 req/s.

### Predictions (written before the session)

1. **Chunked prefill**, engine, budget 2048 with whole prompts vs chunked with budget 512: what happens to p99 ITL
   and to p50 TTFT? Which gets better, which worse, and by roughly how much?
   - Prediction: p99 ITL of chunked with budget 512 is much shorter than budget 2048 with whole prompts. With 512, it can be broken into 2-3 chunks, while scheduling decode steps with running chunked pre-fills of newly admitted sequences. There's no long tail in ITL with chunked prefill, but if we stop decoding to schedule a bigger pre-fill, we expect to see long tails.
   TTFT gets worse with chunking: a prompt now needs 2–3 steps instead of 1.
2. **Prefix caching**, engine, 1024-token shared prefix + ~128-token questions: TTFT with vs without, roughly what
   ratio?
   - Prediction: without shared pre-fix we need to forward pass the whole sequence total 1152 tokens, which may take 1 forward passes. With shared pre-fix we re-use the 1024-token shared prefix, and only need to forward pass the 128-token question. 
   - A 512-token prefill took 37ms, 1152 might take about 90ms. This includes time to attend over the past 1152 tokens. For prefix caching, we do not need to run fwd pass on 1024-token, but we still need to attend over 1152 tokens. 
   TTFT also includes queueing time, predict ~1.5-3x improvement with prefix caching.
3. **Sweep**: the request rate where p99 TTFT passes 1 s, for your engine and for vLLM.
   - Prediction (engine): With BS=64 on H100, we found 107 tok/s. With looping over sequences for attention, we launched 34,768 kernels, and batched attention uses 3000 operations whatever is the batch size. So 11x reduction in attention step, and overall 8-10x drop to roighly 50-80ms. This is equivalent to 856 tok/s / 128 tok/req ~ 6.67 req/s. The prefill step still goes through loops over sequences, so I predict closer to 4 req/s. each prefill = 37ms. With 6.67 req/s, that's 250ms every sec (1/4) so its a large fraction of overall time.
   - Prediction (vLLM): 
   B=64, we measured 841 tok/s for transformers (no vLLM), 
   B=64, assuming memory bound = 6GB (147KB*640 tokens*B) so 22.4/3.35TB/s =  6.7 ms per step (assume 10ms in practice), 
  B=256, assuming memory bound = 24GB (147KB*640 tokens*B) so 41/3.35TB/s =  12.2 ms per step (assume 15ms in practice), Token/s = 256/15ms = 17066 tok/s = 133 req/s
   Prefill = 2*8.2B*512 = 8.4TFLOP which takes about 15ms at 60% MFU. 
  Assume 50 req/s, prefill time = 750ms, decode time for 128 tokens (128*50 tok) = 375ms. So in 1s, we support close to 50 req/s
  x req/s *15ms + (128*x)/17066 = 1s, solve for x (x~44 req/s)
  p99 TTFT passes 1 s at about 70–90% of capacity, so about 35 req/s
  
4. **Gap**: the highest output tok/s each server sustains (the knee of its sweep), vLLM's divided by your engine's;
   and p50 TPOT at a rate both sustain (the same rate gives the same output tok/s while both keep up, so compare
   latency there).
   - Prediction: Knee: vLLM ~35–40 req/s ÷ engine ~4 req/s ≈ 8–10x.
- p50 TPOT at 2–4 req/s:
  - vLLM's batch stays small (about 4 × 1 s ≈ 4), so its TPOT is about 7–8 ms: one weight read plus CUDA graphs. 7-8ms is time taken to read weights + kv cache
  - engine is overhead bound, so ~ 45ms.
  - Ratio ~ 7x

### Results

Two engine runs. **Before** (session 2, `results/raw/session2/`): the engine as of Day 18. **After** (Day 19,
`results/raw/session2b/`), with two fixes:
1. **Split mixed steps** (`b853ea8`). Any step holding a prefill sent every sequence through the per-sequence
   loop. Under traffic that is nearly every step, so the engine ran at Day 9's loop speed. Now decodes take one
   batched call and only the prefills loop.
2. **Greedy sampling on the GPU.** `sample()` ran on the CPU and sorted the whole 152k vocabulary for every row,
   greedy or not: 100–220 ms per step at batch 12, more than the forward pass. Now greedy rows take an `argmax`
   on the device. Found during the re-run, on a host whose 208 visible CPUs (22 actually allotted) made PyTorch
   oversubscribe threads.

The after-run was on a different H100 host. Batch 1 and 8 decode steps were ~30% faster there (A1), so part of
the low-load gain is the host. vLLM was run once, in session 2.

**Engine sweep, before → after** (ShareGPT-like, chunked prefill on, budget 2048):

| Rate | Done/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|
| 1 | 0.61 → 0.86 | 75 → 107 | 295, 606 → 81, 126 | 122, 168 → 33, 36 | 334 → 62 |
| 2 | 0.86 → 2.07 | 105 → 253 | 1167, 60863 → 79, 148 | 480, 709 → 35, 40 | 1014 → 68 |
| 3 | – → 2.72 | – → 337 | – → 85, 141 | – → 36, 51 | – → 74 |
| 4 | 0.84 → 3.50 | 111 → 462 | 109421, 269974 → 97, 205 | 579, 703 → 44, 66 | 1152 → 96 |
| 6 | – → 4.60 | – → 604 | – → 139, 3036 | – → 70, 93 | – → 129 |
| 8 | 0.88 → 4.95 | 115 → 651 | 149982, 348875 → 2472, 13361 | 560, 685 → 81, 90 | 1196 → 116 |

**vLLM 0.34.0 sweep** (V1, chunked prefill and prefix caching on, CUDA graphs, `torch.compile`):

| Rate | Done/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|
| 2 | 2.16 | 264 | 27, 68 | 7, 7 | 10 |
| 4 | 3.94 | 520 | 23, 41 | 7, 7 | 10 |
| 8 | 7.89 | 1049 | 24, 50 | 7, 8 | 17 |
| 16 | 15.49 | 2041 | 25, 55 | 7, 9 | 19 |
| 32 | 30.47 | 3982 | 41, 94 | 10, 14 | 27 |
| 48 | 44.50 | 5794 | 72, 178 | 18, 26 | 61 |
| 64 | 43.43 | 5654 | 4589, 20131 | 85, 254 | 815 |

At 64 req/s, 105 of 3,000 requests failed with `ConnectError`: the benchmark client ran out of connections once
the queue held thousands of open requests. The server logged no errors. That row is past saturation.

**Ablations**, 1 req/s for the engine and 8 req/s for vLLM:

| Run | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|
| Engine, whole prompts (budget 2048): before → after | 272, 463 → 83, 145 | 109, 166 → 33, 39 | 319 → 65 |
| Engine, chunked (budget 512): before → after | 299, 915 → 78, 167 | 116, 170 → 30, 34 | 300 → 50 |
| Engine, prefix caching on: before → after | 336, 746 → 80, 174 | 132, 205 → 33, 38 | 391 → 53 |
| Engine, prefix caching off: before → after | 578, 1602 → 120, 252 | 220, 331 → 34, 40 | 636 → 89 |
| vLLM, chunked (sweep at 8 req/s) | 24, 50 | 7, 8 | 17 |
| vLLM, chunked off | 28, 56 | 7, 8 | 20 |
| vLLM, prefix caching on | 23, 35 | 7, 7 | 9 |
| vLLM, prefix caching off | 45, 102 | 9, 12 | 25 |

**Against the predictions** (engine after the fixes):

| | Predicted | Measured |
|---|---|---|
| Q1, chunked prefill | p99 ITL much better, TTFT worse | Before: ITL −6%, p99 TTFT 2x worse (mixed steps all looped). After: p99 ITL 65 → 50 ms (−23%), p99 TTFT 145 → 167 ms |
| Q2, prefix caching | TTFT 1.5–3x better | Engine 1.5x p50, 1.4x p99 (before the fixes: 1.7x, 2.1x). vLLM 2.0x, 2.9x |
| Q3, knee: engine | ~4 req/s | p99 TTFT passes 1 s between 4 and 6 req/s; ceiling ~5 req/s, ~650 tok/s (before: between 1 and 2 req/s, ~110 tok/s) |
| Q3, knee: vLLM | ~35 req/s, capacity ~44 | Between 48 and 64 req/s; capacity 44.5 req/s, 5,794 tok/s |
| Q4, gap at the knee | ~9x | ~9x in peak tok/s (5,794 vs ~650); ~10x in the rate held under 1 s p99 TTFT (48 vs 4). Before the fixes: ~52x |
| Q4, p50 TPOT at 2 req/s | ~7x | 35 vs 6.5 ms: 5.4x |

**What's left of the gap** (the A3 and session 3 work):
- **Decode at large batch is GPU-bound on the block gather** (A1: 77% of batch 64's GPU time is `index` and
  `copy_`). A paged kernel that reads blocks in place should take batch 64 from 87 ms toward the ~20 ms that
  weights plus KV take at full bandwidth.
- **Decode at small batch is launch-bound.** About 3,000 kernels per step, with the GPU idle 74–87% at batch 1–8.
  vLLM's 6.5 ms TPOT is CUDA graphs plus fused kernels.
- **Prefills still loop, one sequence at a time.** A varlen attention kernel would make every step one call
  per layer.
- **Smaller items:** synchronous scheduling (vLLM overlaps CPU work with the GPU step), CPU top-p sampling for
  non-greedy requests, and max_num_seqs 64 vs 256.

Perplexity with quantization: Each weight is off by 0.8% and errors mostly cancel across a dot product. So we'd be willing to accept a max error of ~0.3-0.4% before assuming something is implemented incorrectly.

### Day 22: weight-only int8 on Qwen3-0.6B (M1 CPU)

Per-channel symmetric int8 (`engine/quant.py`) for every decoder Linear; embedding and tied lm_head stay bf16.
WikiText-2 test, 16,368 tokens scored in windows of 1,024. Both rows compute in fp32, so the only difference is the
weights (the checkpoint is stored in bf16). Raw: `results/raw/day22-quant.json`.

| Weights | Perplexity | Δ vs bf16 | KL(bf16 ‖ x) per token | Top-1 = bf16 | Weight bytes (bf16 storage) |
|---|---|---|---|---|---|
| bf16 | 20.688 | – | 0 | 100% | 1,137 MB |
| int8 | 20.775 | **+0.42%** | 0.0037 nats | 96.7% | 718 MB (−37%) |

- **Against the threshold (≤ 0.3–0.4%):** just over, at +0.42%.
- **Not a bug:** a separate reference implementation gives the same numbers to three decimals.
- **Why only −37% and not −50%:** the bf16 embedding (156M params, 311 MB) is untouched, and on 0.6B it is a
  quarter of the model. On 8B, where the embedding is a far smaller share, int8 should come close to half.
- **Noise floor:** running activations in bf16 too (`--bf16-compute`, 2k tokens) moved perplexity by +0.06%, so int8
  weights cost roughly 7x what ordinary bf16 inference already does.
- **Accepted** at +0.42%: 96.7% top-1 agreement, in the usual range for round-to-nearest int8 on a model this
  small, and measured rounding error per row is 0.86–1.06% (not the 0.8% Gaussian estimate the threshold assumed).
  Groups of 128 would cut rounding error 25–35% (about half the KL); kept for int4, where it matters.
