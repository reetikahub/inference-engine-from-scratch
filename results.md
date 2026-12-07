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

| Batch | Engine, loop (Day 9) | Engine, batched (session 2) | transformers sdpa (Day 9) |
|---|---|---|---|
| 1 | 25 (40.1 ms) | | 39 (25.6 ms) |
| 8 | 79 (101.4 ms) | | 319 (25.0 ms) |
| 64 | 107 (598.8 ms) | | 841 (76.1 ms) |

**Engine decode step, profiled** (`torch.profiler`; profiled wall time is about 2x the real one, so use it for
the breakdown only):

| Batch | Attention | Kernel launches | GPU idle | Top ops by GPU time |
|---|---|---|---|---|
| 1 | loop | 3,106 | 83% | `aten::mm` 47%, `copy_` 18% |
| 8 | loop | 6,634 | 82% | `copy_` 40%, `bmm` 19%, `mm` 16% |
| 64 | loop | 34,786 | 83% | `copy_` 50%, `bmm` 25%, `index` 8% |
| 1 | batched | | | |
| 8 | batched | | | |
| 64 | batched | | | |

Day 9's finding: the loop engine is launch-bound (the GPU idles 83% of every decode step, at every batch), and
the gather copies (`copy_`) are the largest GPU cost from batch 8 up.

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

(paste `results/raw/session2/report.md` here)
