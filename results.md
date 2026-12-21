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


## A3/A5: GPU session 3, CUDA graphs, int8 and vLLM quantization/EAGLE (H100, Qwen3-8B)

Script: `scripts/session3.sh`. Context for the engine rows: 512 tokens; batch 1, 8, 32. vLLM rows: B chat requests
at once (summaries, greedy, up to 256 new tokens), perplexity on the same 16k WikiText-2 tokens as Day 22.

### Predictions (written before the session)

Starting points: the engine's eager decode step at batch 1 and 8 is launch-bound (~3,000 kernels; 26–37 ms
depending on the host, table above), at 64 GPU-bound (87 ms). Weight bytes: 8B bf16 ≈ 15.1 GB of Linear weights.
H100: ~3.35 TB/s HBM.

1. **CUDA graphs (`graph` and `compile` modes) vs eager, batch 1, 8, 32.** Step time for each, and why the gain
   shrinks with batch. What is the floor at batch 1 (weight bytes / bandwidth)? Does `compile` beat `graph`, and why
   (what does Inductor do that a captured graph doesn't)?
   - Prediction:In eager CPU launches each operation separately. For this decode we have 3000 ops, and total time = ~33-47ms (36 layers instead of 28 layers which take 27-35ms) only for CPU launching. For batch size 32, gather operation can cost ~35ms. for larger batch size it'll be max of CPU, GPU work, so estimate slightly higher 40-50ms total time.
 
   Step time for graph = Graph doesn't have the big CPU overhead of launching each operation from the CPU, but it pays a fixed price per kernel, about a few us for each kernel in the GPU. It may have multiple read/writes to HBM which compile optimizes though this is small increase in time. For BS=1,8,32 assuming dominated by read/write from memory we can predict ~8-12ms range. This scales with batch size, as bytes read/written scales with batch size. At batch size 32, gather operation gathers KV block in a continuous way that increases GPU work & time. This could lead to 35-45ms of total time.

     Step time for compile = BS=1 (15.1GB),8 (15.1GB+0.75GB) , BS=32 memory-bound (15.1+(147 KB × 512 × 32 = 2.4 GB) kv cache)
   Assuming 70% MBU, time taken to read weights = 6.4ms(BS=1), 6.75ms (BS=8), 7.46ms (BS=32). Besides we still launch few 100s of kernel, so estimate about 2-3ms for kernel launches. So overall 8.4ms for BS=1, 10ms for BS=32. At batch size 32 if inductor cannot handle compile, then that's about 30ms of GPU work, same as graph. 

   In lower batch size, CPU overhead is a big bottleneck. As batch size grows GPU work grows, and GPU isn't sitting idle and needs more time to finish the work. In this case, CPU time is partly hidden by GPU work. Eager being fully dominated by CPU launch time, the gain over compile is significant at lower batch size, and reduces at higher batch sizes where GPU work grows, and partly hides CPU launch time cost.
    Floor at batch size = 15.1G/0.6*3.35Tb/s = 7.5ms to fetch weights, assuming 60% MBU. At 100% MBU its 4.5ms.      
   compile should beat graph as compile fuses kernel. compile wins by running fewer kernels, and so paying the per-kernel minimum time fewer times. Fewer HBM bytes only matters at large batch. Inductor combines a chain of elementwise ops into a fused kernel which a captured graph doesnt. compile implements a lot of optimizations to improve performance. 'graph' simply reduces CPU launch overhead cost, by launching all operations together.
2. **Int8 weights in your engine, 8B.** Weight memory. Step time eager and compiled at batch 1 and 32: faster or
   slower than bf16, and why (what does `.to(x.dtype)` cost per call; can Inductor remove it)?
   Perplexity change on 8B vs the +0.42% on 0.6B.
   - Prediction: Weight memory: 1.26GB is still in bf16, remaining 13.84GB went from bf16 to int8. So total = 1.26GB+13.84/2 = 8.19G (54%)
   The table will show different memory numbers. weight_bytes includes the embedding, so expect ~9.4 GB int8 vs ~16.4 GB bf16 (−43%). 8.19 GB counts Linear weights only.

   In eager, we're dominated by CPU overhead of launching 3000 ops. 
   For Int8Linear, we're launching more operations like .to, scale, 3425 instead of 3033 operations, therefore it is slower than bf16. Also in batch size 32, we're moving more weights around, if we're gpu bound at batch size 32 then the moving of weights will further slow down.
   Compiled: I expect it to be faster with the fused kernel that loads int8, converts into bf16 in registers and carries out the operation. batch-size 32 will go to cuBLAS which brings back the float copy, and expect that to be slower than bf16. With the copy, the step moves 1.26 + 13.84 × 2.5 (the 5-bytes-per-weight cost) + 2.4 (KV at 512 tokens) ≈ 38 GB. That's about 16 ms at 70% bandwidth, against about 10 ms for compiled bf16.
   For this batch size 1 ~8.19G weights 6-7ms and batch size 32 ~ 8.19G+kv cache (3GB) - 8-10ms if purely memory limited. And ~16ms for BS=32.
    `.to(x.dtype)` Additional cost is reading 1 byte, writing 2 bytes and then reading 2 bytes again total 5 bytes moved instead of the prev 2 bytes. 2.5x more cost.
   Perplexity change on 8B ~ 0.1-0.2% assumption is bigger models are less sensitive to quantization due to redundancy. 
3. **vLLM bf16 vs FP8 vs AWQ int4.** Weight memory each. Decode tok/s at batch 1 and 128: which wins at which batch,
   and why (bytes per step vs compute, dequantization cost)? Perplexity change for each.
   - Prediction:
     - **Weight memory** (vLLM's "Model loading took" includes the 1.24 GB embedding and the bf16 lm_head):
       bf16 15.1 + 1.24 ≈ **16.4 GB**; FP8 1.26 (lm_head) + 13.84 / 2 + 1.24 ≈ **9.4 GB**; AWQ 1.26 + 13.84 / 4 +
       ~0.14 (an fp16 scale and int4 zero per 128 weights) + 1.24 ≈ **6.1 GB**.
     - **Batch 1: bytes decide, int4 wins, by less than 4x.** Linear weight reads at 3.35 TB/s: 4.5, 2.45, 1.45 ms.
       vLLM bf16 measured 6.5–7 ms TPOT in session 2, so ~2.5 ms per step doesn't shrink with the weights (kernel
       floors, sampling, scheduler, bandwidth below peak). Steps 7.0 / 4.95 / 3.95 ms → **~143 / 200 / 250 tok/s**.
       FP8 also quantizes the activations each step (W8A8), which is negligible at batch 1.
     - **Batch 128: each kernel takes max(memory time, compute time), and kernels run one after another**, so split
       the step:
       - Weight matmuls: 2 × 7.55 G params × 128 tokens = 1.93 TFLOP per step. Intensity (FLOPs per weight byte) vs
         ridge (peak FLOP/s ÷ 3.35 TB/s): bf16 128 vs 295, memory-bound; FP8 256 vs 590 (FP8 tensor cores, 1,979
         TFLOP/s), memory-bound; AWQ 512 vs 295, **compute-bound**, because H100 has no int4 tensor cores, so AWQ
         dequantizes to fp16 and multiplies at fp16 speed. At ~60% of peak FLOP/s: bf16 max(4.5, 3.25) = 4.5 ms;
         FP8 max(2.45, 1.63) = 2.45 ms; AWQ max(1.45, 3.25) = 3.25 ms + dequantization.
       - Attention reads the KV cache, the same for every format: 147 KB/token × ~450 tokens (~300 prompt + ~128
         generated on average) = 66 MB per sequence, 8.5 GB per step = 2.5 ms.
       - Fixed per-step cost ~3 ms (more than batch 1: scheduling and sampling 128 sequences).
       - Decode steps: bf16 ~10 ms, FP8 ~8 ms, AWQ ~8.8+ ms → ~12.8k / 16k / 14.5k tok/s.
       - Prefill is in the measured time too: 128 × ~300 = 38k prompt tokens = 2 × 7.55 G × 38k ≈ 580 TFLOP,
         compute-bound: ~1 s for bf16 and AWQ, ~0.5 s for FP8, against ~2–2.5 s of decode. Measured end-to-end:
         **~9k (bf16), ~13k (FP8), ~10k (AWQ) tok/s**. Fewer if summaries stop before 256 tokens, since the batch
         then shrinks.
       - **FP8 wins at batch 128**: it cuts bytes *and* FLOPs. AWQ's byte saving is capped by fp16 compute and its
         dequantization; the KV cache (a quarter of the step for everyone) dilutes all the weight savings.
     - **Perplexity** vs bf16: FP8 **+0.1–0.5%** (weights and activations both rounded; FP8's exponent tolerates
       activation outliers); AWQ int4 **+1–4%** (16 levels instead of 256; AWQ's scales and groups of 128 recover
       most, not all, of round-to-nearest's loss; the paper shows ~+2–3% on 7B Llamas).
4. **EAGLE-3, 3 draft tokens.** Mean acceptance length. Speedup over vLLM bf16 at batch 1 and at batch 32, and why
   they differ.
   - Prediction: I predict a mean acceptance length between 2-2.5. Speedup would be sightly less than the mean acceptance lenght since we need to budget time to verify the new sequence generating. predict 1.6-2x improvement in speed.
   At batch size 1, since we're memory bound and not compute bound, running the draft model costs 10-15% of a target step. At batch size grows to 32, we're nearing compute bound region, and running the additional draft model could cost extra compute and slowdown. At batch 32 the verify pass handles 32 × 4 = 128 tokens. That's what approaches the compute limit, not mainly the draft. Expect a slower speedup, maybe 1.1-1.6x speedup.

### Results

H100 SXM 80GB (RunPod Secure, EUR-IS-3), torch from `uv.lock`, vLLM 0.35.0. Raw logs and JSON:
`results/raw/session3/`.

**Engine decode step, Qwen3-8B, 512 tokens of context** (median of 20 steps, ms):

| Batch | eager | graph | compile, shared cache | **compile** | int8 eager | int8 compile, shared | **int8 compile** |
|---|---|---|---|---|---|---|---|
| 1 | 30.9 | 11.1 | 8.6 | **7.8** | 38.4 | 15.5 | **14.9** |
| 8 | 32.1 | 14.1 | 19.6 | **8.9** | 40.6 | 26.9 | **16.3** |
| 32 | 32.5 | 21.1 | 56.4 | **12.4** | 44.8 | 63.9 | **19.9** |

- Ops per eager step: 4,403 bf16, 5,159 int8 (+17%). Weights 16.38 GB bf16, **9.44 GB int8 (−42%)**. Compile: 0 graph
  breaks, 0 CUDA-graph skips in every row.
- **The bug the session found: compile copied the whole KV cache, once per layer, every step.** The cache was one
  `(layers, ...)` tensor and each layer wrote into its slice `cache.k[i]`. Functionalization turns a write into a
  slice into a `select_scatter` that rebuilds the whole tensor (20 of them in a 2-layer trace), and Inductor didn't
  put it back in place. The cost grows with the cache: +1 ms at batch 1, +11 at 8, +44 at 32. **Fix: one tensor
  per layer** (`KVCache`, committed with these results). Measured on the pod with the same change in the benchmark
  (`compile-split` in the logs); on the M1 the engine's own trace now has 0 `select_scatter`, and logits and cache
  writes match eager exactly. The "compile" columns are the fixed runs.
- **Launch overhead** (eager − graph): 20 ms at batch 1, 11 at batch 32. Eager stays flat from batch 1 to 32
  (31–32 ms): the CPU is the bottleneck throughout, and the GPU work hides under it.
- **Fusion** (graph − compile): 3.3 ms at batch 1 (fewer kernels, each with a fixed minimum time), 8.7 ms at batch
  32 (fewer HBM round trips once activations are big). Compile at batch 1, 7.8 ms, is 1.7x the 4.5 ms weight floor.
- **Int8 is slower than bf16 even compiled.** Profile at batch 1 (10 steps): `triton_poi_fused__to_copy` kernels
  take 6.7 ms per step. Inductor converts each int8 weight to a bf16 copy in a kernel of its own, then the matmul
  is still cuBLAS (`nvjet`) on that copy. The dequantization is never fused into the matmul, so int8 moves 5 bytes
  per weight against bf16's 2. Weight-only int8 pays off only with a kernel that reads int8 and converts in
  registers (vLLM's Machete or Marlin, gpt-fast's Triton GEMV).
- **Int8 quality on 8B** (16,368 WikiText-2 tokens, fp32 compute): perplexity 9.583 → 9.572 (−0.11%, noise), KL
  0.0018, top-1 agreement 98.2%. Int8 costs effectively nothing on 8B, against +0.42% on 0.6B.

**vLLM, Qwen3-8B** (B chat requests at once, greedy, thinking off; tok/s = output tokens ÷ wall time, prefill
included; each row is a single run of 0.5–2.2 s):

| | Weights (vLLM log) | Perplexity | Batch 1 | 8 | 32 | 128 tok/s |
|---|---|---|---|---|---|---|
| bf16 | 15.27 GiB (16.4 GB) | 9.592 | 150 | 944 | 2,667 | 6,396 |
| FP8 (W8A8, CutlassFP8ScaledMM) | 9.06 GiB (9.7 GB) | 9.598 (+0.06%) | **223** | **1,344** | 3,638 | **8,739** |
| AWQ int4 (Machete) | 5.78 GiB (6.2 GB) | 10.171 (+6.0%) | 207 | 1,308 | **3,711** | 6,822 |
| EAGLE-3, 3 draft tokens | 17.17 GiB (18.4 GB) | – | **309 (2.06x)** | – | **4,822 (1.81x)** | – |

- EAGLE-3 mean acceptance length: **2.46** at batch 1, **2.35** at batch 32 (from vLLM's counters; the first run's
  counters failed on a per-position `Vector` metric, fixed and re-run).
- The summaries average ~110 tokens, not the 256 maximum, so prefill is a bigger share of the time than the
  predictions assumed: that is most of why batch 128 lands below the estimates.
- The engine (compiled, after the fix) against vLLM bf16 at batch 1: 7.8 ms per step against ~6.7 ms per token
  (prefill included). Same order now; at session 2 it was 31–37 ms against 6.5.

**Against the predictions:**

| | Predicted | Measured |
|---|---|---|
| Q1, eager | 33–47 ms; 40–50 at batch 32 | 31–32 at every batch (the gather is cheaper than the old A1 numbers, which predate batched attention) |
| Q1, graph | 8–12 ms; 35–45 at batch 32 | 11.1 / 14.1 / 21.1 |
| Q1, compile | 8.4 ms at batch 1, 10 at 32 | 8.6 / 19.6 / 56.4 with the shared cache; **7.8 / 8.9 / 12.4** after the fix |
| Q1, compile beats graph | yes, fewer kernels | yes after the fix; with the shared cache, slower than graph from batch 8 |
| Q2, int8 memory | ~9.4 GB | 9.44 GB |
| Q2, int8 eager | slower (more launches) | yes: +24–38%, 5,159 vs 4,403 ops |
| Q2, int8 compiled | faster at batch 1 (fused), slower at 32 | **slower at both**: 14.9 vs 7.8, 19.9 vs 12.4 (dequant not fused) |
| Q2, int8 perplexity on 8B | +0.1–0.2% | −0.11% (≈ 0) |
| Q3, memory | 16.4 / 9.4 / 6.1 GB | 16.4 / 9.7 / 6.2 GB |
| Q3, batch 1 | ~143 / 200 / 250 tok/s, int4 wins | 150 / 223 / 207: **FP8 wins**, AWQ's kernel doesn't reach its byte advantage at batch 1 |
| Q3, batch 128 | ~9k / 13k / 10k, FP8 wins | 6.4k / 8.7k / 6.8k: FP8 wins (1.37x bf16) |
| Q3, perplexity | FP8 +0.1–0.5%, AWQ +1–4% | FP8 +0.06%, AWQ **+6.0%** |
| Q4, acceptance length | 2–2.5 | 2.46 (batch 1), 2.35 (batch 32) |
| Q4, speedup | 1.6–2x at batch 1, 1.1–1.6x at 32 | 2.06x, **1.81x** |

- **Q4 at batch 32:** the verify pass handles 32 × 4 = 128 tokens, an intensity of 128 FLOPs per weight byte,
  still under the ridge (295). So it is still memory-bound and nearly as cheap as a normal step. The crossover
  would come near batch 295 / 4 ≈ 75, not at 32.
- **AWQ's +6%** is the checkpoint as published (`Qwen/Qwen3-8B-AWQ`, fp16), so it includes that checkpoint's own
  calibration. Qwen3 is reported to be more sensitive to low-bit weights than older models.

## A3 follow-up: GPU session 4, graphed decode in the serving engine vs vLLM (H100, Qwen3-8B bf16)

Session 3's compiled decode step (7.8 ms against 31 ms eager) existed only in `decode_speed.py`; the server ran
eager. `--compile-decode` (commit 7734fd7) pads every pure-decode step to a (batch, block-table width) bucket and
replays a CUDA graph of the `torch.compile(mode="reduce-overhead")` model. Steps with prefill rows still run eager.
Script: `scripts/session4.sh`. H100 SXM 80GB (RunPod Secure, EUR-IS-3), vLLM 0.35.0 in the same pod. Same workload
and settings as session 2's sweep: ShareGPT-like lengths (prompt mean 512, output mean 128, each capped at 1,024),
Poisson arrivals, ~90 s of arrivals per rate, 20,000 KV blocks, max 64 sequences, chunked prefill at 2,048 tokens,
`--max-blocks-per-seq 128` (every context fits a bucket). Raw logs and JSON: `results/raw/session4/`.

### Results

**Offline check** (`experiments/graphed_check.py`: 64 chat prompts, 64–128 tokens each, all added at once):

| | Eager | Compiled |
|---|---|---|
| Warmup | – | 42 buckets (7 batch × 6 width), 2 compiles, 90 s |
| Steps | 128 eager | 1 eager (the prefill) + 127 graphed |
| Output tok/s | 1,120 | **3,318 (2.96x)** |

- A pure-decode step at batch 64 costs ~13 ms: the engine decodes at ~4,900 tok/s when nothing else is in the step.
- Greedy outputs: 34/64 identical; the rest agree for 65 of ~96 tokens on average, and **none differ at token 1**,
  the first graphed decode (a padding or stale-input bug would show there). The later divergence fits bf16
  rounding from Inductor's fused, reordered reductions and the padded matmul shapes; not yet confirmed against
  eager vs eager at a different batch size.

**Sweep, engine before → after** (before: session 2b, eager, same workload):

| Rate | Done/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|
| 4 | 3.50 → 3.88 | 462 → 513 | 97, 205 → 76, 167 | 44, 66 → **21, 45** | 96 → 79 |
| 8 | 4.95 → 6.33 | 651 → 841 | 2472, 13361 → 1546, 9981 | 81, 90 → 66, 78 | 116 → 140 |
| 12 | – → 6.68 | – → 876 | – → 29317, 60905 | – → 70, 79 | – → 154 |

The sweep was stopped after 12 req/s: the engine was saturated, and the planned 16–48 req/s runs would only have
drained a growing queue (~25 minutes for no new information).

**vLLM 0.35.0, same pod** (V1, chunked prefill and prefix caching on, CUDA graphs, `torch.compile`):

| Rate | Done/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|
| 8 | 7.88 | 1048 | 27, 52 | 7, 8 | 20 |
| 16 | 15.49 | 2040 | 25, 56 | 8, 9 | 20 |
| 32 | 30.46 | 3980 | 42, 93 | 11, 14 | 28 |
| 48 | 44.45 | 5788 | 73, 173 | 19, 27 | 63 |
| 64 | 43.18 | 5614 | 390, 14501 | 75, 209 | 736 |

Within 1% of vLLM 0.34.0 in session 2 at every rate, so the two sessions compare directly. At 64 req/s, 233 of
3,000 requests failed with the client's connection errors, as in session 2: that row is past saturation.

**Where the engine stands against vLLM:**

| | Engine, session 2b (eager) | Engine, session 4 (graphed decode) | vLLM |
|---|---|---|---|
| Capacity | ~5.0 req/s | **~6.7 req/s** | ~44.5 req/s |
| Peak output tok/s | ~650 | **~876** | 5,788 |
| Gap at peak | ~9x | **~6.6x** | – |
| TPOT p50 at 4 req/s | 44 ms | **21 ms** | ~7 ms |
| Offline pure decode, batch 64 | ~1,120 tok/s | **~4,900 tok/s** (13 ms/step) | – |

**Why throughput rose only 1.35x when the decode step got ~3x faster:**
- Under load almost every arrival brings a prefill, and **any step with a prefill chunk runs eager**: the batch's
  decode rows lose the graph too. Over the whole sweep, 1,760 of 10,315 steps (17%) were eager.
- At saturation (64 running, a queue waiting) one 30-second window held 262 graphed and 163 eager steps, ~14 steps/s
  for ~70 ms TPOT. With a graphed batch-64 step at ~13–20 ms, the eager steps average ~150 ms: **~80% of GPU time
  in ~40% of the steps.**
- Those eager steps are overhead, not compute: ~3,100 prompt tok/s is ~50 TFLOP/s, about 7% of the H100's bf16 peak.
  The time goes to the ~4,400 eager launches and to the per-sequence prefill loop (`attend`, one call per sequence
  per layer, with the full score matrix and `repeat_interleave` for GQA).
- `max_num_seqs` 64 caps the batch at saturation; vLLM admits up to 256 and keeps adding rows to a step whose
  weight read is already paid for.

**What would close the rest, cheapest first:**
1. Split mixed steps: the decode rows through the graph, the prefill chunk as its own eager forward. The weights are
   read twice in those steps (~5 ms on 8B), but the decode rows stop paying ~150 ms.
2. One batched variable-length prefill attention call instead of the per-sequence loop (SDPA with a block mask, or
   the Day 21 FlashAttention).
3. `max_num_seqs` 128–256, with buckets to match.
4. A paged-decode kernel that reads blocks in place and stops at `context_len` (the gather triples KV traffic).
5. Piecewise graphs (everything but attention) for mixed steps, as vLLM does; and overlapping scheduling with the
   GPU step.

## GPU session 5: split mixed steps, SDPA prefill, 256 sequences, profiled (H100, Qwen3-8B bf16)

Session 4 found that any step with a prefill chunk ran eager, so I proposed splitting those steps: the decode rows
through the CUDA graph, the prefill rows as their own eager forward (`_split_forward`), plus SDPA prefill attention
(`prefill_attention`: one `F.scaled_dot_product_attention` call with a bottom-right causal mask and
`enable_gqa=True`, replacing the per-sequence `attend`) and `max_num_seqs` 256. This session also added a
kernel-level profiler (`experiments/profile_engine.py`: the engine at steady load, step times by kind, then
`torch.profiler` with phases labelled). Script: `scripts/session5.sh`. H100 SXM 80GB (RunPod Secure). Same workload
as session 4, except max 256 sequences. Raw logs and JSON: `results/raw/session5/` (traces gitignored).

**Mistake:** the split was proposed from step-kind counts, without a kernel-level profile, and the session changed
two things at once (split, and `max_num_seqs` 64 → 256). The profile below is what should have come first.

**Offline check** (64 prompts, max 64 sequences): compiled 3,641 tok/s against eager 802 (4.54x). 38/64 outputs
identical, none differ at token 1. The control settles session 4's open question: **eager against eager at max 16
sequences agrees on only 31/64**, so the differences are bf16 rounding from changing batch shapes, not a bug.

**Profile at 256 in flight** (500 timed steps, then 20 under `torch.profiler`):

| Setting | Graphed step (ms) | Mixed step (ms) | Mixed share of steps | tok/s | GPU busy |
|---|---|---|---|---|---|
| Split on | 166 | 256 (split) | 90% | ~1,035 | 76% |
| Split off | 166 | 287 (eager) | 90% | ~929 | 81% |
| Split on, 4,096-token budget | 167 | 250 (split) | 88% | ~1,067 | 75% |

The split saved ~11%; the token budget nothing. **The profile showed the real cost: decode attention.** Of a ~166 ms
graphed decode step at batch 256, ~145 ms was attention, and most of that one Inductor kernel
(`triton_poi_fused_clone_index_permute_view`, ~2.8 ms per layer): the gather `k_cache[block_table]` plus its
permute. It copies every row's K and V padded to the widest row's block count, writes the copy transposed
(~750 GB/s), and the matmuls then read the copy, so each KV byte crosses HBM about three times, padding included.
The V gather added ~18 ms per step, the score and value matmuls ~27 ms, the softmax ~2 ms.

**Why decode looked competitive in session 3:** batch × context there was small (1 × 512, 32 × 512), so a step was
weight-bound (16.4 GB per step). KV per token across all layers is ~147 KB; weights and KV are equal at batch ×
context ≈ 111k tokens. Serving at 256 sequences padded to 2,048 is ~77 GB of KV before the copies.

**Sweep** (max 256 sequences; stopped at the first rate below 80% completion):

| Run | Rate | Done/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) |
|---|---|---|---|---|---|
| Split on | 4 | 3.82 | 505 | 128, 313 | 30, 84 |
| Split on | 8 | 5.58 | 742 | 410, 2590 | 193, 317 |
| Split off | 8 | 5.54 | 736 | 381, 3176 | 194, 329 |
| Budget 4,096 | 8 | 5.59 | 743 | 441, 2310 | 229, 292 |

Capacity fell from session 4's ~6.7 req/s to ~5.6: with 256 sequences admitted, the attention gather grows with
the batch, so the larger batch costs more than it saves.

## GPU session 6: a Triton paged decode kernel (H100 NVL, Qwen3-8B bf16)

`engine/kernels/paged_attention.py`: one Triton program per (sequence, KV head), grid `(B, kv_heads)`. Each program
loads its 4 query heads once, then loops over only its own row's `ceil(context_len / 16)` blocks, reading K and V in
place through the block table, masking positions past `context_len` before the max, and keeping the online-softmax
state (`m`, `l`, `acc`) in registers. No copy, no padding, each real KV byte read once. `paged_decode_online` is the
same algorithm in PyTorch (one block column at a time), for testing on the M1. The engine picks one with
`--decode-attention gather|online|triton`. Script: `scripts/session6.sh`.

**Setup:** the H100 SXM was out of stock everywhere, so this ran on an **H100 NVL** (94 GB, ~3.9 TB/s HBM, lower
clocks; RunPod Secure). Every comparison below is gather vs Triton on that one pod; session 5's SXM numbers aren't
directly comparable. The host's driver (570, CUDA 12.8) was older than torch 2.15's CUDA 13.2; NVIDIA's
`cuda-compat-13-2` package fixed it (now automatic in `scripts/pod_setup.sh`). Raw: `results/raw/session6/`.

**Correctness:** all 45 kernel tests pass on the GPU (8B shapes in bf16, stale cache values ignored, inside
`torch.compile` + CUDA graphs, engine tokens). Offline, the compiled engine with Triton against the eager engine with
the gather: 40/64 identical, none differ at token 1, 3,596 tok/s (4.19x): the same bf16 drift as session 5.

**One layer of decode attention** (`experiments/bench_decode_attention.py`, ragged contexts like the sweep):

| Batch | Mean ctx | Gather, eager (ms) | Gather, compiled (ms) | Triton (ms) | Triton GB/s |
|---|---|---|---|---|---|
| 1 | 371 | 0.242 | 0.085 | 0.111 | 14 |
| 64 | 494 | 1.874 | 0.635 | 0.695 | 186 |
| 256 | 529 | 7.632 | 2.693 | **1.533** | 362 |

**Engine profile at 256 in flight** (one variable: the decode attention):

| | Gather | Triton |
|---|---|---|
| Graphed decode step | 211 ms | **80 ms** (2.6x) |
| Split step | 312 ms | **181 ms** |
| Throughput | ~847 tok/s | **~1,500 tok/s** (1.77x) |
| GPU busy | 83% | 68% |

**Sweep, same pod** (max 256 sequences, split on, SDPA prefill):

| Decode attention | Rate | Done/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|---|
| Gather | 4 | 3.79 | 501 | 130, 337 | 35, 91 | 163 |
| Gather | 8 | 5.05 | 671 | 597, 10662 | 266, 428 | 519 |
| Triton | 4 | 3.79 | 500 | 118, 290 | 28, 58 | 133 |
| Triton | 8 | 6.64 | 882 | 159, 436 | 56, 99 | 197 |
| Triton | 12 | **9.20** | **1,206** | 253, 2022 | 116, 205 | 325 |

Capacity rose from ~5.0 to **~9.2 req/s** (1.8x); at 8 req/s the gather engine falls behind (TTFT p99 10.7 s) while
the Triton engine keeps up (0.44 s). Against vLLM's 44.5 req/s (session 4, on the faster SXM) the gap is roughly
**5x**, from 7–8x; a same-GPU comparison is still to do.

**What's left, from the Triton profile** (20 steps, 18 of them split):
- **The kernel is still the largest single cost:** ~56 ms per step, 53% of GPU time, at ~10% of HBM bandwidth
  (362 GB/s). Each loop iteration loads one 4 KB block and does its arithmetic with no overlap; loading several
  blocks per iteration and tuning `num_warps`/`num_stages` should help.
- **The eager prefill in split steps is CPU-bound:** 135 ms of CPU against 83 ms of GPU per step, 2,662 launches per
  step, and the GPU idle for 50 ms of each ~156 ms step. Compiling the prefill forward would fuse most launches.

## GPU session 7: tuning the paged decode kernel (H100 NVL, Qwen3-8B bf16)

Session 6's kernel (v1) reached ~362 GB/s, ~10% of HBM bandwidth: each loop iteration loaded one 4 KB block and did
its arithmetic on the CUDA cores as `(GROUP, BLOCK_SIZE, HEAD_DIM)` broadcast products. v2
(`_paged_decode_kernel_v2`) keeps the algorithm and changes three things:
1. **Tiles of several blocks** (32–128 tokens per iteration): each token looks up its own block number, so a tile
   spans blocks; loads past `context_len` are masked.
2. **`tl.dot` on the tensor cores** for both products. `tl.dot` needs dimensions >= 16, so the 4 query heads of a
   group are padded to 16 rows (zeros, masked on load and store); `p` is cast to bf16 for the second product, as in
   FlashAttention, with `m`, `l` and `acc` in float32.
3. **`num_warps` / `num_stages` as launch options**, swept by the microbenchmark.

Script: `scripts/session7.sh` (no sweeps). Same GPU type as session 6. All 105 kernel tests pass on the GPU (v1 and
three v2 configurations; correctness, stale cache values, 8B shapes in bf16, inside `torch.compile` + CUDA graphs,
engine tokens). Raw: `results/raw/session7/`.

**One layer of decode attention** (ms; effective GB/s on the KV bytes the rows need):

| Batch | Gather, compiled | v1 | v2, tile 64 | v2, tile 128 | v2 vs v1 |
|---|---|---|---|---|---|
| 1 | 0.086 | 0.112 | 0.034 | **0.030** (51 GB/s) | 3.8x |
| 64 | 0.636 | 0.665 | 0.091 | **0.077** (1,686 GB/s) | 8.7x |
| 256 | 2.690 | 1.668 | 0.239 | **0.221** (2,505 GB/s) | 7.5x |

Tile 128, 4 warps, 2 stages was fastest at every batch size (now the default); tiles 32 and 64 were within ~8%,
8 warps or a single stage ~20% slower. At batch 256, v2 reaches ~64% of the NVL's ~3.9 TB/s. Batch 1 stays slow
(8 programs on 132 SMs): split-KV would fix it, and serving doesn't run there.

**Engine profile at 256 in flight** (one variable: the kernel):

| | Gather (session 6) | v1 | v2 |
|---|---|---|---|
| Graphed decode step | 211 ms | 87 ms | **33 ms** |
| Split step | 312 ms | 191 ms | **140 ms** |
| Throughput | ~847 tok/s | ~1,414 tok/s | **~1,982 tok/s** |
| GPU busy | 83% | 71% | 57% |

From the gather to v2: the decode step 6.4x faster, throughput 2.3x. Decode attention is now ~9 ms per step, 14% of
GPU time; the linear layers (`aten::mm`, 41%) are the largest GPU cost, as they should be.

**The next bottleneck is the CPU:** in split steps the eager prefill takes ~99 ms of CPU per step with 2,662 launches,
and the GPU sits idle ~50 ms of each ~116 ms step. Compiling the prefill forward would fuse most of those launches.

The engine now defaults to `--decode-attention auto`: v2 on CUDA when Triton is installed, the gather otherwise.
