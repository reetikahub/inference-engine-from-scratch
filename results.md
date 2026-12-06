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

## A1: Roofline sweep, GPU session 1 (H100 SXM, Qwen3-8B bf16)

Forward pass only (no scheduler or sampling), median of 5 after 2 warm-ups. Decode: every sequence has 2,048 tokens
of context. Predicted: the Day 6 worksheet (Q6, at 60% of peak FLOP/s and 70% of peak bandwidth) and the Day 9
predictions (engine decode: 5 us per kernel launch). Raw logs: `results/raw/` (see its README). Plot:
`results/roofline-h100-qwen3-8b.png`. MFU and MBU use the ideal FLOPs and bytes (`experiments/common.py`).

| GPU | Model | Point | Impl | Predicted | Measured | tok/s | MFU | MBU |
|---|---|---|---|---|---|---|---|---|
| H100 SXM | Qwen3-8B bf16 | prefill 512 | engine | 13.2 ms | 37.2 ms | 13,778 | 21.3% | 12.2% |
| H100 SXM | Qwen3-8B bf16 | prefill 512 | transformers sdpa | 13.2 ms | 26.6 ms | 19,226 | 29.7% | 17.1% |
| H100 SXM | Qwen3-8B bf16 | prefill 4096 | engine | ~171 ms (68 compute + 103 scores), MFU 39% | 424.6 ms | 9,646 | 15.9% | 1.1% |
| H100 SXM | Qwen3-8B bf16 | prefill 4096 | transformers sdpa | 112.9 ms | 141.6 ms | 28,925 | 47.8% | 3.3% |
| H100 SXM | Qwen3-8B bf16 | decode b1 | engine | 13.5 ms (launch-bound) | 40.1 ms | 25 | 0.0% | 11.5% |
| H100 SXM | Qwen3-8B bf16 | decode b1 | transformers sdpa | 10-20 ms | 25.6 ms | 39 | 0.1% | 18.0% |
| H100 SXM | Qwen3-8B bf16 | decode b8 | engine | 32 ms (launch-bound) | 101.4 ms | 79 | 0.1% | 5.2% |
| H100 SXM | Qwen3-8B bf16 | decode b8 | transformers sdpa | (not predicted) | 25.0 ms | 319 | 0.5% | 20.9% |
| H100 SXM | Qwen3-8B bf16 | decode b64 | engine | 184 ms (launch-bound) | 598.8 ms | 107 | 0.2% | 1.7% |
| H100 SXM | Qwen3-8B bf16 | decode b64 | transformers sdpa | ~22 ms (memory-bound) | 76.1 ms | 841 | 1.4% | 13.5% |

Correctness on the GPU: logits identical to transformers (max |difference| 0.0000, predicted 0.1-0.5), and all
four 32-token greedy outputs identical.

Profile of one engine decode step (2,048 context; the profiler roughly doubles wall time, so these are for the
breakdown, not the timing):

| Batch | Kernel launches (predicted) | GPU kernel time | Profiled wall time | GPU idle | Top ops by GPU time |
|---|---|---|---|---|---|
| 1 | 3,106 (2,700) | 13.1 ms | 76.6 ms | 83% | `aten::mm` 47%, `copy_` 18% |
| 8 | 6,634 (6,480) | 38.6 ms | 217.7 ms | 82% | `copy_` 40%, `bmm` 19%, `mm` 16% |
| 64 | 34,786 (36,720) | 238.8 ms | 1,388.6 ms | 83% | `copy_` 50%, `bmm` 25%, `index` 8% |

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
