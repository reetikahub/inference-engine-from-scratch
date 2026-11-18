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
