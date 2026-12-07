# Raw results

## GPU session 1 (Day 9): Qwen3-8B bf16 on one H100 SXM (RunPod, EUR-IS-3, 2026-11-28, $1.68)

| File | What it is |
|---|---|
| `setup.log` | `scripts/pod_setup.sh`: install, weight downloads, 31 tests passing on the pod |
| `day9.log` | the whole `scripts/day9.sh` run |
| `day9-check-hf.log` | engine vs transformers on the GPU: logits and 32-token greedy outputs (identical) |
| `day9-profile-b{1,8,64}.log` | `torch.profiler` on one decode step, 2,048 context: top 10 ops, kernel launches. The "GPU busy" and "GPU idle" lines in these are wrong (they double-count the `decode_step` annotation; fixed since): use "Self CUDA time total" / 3 steps instead |
| `day9-gpu.log` | the GPU's max SM clock and power limit |
| `day9-roofline.log` | the roofline sweep, both implementations. The engine rows are from a rerun: the first run had `no_grad` around the input builder instead of the call, so autograd ran and 3 of 5 points ran out of memory |
| `roofline-engine.json` | the engine rows as JSON (the rerun) |

Profiled step times are about twice the unprofiled ones (the profiler adds per-op overhead): use the roofline
logs for timings and the profile logs for the breakdown.

## Day 9 tables in full (moved from results.md)

The engine rows were measured with the per-sequence attention loop, before `paged_decode_attention`. Prefill
still takes that path (one sequence), so its rows still hold; the decode rows are superseded by GPU session 2.

### Roofline sweep, GPU session 1 (H100 SXM, Qwen3-8B bf16)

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
