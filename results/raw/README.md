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
