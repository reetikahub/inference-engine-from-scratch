# Raw results

## GPU session 1 (Day 9): Qwen3-8B bf16 on one H100 SXM (RunPod, EUR-IS-3, 2026-11-28, $1.68)

| File | What it is |
|---|---|
| `setup.log` | `scripts/pod_setup.sh`: install, weight downloads, 31 tests passing on the pod |
| `day9.log` | the whole `scripts/day9.sh` run |
| `day9-check-hf.log` | engine vs transformers on the GPU: logits and 32-token greedy outputs (identical) |
| `day9-profile-b{1,8,64}.log` | `torch.profiler` on one decode step, 2,048 context: top 10 ops, kernel launches. The "GPU busy" and "GPU idle" lines in these are wrong (they double-count the `decode_step` annotation; fixed since): use "Self CUDA time total" / 3 steps instead |
| `day9-gpu.log` | the GPU's max SM clock and power limit |
| `day9-roofline.log` | the roofline sweep. **The HF (sdpa) rows here are valid**; the engine rows are not (see the next line). HF's JSON was overwritten, so this log is the record of the HF numbers |
| `day9-roofline-first-run-autograd-bug.log` | copy of the first sweep: engine rows ran with autograd on (`no_grad` wrapped the input builder, not the call), so they're slow and 3 of 5 ran out of memory |
| `day9-roofline-oom-details.log` | the rerun that printed the out-of-memory details (81 GB allocated at prefill 4096), which exposed the autograd bug |
| `day9-roofline-engine.log`, `roofline-engine.json` | **the valid engine sweep**, after the fix |

Profiled step times are about twice the unprofiled ones (the profiler adds per-op overhead): use the roofline
logs for timings and the profile logs for the breakdown.
