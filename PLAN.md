# Plan: a mini inference engine
*Goal: build a small vLLM-style serving engine for a real model, write its attention kernels, and benchmark it against vLLM and SGLang. Covers GPU performance (main Week 11), the serving track's S1–S3 and S6, and the inference parts of the Apple postings.* About 4 weeks.

*This is Project A from `~/workspace/PROJECTS.md`, which has the full set of projects, the concept checklist and the job map. Code from earlier tracks (`gpt.py`, `paged.py`, `speculative.py`) lives in `~/workspace/llm/`.*

**Rules** (from `PROJECTS.md`)
- Every measurement adds a row to `results.md`: the GPU, model, precision, batch or request rate, and the metric.
- Before every benchmark, write down the number you expect and how you got it. A result is only finished once you can explain the gap between prediction and measurement.
- Build from scratch first, then compare against the real library.
- Each milestone ends with an explain back from memory in `notes.md`.
- GPU work (☁️) runs on RunPod. Do everything possible on the M1 first, and stop pods as soon as a run finishes. Budget: about $100–150.
- No line of code you can't explain.

**Models:** the Qwen3 family (ungated, same tokenizer across sizes, same architecture at every size).
- **Qwen3-0.6B** (about 1.2 GB in bf16) for development and correctness tests on the M1 (A0), and for quick checks on the GPU.
- **Qwen3-8B** (16.4 GB in bf16) as the target from A1 on: rooflines, benchmarks, kernels, quantization, and your engine vs vLLM. It doesn't fit in the M1's 16 GB, so every 8B run is on a GPU: an 80 GB A100 or H100 (an H100 or L40S for FP8).
- **Speculative decoding:** Qwen3-0.6B drafting for Qwen3-8B.

The architecture is the one you built in L1 (RoPE, GQA, RMSNorm, SwiGLU), plus **QK-norm** (an RMSNorm on each head's queries and keys, before RoPE), no biases, and a head dimension of 128 set separately from the hidden size.

**Main sources**
- *How to Scale Your Model* (Google DeepMind): https://jax-ml.github.io/scaling-book/, the chapters on rooflines, transformer math and inference.
- Horace He, *Making Deep Learning Go Brrrr From First Principles*.
- GPU MODE lectures: https://github.com/gpu-mode/lectures (profiling, GPU architecture, Triton, FlashAttention).
- The vLLM and SGLang source code and docs; the nano-vllm repository as a small reference to read *after* writing each piece yourself.

### A0: Engine skeleton and capacity math (M1, no GPU)
- **Reading:** *Orca* (Yu et al., 2022), iteration-level scheduling; *PagedAttention / vLLM* (Kwon et al., 2023) in full.
- **Capacity math, on paper:** for Qwen3-8B, compute parameter bytes, KV-cache bytes per token (layers × 2 × KV heads × head dim × bytes), how many cached tokens fit next to the weights on an 80 GB GPU, and the theoretical decode speed at batch 1 (memory bandwidth ÷ bytes read per step).
- **Build:**
  - `engine/model.py`: Qwen3 written from your L1 GPT, loading the Hugging Face weights of Qwen3-0.6B. Check logits match `transformers` to a set tolerance. The same code must load Qwen3-8B unchanged.
  - `engine/block_manager.py`: the paged KV cache from `~/workspace/llm/paged.py`, now with allocate, append, free and a free-block count.
  - `engine/scheduler.py` and `engine/engine.py`: a request queue and a step loop with **continuous batching**: admit new requests every step while blocks are free, and free blocks as sequences finish. Greedy and top-p sampling, stop tokens, max tokens.
  - A correctness test: every request's output matches generating it alone.
- **Experiment:** continuous vs static batching on 64 requests of mixed length (CPU or MPS is fine): total time and average latency.
- **Explain back:** "Why does continuous batching beat static batching?" "How many concurrent 4k-token requests fit for Qwen3-8B on one 80 GB GPU, and what limits it?"

### A1: GPU profiling and rooflines ☁️
- **Reading:** the scaling-book roofline and inference chapters; GPU MODE Lectures 1 (profiling) and 4 (compute and memory architecture); your GPU's spec sheet (peak bf16 FLOP/s, HBM bandwidth).
- **Build:**
  - **Profiling basics:** profile one decode step of your engine with `torch.profiler` and Nsight Systems (`nsys`). Make a table of the top 10 operations by GPU time, and note launch overhead and idle gaps.
  - **Cheap wins, measured one at a time:** bf16, `torch.compile`, `scaled_dot_product_attention`.
  - **Rerun your L2 benchmarks on the GPU:** on the M1 the cache only helped at batch ≥ 8, and speculative decoding was 0.69×. Predict what changes, then measure.
  - **Rooflines:** time Qwen3-8B prefill and decode, first with plain `transformers` and then with your engine, at prompt lengths 128–8192 and batch sizes 1–64. Plot achieved FLOP/s and bytes/s on a roofline, marking each point compute- or memory-bound.
- **Experiment:** at what batch size does decode turn compute-bound? Compare the math with the measurement. Report model FLOP utilization (MFU) for prefill and memory bandwidth utilization (MBU) for decode.
- **Explain back:** "Why is prefill compute-bound and decode memory-bound?" "Why does batching make decode nearly free up to a point?"

### A2: Scheduling features ☁️
- **Reading:** *SARATHI* (Agrawal et al., 2023/2024), chunked prefill; *SGLang* (Zheng et al., 2024), RadixAttention; the vLLM docs on the scheduler, preemption and automatic prefix caching. Then read vLLM's scheduler and block manager, and trace one request through them.
- **Build:**
  - **Chunked prefill:** split long prompts into chunks and mix them with decode steps under a per-step token budget.
  - **Prefix caching:** hash full blocks by their token contents (chained with the previous block's hash) and share them across requests, with reference counts and LRU eviction.
  - **Preemption:** when blocks run out, evict the newest running request and recompute it later.
  - **HTTP server** (`engine/server.py`): a small OpenAI-compatible endpoint with streaming in front of the engine, so the same client can benchmark your engine, vLLM and SGLang.
  - **Benchmark harness** (`engine/bench.py`), reused through the rest of the project: Poisson arrivals at a set request rate, ShareGPT-style prompt and output lengths, streaming, and p50/p99 TTFT, TPOT and end-to-end latency, plus throughput.
- **Experiment:** on a workload that shares a long system prompt, the effect of chunked prefill on p99 TPOT and of prefix caching on TTFT. Find the request rate where p99 TTFT passes 1 s ("goodput" under a latency target).
- **Explain back:** "What does chunked prefill trade?" "When does prefix caching help, and when is it useless?" "Recompute or swap on preemption: which, and when?"

### A3: Attention kernels and CUDA graphs ☁️
- **Reading:** *FlashAttention* (Dao et al., 2022) in full and *FlashAttention-2* (Dao, 2023): tiling, the online softmax, and how work is split across thread blocks. The official Triton tutorials (vector add, fused softmax, matmul, fused attention). Skim *FlashDecoding* (split-KV for long-context decode) and the FlashInfer docs.
- **Build (`engine/kernels/`):**
  - **Warm-up:** vector add, then a fused softmax in Triton. Check against PyTorch; measure bandwidth against the A1 roofline.
  - **FlashAttention forward** for prefill: causal, bf16, online softmax. Test against `scaled_dot_product_attention` at several shapes, then benchmark both from 512 to 16k tokens.
  - **Paged-attention decode kernel:** one query per sequence, reading keys and values through the block table. Test against a gather-then-attend reference.
  - Plug both kernels into the engine, then capture the decode step in **CUDA graphs** for a fixed set of batch sizes (pad to the nearest one).
- **Experiment:** block size 8, 16 and 32 tokens for the paged kernel: speed vs wasted memory. Decode step time with and without CUDA graphs at batch 1, 8 and 32. Where does your FlashAttention fall short of the library's, and what would close the gap?
- **Explain back:** "Derive the online softmax update." "Why is FlashAttention faster even though it does the same math?" "Why do CUDA graphs help most at small batch?" "Why does long-context decode need split-KV but prefill does not?"

### A4: Real engines ☁️
- **Build:**
  - Serve Qwen3-8B with vLLM, then SGLang. Benchmark both with your A2 harness on the same workloads.
  - vLLM ablations, one at a time: `max_num_seqs`, chunked prefill, prefix caching, FP8 KV cache.
  - **EAGLE** speculative decoding in vLLM or SGLang: acceptance length and speedup at batch 1, 8 and 32. Read *EAGLE* (Li et al., 2024) and skim *Medusa* (Cai et al., 2024).
  - **Your engine vs vLLM** on Qwen3-8B with the same workload: throughput and p99 latency. List where the gap comes from.
- **Explain back:** "Why does speculative decoding help less at high batch?" "Which vLLM setting mattered most for goodput, and why?"

### A5: Quantization and speculative decoding in your engine ☁️
- **Reading:** *AWQ* (Lin et al., 2023), *GPTQ* (Frantar et al., 2022), and NVIDIA's FP8 formats paper (Micikevicius et al., 2022).
- **Build:**
  - **Weight-only int8** in your engine (per-channel scales, dequantize inside the matmul), then **FP8** with `torch._scaled_mm` if the GPU supports it (H100 or L40S).
  - Compare bf16, FP8 and AWQ int4 for Qwen3-8B in vLLM: memory, throughput, and a quick quality check (perplexity on a held-out set, plus a small task benchmark).
  - **Speculative decoding in your engine:** Qwen3-0.6B drafting for Qwen3-8B, carried over from your L2 code, now batched. Measure acceptance rate and speedup for k = 2, 4, 8.
- **Explain back:** "Why does weight-only int4 speed up decode but not prefill?" "Why is speculative decoding's output distribution exact?"

### A6: Write-up
A 1–2 page post: the engine's design with a diagram, the roofline plot, the kernel benchmarks, your engine vs vLLM, and what you'd do next. Link it from the README.

---

## Progress
- [ ] A0: Engine skeleton and capacity math
- [ ] A1: GPU profiling and rooflines
- [ ] A2: Scheduling features
- [ ] A3: Attention kernels and CUDA graphs
- [ ] A4: Real engines
- [ ] A5: Quantization and speculative decoding in your engine
- [ ] A6: Write-up
