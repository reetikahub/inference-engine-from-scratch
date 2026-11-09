# Inference Engine from Scratch

A small vLLM-style LLM inference engine, built from scratch to learn how models are served: paged KV cache, continuous batching, chunked prefill, prefix caching, Triton attention kernels, CUDA graphs, quantization and speculative decoding. It is developed on Qwen3-0.6B, serves Qwen3-8B on a GPU, and is benchmarked against vLLM and SGLang.

See [PLAN.md](PLAN.md) for the milestones and progress, [results.md](results.md) for measurements, and [notes.md](notes.md) for explain-backs.

| Folder | Contents |
|---|---|
| [`engine/`](engine/) | The engine: model, block manager, scheduler, step loop, server, kernels |
| [`tests/`](tests/) | Correctness tests against Hugging Face `transformers` |

Setup: `uv sync`, then `uv run pytest`.
