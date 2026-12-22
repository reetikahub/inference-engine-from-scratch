# Inference Engine from Scratch

A small vLLM-style LLM inference engine, built from scratch to learn how models are served: a paged KV cache,
continuous batching, chunked prefill, prefix caching, preemption, CUDA graphs with `torch.compile`, and a paged
decode-attention kernel in Triton. It is developed on Qwen3-0.6B on a laptop, serves Qwen3-8B on a GPU, and is
benchmarked against vLLM on the same GPU.

See [PLAN.md](PLAN.md) for the milestones and progress, [results.md](results.md) for measurements, and
[notes.md](notes.md) for explain-backs.

| Folder | Contents |
|---|---|
| [`engine/`](engine/) | The engine: model, block manager, scheduler, step loop, server, benchmark client, kernels |
| [`tests/`](tests/) | Correctness tests, against Hugging Face `transformers` and between the engine's own paths |
| [`experiments/`](experiments/) | Benchmarks, the profiler, the ladder of configurations, the saturation test |
| [`scripts/`](scripts/) | Pod setup and the GPU session scripts |
| [`results/raw/`](results/raw/) | Logs and JSON from every GPU session |

## Run the tests on a laptop

Everything except the Triton kernels runs on a CPU, including an end-to-end engine on Qwen3-0.6B:

```bash
uv sync
uv run pytest -q          # about 340 tests; the GPU-only ones skip themselves
```

## Reproduce the blog post's numbers

Every number in the blog post comes from one script, run once on one GPU: every step of the ladder
([`experiments/ladder.py`](experiments/ladder.py)), vLLM, the scheduler-feature runs and the correctness checks, all
with the same workload. It took about 2.5 hours on an H100 SXM (RunPod, about $10).

1. Get a GPU machine with CUDA (an H100 80 GB, or anything with enough memory for Qwen3-8B in bf16 plus its KV
   cache), and copy the repo onto it, for example with `rsync`.
2. From the repo root, install the dependencies from the lockfile and download the weights:

   ```bash
   bash scripts/pod_setup.sh
   ```

3. Run the measurements. Logs, JSON and `torch.profiler` traces go to `results/raw/final/`:

   ```bash
   bash scripts/final.sh                 # everything
   bash scripts/final.sh ladder vllm     # or some phases: env kernel check profile ladder vllm-setup vllm features
   ```

   Any measurement whose results already exist is skipped, so an interrupted run picks up where it stopped.

4. Turn the results into the post's numbers (a Quarto variables file):

   ```bash
   uv run python experiments/fill_post.py results/raw/final _variables.yml    # or "-" to print them
   ```

To check the whole pipeline before paying for a GPU, run it on a laptop with the small model and tiny workloads
(vLLM is skipped, and the Triton steps use the PyTorch version of the kernel):

```bash
MODEL=Qwen3-0.6B QUICK=1 bash scripts/final.sh
```

The results of the run behind the post are in [`results/raw/final/`](results/raw/final/) (the profiler traces are
too large for git and aren't included).
