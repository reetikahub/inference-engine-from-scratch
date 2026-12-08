"""Shared by the A1 scripts: device handling, timing, synthetic prefill/decode inputs, and the FLOP/byte model.

Decode inputs are built directly, without running any prefill: every sequence gets `context` tokens' worth of
blocks in the cache, left as zeros. Timing doesn't depend on what the K/V values are, and this way a batch of
64 sequences at 2,048 context costs nothing to set up.
"""
import statistics
import time
from pathlib import Path

import torch

from engine.model import AttentionMetadata, Config, KVCache, Qwen3

ROOT = Path(__file__).parent.parent
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"            # MPS works too (--device mps), but is about 3x slower than the CPU for 0.6B


def sync(device):
    """GPU calls return before the work is done: wait for it, or the timer measures only the launch."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device).startswith("mps"):
        torch.mps.synchronize()


def timed(fn, device, warmup=2, repeat=5):
    """Median wall time of fn() in seconds, after warm-up runs (the first calls pay for allocation and setup)."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def blocks_for(n, block_size):
    return -(-n // block_size)


def prefill_inputs(model, length, block_size=16):
    """One sequence prefilling `length` random tokens into an empty cache. Returns (tokens, positions, cache, meta)."""
    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    nb = blocks_for(length, block_size)
    cache = KVCache(model.cfg, nb, block_size, dtype, device)
    tokens = torch.randint(1000, 100_000, (length,), device=device)
    positions = torch.arange(length, device=device)
    meta = AttentionMetadata.build(positions.clone(), [0, length], [length], [list(range(nb))],  # blocks 0..nb-1
                                   device)                                                       # in order
    return tokens, positions, cache, meta


def decode_inputs(model, batch, context, block_size=16, prefill=0):
    """`batch` sequences, each with `context` tokens already cached, decoding 1 token each at position `context`.
    With prefill > 0, one more sequence prefills `prefill` new tokens into an empty cache in the same step: the
    mixed step that continuous batching runs whenever a request arrives (Day 19).

    Sequence i owns blocks [i*nb, (i+1)*nb), where nb covers context + 1 tokens; the prefill's blocks come after.
    Returns (tokens, positions, cache, meta). Calling the model again rewrites the same slots, so the inputs can be
    reused for repeated timing.
    """
    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    nb, npre = blocks_for(context + 1, block_size), blocks_for(prefill, block_size)
    cache = KVCache(model.cfg, batch * nb + npre, block_size, dtype, device)
    tables = [list(range(i * nb, (i + 1) * nb)) for i in range(batch)]
    slots = [t[context // block_size] * block_size + context % block_size for t in tables]
    positions = [context] * batch
    query_start, context_lens = list(range(batch + 1)), [context + 1] * batch
    if prefill:
        tables.append(list(range(batch * nb, batch * nb + npre)))
        slots += [batch * nb * block_size + p for p in range(prefill)]
        positions += range(prefill)
        query_start.append(batch + prefill)
        context_lens.append(prefill)
    meta = AttentionMetadata.build(slots, query_start, context_lens, tables, device)
    tokens = torch.randint(1000, 100_000, (len(positions),), device=device)
    return tokens, torch.tensor(positions, device=device), cache, meta


class Cost:
    """FLOPs and bytes moved for one forward pass, from the config. Same formulas as the Day 6 worksheet:

        matmul FLOPs     2 * matmul_params per token (every nn.Linear, lm_head included)
        attention FLOPs  4 * layers * (query positions x key positions) * heads * head_dim, halved for a causal prefill
        weight bytes     every nn.Linear's bytes, read once per step. Day 6 used all 16.38 GB, but the embedding is
                         a lookup that reads only one row per token, so it's left out here (8B: 15.1 GB, not 16.4)
        KV bytes         2 * layers * kv_heads * head_dim * dtype bytes per token, read (decode) or written (prefill)

    Activations are ignored: they're small next to the weights, except for the attention scores, which the
    eager attention writes out in full. That's one of the gaps the roofline analysis should find.
    """

    @classmethod
    def from_pretrained(cls, path, dtype):
        """From the config alone: the model is built on the meta device, so no weights are loaded."""
        with torch.device("meta"):
            return cls(Qwen3(Config.from_pretrained(path)).to(dtype))

    def __init__(self, model):
        cfg = model.cfg
        self.cfg = cfg
        linears = {id(m.weight): m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)}
        self.matmul_params = sum(w.numel() for w in linears.values())
        self.elt = next(model.parameters()).element_size()
        self.weight_bytes = self.matmul_params * self.elt
        self.kv_per_token = 2 * cfg.layers * cfg.kv_heads * cfg.head_dim * self.elt
        self.attn_width = cfg.heads * cfg.head_dim

    def prefill(self, length):
        flops = 2 * self.matmul_params * length + 4 * self.cfg.layers * length ** 2 * self.attn_width / 2
        return flops, self.weight_bytes + self.kv_per_token * length

    def decode(self, batch, context):
        flops = batch * (2 * self.matmul_params + 4 * self.cfg.layers * (context + 1) * self.attn_width)
        return flops, self.weight_bytes + self.kv_per_token * batch * (context + 1)
