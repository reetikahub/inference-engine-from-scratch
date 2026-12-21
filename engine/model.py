"""Qwen3 written from scratch, loading the Hugging Face weights. Developed on Qwen3-0.6B; the same code loads Qwen3-8B.

The architecture is the L1 GPT (RoPE, GQA, RMSNorm, SwiGLU, pre-norm) plus three Qwen3 details:
    - QK-norm: an RMSNorm over each head's head_dim on queries and keys, after the projection and before RoPE
    - head_dim is set in the config (128), not hidden // heads: in 0.6B, q_proj maps 1024 -> 16 * 128 = 2048
    - no biases anywhere; 0.6B ties the output layer to the embedding, 8B doesn't

Unlike L1, the model takes a flat list of tokens (N,) and each token's position (N,), with no batch dimension.
A continuous-batching engine packs sequences of different lengths, at different positions, into one forward pass,
so every token carries its own position.

The KV cache is paged, as in vLLM. KVCache holds one pool of fixed-size blocks per layer, allocated once.
Each forward pass gets an AttentionMetadata saying where to write each new token's keys and values
(slot_mapping) and where each sequence's history lives (block_tables). Which blocks a sequence gets is
the block manager's decision; the model only reads and writes the slots it's given.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.kernels.paged_attention import (HAVE_TRITON, paged_decode_online, paged_decode_triton,
                                            paged_decode_triton_v2)


@dataclass
class Config:
    vocab: int
    d: int                    # hidden size
    layers: int
    heads: int                # query heads
    kv_heads: int             # key/value heads (GQA)
    head_dim: int
    ffn: int                  # MLP intermediate size
    rope_base: float
    max_pos: int              # length of the RoPE tables
    eps: float                # RMSNorm epsilon
    tie: bool                 # output layer shares the embedding matrix

    @classmethod
    def from_pretrained(cls, path):
        c = json.loads((Path(path) / "config.json").read_text())
        return cls(vocab=c["vocab_size"], d=c["hidden_size"], layers=c["num_hidden_layers"],
                   heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"],
                   ffn=c["intermediate_size"], rope_base=c["rope_theta"], max_pos=c["max_position_embeddings"],
                   eps=c["rms_norm_eps"], tie=c["tie_word_embeddings"])


class RMSNorm(nn.Module):
    """x / rms(x) * weight. The normalization runs in float32 and is cast back before the weight is applied,
    as in Hugging Face's Qwen3, so bf16 results match bit for bit."""

    def __init__(self, d, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)


def rope_tables(head_dim, max_pos, base):
    """cos and sin for every (position, frequency), each (max_pos, head_dim/2), in float32.

    Pair i rotates by angle pos * base^(-2i/head_dim). Qwen3's base is 1,000,000 (L1 used 10,000), which
    makes the slowest pairs turn slowly enough to tell apart positions tens of thousands of tokens apart.

    Frequencies are 1 / base^x, as in Hugging Face, not base^-x: the two differ in the last float32 bit, and
    at position 40,000 that's a 1e-2 difference in the rotated values. Neither is more accurate (both are
    about 1.6e-3 off in float64 at that position), but the model was trained with this one.
    """
    freqs = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)    # (head_dim/2,)
    angles = torch.arange(max_pos).float()[:, None] * freqs[None]         # (max_pos, head_dim/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin, positions):
    """Rotate each pair (x1[i], x2[i]) of every head by its token's angle. x: (N, heads, head_dim).

    positions: (N,) absolute position of each token. In L1 this was one `start` for the whole batch;
    here every token looks up its own row, because packed sequences sit at different positions.
    """
    cos = cos[positions][:, None].to(x.dtype)                 # (N, 1, head_dim/2), broadcasts over heads
    sin = sin[positions][:, None].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)                               # first half and second half of each head
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class MLP(nn.Module):
    """SwiGLU: down(silu(gate(x)) * up(x)). Layer names match the checkpoint, so weights load by name."""

    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.up_proj = nn.Linear(cfg.d, cfg.ffn, bias=False)
        self.down_proj = nn.Linear(cfg.ffn, cfg.d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class KVCache:
    """Every layer's keys and values, in blocks of block_size tokens. Allocated once at startup, never resized.

    Shape per layer: (num_blocks, block_size, kv_heads, head_dim), the layout vLLM uses. Within a block, each
    token's keys for all heads sit together, so writing one token is one contiguous copy. (L2 used
    (kv_heads, block_size, head_dim).) A slot is one token's place: slot = block_id * block_size + offset.

    One tensor per layer, not one (layers, ...) tensor. Under torch.compile, a write into a slice of a shared tensor
    is functionalized into a select_scatter that rebuilds the WHOLE tensor, every layer's cache, once per layer per
    step, and Inductor doesn't turn it back into an in-place write. Session 3 (8B, batch 32): compile took 56 ms
    per step with one shared tensor, 12 ms with one per layer. In eager mode the two are the same.
    """

    def __init__(self, cfg, num_blocks, block_size, dtype=torch.bfloat16, device="cpu"):
        shape = (num_blocks, block_size, cfg.kv_heads, cfg.head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.layers)]
        self.num_blocks, self.block_size = num_blocks, block_size

    def layer(self, i):
        return self.k[i], self.v[i]

    def tensors(self):
        return self.k + self.v

    def nbytes(self):
        return sum(t.nbytes for t in self.tensors())


@dataclass
class AttentionMetadata:
    """What attention needs to know about one forward pass of S packed sequences and N tokens.

    The engine builds this every step from the block manager's tables. For example, sequence 0 prefills
    3 prompt tokens while sequence 1 decodes 1 token after 9 cached ones:
        query_start  = [0, 3, 4]     sequence i's new tokens are rows query_start[i] : query_start[i+1]
        context_lens = [3, 10]       tokens sequence i can attend to after this step (cached + new)
        block_tables = [[5], [2, 7, 0]]   physical blocks holding sequence i's tokens, in order (block_size 4)
        slot_mapping = [20, 21, 22, 1]    where each new token's K/V is written: 5*4+0, 5*4+1, 5*4+2, then 0*4+1

    Day 19, the split step. A sequence with exactly one new row (a decode, or a 1-token prefill chunk) is a
    "decode" here: its one query attends to all context_lens[i] keys, which is what paged_decode_attention computes.
    Every other sequence is a "prefill" and goes through the per-sequence loop. build() works both lists out once
    per step, as tensors on the device, so the 36 layers share them. For the example above:
        decode_rows         = [3]          query row of each decode sequence (row query_start[i])
        decode_block_table  = [[2, 7, 0]]  their block tables, padded with block 0 to the longest
        decode_context_lens = [10]
        prefill_seqs        = [0]          indices of the other sequences, for the loop
    """
    slot_mapping: torch.Tensor     # (N,) long, on the model's device
    query_start: list              # S + 1 ints
    context_lens: list             # S ints
    block_tables: list             # S lists
    decode_rows: torch.Tensor = None            # (D,) long
    decode_block_table: torch.Tensor = None     # (D, max_blocks) long
    decode_context_lens: torch.Tensor = None    # (D,) long
    prefill_seqs: list = None                   # the S - D other sequence indices

    @classmethod
    def build(cls, slot_mapping, query_start, context_lens, block_tables, device="cpu"):
        """The metadata for one step, with the decode/prefill split worked out. slot_mapping: list or tensor."""
        decode = [i for i in range(len(context_lens)) if query_start[i + 1] - query_start[i] == 1]
        width = max([len(block_tables[i]) for i in decode], default=1)
        return cls(
            slot_mapping=torch.as_tensor(slot_mapping, device=device),
            query_start=query_start, context_lens=context_lens, block_tables=block_tables,
            decode_rows=torch.tensor([query_start[i] for i in decode], dtype=torch.long, device=device),
            decode_block_table=torch.tensor([block_tables[i] + [0] * (width - len(block_tables[i])) for i in decode],
                                            dtype=torch.long, device=device).view(len(decode), width),
            decode_context_lens=torch.tensor([context_lens[i] for i in decode], dtype=torch.long, device=device),
            prefill_seqs=[i for i in range(len(context_lens)) if query_start[i + 1] - query_start[i] != 1],
        )

def attend(q, k, v, q_pos, k_pos):
    """Causal GQA attention for one sequence. q: (T, heads, head_dim); k, v: (S, kv_heads, head_dim).

    Same steps and rounding as Hugging Face's eager attention: scores are multiplied by head_dim^-0.5
    (not divided by sqrt(head_dim)), and the softmax runs in float32.
    """
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)          # heads first
    group = q.shape[0] // k.shape[0]                # GQA: each K/V head is shared by `group` query heads
    k, v = k.repeat_interleave(group, dim=0), v.repeat_interleave(group, dim=0)
    scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5                   # (heads, T, S)
    causal = k_pos[None, :] <= q_pos[:, None]                                  # key position <= query position
    scores = scores.masked_fill(~causal, float("-inf"))
    att = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return (att @ v).transpose(0, 1)                                           # (T, heads, head_dim)


# Session 4 follow-up, part B. The prefill loop called `attend` per sequence: it repeats K/V for GQA, builds the full
# (heads, T, S) score matrix in float32, and launches ~10 kernels per sequence per layer. prefill_attention does the
# same math in one fused SDPA call. On by default; set False to go back to `attend`.
PREFILL_SDPA = True


def prefill_attention(q, k, v, q_pos, k_pos):
    """Causal GQA attention for one sequence's prefill chunk, in one F.scaled_dot_product_attention call.

    Same contract as `attend`: q: (T, heads, head_dim); k, v: (S, kv_heads, head_dim); q_pos: (T,) absolute positions
    of the queries; k_pos: (S,) positions of the keys. Returns (T, heads, head_dim) in q's dtype. Query i sees key j
    when k_pos[j] <= q_pos[i]; with a cached prefix (S > T) that's a bottom-right-aligned causal mask.
        1. Heads first, with a batch dim of 1: (1, heads, T, head_dim) and (1, kv_heads, S, head_dim).
        2. The mask as a bool tensor (T, S), True where attention is allowed.
        3. F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True): GQA without copying K/V
           (kv_heads must divide heads). The default scale is head_dim^-0.5, as in `attend`.
        4. Back to (T, heads, head_dim).
    SDPA computes in the input dtype (`attend` does the softmax in float32), so bf16 results differ in the last bits.
    """
    mask = k_pos[None, :] <= q_pos[:, None]                                  # (T, S), True = may attend
    out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                         v.transpose(0, 1)[None], attn_mask=mask, enable_gqa=True)
    return out[0].transpose(0, 1)                                            # (T, heads, head_dim)


class Attention(nn.Module):
    """Causal self-attention with GQA and QK-norm.

    Without a cache, the N tokens are one sequence attending to each other (used to check against Hugging Face).
    With a cache, new keys and values are written to their slots first, then each sequence's queries attend to
    its whole history, read back through its block table.
    """

    def __init__(self, cfg):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = cfg.heads, cfg.kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.d, cfg.heads * cfg.head_dim, bias=False)      # 0.6B: 1024 -> 2048
        self.k_proj = nn.Linear(cfg.d, cfg.kv_heads * cfg.head_dim, bias=False)   # 0.6B: 1024 -> 1024
        self.v_proj = nn.Linear(cfg.d, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * cfg.head_dim, cfg.d, bias=False)      # 0.6B: 2048 -> 1024
        self.q_norm = RMSNorm(cfg.head_dim, cfg.eps)    # QK-norm: normalizes each head's 128 values
        self.k_norm = RMSNorm(cfg.head_dim, cfg.eps)

    def forward(self, x, positions, rope, cache=None, meta=None):
        N = x.shape[0]
        q = self.q_norm(self.q_proj(x).view(N, self.heads, self.head_dim))          # (N, heads, head_dim)
        k = self.k_norm(self.k_proj(x).view(N, self.kv_heads, self.head_dim))       # (N, kv_heads, head_dim)
        v = self.v_proj(x).view(N, self.kv_heads, self.head_dim)
        q, k = apply_rope(q, *rope, positions), apply_rope(k, *rope, positions)
        if cache is None:
            return self.o_proj(attend(q, k, v, positions, positions).reshape(N, -1))

        k_cache, v_cache = cache                        # each (num_blocks, block_size, kv_heads, head_dim)
        k_cache.view(-1, self.kv_heads, self.head_dim)[meta.slot_mapping] = k      # write first, so a token
        v_cache.view(-1, self.kv_heads, self.head_dim)[meta.slot_mapping] = v      # attends to itself too
        # Split the step (Day 19): every one-row sequence in one batched call, only the prefills one at a time.
        # Before this, a single prefill row in the step sent every sequence through the loop; DECODE_ATTENTION
        # "loop" brings that back (eager only), as the blog ladder's rung before batched decode attention.
        if DECODE_ATTENTION == "loop":
            return self.o_proj(self._loop(q, k_cache, v_cache, positions, meta,
                                          range(len(meta.context_lens))).reshape(N, -1))
        if not meta.prefill_seqs:                       # all decodes: rows are already in sequence order
            out = decode_attention(q, k_cache, v_cache, meta.decode_block_table, meta.decode_context_lens)
            return self.o_proj(out.reshape(N, -1))
        out = self._loop(q, k_cache, v_cache, positions, meta, meta.prefill_seqs)
        if len(meta.decode_rows):
            out[meta.decode_rows] = decode_attention(q[meta.decode_rows], k_cache, v_cache,
                                                     meta.decode_block_table, meta.decode_context_lens)
        return self.o_proj(out.reshape(N, -1))

    def _loop(self, q, k_cache, v_cache, positions, meta, seqs):
        """Attention for the given sequences one at a time (rows of other sequences are left unwritten)."""
        bs = k_cache.shape[1]
        out = torch.empty_like(q)
        for i in seqs:                                  # one sequence at a time
            n = meta.context_lens[i]
            rows = slice(meta.query_start[i], meta.query_start[i + 1])
            blocks = meta.block_tables[i][: -(-n // bs)]                               # ceil(n / bs) blocks hold n tokens
            # Gather this sequence's blocks into a contiguous copy, as L2 did. A paged-attention kernel reads
            # the blocks in place instead, which is the point of A3.
            ks = k_cache[blocks].flatten(0, 1)[:n]                                     # (n, kv_heads, head_dim)
            vs = v_cache[blocks].flatten(0, 1)[:n]
            attn = prefill_attention if PREFILL_SDPA else attend
            out[rows] = attn(q[rows], ks, vs, positions[rows], torch.arange(n, device=q.device))
        return out


# Decode attention: "gather" is the reference (k_cache[block_table], padded to the bucket width; session 5 found it
# ~118 of a ~166 ms decode step at batch 256). "online" is the same paged online softmax in PyTorch, for the M1
# (correct, not fast). "triton" is kernel v1 (session 6), "triton2" the tuned v2 (session 7: ~7.5x v1). "auto", the
# default, picks triton2 on CUDA when Triton is installed and the gather otherwise. "loop" sends decodes through the
# per-sequence loop with the prefills, as before batched decode attention (eager only; the blog ladder's rung 2).
DECODE_ATTENTION = "auto"


def decode_attention(q, k_cache, v_cache, block_table, context_lens):
    """Dispatch on DECODE_ATTENTION. Same contract for all: q (B, heads, head_dim) -> (B, heads, head_dim)."""
    choice = DECODE_ATTENTION
    if choice == "loop":
        raise ValueError('DECODE_ATTENTION "loop" runs in Attention.forward\'s per-sequence loop (eager only)')
    if choice == "auto":
        choice = "triton2" if q.is_cuda and HAVE_TRITON else "gather"
    if choice == "triton":
        return paged_decode_triton(q, k_cache, v_cache, block_table, context_lens)
    if choice == "triton2":
        return paged_decode_triton_v2(q, k_cache, v_cache, block_table, context_lens)
    if choice == "online":
        return paged_decode_online(q, k_cache, v_cache, block_table, context_lens)
    return paged_decode_attention(q, k_cache, v_cache, block_table, context_lens)


def paged_decode_attention(q, k_cache, v_cache, block_table, context_lens):
    k_cache_flat = k_cache[block_table] # (batch_size, num_blocks, slots, kv_heads, head_dim)
    batch_size, num_blocks, slots, kv_heads, head_dim = k_cache_flat.shape
    k_cache_flat = k_cache_flat.view(batch_size, num_blocks*slots, kv_heads, head_dim)
    mask = torch.arange(num_blocks * slots, device=context_lens.device)[None, :] < context_lens[:, None]
    q_heads = q.shape[1]
    q = q.view(batch_size, kv_heads, q_heads//kv_heads, head_dim) #  (B, kv_heads, group, head_dim).
    att = torch.matmul(q, k_cache_flat.permute(0,2,3,1)) # (B, kv, group, hd) @ (B, kv, hd, L) gives (B, kv, group, L).
    att = att * head_dim ** -0.5  # (batch_size, kv_heads, groups, L)
    att = att.masked_fill(~mask[:,None,None,:], float("-inf"))
    att = att.softmax(-1, dtype=torch.float32).to(q.dtype)
    v_cache_flat = v_cache[block_table].view(batch_size, num_blocks*slots, kv_heads, head_dim).permute(0,2,1,3)  # (B, kv_heads, L, head_dim)
    output = att @ v_cache_flat 
    return output.reshape(batch_size, q_heads, head_dim)

class DecoderLayer(nn.Module):
    """Pre-norm, as in L1: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm, self.self_attn = RMSNorm(cfg.d, cfg.eps), Attention(cfg)
        self.post_attention_layernorm, self.mlp = RMSNorm(cfg.d, cfg.eps), MLP(cfg)

    def forward(self, x, positions, rope, cache=None, meta=None):
        x = x + self.self_attn(self.input_layernorm(x), positions, rope, cache, meta)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    """Attribute names mirror the checkpoint ("model.layers.0.self_attn.q_proj.weight" -> layers[0].self_attn.q_proj),
    so loading is a rename plus load_state_dict."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab, cfg.d)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.d, cfg.eps)
        self.lm_head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        if cfg.tie:
            self.lm_head.weight = self.embed_tokens.weight    # one matrix embeds and un-embeds tokens
        cos, sin = rope_tables(cfg.head_dim, cfg.max_pos, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)  # float32 always; cast per use in apply_rope
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, tokens, positions, cache=None, meta=None):
        """tokens, positions: (N,). Returns logits (N, vocab).

        cache=None: the N tokens are one sequence, attended to in full. With a KVCache and AttentionMetadata:
        the N tokens are the new tokens of several sequences, attending to everything cached for them.
        """
        x = self.embed_tokens(tokens)
        for i, layer in enumerate(self.layers):
            x = layer(x, positions, (self.cos, self.sin), cache.layer(i) if cache else None, meta)
        return self.lm_head(self.norm(x))


def load(path, dtype=torch.bfloat16, device="cpu"):
    """Build Qwen3 from a Hugging Face folder (config.json + *.safetensors) and load its weights."""
    from safetensors.torch import load_file

    cfg = Config.from_pretrained(path)
    with torch.device("meta"):                      # no memory allocated until the real weights arrive
        model = Qwen3(cfg)
    state = {}
    for f in sorted(Path(path).glob("*.safetensors")):     # 8B is split over several files
        for name, t in load_file(f).items():
            if cfg.tie and name == "lm_head.weight":
                continue                            # a duplicate copy of the embedding (the 752M vs 596M gap)
            state[name.removeprefix("model.")] = t.to(dtype)
    if cfg.tie:
        state["lm_head.weight"] = state["embed_tokens.weight"]   # a tied model still lists both names
    model.load_state_dict(state, strict=True, assign=True)  # strict: every name must match, none left over
    if cfg.tie:
        model.lm_head.weight = model.embed_tokens.weight    # assign=True replaced the tensor, so re-tie
    cos, sin = rope_tables(cfg.head_dim, cfg.max_pos, cfg.rope_base)
    model.cos, model.sin = cos, sin                 # buffers aren't in the checkpoint; rebuild off the meta device
    return model.to(device).eval()
