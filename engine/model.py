"""Qwen3 written from scratch, loading the Hugging Face weights. Developed on Qwen3-0.6B; the same code loads Qwen3-8B.

The architecture is the L1 GPT (RoPE, GQA, RMSNorm, SwiGLU, pre-norm) plus three Qwen3 details:
    - QK-norm: an RMSNorm over each head's head_dim on queries and keys, after the projection and before RoPE
    - head_dim is set in the config (128), not hidden // heads: in 0.6B, q_proj maps 1024 -> 16 * 128 = 2048
    - no biases anywhere; 0.6B ties the output layer to the embedding, 8B doesn't

Unlike L1, the model takes a flat list of tokens (N,) and each token's position (N,), with no batch dimension.
A continuous-batching engine packs sequences of different lengths, at different positions, into one forward pass,
so every token carries its own position.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class Attention(nn.Module):
    """Causal self-attention with GQA and QK-norm, over one sequence for now (no KV cache yet).

    The steps follow Hugging Face's eager attention exactly, so bf16 results round the same way: scores are
    multiplied by head_dim^-0.5 (not divided by sqrt(head_dim)), and the softmax runs in float32.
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

    def forward(self, x, positions, rope):
        N = x.shape[0]
        q = self.q_norm(self.q_proj(x).view(N, self.heads, self.head_dim))          # (N, heads, head_dim)
        k = self.k_norm(self.k_proj(x).view(N, self.kv_heads, self.head_dim))       # (N, kv_heads, head_dim)
        v = self.v_proj(x).view(N, self.kv_heads, self.head_dim)
        q, k = apply_rope(q, *rope, positions), apply_rope(k, *rope, positions)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)          # heads first: (h, N, head_dim)
        group = self.heads // self.kv_heads             # GQA: each K/V head is shared by `group` query heads
        k, v = k.repeat_interleave(group, dim=0), v.repeat_interleave(group, dim=0)
        scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5                 # (heads, N, N)
        causal = positions[None, :] <= positions[:, None]                          # key position <= query position
        scores = scores.masked_fill(~causal, float("-inf"))
        att = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        out = (att @ v).transpose(0, 1).reshape(N, -1)                              # heads back side by side
        return self.o_proj(out)


class DecoderLayer(nn.Module):
    """Pre-norm, as in L1: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm, self.self_attn = RMSNorm(cfg.d, cfg.eps), Attention(cfg)
        self.post_attention_layernorm, self.mlp = RMSNorm(cfg.d, cfg.eps), MLP(cfg)

    def forward(self, x, positions, rope):
        x = x + self.self_attn(self.input_layernorm(x), positions, rope)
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

    def forward(self, tokens, positions):
        """tokens, positions: (N,). Returns logits (N, vocab)."""
        x = self.embed_tokens(tokens)
        for layer in self.layers:
            x = layer(x, positions, (self.cos, self.sin))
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
