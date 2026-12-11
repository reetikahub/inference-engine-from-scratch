"""Day 21: FlashAttention forward in plain PyTorch, a tiled attention with the online softmax.

Shapes follow `engine.model.attend`, so it can later replace the prefill path:
    q: (T, heads, head_dim)          the new tokens' queries
    k, v: (S, kv_heads, head_dim)    every key and value the queries may see, S >= T; heads % kv_heads == 0 (GQA)
    returns out: (T, heads, head_dim) in q's dtype, and with return_lse=True also lse: (heads, T) in float32

Causal masking is aligned bottom right: query i sits at position S - T + i and sees keys 0 .. S - T + i. With
T == S this is ordinary causal attention; with T < S it is a prefill chunk attending to a cached prefix.
causal=False lets every query see all S keys.

The rule: never build the (heads, T, S) score matrix. Loop over query tiles of block_q rows and, inside, over key/value
tiles of block_k rows. Each query tile keeps three running values, all float32:
    m:   (heads, block_q)            the largest score seen so far in each row
    l:   (heads, block_q)            sum of exp(score - m) over the keys seen so far
    acc: (heads, block_q, head_dim)  sum of exp(score - m) * v over the keys seen so far
When a new tile raises the max from m to m_new, rescale the old l and acc by exp(m - m_new) before adding the
tile's terms. After the last tile, out = acc / l and lse = m + log(l).

Scores are q @ k^T * head_dim^-0.5, as in `attend`. T and S need not be multiples of the tile sizes.

Things to get right:
    - with causal masking, a whole key tile can lie past a query tile's last position. Skip it (that skip is
      half the FLOPs saved in causal prefill), don't just mask it
    - inside a tile that is not skipped, some entries are still in the future: mask them to -inf before the max
    - visiting key tiles from 0 upward, every row sees key 0 in its first tile, so m is finite from then on. Think
      about what breaks (exp(-inf - (-inf)) is NaN) if a tile could hold no visible key for some row; split-KV
      decoding, later, hits exactly that
"""
import torch


def flash_attention(q, k, v, causal=True, block_q=64, block_k=64, return_lse=False):
    (T, heads, head_dim) = q.shape
    (S, kv_heads, _) = k.shape
    group = heads // kv_heads
    out = torch.empty_like(q)
    lse = torch.zeros((heads, T), dtype=torch.float32, device=q.device)
    for qs in range(0, T, block_q):
        qe = min(qs + block_q, T)
        q_block = q[qs:qe].float().permute(1, 0, 2)                                # (heads, n, head_dim)
        q_pos = torch.arange(S - T + qs, S - T + qe, device=q.device)              # bottom-right aligned
        m = torch.full((heads, qe - qs), float("-inf"), device=q.device)
        l = torch.zeros((heads, qe - qs), device=q.device, dtype=torch.float32)
        acc = torch.zeros((heads, qe - qs, head_dim), device=q.device, dtype=torch.float32)
        k_end = min(S, S - T + qe) if causal else S         # key tiles from here on lie past the last query
        for ks in range(0, k_end, block_k):
            ke = min(ks + block_k, S)
            k_block = k[ks:ke].float().permute(1, 2, 0).repeat_interleave(group, dim=0)   # (heads, head_dim, kt)
            v_block = v[ks:ke].float().permute(1, 0, 2).repeat_interleave(group, dim=0)   # (heads, kt, head_dim)
            att_score_ij = (q_block @ k_block) * head_dim ** -0.5                         # (heads, n, kt)
            if causal:
                k_pos = torch.arange(ks, ke, device=q.device)
                mask_positions = k_pos[None, :] > q_pos[:, None]                          # (n, kt)
                att_score_ij = att_score_ij.masked_fill(mask_positions, float("-inf"))
            m_ij = att_score_ij.amax(-1)                                                  # (heads, n)
            prev_m = m
            m = torch.maximum(m, m_ij)
            att_score_exp_ij = torch.exp(att_score_ij - m[..., None])                     # (heads, n, kt)
            l = att_score_exp_ij.sum(-1) + l * torch.exp(prev_m - m)
            Pij = att_score_exp_ij @ v_block                                              # (heads, n, head_dim)
            acc = acc * torch.exp(prev_m - m)[..., None] + Pij
        out[qs:qe] = (acc / l[..., None]).transpose(1, 0)
        lse[:, qs:qe] = m + torch.log(l)
    if return_lse:
        return out, lse
    return out
