"""Paged decode attention that reads K and V in place: the fix for the gather session 5's profile found.

Session 5 (8B, 256 in flight): `paged_decode_attention` in engine/model.py spends ~118 of a ~166 ms decode step in
one fused Inductor kernel, `k_cache[block_table]` plus a permute. It copies every row's blocks up to the bucket width
(set by the longest context in the batch) into a new tensor, transposed, and the matmuls then read that copy: each
byte of KV crosses HBM about three times, padding included. A paged decode kernel reads each sequence's real blocks
once, straight from the cache, and keeps the softmax in registers.

Contract (the same as `engine.model.paged_decode_attention`, which stays as the reference):
    q:            (B, heads, head_dim)                       one query per sequence
    k_cache:      (num_blocks, block_size, kv_heads, head_dim)   one layer's cache, the KVCache layout
    v_cache:      same shape as k_cache
    block_table:  (B, W) long; row b's blocks in order. Only the first ceil(context_lens[b] / block_size) entries
                  are meaningful: the rest is padding (block 0, or the scratch block for graph padding rows)
    context_lens: (B,) long, >= 1; row b attends to its tokens at positions 0 .. context_lens[b] - 1
    returns       (B, heads, head_dim) in q's dtype
GQA: heads = kv_heads * group, and query head h uses kv head h // group (Qwen3-8B: 32 = 8 * 4). Scale head_dim^-0.5.

The algorithm, for one (sequence b, kv head g), in both parts:
    qg = q[b, g*group:(g+1)*group]                        (group, head_dim): every query head that reads kv head g
    m = -inf, l = 0, acc = 0                              (group,), (group,), (group, head_dim), all float32
    for j in 0 .. ceil(ctx / block_size) - 1:             only this sequence's blocks
        blk = block_table[b, j]                           the paging: one integer per block
        K = k_cache[blk, :, g], V = v_cache[blk, :, g]    (block_size, head_dim) each
        s = qg @ K^T * scale                              (group, block_size)
        s[:, t] = -inf where j*block_size + t >= ctx      the last block can be partly filled
        m_new = max(m, rowmax(s));  alpha = exp(m - m_new);  p = exp(s - m_new)
        l = l * alpha + rowsum(p);  acc = acc * alpha + p @ V;  m = m_new
    out[b, g*group:(g+1)*group] = acc / l
Block 0 holds position 0, which every row can see (ctx >= 1), so m is finite after the first block, and a later
block that is masked out entirely adds exp(-inf - m) = 0. The tail of the last block holds stale values from
whichever sequence used that block before: they must be masked BEFORE the max, or a large stale score takes over.

Part A (`paged_decode_online`, PyTorch, runs on the M1): the algorithm above, vectorised over sequences and kv heads,
one loop iteration per block column j of the block table. Every row runs all W columns (rows past their context
are masked), so it is not fast; it is where the algorithm gets checked against the reference.

Part B (`_paged_decode_kernel`, Triton, CUDA only): the algorithm above as one program per (b, g), looping only over
row b's own blocks. Triton needs CUDA (no macOS build), so its tests skip on the M1 and run on the pod.
"""
import torch
import math
try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:                                     # macOS: no Triton build. Part B's tests skip there
    HAVE_TRITON = False


def paged_decode_online(q, k_cache, v_cache, block_table, context_lens):
    """Part A. YOU IMPLEMENT THIS: the online-softmax paged decode in PyTorch, same contract as the module docstring.

        1. Shapes: B, heads, head_dim from q; block_size, kv_heads from k_cache; group = heads // kv_heads; W from
           block_table. View q as (B, kv_heads, group, head_dim) and work in float32 from here.
        2. m = -inf (B, kv_heads, group), l = 0 (same), acc = 0 (B, kv_heads, group, head_dim), all float32.
        3. For each column j of the block table:
             - K = k_cache[block_table[:, j]]: (B, block_size, kv_heads, head_dim). One block per row: this is the
               only gather, and it is one block, not W. Same for V.
             - s = q @ K^T * scale, per (b, kv head): (B, kv_heads, group, block_size). Mind the axis order: K is
               (B, block_size, kv_heads, head_dim), so put kv_heads before block_size first.
             - positions j*block_size + t for t in 0..block_size-1; mask s to -inf where position >= context_lens[b]
             - the online update from the module docstring: m_new, alpha, p, then l, acc, m
        4. out = acc / l[..., None], back to (B, heads, head_dim) and q's dtype.
    Columns past a row's last block are masked entirely; that's fine (see the docstring) as long as m is finite,
    which it is after column 0.
    """
    B, heads, head_dim = q.shape
    _, block_size, kv_heads, _ = k_cache.shape
    group = heads // kv_heads
    q_dtype = q.dtype
    q = q.view(B, kv_heads, group, head_dim).float()
    m = torch.full((B, kv_heads, group), float("-inf"), dtype=torch.float32, device=q.device)
    l = torch.zeros((B, kv_heads, group), dtype=torch.float32, device=q.device)
    acc = torch.zeros((B, kv_heads, group, head_dim), dtype=torch.float32, device=q.device)
    offsets = torch.arange(block_size, device=q.device)

    for j in range(block_table.shape[1]):                     # fixed per bucket: padding columns are masked
        K = k_cache[block_table[:, j]].float()                # (B, block_size, kv_heads, head_dim)
        V = v_cache[block_table[:, j]].float()
        s = q @ K.permute(0, 2, 3, 1) * head_dim ** -0.5      # (B, kv_heads, group, block_size)
        valid = (j * block_size + offsets)[None, :] < context_lens[:, None]   # (B, block_size)
        s = s.masked_fill(~valid[:, None, None, :], float("-inf"))           # mask before the max
        m_new = torch.maximum(m, s.amax(-1))                  # (B, kv_heads, group)
        alpha = torch.exp(m - m_new)                          # rescales the old sums to the new max
        p = torch.exp(s - m_new[..., None])                   # (B, kv_heads, group, block_size)
        l = l * alpha + p.sum(-1)
        acc = acc * alpha[..., None] + p @ V.permute(0, 2, 1, 3)   # (B, kv_heads, group, head_dim)
        m = m_new
    out = acc / l[..., None]                                  # (B, kv_heads, group, head_dim)
    return out.view(B, heads, head_dim).to(q_dtype)

if HAVE_TRITON:
    @triton.jit
    def _paged_decode_kernel(q_ptr, k_ptr, v_ptr, block_table_ptr, context_lens_ptr, out_ptr,
                             stride_q_b, stride_q_h,
                             stride_k_block, stride_k_tok, stride_k_head,
                             stride_bt_b,
                             stride_o_b, stride_o_h,
                             scale,
                             GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr):
        """Part B. YOU IMPLEMENT THIS: one program per (sequence b, kv head g); grid (B, kv_heads).

        Pointers are to element 0 of each tensor; strides are in elements (the launcher passes them; head_dim is
        contiguous in q, the caches and out, stride 1). v_cache has the same strides as k_cache.
            1. b = tl.program_id(0), g = tl.program_id(1); ctx = load context_lens[b].
            2. Load the query group: rows g*GROUP + tl.arange(0, GROUP), columns tl.arange(0, HEAD_DIM), from
               q_ptr + b*stride_q_b + row*stride_q_h + col. Convert to float32: (GROUP, HEAD_DIM).
            3. m = full((GROUP,), -inf), l = zeros((GROUP,)), acc = zeros((GROUP, HEAD_DIM)), float32.
            4. for j in range(0, tl.cdiv(ctx, BLOCK_SIZE)):           only this row's blocks
                 - blk = load block_table[b, j]  (block_table_ptr + b*stride_bt_b + j)
                 - offsets of the (BLOCK_SIZE, HEAD_DIM) tile for kv head g:
                   blk*stride_k_block + t*stride_k_tok + g*stride_k_head + col, t = tl.arange(0, BLOCK_SIZE)
                 - K, V: load the tiles, float32
                 - s = qg @ K^T * scale, (GROUP, BLOCK_SIZE). tl.dot needs every dimension >= 16 and GROUP is 4,
                   so broadcast instead: tl.sum(qg[:, None, :] * K[None, :, :], axis=2)
                 - mask: s = tl.where((j*BLOCK_SIZE + t)[None, :] < ctx, s, -inf)
                 - the online update; p @ V as tl.sum(p[:, :, None] * V[None, :, :], axis=1): (GROUP, HEAD_DIM)
            5. store acc / l[:, None], cast to out's element type (out_ptr.dtype.element_ty), at
               out_ptr + b*stride_o_b + row*stride_o_h + col.
        """
        b = tl.program_id(0)
        g = tl.program_id(1)
        ctx = tl.load(context_lens_ptr + b)
        rows = g * GROUP + tl.arange(0, GROUP)                    # (GROUP,) query heads sharing kv head g
        cols = tl.arange(0, HEAD_DIM)                             # (HEAD_DIM,)
        t = tl.arange(0, BLOCK_SIZE)                              # (BLOCK_SIZE,) slot within a block
        q_off = b * stride_q_b + rows[:, None] * stride_q_h + cols[None, :]
        qg = tl.load(q_ptr + q_off).to(tl.float32)                # (GROUP, HEAD_DIM)
        m = tl.full([GROUP], float("-inf"), dtype=tl.float32)
        l = tl.zeros([GROUP], dtype=tl.float32)
        acc = tl.zeros([GROUP, HEAD_DIM], dtype=tl.float32)
        for j in range(0, tl.cdiv(ctx, BLOCK_SIZE)):              # only this row's blocks
            blk = tl.load(block_table_ptr + b * stride_bt_b + j)  # int64 block number
            kv_off = blk * stride_k_block + t[:, None] * stride_k_tok + g * stride_k_head + cols[None, :]
            K = tl.load(k_ptr + kv_off).to(tl.float32)            # (BLOCK_SIZE, HEAD_DIM)
            V = tl.load(v_ptr + kv_off).to(tl.float32)
            s = tl.sum(qg[:, None, :] * K[None, :, :], axis=2) * scale          # (GROUP, BLOCK_SIZE)
            s = tl.where((j * BLOCK_SIZE + t)[None, :] < ctx, s, float("-inf"))  # mask before the max
            m_new = tl.maximum(m, tl.max(s, axis=1))              # (GROUP,)
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new[:, None])                        # (GROUP, BLOCK_SIZE)
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * V[None, :, :], axis=1)   # (GROUP, HEAD_DIM)
            m = m_new
        out = acc / l[:, None]
        o_off = b * stride_o_b + rows[:, None] * stride_o_h + cols[None, :]
        tl.store(out_ptr + o_off, out.to(out_ptr.dtype.element_ty))

def paged_decode_triton(q, k_cache, v_cache, block_table, context_lens):
    """Part B's launcher (written for you): checks the contract, then one program per (sequence, kv head)."""
    if not HAVE_TRITON:
        raise RuntimeError("Triton is not installed (it has no macOS build): use paged_decode_online or the gather")
    B, heads, head_dim = q.shape
    _, block_size, kv_heads, _ = k_cache.shape
    group = heads // kv_heads
    for name, n in (("group", group), ("block_size", block_size), ("head_dim", head_dim)):
        if n & (n - 1):
            raise ValueError(f"{name} = {n}: tl.arange needs a power of two")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or k_cache.stride() != v_cache.stride():
        raise ValueError("head_dim must be contiguous, and k_cache and v_cache must share strides")
    out = torch.empty_like(q)
    _paged_decode_kernel[(B, kv_heads)](
        q, k_cache, v_cache, block_table, context_lens, out,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        block_table.stride(0),
        out.stride(0), out.stride(1),
        head_dim ** -0.5,
        GROUP=group, BLOCK_SIZE=block_size, HEAD_DIM=head_dim)
    return out
