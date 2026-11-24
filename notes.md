# Notes

## A0: Capacity math (on paper, before any code)

Work these out by hand from the config values below, showing each step. Round to 3 significant figures.

**Qwen3 configs** (from each model's `config.json` on Hugging Face):

| | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| Layers | 28 | 36 |
| Hidden size | 1024 | 4096 |
| Query heads | 16 | 32 |
| Key/value heads | 8 | 8 |
| Head dimension | 128 | 128 |
| MLP intermediate size | 3072 | 12288 |
| Vocabulary | 151,936 | 151,936 |
| Input and output embeddings tied | yes | no |
| Biases | none | none |
| Extra weights | QK-norm: one RMSNorm weight of size 128 for q and one for k, per layer | same |
| Weights dtype | bf16 | bf16 |

Note: the head dimension is set separately. In Qwen3-0.6B, 16 query heads × 128 = 2048, so the query projection maps 1024 → 2048 dimensions.

**GPUs:** H100 SXM: 80 GB HBM3, about 3.35 TB/s, about 989 TFLOP/s dense bf16. A100 SXM 80 GB: about 2.0 TB/s, about 312 TFLOP/s dense bf16.

**Questions** (for Qwen3-8B unless stated)
1. The shapes of the q, k, v and o projection weights, and the size of one key (or value) vector per token per layer.
2. Parameter count, split into embeddings, attention per layer, MLP per layer, and total. Then the weight bytes in bf16.
3. KV-cache bytes per token, in bf16. How many times smaller is it than full multi-head attention would be?
4. On an 80 GB GPU, keep 10% of memory for activations and overhead. How many tokens fit in the KV cache next to the weights? How many concurrent requests is that at 4,096 tokens each?
5. Upper bound on decode speed at batch 1 on the H100, in tokens per second (each step reads every weight once). And on the A100?
6. At batch 64, each sequence at 2,048 tokens of context: bytes read per decode step (weights plus every sequence's KV cache), step time, and total tokens per second on the H100. Which part dominates the bytes?
7. Prefill of one 2,048-token prompt: FLOPs (about 2 × parameters × tokens, ignoring attention) and the time at full H100 compute. Is prefill compute- or memory-bound?
8. Repeat questions 2, 3 and 5 for Qwen3-0.6B. What share of its parameters is the embedding table?

Check for question 2: the weights file for Qwen3-8B is 16.38 GB.

**Answers for Qwen3-0.6B**
1. q projection matrix (1024, 2048), k, v = (1024, 1024) and output = (2048, 1024). Size of one key per token per layer = 1024
qwen-8b q= (4096, 4096) k,v = (4096, 1024), out=(4096, 4096)
2. attention per layer = Wq, Wk, Wv, and Wo = (2*2048*1024+2*1024*1024) = 6.29M
MLP per layer = 2*1024*3072 + 3072*1024 = 9.43M, embedding layer = 151936*1024. For weight bytes multiply 2bytes to the parameter count.
15.72M*28=440M. Added with embedding layer = 440M+156M = 596M (0r 1.19GB parameters)
Qwen - 8b attention per layer = (16.777M) query, (8.388M) k,v and out=16.77M. embedding layer = 622m. MLP layer = 3*(3*4096)*4096 = 151m. so 36*192.87m = 6.943g+2*622.3M = 8.19B parameters or 16.38 GB.
3. kv cache has 8 heads not 16, so its half of what it would be with MHA. KV cacjhe = 2*1024*2bytes=4096 bytes per layer. 
qwen-0.6b = 4096*28 layer = 114kb
qwen-8b = 4096*36 = 147kb. for this model we have 8 heads instead of 32 of query, so 4x smaller with GQA.
4. 16gb for weights, 8 gb for overhead, left with 80-24=56gb. kv cache per token = 147kb, 380952 tokens. at 4096 tokens, thats 93 concurrent requests
5. 3.35Tb/s, we need to read 16.38gb weights, so decode speed is limited by memory bandwidth = 4.88ms (1/4.88ms = 205 tokens/s). and 2Tb/s on A100= 8.19ms (122 tokens/s). if we have 1.19GB weights then 0.355ms (2816 tokens/s) in H100, and 0.6ms (1667 tokens/s) in A100. 
6. bytes read per token step = 16.38gb weights + 64*2048tokens*147Kb =  35.64gb. we can read 3.35TB/s, so 10.6ms to read both. total tokens per sec = 64/10.6ms=6037tok/s tokens. KV cache dominates the bytes slightly over parameters
7. 2*8.19g*2048 tokens = 33546 Gflops. at 989 Tflops/s, this will take 33.9ms. this is compute bound. as we need to fetch 16.38gb+(147kb*2048)~17gb, 5ms to fetch weights & kv cache. Much less time to fetch rather than compute
8. Answered inline in 1,2,3,5 - I have both models answers. 26% for shared vs 15% for unshared. 0.6B shares the embedding so its 26% of overall share, and 8B model doesn't share embeddings, so its 15% of overall share. Smaller model, the embedding layer is a bigger fraction of the overall params.

2. The three explain-back questions from the model build:
- Where does QK-norm sit, and what does it normalize over?
QK-norm is an RMSNorm that normalizes the projected Query, key vectors. It normalizes each head independently over the head-dimension before computing attention scores. It is applied after the projection layer, before RoPE, when the QK are reshaped into (heads, head_dim). There's one learned weight vector shared by all heads.
- Why do our bf16 logits match Hugging Face bit for bit on the CPU, and why might they not on a GPU?
- Why ours matches: we run the same operations in the same order as Hugging Face, on the same CPU kernels:
  - RMSNorm in fp32, cast back, then multiply by the weight
  - scores × head_dim^-0.5 rather than ÷ √head_dim
  - softmax in fp32
- Why a GPU differs: floating-point addition isn't associative, (a + b) + c ≠ a + (b + c) in the last bit, and GPU kernels sum in a different order:
  - cuBLAS picks matmul algorithms and tilings by shape
  - fused kernels like SDPA and FlashAttention compute softmax in tiles

  The last bits differ, the differences grow through 28 layers, and that's why GPU checks use a tolerance.
- Why is the causal mask built from positions rather than with tril? Use a single decode query against 10 cached keys as the example.
tril assumes a square matrix where queries and keys both start at position 0. Decode steps, later prefill chunks and mixed batches are rectangular and offset, and tril only handles the square case that starts at position 0. 
- The example: a decode step has 1 query at position 9 and 10 cached keys at positions 0–9. tril on a (1, 10) matrix keeps only key 0. With positions, the mask k_pos ≤ q_pos keeps all 10, which is correct.

3. The A0 explain back, from memory:
- How many 4k-token requests fit for Qwen3-8B on an 80 GB GPU, and what limits it? You found about 93 in Q4. Now add your scheduler's view: with the worst-case reservation, each request reserves prompt + max_tokens. If a request has a 2k prompt and max_tokens = 4k, how many can it admit, and how many of those reserved slots will actually be used if the average output is 500 tokens?
56gb is the cache left. per token we need 147kb. suppose each request we want to reserve 6k tokens (or 882mb) then we can only admit 63 sequences. Now if the average output = 500, we're using 2500 tokens over 63 sequences = 23.152gb. So only 41.3% will be used. this is limited by KV cache, not compute.

Allocated on demand, each request holds only 2,500 tokens: 56 GB / (2,500 × 147 KB) ≈ 152 requests.

- Why does continuous batching beat static batching? Use your Day 4 numbers: mean batch 8.3 → 12.8, and why the speedup is 1.2–1.26× and not 1.53×.
Continuous batching can accept a sequence without waiting for the full batch to finish. The mean batch size is 12.8 instead of 8 sequences so time taken is less to complete all the sequences. We gain 1.5x in terms of overall steps. The gain in time is less 1.44x because in static batching during the tail end when batch size is 1, it takes less time (we suspect its due to optimizations that favor batch size 1). About 40 s of time is the same in both modes and dilutes the speedup to 1.2–1.26×.

## A1: Roofline predictions for Qwen3-8B on an H100 (Day 6, on paper, before any GPU)

Day 9 measures these. Write each answer with its working, so the gap can be traced to a specific assumption.

**Numbers:** H100 SXM: 989 TFLOP/s dense bf16, 3.35 TB/s. Qwen3-8B: 8.19B parameters (16.38 GB), of which
7.57B take part in matmuls (the 622M input embedding is a lookup, not a matmul); KV cache 147,456 B per token;
36 layers, 32 query heads of 128 (4,096 wide).

**Questions**
1. The H100's ridge point: the arithmetic intensity (FLOPs per byte moved) above which a kernel is compute-bound.
   Same for the A100 (312 TFLOP/s, 2.0 TB/s).
2. A bf16 matmul of a (B × D) input with a (D × F) weight: FLOPs, bytes moved (read input and weight, write output),
   and the arithmetic intensity when B is much smaller than D and F. What does that say about decode at batch B?
3. Prefill of one prompt at 512 and at 4,096 tokens:
   - matmul FLOPs (2 × 7.57B × tokens) and attention FLOPs (QKᵀ and attention × V: about 4 × layers × tokens² ×
     4,096, halved for the causal mask). At what length does attention reach 10% of the total?
   - time at peak compute vs time to read the weights once. Compute- or memory-bound at each length?
4. Decode, one step, every sequence with 2,048 tokens of context, at batch 1, 8 and 64:
   - bytes read (weights + every sequence's KV cache) and FLOPs (2 × 7.57B × batch, plus attention)
   - step time = the larger of compute time and memory time; tokens per second
5. The batch size at which decode turns compute-bound:
   - counting weights only (the answer from question 2)
   - counting the KV cache too, at 2,048 tokens of context. Does it ever turn compute-bound? Why not?
     (Hint: what's the arithmetic intensity of attention during decode, and does batching change it?)
6. Real kernels don't reach peak. Assume 70% of peak bandwidth and 60% of peak FLOP/s, and restate the
   answers to 3 and 4 as the numbers you expect Day 9 to measure.

**Answers**
1. We're compute bound if arithmetic intensity >= (FLOPs/s)/(memory bandwidth) = 989 TFLOP/s/3.35TB/s = 295 Flop/byte. 295 floating point operation for every byte of data moved
For A100 = 312/2 = 156 Flop/byte
2. FLOPs = 2BDF, bytes moved = 2(BD+DF+BF). Arithmetic intensity = 2BDF/(2BD+2DF+2BF) ~ B. Decode at batch B is memory-bound until B ~ 295. Each weight byte is read once and used by all B rows of the batch.
3. 0.9*0.5*4*36*tokens^2*4096 = 0.1*(2*7.57B*tokens) = 5703 tokens. If prefill=512, then 0.5*4*36*tokens*4096/(2*7.57B) = 1%. If prefill=4096 tokens, then 0.5*4*36*tokens*4096/(2*7.57B) = 8%. Time at peak compute for prefill=512, total flops = 2*7.57e9*512+4*36*512^2*4096/2= 7.828 TFLOP , time taken to compute = 7.828/989 = 7.92ms, time to read weights = 16.38GB/3.35TB/s = 4.8ms. Compute bound. At 512 tokens, its 1.6x time taken to read weights
For length = 4096 tokens, FLOPs = 2*7.57B*4096 + 4*36*4096^2*4096/2 = 66.961TFLOPs. Time to compute = 66.961/989 = 67ms. Time to read weights once = 4.8ms. heavily compute bounded - as seq length of prefill grows we become more & more compute bounded. At 4096 tokens, its 14x time to read weights
4. Bytes read = 16.38GB + B*147.456KB*2048. At B=1, 0.30198GB, total = 16.68GB, B=8, 16.38+2.415G = 18.795GB, at B=64, 19.327GB, total = 35.7GB. 
FLOPs at B=1 = B(2*7.57B*1+4*36*2048*4096) = 16.347GFlops per batch. At B=1, 16.347GFlops, B=8, 130.78GFlops, B=64, 1046GFlops. compute time = 0.0165ms, at B=8, 0.132ms, B=64, 1ms.
Time to read weights = 4.9ms, B=8, 5.6ms, B=64 = 10.6ms. This is dominated by memory bound. So step time~ time to read weights+KV cache since we're memory bound for decode.
At B=1, 1/4.9m = 204 tok/s, B=8 8/5.6m = 1429 tok/s, B=64 64/10.6ms = 6037 tok/s
5. Batch size at which decode turns compute bound 
- counting weights only = 16.38G total weights, time taken to read = 4.88ms. B*(2*7.57B)Flops/989Tflops/s = 4.88, B = 318 at this point we become compute bound. This is higher than 295 because only 7,57B of the 8.19B parameters are used in matmul (remaining are in attention) but we need to read all the weights. So a higher batch size is needed to be compute-bound.
- counting KVcache. FLOPs = B*16.347GFlops, reading weights at high batch is dominated by KV cache reads = B*302MB. The FLOPS/byte = B*16.347GFlops/B*302Mb= 54.4. This can never become compute bound, as increasing batch size increases both KV cache and FLOP proportionally. Since we're performing 54 Floating point operation per byte fetched we're always memory bound. 
So the first number is affected by batch size, but the second one is not.
Arithmetic intensity of attention during decode = 4*36*2048*4096*B/147,456*B*2048 = 4 FLOP/byte. Attention has low computation for every byte read. We reduce KV cache by allowing 32 query heads to share 8 KV heads, to reduce KV cache size.
Each K/V element is read once and used by the 4 query heads due to GQA, each doing 2 FLOPs. 4*2/2 = 4. Without GQA it would be 1. Batching doesnt help, each sequence has its own KV cache, so there's no reuse across the batch. Therefore long-contexted stay memory bound.
6. 70% of peak bandwith = 2.345TB/s, and 60% of peak FLOP/s = 593TFLOPs/s. 
prefill = time at peak compute = 13.2ms (for 512 tokens), 112.9ms (for 4096 tokens) time to read weights = 6.985ms.
For ques 4. step time ~ time to read weigths + KV cache. we need to read 16.68GB for B=1, 18.79GB for B=8, and 35.7GB at B=64. ~ 7.1ms (B=1), 8ms (B=8), 15.22ms (B=64). Token/s = 140 (B=1), 1000 (B=8), 4204 (B=64)
