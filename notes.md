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

## A1: Predictions for GPU session 1 (Day 8, before running anything)

Day 6 predicted the ideal: what the hardware allows. These are about what *this code* will do on the H100. Write a
number and one line of reasoning for each; Day 10 compares them with `results/raw/day9-*.log`.

**Useful facts:** a kernel launch costs about 5 us of CPU time. Your attention loops over sequences in Python
(`engine/model.py:190`): for each sequence and layer, about 15 small kernels (index the blocks for K and for V,
flatten, repeat_interleave, two matmuls, scale, mask, softmax, cast, copy into `out`, ...). Outside attention, each
layer runs about 60 kernels whatever the batch: 4 RMSNorms of about 7 kernels each (cast, pow, mean, add, rsqrt,
multiply, cast back, weight), RoPE on q and k (about 10 each), 7 projections, SiLU, the gating multiply, 2 residual
adds. Qwen3-8B: 36 layers.
`experiments/common.py` counts 15.1 GB of matmul weights, not Day 6's 16.38 GB (the embedding is a lookup).

**Questions**
1. Correctness (`check_hf.py`, bf16): what max |logit difference| do you expect against transformers, and will
   the top-1 token agree everywhere? Will all four 32-token greedy outputs be identical? Why might one split?
2. Redo Day 6's decode memory time at batch 1, 8 and 64 with 15.1 GB of weights. How much does it change?
3. Kernel launches per decode step for your engine at batch 1, 8 and 64 (2,048 context). At 5 us each, how long
   does launching take? Compare with your answer to 2: at which batch sizes is the step **launch-bound** rather
   than memory-bound? What will `profile_step.py` show as GPU idle time?
4. The attention gather: `k_cache[blocks].flatten(0, 1)` makes a contiguous **copy** of each sequence's keys (and
   values) before attending. At batch 64, how many bytes of KV traffic is that per step, compared with reading the
   cache once (19.3 GB)? What does it do to the decode time and the MBU?
5. Engine vs transformers (sdpa) for decode: which is faster at batch 1, and at batch 64? By roughly how much?
   (Hint: HF's attention is one batched kernel call per layer on a contiguous cache, whatever the batch.)
6. Prefill at 4,096 with your eager attention: the scores are (32 heads x 4,096 x 4,096) per layer, written and
   read in bf16 and again in fp32 for the softmax. How many bytes per layer, and over 36 layers? Does prefill
   stay compute-bound? Predict the MFU for your engine and for transformers (sdpa never writes the scores out).
7. Top of the profiler table: which operation will take the most GPU time at batch 1? At batch 64?
8. Cost: the session takes about 20 minutes plus setup. At roughly $2.50–3/hour for an H100, what's your budget
   for this session, and when do you stop the pod even if something's broken?

**Answers**
1. I expect small |logit differences| between the two, because my engine and HF dont have the exact same shapes, and different shapes will round differently. So a + (b+c) ~ (a+b)+c but may not be same in floating point. In bf16, the spacing is 2^-7 =  0.0078125, and at 16, its 0.125, and its nearly 2 at high value (near 256). Since logits are typically around 10-40, a max difference of abput 0.1-0.5 is possible. top-1 agrees at at least 95% of positions. 1-2 words or None may flip when logits are close by.
My engine runs it in batch of 4, but HF runs it alone. The same token can get slighlty different logit depending upon what else is in the batch. So all four 32-token greedy outputs may not be identical. whenever two tokens are very close in value, small differences in logits can pick one over the other, changing the output token picked. Lack of Batch invariance due to server load can cause the outputs to differ slightly. 
In practice, the batch size changes the order of additions. The GPU's matmul library (cuBLAS) picks a different kernel for each matrix shape. Each output number is a long dot product: for 8B, the MLP's down-projection sums 12,288 products per output. Different kernels split that sum differently:

- Large batch (many rows): there's plenty of parallel work across rows, so each thread block sums a whole dot product in one long sequence.
- Small batch (1–8 rows): there isn't enough work to fill 132 streaming multiprocessors, so the kernel uses split-K. It cuts the 12,288-long sum into chunks, computes them in parallel and adds the partial sums at the end.
- Tile sizes also vary with shape, and they change how the products are grouped.
2. Bytes read = 15.1GB + B*147.456KB*2048. At B=1, 0.30198GB, total = 15.4GB, B=8, 15.1+2.415G = 17.515GB, at B=64, 15.1+19.32, total = 34.42GB. 
Time to read weights = 4.59ms, B=8, 5.23ms, B=64 = 10.27ms. B=1, 218 tok/s, B=8, 1529.6 tok/s, B=64, 6231.7 tok/s
3. Total kernels at every batch size, 
At BS=1, 36*(60+15*b) = 2700, BS=8, 36*(60+120) = 6480, BS=64, 36*(60+960) = 36720. In all steps, we're overhead bound. In our case, the 15 attention kernels scale with batch size, but the other 60 kernels are fixed. If no of kernel launches were independent of context size then larger batch size would tend to become more memory bound than overhead bound. In this case, we're still overhead bound.
4. ks = k_cache[blocks].flatten(0, 1)[:n]                                 # (n, kv_heads, head_dim)
   vs = v_cache[blocks].flatten(0, 1)[:n]
   read, write is 1x for gather operation
   k, v = k.repeat_interleave(group, dim=0), v.repeat_interleave(group, dim=0)
   read 1x, write 4x.
   scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5                   # (heads, T, S)
   read 4x, writing the scores are small
Total 4x+4x+1x+1x+1x = 11x read/write the original KV cache. compared to reading kV cache once, its 11*19.3gb traffic. total traffic = 15.1+212.3=227.4G. 
- Reported MBU = ideal bytes/measured time = 34.4GB/184ms = 187 GB/s. 
- Bandwidth actually used  = actual bytes/measured time 184ms. (227.4)G/184ms = 1.24 TB/s. A low MBU means the code is moving more bytes than what it needs to.
GPU idle time is the time the GPU is waiting for the kernels to launch. There are total 1020 kernels that are launched per step since we're iterating over batch.
5. At batch size 1 total no of kernel launches are the same. Since we're overhead bound, launching kernels itself take 13.5ms. Reading parameters takes 13.5ms. Predicting around 10-20ms for batch size1.

At batch size 64, HF is a batched kernel call and ours is an iteration over batches. Overhead of hugging face stays at 13.5ms, where ours grow to 184ms. In HF, we need to calculate time to read memory. We have 15.1gb+3*19.3gb. 19.3gb is 1 time read from kv cache but in HF transformer there's an additional read/write so 2x more, total time= 73gb/3.35tb/s = 22ms. We're overhead bound so max(184m,63m)/22ms = 8x more.

6. per layer scores are bf16, and then fp32 for the softmax. bytes written = bf16 (scores), fp32 (softmax). 16*4096*4096*32/8 + 32*4096*4096*32/8 =  3.22 GBytes. we're also reading to compute the mask, softmax before cast that's bf16, and reading to cpmoute att @v (fp32). 2x read bf16, 2x read fp32. So that 2*3.22Gbytes per layer for read. Overall 116G for write and 232G for reading over 36 layers. Time taken for read/write = 103ms. Compute time = 68ms. So pre-fill is memory bound now. 
For length = 4096 tokens, FLOPs = 2*7.57B*4096 + 4*36*4096^2*4096/2 = 66.961TFLOPs. Time to compute = 66.961/989 = 67ms.
MFU = (66.961Tflops)/(103ms+68ms) = 391 TFLOPs/s. MFU = 39%
For HG we dont write out the scores. MFU = (66.961Tflops)/(68ms) = 984 TFLOPs/s. MFU = 99%. In real systems it would be 65-70% MFU.
7. BS=1, reading parameters should take the longest so that's the matmul and the GEMM kernels. BS=64, reading KV cache should take the longest, in particular the repeat_interleave step is 1x read and 4x write, and batch multiplication for attention is 4x read, expect those to show up at the top.
8. Maybe 1 hr of budget, so $3/hr. If something goes wrong we should finish setup, and download weights etc and then check prefill/decode time. The first experiment should run within 30mins. If pod setup doesnt finish is half an hour, stop and debug. Also after that run check_hf to ensure our implemenation is correct.
## A1: Day 10 analysis (explain every gap of more than 2x)

Measured numbers: `results.md`, section "A1: Roofline sweep". Plot: `results/roofline-h100-qwen3-8b.png`.
For each gap, write the cause in one or two lines, with the number that shows it.

**Evidence you'll need** (from `results/raw/`)
- Profile, batch 1: "Self CPU time total" 229 ms and "Self CUDA time total" 39 ms over 3 steps, wall 76.6 ms per step.
- Kernel launches per step: 3,106 / 6,634 / 34,786. Unprofiled step times: 40.1 / 101.4 / 598.8 ms.
- The weight matmuls (`aten::mm`) take about 6.1 ms per step at batch 1 and at batch 8.
- HF: decode b1 25.6 ms, decode b8 25.0 ms, prefill 512 26.6 ms.

**Gaps**
1. Engine decode is about 3x slower than your launch-bound prediction at every batch size (40 vs 13.5, 101 vs 32,
   599 vs 184 ms). The ratio is the same at all three sizes: what does that tell you about which assumption is off?
   Compute the real cost per launch from the unprofiled times.
2. Is the engine's decode step CPU-bound or GPU-bound? Use the batch-1 profile's CPU and CUDA totals per step.
3. HF decode: b1 (25.6 ms) and b8 (25.0 ms) take the same time, and HF prefill 512 (26.6 ms) too, though prefill 512
   does about 500x the FLOPs of decode b1. What sets that ~25 ms floor? Is your engine's prefill 512 (37.2 ms) on
   the same kind of floor?
4. Prefill 512: both implementations are about 2-3x the Day 6 prediction (13.2 ms), and you predicted
   compute-bound. Using 3, what bound is prefill 512 actually under?
5. HF decode b64: 76 ms vs your ~22 ms. Is it launch time, the KV-cache `torch.cat` copies, or something in sdpa
   with GQA? Which number in the table would you check first, and what would you measure on the next GPU session?
6. Engine prefill 4096: 425 ms vs your ~171 ms. Recount the bytes for the attention scores with every pass
   (scale, mask, softmax in fp32, cast, `att @ v`), and the `repeat_interleave` of K and V at 4,096 tokens.
7. The matmuls alone reach 15.1 GB / 6.1 ms = about 2.5 TB/s (74% of peak). Why does that matter for A3: what
   would decode at batch 64 cost if everything outside the matmuls cost nothing?
8. Not a gap but a miss: you predicted a 0.1-0.5 logit difference on the GPU, and got exactly 0. What did your
   prediction assume that didn't happen? (Hint: what are the shapes of the matmuls in each implementation?)
9. Your Q6 prediction for HF prefill 4096 was 99% MFU; it measured 48%. Which assumption was off?

**Answers**
1. there's a fixed time for kernel launches that's independent of batch size, and a batch dependent launch time for attention related kernels. It seems that the launch overhead is off. We have 60 fixed+ 15*B
(40 vs 13.5, 101 vs 32,
   599 vs 184 ms)
60*fixed_time+15*1*bt = 40ms (for the 36 layers)
60*fixed_time+15*8*bt = 101ms
60*fixed_time+15*64*bt = 599ms
bt = 0.58ms, ft = 0.52ms (for all 36 layers)
Therefore time to launch a kernel is not 5us, but ~550us/36 = 15us.
Counts were right, each launch costs 3x more.
2. Self CPU time total: 229.328ms
Self CUDA time total: 39.344ms
So batch 1 is CPU bound as CPU time is 5.8x larger than CUDA time.
Also its cpu bound at every batch size, and GPU is mostly idle (~83%)
3. Looks like HF decode BS=1, BS=8 may be overhead bound, which sets the floor. If it werent overhead bound, I'd except some scaling in time with batch size to fetch the kv cache memory. Also prefill at context length=512 is still at 25ms despite having many more FLOPs than decode. This means prefill at 512 context length is also overhead bound. We just calculated that 40ms is the time taken to launch kernels for my engine. So my 37.5ms for prefill at 512 context length is actually overhead bound, not compute or memory bound. GPU work for prefill = 7.75 TFLOP which take about 8ms at peak, 13ms at 60%. Thats well under the 25ms floor, so it waits for CPU.
4. Prefill for both implementations is overhead bound. For HF, its close to 25ms. For our engine its close to 37.5ms which is close to the 40ms we calculated as time taken to launch kernels (at BS=1).
5. Since 22ms is the time taken to fetch 15.1G parameters and 19.3G of KV cache. If the time is actually 76ms then it must be reading more from the KV cache. It could be the KV-cache torch.cat copies, or something in sdpa with GQA where we are doing extra writes of shared KV which is causing increasing in read/write KV cache bytes. I would check the overhead number (bs=1, or small context prefill) and check if bs=64 is also overhead limited. Since its 25ms, its not overhead bound. Therefore it is memory limited. On the next GPU session, we should check how many read/writes of KV cache are happening by checking which layer in attention is taking time. 76ms = (15.1+19.3*x)/3.35 
x = 12.4. So we're doing 12x more read/write for cache. torch.cat maybe 1x+1x more read/write. If kv cache is handled by interleaving thats 4x+4x more read/write. that's total 10x more fetches. Next time, check how much time goes into cat/copy kernels compared to sdpa kernel.
6. scale is 1x read, 1x write, mask is 1x read, 1x write, softmax is 1x read, 1x write 3*16*4096*4096*32/8 = 3.22GBytes. This is all in bf16. Then cast, and att@v is 2x read, write in fp32. 2*32*4096*4096*32/8 = 4.294GBytes. 
Per layer, one bf16 scores tensor is 32 × 4096² × 2 B ≈ 1.07 GB:
  - the QKᵀ matmul writes the scores (1.07 GB)
  - *scale reads and writes them (2.15 GB)
  - masked_fill reads and writes them (2.15 GB)
  - softmax reads bf16 and writes fp32 (1.07 + 2.15 GB)
  - .to() reads fp32 and writes bf16 (2.15 + 1.07 GB)
  - att @ v reads them (1.07 GB)

Total over 36 layers = 270.5 GBytes (x2 for read and write). This should take 160ms to read. Additionally KV cache is 147KB*4096*4 ~ 2.4GB to write the kv cache. This is small. And the FLOPs we computed were an additional 68ms. Total = 160m+68m = 228ms. - The engine also computes the full T×S scores, not the causal half, so attention FLOPs double to about 9.9 TFLOP (about 15 ms). Total = 160m+68m+15ms ~ 250ms. This covers some of the gap. When we compute softmax we need to read/write multiple times, first to compute the max, then read again and divide by max, and then compute att @v. These can add additional read/write cycles.
7. At B64, we need to read 15.1 GB of weights+ 19.3 GB of KV cache. if everthing ran at 2.5 TB/s. we need 13.76ms. thats 4651 tok/s. Now we actually measured 599ms. so 106.8 tok/s.
8. I predicted that different shapes will result in slightly different floating point rounding. So for example if we have batch size 1 vs batch size 4 the matmuls would have different shape, and lack of batch invariance might result in 2 logits being close enough and a different logit being picked. I did predict this with low probability. In part1, we compared batch size 1, so same cuBLAS kernels were selected and we got bit-identical results. Part 2 changed shapes, here either floating point rounding was small, or logits werent close enough that a different one got picked after rounding. its also possible that kernels reduce each row in the same way. we can compare engine logits at 1 and 64 to check if we still get 0 difference. That would mean that batch invariance doesnt flip the output.
9. If we're operating at peak FLOPs/s then we would reach a perfect MFU. in this case, we had 66TFLOPs operations, but we're not operating at peak FLOPs/s. In reality we need additional read/writes, cpu launches etc, so realistically we're operating at lower FLOPs/s.
- bf16 GEMMs on an H100 reach about 60-75% efficiency, not 100%
- RMS Norm, RopE, SiLUxmul, and the residual adds are memory-bound kernels whose time adds to the matmul instead of being max(compute, memory) always. These result into lower efficiency.
