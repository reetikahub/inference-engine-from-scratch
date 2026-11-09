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
MLP per layer = 2*1024*3072 + 3072*1024 = 9.43MB, embedding layer = 151936*1024. For weight bytes multiply 2bytes to the parameter count.
15.72mb*28=595mb
Qwen - 8b attention per layer = (16.777M) query, (8.388M) k,v and out=16.77Mb. embedding layer = 622m. MLP layer = 3*(3*4096)*4096 = 151m. so 36*192.87m = 6.943gb+2*622b = 8.1g or 16.2 gigabytes
3. kv cache has 8 heads not 16, so its half of what it would be with MHA. KV cacjhe = 2*1024*2bytes=4096 bytes per layer. 
qwen-0.6b = 4096*28 layer = 114kb
qwen-8b = 4096*36 = 147kb. for this model we have 8 heads instead of 32 of query, so 4x smaller with GQA.
4. 16gb for weights, 8 gb for overhead, left with 80-24=56gb. kv cache per token = 147kb, 380952 tokens. at 4096 tokens, thats 93 concurrent requests
5. 3.35Tb/s, we need to read 16.38gb weights, so decode speed is limited by memory bandwidth = 4.88ms. and 2Tb/s on A100= 8.19ms. if we have 0.6g weights then 0.355ms in H100, and 0.6ms in A100
6. bytes read per token step = 16.38gb weights + 64*2048tokens*147Kb =  35.64gb. we can read 3.3.35TB/s, so 10.6ms to read both. total tokens per sec = 64/10.6ms=6037tok/s tokens. KV cache dominates the bytes slightly over parameters
7. 2*8gb*2048 tokens = 32678 Gflops. at 989 Tflops/s, this will take 34ms. this is compute bound. as we need to fetch 16.83gb+(147kb*2048)~17gb, 5ms to fetch weights & kv cache. Much less time to fetch rather than compute
8. Answered inline in 1,2,3,5 - I have both models answers. 26% vs 15% when unshared vs shared