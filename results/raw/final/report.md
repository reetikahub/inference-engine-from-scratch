| Run | Workload | Rate (req/s) | Done | req/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|---|---|---|
| sweep-naive-0.15 | sharegpt | 0.15 | 30/30 | 0.16 | 17 | 568, 16937 | 33, 53 | 57 |
| sweep-naive-0.2 | sharegpt | 0.2 | 30/30 | 0.20 | 22 | 897, 19439 | 32, 48 | 53 |
| sweep-naive-0.3 | sharegpt | 0.3 | 30/30 | 0.27 | 28 | 3569, 24322 | 32, 35 | 40 |
| sweep-naive-0.4 | sharegpt | 0.4 | 30/30 | 0.28 | 30 | 7949, 40597 | 32, 39 | 52 |
| sweep-batching-0.5 | sharegpt | 0.5 | 30/30 | 0.46 | 49 | 92, 159 | 55, 84 | 108 |
| sweep-batching-0.75 | sharegpt | 0.75 | 45/45 | 0.54 | 60 | 185, 298 | 101, 152 | 191 |
| sweep-batched-decode-2 | sharegpt | 2.0 | 120/120 | 1.73 | 224 | 102, 175 | 45, 56 | 83 |
| sweep-batched-decode-3 | sharegpt | 3.0 | 180/180 | 2.98 | 364 | 83, 194 | 37, 56 | 90 |
| sweep-batched-decode-4 | sharegpt | 4.0 | 240/240 | 3.45 | 417 | 113, 219 | 58, 70 | 107 |
| sweep-batched-decode-5 | sharegpt | 5.0 | 300/300 | 3.69 | 477 | 104, 205 | 49, 67 | 95 |
| sweep-graphs-3 | sharegpt | 3.0 | 180/180 | 3.20 | 391 | 67, 182 | 16, 36 | 76 |
| sweep-graphs-4 | sharegpt | 4.0 | 240/240 | 3.98 | 480 | 76, 192 | 18, 51 | 82 |
| sweep-graphs-5 | sharegpt | 5.0 | 300/300 | 4.45 | 576 | 73, 166 | 23, 54 | 77 |
| sweep-graphs-6 | sharegpt | 6.0 | 360/360 | 5.23 | 691 | 89, 197 | 35, 63 | 103 |
| sweep-graphs-8 | sharegpt | 8.0 | 480/480 | 5.80 | 774 | 144, 597 | 65, 148 | 244 |
| sweep-split-3 | sharegpt | 3.0 | 180/180 | 3.20 | 391 | 78, 190 | 16, 35 | 77 |
| sweep-split-4 | sharegpt | 4.0 | 240/240 | 3.97 | 479 | 77, 155 | 19, 44 | 76 |
| sweep-split-5 | sharegpt | 5.0 | 300/300 | 4.37 | 565 | 94, 209 | 32, 64 | 106 |
| sweep-split-6 | sharegpt | 6.0 | 360/360 | 5.07 | 670 | 120, 236 | 56, 69 | 110 |
| sweep-split-8 | sharegpt | 8.0 | 480/480 | 5.78 | 771 | 205, 460 | 106, 138 | 199 |
| sweep-sdpa-4 | sharegpt | 4.0 | 240/240 | 3.93 | 474 | 137, 350 | 26, 90 | 171 |
| sweep-sdpa-5 | sharegpt | 5.0 | 300/300 | 4.33 | 560 | 149, 409 | 44, 94 | 171 |
| sweep-sdpa-6 | sharegpt | 6.0 | 360/360 | 4.97 | 656 | 126, 361 | 56, 80 | 174 |
| sweep-sdpa-8 | sharegpt | 8.0 | 480/480 | 5.26 | 702 | 230, 1309 | 111, 303 | 474 |
| sweep-triton-v1-6 | sharegpt | 6.0 | 360/360 | 5.17 | 683 | 159, 647 | 42, 85 | 204 |
| sweep-triton-v1-8 | sharegpt | 8.0 | 480/480 | 6.11 | 815 | 180, 427 | 52, 107 | 205 |
| sweep-batching-1 | sharegpt | 1.0 | 60/60 | 0.65 | 76 | 191, 379 | 132, 172 | 207 |
| sweep-batching-1.5 | sharegpt | 1.5 | 90/90 | 0.73 | 91 | 327, 712 | 233, 348 | 401 |
| sweep-batching-2 | sharegpt | 2.0 | 120/120 | 0.75 | 97 | 517, 1355 | 416, 584 | 705 |
| sweep-batching-3 | sharegpt | 3.0 | 180/180 | 0.86 | 105 | 945, 4047 | 744, 1121 | 1598 |
| sweep-batched-decode-6 | sharegpt | 6.0 | 360/360 | 4.39 | 580 | 149, 270 | 73, 88 | 141 |
| sweep-batched-decode-8 | sharegpt | 8.0 | 480/480 | 4.54 | 606 | 197, 696 | 109, 194 | 285 |
| sweep-batched-decode-10 | sharegpt | 10.0 | 600/600 | 4.99 | 662 | 253, 940 | 160, 308 | 401 |
| sweep-graphs-10 | sharegpt | 10.0 | 600/600 | 5.56 | 737 | 515, 9291 | 233, 348 | 413 |
| sweep-split-10 | sharegpt | 10.0 | 600/600 | 6.02 | 798 | 422, 3431 | 202, 277 | 334 |
| sweep-triton-v1-10 | sharegpt | 10.0 | 600/600 | 7.29 | 966 | 296, 1189 | 108, 201 | 360 |
| sweep-triton-v1-12 | sharegpt | 12.0 | 720/720 | 8.18 | 1087 | 208, 1238 | 82, 201 | 386 |
| feat-ours-prefix-on | shared-prefix (1024) | 4.0 | 240/240 | 3.89 | 528 | 99, 238 | 14, 28 | 91 |
| feat-ours-chunked-on | sharegpt | 4.0 | 240/240 | 3.99 | 482 | 101, 274 | 14, 27 | 96 |
| sweep-triton-v2-8 | sharegpt | 8.0 | 480/480 | 7.08 | 944 | 128, 350 | 23, 80 | 168 |
| sweep-triton-v2-10 | sharegpt | 10.0 | 600/600 | 8.86 | 1174 | 194, 1011 | 39, 106 | 287 |
| sweep-triton-v2-12 | sharegpt | 12.0 | 720/720 | 10.31 | 1370 | 124, 702 | 31, 74 | 175 |
| sweep-triton-v2-16 | sharegpt | 16.0 | 960/960 | 11.13 | 1473 | 1168, 10288 | 119, 277 | 372 |
| feat-vllm-prefix-on | shared-prefix (1024) | 4.0 | 240/240 | 3.96 | 537 | 29, 42 | 7, 7 | 10 |
| feat-vllm-chunked-on | sharegpt | 4.0 | 240/240 | 4.06 | 490 | 34, 54 | 7, 8 | 14 |
| sweep-vllm-24 | sharegpt | 24.0 | 1440/1440 | 22.67 | 2986 | 46, 88 | 9, 12 | 23 |
| sweep-vllm-32 | sharegpt | 32.0 | 1920/1920 | 30.31 | 3950 | 59, 128 | 11, 15 | 32 |
| sweep-vllm-40 | sharegpt | 40.0 | 2400/2400 | 37.49 | 4905 | 68, 153 | 13, 18 | 46 |
| sweep-vllm-48 | sharegpt | 48.0 | 2880/2880 | 38.58 | 5040 | 1105, 14150 | 21, 84 | 200 |
| feat-vllm-prefix-off | shared-prefix (1024) | 4.0 | 240/240 | 3.96 | 537 | 48, 119 | 8, 9 | 22 |
| feat-vllm-chunked-off | sharegpt | 4.0 | 240/240 | 4.06 | 490 | 34, 65 | 7, 8 | 15 |
| feat-ours-prefix-off | shared-prefix (1024) | 4.0 | 240/240 | 3.87 | 524 | 121, 425 | 17, 47 | 145 |
| feat-ours-chunked-off | sharegpt | 4.0 | 240/240 | 4.00 | 483 | 98, 306 | 14, 28 | 92 |
| feat-ours-preempt-on | sharegpt | 8.0 | 480/480 | 7.03 | 938 | 155, 607 | 28, 76 | 210 |
| feat-ours-preempt-off | sharegpt | 8.0 | 480/480 | 6.93 | 925 | 168, 606 | 28, 94 | 241 |
