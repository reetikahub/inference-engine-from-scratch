| Run | Workload | Rate (req/s) | Done | req/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|---|---|---|
| engine-chunked-off | sharegpt | 1.0 | 90/90 | 0.65 | 81 | 272, 463 | 109, 166 | 319 |
| engine-chunked-on | sharegpt | 1.0 | 90/90 | 0.62 | 77 | 299, 915 | 116, 170 | 300 |
| engine-prefix-on | shared-prefix (1024) | 1.0 | 90/90 | 0.60 | 89 | 336, 746 | 132, 205 | 391 |
| engine-prefix-off | shared-prefix (1024) | 1.0 | 90/90 | 0.58 | 85 | 578, 1602 | 220, 331 | 636 |
| engine-sweep-0.5 | sharegpt | 0.5 | 45/45 | 0.36 | 40 | 205, 432 | 95, 117 | 205 |
| engine-sweep-1 | sharegpt | 1.0 | 90/90 | 0.61 | 75 | 295, 606 | 122, 168 | 334 |
| engine-sweep-2 | sharegpt | 2.0 | 180/180 | 0.86 | 105 | 1167, 60863 | 480, 709 | 1014 |
| engine-sweep-4 | sharegpt | 4.0 | 360/360 | 0.84 | 111 | 109421, 269974 | 579, 703 | 1152 |
| engine-sweep-8 | sharegpt | 8.0 | 400/400 | 0.88 | 115 | 149982, 348875 | 560, 685 | 1196 |
| vllm-sweep-2 | sharegpt | 2.0 | 180/180 | 2.16 | 264 | 27, 68 | 7, 7 | 10 |
| vllm-sweep-4 | sharegpt | 4.0 | 360/360 | 3.94 | 520 | 23, 41 | 7, 7 | 10 |
| vllm-sweep-8 | sharegpt | 8.0 | 720/720 | 7.89 | 1049 | 24, 50 | 7, 8 | 17 |
| vllm-sweep-16 | sharegpt | 16.0 | 1440/1440 | 15.49 | 2041 | 25, 55 | 7, 9 | 19 |
| vllm-sweep-32 | sharegpt | 32.0 | 2880/2880 | 30.47 | 3982 | 41, 94 | 10, 14 | 27 |
| vllm-sweep-48 | sharegpt | 48.0 | 3000/3000 | 44.50 | 5794 | 72, 178 | 18, 26 | 61 |
| vllm-sweep-64 | sharegpt | 64.0 | 2895/3000 | 43.43 | 5654 | 4589, 20131 | 85, 254 | 815 |
| vllm-prefix-on | shared-prefix (1024) | 8.0 | 720/720 | 7.91 | 1044 | 23, 35 | 7, 7 | 9 |
| vllm-prefix-off | shared-prefix (1024) | 8.0 | 720/720 | 7.89 | 1041 | 45, 102 | 9, 12 | 25 |
| vllm-chunked-off | sharegpt | 8.0 | 400/400 | 7.82 | 1028 | 28, 56 | 7, 8 | 20 |
