| Run | Workload | Rate (req/s) | Done | req/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) | ITL p99 (ms) |
|---|---|---|---|---|---|---|---|---|
| engine-chunked-off | sharegpt | 1.0 | 90/90 | 0.86 | 107 | 83, 145 | 33, 39 | 65 |
| engine-chunked-on | sharegpt | 1.0 | 90/90 | 0.88 | 109 | 78, 167 | 30, 34 | 50 |
| engine-prefix-on | shared-prefix (1024) | 1.0 | 90/90 | 0.84 | 124 | 80, 174 | 33, 38 | 53 |
| engine-prefix-off | shared-prefix (1024) | 1.0 | 90/90 | 0.85 | 125 | 120, 252 | 34, 40 | 89 |
| engine-sweep-1 | sharegpt | 1.0 | 90/90 | 0.86 | 107 | 81, 126 | 33, 36 | 62 |
| engine-sweep-2 | sharegpt | 2.0 | 180/180 | 2.07 | 253 | 79, 148 | 35, 40 | 68 |
| engine-sweep-3 | sharegpt | 3.0 | 270/270 | 2.72 | 337 | 85, 141 | 36, 51 | 74 |
| engine-sweep-4 | sharegpt | 4.0 | 360/360 | 3.50 | 462 | 97, 205 | 44, 66 | 96 |
| engine-sweep-6 | sharegpt | 6.0 | 400/400 | 4.60 | 604 | 139, 3036 | 70, 93 | 129 |
| engine-sweep-8 | sharegpt | 8.0 | 400/400 | 4.95 | 651 | 2472, 13361 | 81, 90 | 116 |
