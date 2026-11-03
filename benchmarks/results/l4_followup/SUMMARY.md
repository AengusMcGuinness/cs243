## Single model: default

| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|---:|
| baseline-qwen | OK | 138.2 | 18122 | 18,296 |
| kvcached-qwen | OK | 137.2 | 2832 | 3,406 |
| mooncake-qwen | OK | 138.2 | 18122 | 18,296 |

### default / unique

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-qwen | 723.9 | 129.6 | 147.9 | 704.9 | 0 |
| kvcached-qwen | 689.4 | 146.5 | 165.4 | 738.6 | 0 |
| mooncake-qwen | 724.7 | 128.6 | 148.7 | 703.6 | 0 |

### default / shared

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-qwen | 720.5 | 130.2 | 136.3 | 709.4 | 0 |
| kvcached-qwen | 690.5 | 146.3 | 152.7 | 740.1 | 0 |
| mooncake-qwen | 722.2 | 129.2 | 133.0 | 707.7 | 0 |

### default / shared_long

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-qwen | 728.6 | 123.9 | 132.5 | 701.2 | 0 |
| kvcached-qwen | 797.0 | 91.8 | 104.4 | 640.8 | 0 |
| mooncake-qwen | 724.9 | 128.9 | 138.2 | 706.0 | 0 |

## Single model: pressure

| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|---:|
| hybrid-llama | OK | 40.4 | 3798 | 4,470 |
| mooncake-qwen | OK | 226.9 | 3338 | 3,492 |
| hybrid-qwen | OK | 124.1 | 2392 | 3,492 |

### pressure / reuse

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| hybrid-llama round 1 | 57.3 | 373.7 | 1,368.0 | 928.8 | 0 |
| hybrid-llama round 2 | 68.7 | 364.2 | 416.9 | 929.3 | 0 |
| mooncake-qwen round 1 | 155.8 | 237.0 | 262.2 | 408.1 | 0 |
| mooncake-qwen round 2 | 253.5 | 122.9 | 126.9 | 251.0 | 0 |
| hybrid-qwen round 1 | 136.2 | 269.5 | 304.3 | 465.9 | 0 |
| hybrid-qwen round 2 | 216.5 | 148.3 | 199.8 | 296.9 | 0 |

## Two models on one GPU

| Mode | Status | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|
| baseline | OK | 17514 | 17,664 |
| kvcached | OK | 6190 | 11,836 |
| mooncake | OK | 17512 | 17,662 |
| hybrid | OK | 5706 | 19,180 |

### both-llama

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline | 328.0 | 205.8 | 366.6 | 1,941.1 | 0 |
| kvcached | 324.0 | 206.3 | 344.0 | 1,887.2 | 0 |
| mooncake | 300.0 | 217.8 | 908.0 | 1,072.0 | 0 |
| hybrid | 278.0 | 215.5 | 923.7 | 1,242.0 | 0 |

### both-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline | 381.8 | 188.6 | 245.9 | 1,432.0 | 0 |
| kvcached | 365.1 | 222.8 | 249.5 | 1,490.4 | 0 |
| mooncake | 551.5 | 141.1 | 169.0 | 945.2 | 0 |
| hybrid | 539.7 | 178.1 | 207.6 | 945.3 | 0 |

### warm-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline | 178.8 | 202.5 | 211.2 | 356.3 | 0 |
| kvcached | 176.8 | 181.0 | 195.0 | 361.1 | 0 |
| mooncake | 125.3 | 334.0 | 355.6 | 508.7 | 0 |
| hybrid | 133.7 | 253.3 | 326.1 | 480.6 | 0 |

### skewed-llama

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline | 276.7 | 13,663.4 | 18,049.5 | 21,520.6 | 0 |
| kvcached | 270.2 | 14,192.2 | 19,049.4 | 22,151.2 | 0 |
| mooncake | 148.5 | 24,400.3 | 50,839.4 | 25,770.7 | 0 |
| hybrid | 81.7 | 16,973.0 | 105,463.6 | 24,939.6 | 0 |

### return-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline | 298.9 | 91.2 | 97.0 | 212.7 | 0 |
| kvcached | 176.8 | 182.8 | 190.3 | 360.7 | 0 |
| mooncake | 250.1 | 114.4 | 138.8 | 255.0 | 0 |
| hybrid | 131.5 | 264.8 | 324.4 | 489.7 | 0 |
