## Single model: default

| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|---:|
| baseline-llama | OK | 43.4 | 18880 | 18,880 |
| kvcached-llama | OK | 43.4 | 3798 | 4,438 |
| mooncake-llama | OK | 141.2 | 18880 | 18,880 |
| baseline-qwen | OK | 145.3 | 18122 | 18,264 |
| kvcached-qwen | OK | 136.1 | 2832 | 3,358 |
| mooncake-qwen | OK | 137.1 | 18122 | 18,296 |

### default / unique

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-llama | 577.7 | 146.7 | 185.7 | 883.8 | 0 |
| kvcached-llama | 577.5 | 136.5 | 184.0 | 884.1 | 0 |
| mooncake-llama | 508.5 | 210.4 | 272.3 | 1,000.7 | 0 |
| baseline-qwen | 723.5 | 128.6 | 154.0 | 704.6 | 0 |
| kvcached-qwen | 687.4 | 147.3 | 170.0 | 741.5 | 0 |
| mooncake-qwen | 723.0 | 125.5 | 151.2 | 705.4 | 0 |

### default / shared

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-llama | 704.3 | 34.5 | 45.1 | 725.6 | 0 |
| kvcached-llama | 704.8 | 34.8 | 39.0 | 725.5 | 0 |
| mooncake-llama | 702.6 | 35.2 | 41.1 | 727.0 | 0 |
| baseline-qwen | 721.7 | 126.7 | 130.5 | 708.2 | 0 |
| kvcached-qwen | 687.2 | 148.0 | 154.9 | 743.8 | 0 |
| mooncake-qwen | 718.2 | 126.6 | 129.6 | 712.4 | 0 |

### default / shared_long

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-qwen | not run | | | | |
| kvcached-qwen | not run | | | | |
| mooncake-qwen | 719.2 | 130.3 | 138.2 | 711.2 | 0 |

## Single model: pressure

| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|---:|
| baseline-llama | OK | 29.3 | 4116 | 4,302 |
| kvcached-llama | OK | 26.2 | 3316 | 4,174 |
| mooncake-llama | OK | 26.2 | 4116 | 4,302 |
| baseline-qwen | OK | 122.0 | 3338 | 3,492 |
| kvcached-qwen | OK | 121.0 | 2392 | 3,490 |
| mooncake-qwen | OK | 122.0 | 3338 | 3,492 |

### pressure / reuse

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-llama round 1 | 143.5 | 195.3 | 223.0 | 444.0 | 0 |
| baseline-llama round 2 | 143.6 | 182.5 | 222.8 | 445.1 | 0 |
| kvcached-llama round 1 | 142.8 | 148.6 | 215.1 | 447.0 | 0 |
| kvcached-llama round 2 | 142.5 | 149.6 | 154.6 | 449.0 | 0 |
| mooncake-llama round 1 | 102.4 | 293.4 | 368.4 | 622.5 | 0 |
| mooncake-llama round 2 | 200.8 | 131.9 | 177.2 | 313.0 | 0 |
| baseline-qwen round 1 | 191.4 | 162.5 | 167.3 | 331.5 | 0 |
| baseline-qwen round 2 | 191.7 | 163.2 | 166.6 | 332.6 | 0 |
| kvcached-qwen round 1 | 179.9 | 174.3 | 187.6 | 353.0 | 0 |
| kvcached-qwen round 2 | 180.2 | 175.2 | 183.0 | 354.1 | 0 |
| mooncake-qwen round 1 | 155.0 | 238.3 | 262.7 | 409.7 | 0 |
| mooncake-qwen round 2 | 226.9 | 157.8 | 162.4 | 281.8 | 0 |

## Two models on one GPU

| Mode | Status | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|

### both-llama

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

### both-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

### warm-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

### skewed-llama

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

### return-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

