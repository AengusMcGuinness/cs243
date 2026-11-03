## Single model: default

| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|---:|
| baseline-llama | OK | 38.4 | 19357 | 19,491 |
| kvcached-llama | OK | 48.5 | 3881 | 4,521 |
| mooncake-llama | ? | — | — | — |

### default / unique

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-llama | 856.3 | 141.2 | 159.8 | 594.0 | 0 |
| kvcached-llama | 850.8 | 127.3 | 160.3 | 599.8 | 0 |
| mooncake-llama | failed | | | | |

### default / shared

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|
| baseline-llama | 1,123.3 | 23.5 | 33.1 | 452.3 | 0 |
| kvcached-llama | 1,120.0 | 27.1 | 34.9 | 455.2 | 0 |
| mooncake-llama | failed | | | | |

## Single model: pressure

| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|---:|

### pressure / reuse

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

## Two models on one GPU

| Mode | Status | Idle GPU MiB | Peak GPU MiB |
|---|---|---:|---:|

### both-llama

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

### both-qwen

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

### skewed-llama

| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |
|---|---:|---:|---:|---:|---:|

