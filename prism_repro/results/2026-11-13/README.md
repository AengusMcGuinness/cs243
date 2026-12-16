# Prism reproduction on one L4: first results (2026-11-13)

Two Llama-3.2-3B-Instruct engines (vLLM 0.30.0 defaults: async scheduling, CUDA graphs,
chunked prefill; prefix caching off) on one g6.2xlarge (NVIDIA L4, 24 GB), upstream
kvcached at 9cad682. Static partition = 3 GiB of KV cache per engine
(`--kv-cache-memory-bytes`); kvcached = one shared, elastic pool. Prompts are 1913
random tokens, outputs 162 tokens, Poisson arrivals, seed 1 (overhead) / 2 (memory).

## Overhead (Prism Fig. 14), `ovh-*`, 120 s per point

| req/s per model | static TPOT | kvcached TPOT | overhead |
|---|---|---|---|
| 0.1 | 44.4 ms | 44.8 ms | +1.0% |
| 0.2 | 56.8 ms | 57.0 ms | +0.4% |
| 0.3 | 79.5 ms | 80.5 ms | +1.1% |
| 0.4 | 89.8 ms | 91.6 ms | +2.1% |
| 0.5 (saturated) | 97.2 ms | 96.3 ms | -1.0% |

TPOT averaged over both models. One run per point. Prism reports +3-5% on an A100.

## KV memory follows load (Prism Fig. 6), `mem-*`, `memtime.png`

m1 at 0.9 req/s and m2 at 0.1 req/s for 150 s, then swapped. TTFT (s), mean / p95:

| | static 3 GiB each | kvcached |
|---|---|---|
| m1 busy (0-150 s) | 0.65 / 1.22 | 0.49 / 0.92 |
| m2 busy (150-300 s) | 8.68 / 16.1 | 1.83 / 6.1 |

With kvcached the busy engine grows to 4-4.8 GiB while the idle one shrinks to about
0.6 GiB. One kvcached request (of 288) failed with "Server disconnected"; not yet
investigated.

Reproduce: `bash prism_repro/queue_overhead.sh "0.1 0.2 0.3 0.4 0.5" 120 ovh` and
`bash prism_repro/queue_memtime.sh 0.9 0.1 150 mem` on the server, then
`python3 prism_repro/summarize.py RUN_DIRS` and `python3 prism_repro/plot_memtime.py`.
