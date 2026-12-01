# Raw run results

Every GPU run from the project, one compressed archive per run folder. Unpack one with `tar -xzf <name>.tar.gz`. Each folder holds per-run directories with the run configuration (`run.txt`, `config.json`), status, server and benchmark logs, and per-request records (`*_output_requests.json`).

| Archive | What it holds | Write-up |
|---|---|---|
| 2026-11-04-l4, 2026-11-04-l4-evictions | Midpoint: vLLM + kvcached on one L4, memory and eviction measurements | `cs243` repo, `cpu-offload` branch |
| 2026-11-05-l4-offload | Midpoint: CPU retention of reclaimed prefixes (34 / 177 / 75 ms) | `CPU_RETENTION.md`, `cpu-offload` branch |
| 2026-11-06-hybrid-diagnosis, 2026-11-07-alternating | Midpoint: two-model hybrid and alternating-burst diagnosis | `hybrid-diagnosis` branch |
| 2026-11-13-prism, 2026-11-14-prism | First Prism bring-up runs | — |
| 2026-11-15-prism-ref, -ref-fix, -ref-corrected, -repeat | Prism Figure 5 reproduction, the S-Partition fix and repeats | `ref/README.md` |
| 2026-11-15-prism-multiturn | Multi-turn workload with prefix caching | `ref/README.md` |
| 2026-11-18-prism-kvstore, -kvstore-r4 | Mooncake retention in Prism, rounds 1 and 2 | `kvstore/README.md` |
| 2026-11-19-longctx, -longctx2, -longctx3 | Long-context comparisons (Prism, prismfix, ours) | `kvstore/README.md` |
| 2026-11-20-shortans | Short-answer workload (the +0.22 result) | `kvstore/README.md`, `kvstore/results/shortans/` |
| 2026-11-21-pd | First disaggregated smoke runs | — |
| 2026-11-27-pdcond | Disaggregation, conductor, burst and Figure 5-on-4-GPU runs | `kvstore/README.md`, `kvstore/results/pd/` |
