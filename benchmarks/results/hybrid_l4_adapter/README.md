# L4 adapter validation — November 4, 2026

Host: one NVIDIA L4 on AWS `g6.2xlarge`, `us-east-1c`. See `setup.json` for
resource and runtime identity. The GPU remains active for the two-model runs at
this checkpoint. `VALIDATION.json` recomputes full-set output parity from the
raw records; every clean and injected-failure case below matches baseline for
all 64 prompts in both passes.

| Latest clean pressure probe | Baseline return p95 TTFT | Adapter return p95 TTFT | Restored bundles/blocks |
| --- | ---: | ---: | ---: |
| Llama, independent (`adapter03`) | 148.9 ms | 2,301.0 ms | 5,040 |
| Qwen, joint (`adapter03`) | 199.0 ms | 1,043.9 ms | 64 |

Both completed all 128 requests. The clean runs recorded no GET failures or
recomputations. The native CUDA smoke verifies physical mapping counters, and
the separate `adapter03/cuda-failure-smoke/result.json` verifies actual CUDA
multi-group restore, neighboring-block isolation, and corruption/missing/null
fallback. Synthetic state tensors are distinct from the Qwen model probes.

The `adapter04/missing` and `adapter04/corrupt` probes removed 3,577 and corrupted
3,579 acknowledged native objects before the return pass, leaving catalog hits
advertised. Both preserved exact full-set baseline output hashes through vLLM's
recomputation path. These fault probes are excluded from performance comparisons.

`adapter01` and `adapter02` preserve earlier integration iterations, including
high overhead and the initial smoke's lease-related removal failure. `adapter03`
uses the runtime whose SHA-256 is recorded in `setup.json`. Do not pool timings
across these revisions. These one-off small-model probes establish correctness;
the adapter is slower than baseline and its policy costs remain uncalibrated.
The balanced performance campaign has not been completed.

SQLite databases and WAL files are preserved locally and in the private S3
archives, and excluded from Git. Bucket: `cs243-hybrid-060795944533-us-east-1`;
keys: `runs/adapter02-results.tar.gz`, `runs/adapter03-results.tar.gz`, and
`runs/adapter04-faults.tar.gz`. Text logs, metrics, per-request records, and model
fingerprints are committed here. The pending two-model workflow archives its
results as `runs/adapter04-results.tar.gz`.
