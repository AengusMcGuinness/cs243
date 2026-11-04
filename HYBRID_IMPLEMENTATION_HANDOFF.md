# Hybrid implementation checkpoint — 2026-11-04

User requested this checkpoint before restarting with network access enabled.

## Checkout

- Repository: `/home/aengus/243/cs243`.
- Working branch: `hybrid-kv-cache`, based on `origin/kv-benchmarks` at
  `11a01e2`. `main` contains only the earlier infrastructure setup.
- The parent `/home/aengus/243` directory is not a Git checkout.
- Do not interpret this checkpoint as a completed or GPU-validated hybrid.

## What was implemented

- `hybrid_cache/core.py`: stable namespace/model/prefix keys, checksummed
  multi-buffer bundles, a shared SQLite admission catalog, acknowledged-write
  publication, bounded asynchronous owned-buffer PUTs, GET timeouts, read pins,
  conservative accounting after deletion failures, and page/block/byte counters.
- `hybrid_cache/control.py`: shared whole-page candidate plans across models,
  independent and joint policies, model floors, residence time, and command
  versions. kvcached's native allocator remains the physical-budget authority;
  controller plans are not allocation leases.
- `hybrid_cache/connector.py`: an **experimental, unexecuted** external vLLM
  connector for the pinned stack. Hooks kvcached `_evict_block_ids`, snapshots
  all available cache groups through an ordered worker RPC before freeing,
  serializes dense tensor contents rather than stride-sized regions, and uses
  vLLM load-error reporting with `kv_load_failure_policy=recompute`.
  An idle engine polls controller commands on its scheduler thread.
- The connector currently requires vLLM 0.30.0, kvcached 0.1.6 at the pinned
  source, a single local worker, synchronous scheduling, equal group block
  sizes, and all groups prefix-cacheable. It rejects unsupported configurations.
  CPU snapshots are the transfer-lifetime boundary: background I/O never gets
  GPU addresses. No asynchronous GPU scheduling support is claimed.
- `benchmarks/prepare_hybrid.py`: per-run namespaces/configuration and full
  safetensors/tokenizer/config content fingerprints. Aggregate Store capacity
  is divided among engine contributions; admission uses 80% for headroom.
- `benchmarks/hybrid_metrics.py`: reads catalog/counter snapshots.
- `benchmarks/run_config.sh` plus edits to both remote runners: new
  `independent`/`joint` modes, configurable paths/model snapshots, explicit
  aggregate GPU KV/Store budgets, optional matched block sizes, stable hashes,
  recomputation fallback, adapter snapshots, and refusal to overwrite outputs.
  Old `hybrid` remains the original flag composition; `composition` aliases it.
- `tests/test_hybrid.py`: 14 CPU tests for identity, dense interleaved payloads,
  complete-group validation, concurrent budget reservations, stale completion,
  native failure, deletion failure, staging backpressure, buffer ownership,
  timed-out read pins, and donor/tier policy constraints.

## Diagnosis found

The recorded Llama pressure composition logged `pools=16 page_bytes=32768`
and transferred 8,388,608 bytes per Store key. Dense logical payload is
16 × 32,768 = 524,288 bytes: a factor of 16 less.

The vLLM 0.30.0 `RankLocalStoreLayout.register_kv_caches` fallback records
`cache.stride(0) * cache.element_size()` as both address stride and transfer
length for each layer view. For interleaved Llama views that stride includes
all layers, causing repeated overlapping transfers. This source-derived
explanation and the CPU layout reproduction support write amplification as a
cause of churn, but a corrected live run must still confirm the GET-hit fix.

The multi-model Master actually reported **6 GiB total** (two 3 GiB embedded
segments), despite earlier prose calling it a 3 GiB Store. Preserve historical
raw files; correct the report/design interpretation when updating them.

## Verification completed

`python3 -m pytest -q tests/test_hybrid.py`: 14 passed.

Python compilation and `bash -n` succeeded for the new package/helpers and
modified shell runners. These checks do not validate vLLM integration, CUDA
page lifetime, model output parity, or Mooncake wheel behavior.

## Environment and access

- The user successfully cloned the repo in another pane and reports successful
  login. Do not ask them to replace or upload keys.
- This agent shell repeatedly failed DNS resolution for GitHub and AWS STS;
  STS failed with `Could not connect to the endpoint URL`, not an expired-login
  response. The sandbox had restricted network access. Authentication was not
  independently verified from this shell.
- `gh auth status` in this restricted shell reported an invalid credential;
  this was not sufficient evidence that the user's working-pane login failed.
- The separate GitHub connector listed account `harve27` and could not access
  private `AengusMcGuinness/cs243`, but could read public kvcached/vLLM source.
- `kvcache/` and `mooncake/` submodules were empty at the last check. A pending
  request asked the user to initialize them from their working pane. Recheck.
- Pinned reference source was fetched through the connected GitHub API into
  `/tmp/cs243-reference/` (not committed). It includes kvcached patches,
  manager, model runner, page eviction index, and vLLM connector/layout files.
- No PyTorch/vLLM package or working NVIDIA driver was available locally.
- **No EC2 instance was launched. No AWS resources were changed. No GPU
  evaluation was run. Spot termination is still independently unverified.**
- Previous hosts to verify from `benchmarks/HANDOFF.md`:
  `i-0a2028f27079a5495` and `i-06a593e3dd90d5ecf`, region `us-east-1`.
  Leave unrelated `i-0d859b411f4481065` alone.

## Required continuation

1. Verify AWS identity/connectivity and recorded termination, then initialize
   pinned submodules and read their AGENTS instructions. Review the unexecuted
   connector against the installed vLLM/kvcached APIs before a GPU smoke test.
2. Audit engine construction/binding and worker RPC ordering; synchronous-only
   restrictions are intentional. Test Llama first, then Qwen atomic state
   bundles. Use exact greedy parity on matched geometry and forced eviction.
3. Tighten runtime observability and bounds: current page counters describe
   page bundles, partial retention, or destination bundles touched; native
   physical-unmap counters still need explicit capture. Host staging accounting
   bounds in-flight payloads, not all temporary serialization copies or RSS.
   Policy cost defaults (10/2/1 ms) are placeholders, explicitly marked
   uncalibrated. Measure costs before interpreting policy performance.
4. Review controller freshness, startup/shutdown polling, Store fragmentation,
   failover and queued work behavior on the actual stack. Review/report any
   remaining integration issues; do not promote this checkpoint to baseline
   status just because unit tests pass.
5. Finish the decisive evaluation campaign/summarizer. The existing runners
   now support adapter modes, but randomized repetitions, cost/SLO accounting,
   resource/parity validity gates, process RAM sampling, and full campaign
   orchestration remain to implement. Match synchronous scheduling across
   **all** compared systems using `BENCH_SYNC_SCHEDULING=1`. Match/check actual
   GPU memory as well as configured GPU KV bytes; static vs elastic settings
   alone do not prove equal budgets. Record the full Store segment capacity
   separately from admission and per-engine staging budgets.
6. Run single-model pressure/GET correctness, then the targeted burst and
   matched idle gap controls, three balanced trials, Qwen shared-prefix cases,
   and larger models or trace traffic. Preserve fresh output directories.
7. Update `HYBRID_KV_CACHE_DESIGN.md`, `benchmarks/HANDOFF.md`, and
   `report/report.tex`/PDF. These historical documents have **not** yet been
   updated with implementation or new performance claims. There are no measured
   hybrid performance results to insert yet. Remove projected benefits as
   conclusions; report blocked/unmeasured results honestly.

The closest prior systems were reopened in primary sources this session:
Aegaeon (SOSP 2025 PDF), Mooncake/HiCache design, LMCache arXiv:2510.09665,
PEEK arXiv:2607.02525, MSched arXiv:2512.24637, and predictive multi-tier
management arXiv:2604.26968. Keep the claim restricted to a **tested** donor-model
plus completed-prefix tier decision versus the independent adapter. Integration,
tiering, proactive migration, and queue-informed eviction already exist.
