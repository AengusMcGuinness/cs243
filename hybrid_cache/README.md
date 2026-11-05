# Elastic GPU KV with retained prefixes

This single-host prototype connects kvcached's physical GPU pages to Mooncake's
DRAM Store. Each model runs in its own vLLM process. A shared SQLite catalog
tracks acknowledged prefix objects, capacity reservations, and donor commands.
`independent` and `joint` use the same transfer and restore implementation;
`joint` scores the donor page and its retention action together.

## Run on an L4

Use the pinned model snapshots in [weights](../weights/README.md), vLLM 0.30.0,
kvcached 0.1.6 at `04ccd1da0653d251622122d0695d72bb288fb8ec`, and Mooncake CUDA 13
0.3.13.post1. The benchmark scripts expect a prepared Ubuntu GPU host; paths can
be overridden through `BENCH_HOME`, `BENCH_VENV`, `BENCH_WEIGHTS`, and
`BENCH_REPO_ROOT`.

From the repository root on that host:

```bash
export BENCH_OUT_ROOT=/home/ubuntu/results/hybrid-new-run
export BENCH_GPU_KV_BYTES=1073741824
export BENCH_STORE_BYTES=6442450944
export BENCH_SYNC_SCHEDULING=1
export BENCH_MATCH_BLOCKS=1
export BENCH_MAX_CACHED_TOKENS=200000
bash benchmarks/run_one_remote.sh independent llama pressure
bash benchmarks/run_one_remote.sh baseline llama pressure
```

Run `joint` in a fresh output directory to exercise the joint policy. Use
`run_multi_remote.sh joint` for the two-model warm/burst/return experiment.
`BENCH_GPU_KV_BYTES` is the controller's aggregate KV budget; static baselines
split it across the two engines. Actual GPU allocation must also be checked in
the saved native metrics and resource samples. Model weights, activation memory,
and CUDA graphs consume additional GPU memory.

By default, each model's DRAM retention floor is the Store admission budget
divided by the engine count. A writer may replace its own old objects, and
other models may borrow space above a donor's floor. This prevents a long
unique-prefix burst from erasing an idle model's saved prefixes. The floor
applies to both adapter policies; `BENCH_MODEL_STORE_FLOOR_BYTES=0` reproduces
the earlier global-LRU behavior. Capacity reservations include pending writes
and deletions; only acknowledged objects count toward a retained floor.

The runners create unique namespaces, fingerprint models, launch a local Master,
and retain commands, request hashes, native allocator counters, Store counters,
and GPU/process memory samples. They refuse to overwrite an existing run.
See [evaluation instructions](../benchmarks/EVALUATION.md) for comparison gates.

## Lifecycle and failure behavior

- Only unreferenced prefix blocks can be reclaimed. Donor versions are checked
  on the scheduler thread before executing a command.
- Ordered worker RPCs gather dense views into owned CPU buffers before freeing
  GPU slots. Copies are batched across blocks; interleaved neighboring layers
  are excluded from the serialized payload.
- Pending writes consume shared capacity. A prefix becomes a hit only after
  the native Store acknowledges its PUT. Failed writes and staging pressure
  fall back to dropping the cached copy.
- Restores validate every object, checksum, shape, dtype, and cache group before
  any GPU write. Missing, corrupt, timed-out, or null-destination loads enter
  vLLM's recomputation path. Timed-out native reads retain their catalog pins
  until the underlying call finishes.
- Donor commands trim mapped reserve pages before acknowledgment. Reusing a
  mapped reserve page is excluded from projected physical memory growth.
  Physical unmaps are measured separately from logical block evictions.

For native physical counters, apply `benchmarks/patch_native_metrics.py` to the
pinned kvcached checkout before building its extension. Then run:

```bash
python benchmarks/native_mapping_smoke.py
PYTHONPATH=. python benchmarks/adapter_cuda_smoke.py --out /tmp/adapter-cuda-check
```

The second command starts its own temporary Master and uses real CUDA tensors
and native Mooncake to check dense multi-group restoration, neighboring blocks,
model isolation, corruption, missing objects, and null destinations. Synthetic
recurrent tensors do not prove a model's recurrent boundary semantics; the Qwen
serving checks are separate.

To check vLLM's serving-level recomputation after losing acknowledged objects,
use a fresh output root and run a pressure probe with
`BENCH_INJECT_FAILURE_MODE=missing` or `BENCH_INJECT_FAILURE_MODE=corrupt`.
The injector leaves the catalog entries ready, so the worker must detect the
failed load. `failure_injection.json` records the affected objects. These runs
are correctness probes and should be excluded from performance comparisons.

## Current boundary

The adapter requires one local GPU worker per engine, synchronous scheduling,
EngineCoreProc, prefix-cacheable groups, and equal group block sizes. The policy
uses a recency-based return estimate and configurable, initially uncalibrated
costs. It is a heuristic with native allocation/preemption as the final capacity
authority; donor plans are not allocation leases. This implementation targets
single-host DRAM over TCP. Conductor routing, SSD placement, and multi-host
transfers are later stages of the [design](../HYBRID_KV_CACHE_DESIGN.md).
