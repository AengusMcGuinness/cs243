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
export BENCH_RESTORE_MODE=packed
export BENCH_HARD_GPU_BUDGET=1
export BENCH_INSPECT=1
bash benchmarks/run_one_remote.sh independent llama pressure
bash benchmarks/run_one_remote.sh baseline llama pressure
```

Run `joint` in a fresh output directory to exercise the joint policy. Use
`run_multi_remote.sh joint` for the two-model warm/burst/return experiment.
`BENCH_GPU_KV_BYTES` is the controller's aggregate KV budget; static baselines
split it across the two engines. Actual GPU allocation must also be checked in
the saved native metrics and resource samples. Model weights, activation memory, CUDA graphs, and temporary restore buffers
consume additional GPU memory. `BENCH_HARD_GPU_BUDGET=1` enables atomic shared
physical-growth leases and native caps, disables page preallocation/reserve,
and preserves cached slots while shared capacity is free. Without this option,
the legacy controller target is soft. `BENCH_INSPECT=1` records actual worker
geometry and source hashes; matching flags alone do not prove matching usage.

By default, each model's DRAM retention floor is the Store admission budget
divided by the engine count. A writer may replace its own old objects, and
other models may borrow space above a donor's floor. This protects an idle model's existing saved entries from another writer. It
does not reserve empty capacity for future demotions. The controlled 3B campaign
exposed admission loss when the planner saw a full Store before considering
reclaimable over-floor entries. The current planner credits whole, unpinned,
acknowledged objects that the admission path can replace. Pending demotions
consume that credit across all models. Actual PUTs still reserve capacity
atomically and wait for acknowledged native deletions. Set
`BENCH_STORE_ADMISSION_MODE=free` to reproduce the original planner. The floor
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
- Packed restore acquires catalog pins once per request, runs four bounded
  native-read/checksum workers, retains immutable payload views, and transfers
  one owned pinned CPU slab. All submitted reads finish before a failed batch
  releases pins. The slab and GPU source survive through the completion fence.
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
uses a recency-based return estimate and configurable costs. The completed 3B
campaign supplies measured per-model costs through `BENCH_COSTS`; the default
placeholders are not calibrated. With hard-budget mode, logical scheduler
preflight requests growth, but each actual allocation must acquire a shared byte
lease and set a native mapping cap. Native allocation/preemption remains the
physical safety authority. This implementation targets
single-host DRAM over TCP. Conductor routing, SSD placement, and multi-host
transfers are later stages of the [design](../HYBRID_KV_CACHE_DESIGN.md).

`BENCH_RETURN_HORIZON_S` sets the exponential recency time constant (default
60 seconds). A longer value tests sensitivity to the workload's return interval;
it does not turn the heuristic into a learned probability. The prepared-host
[retention experiments](../benchmarks/RETENTION_EXPERIMENTS.md) compare the
admission and horizon changes separately. The larger-model 8K matrix is
complete, as are the separate 18-case larger-model 32K comparison and 42-case
L4 matrix with six recovery controls. The [central report](../report/hybrid_report.pdf) records the final
status and distinguishes cohorts.

## Measured status

The current 68-test CPU suite and native L4/L40S CUDA/fault checks pass.
The complete 42-case L4 retention matrix and six fresh host controls also pass
local replay. Longer-horizon cohorts repeat 28.4% of return prefill instead of
84.4%, but their return p95 remains 2.87s versus static's 91.4ms. The replacement
host has the same GPU/eight exposed CPUs but more RAM and a different price;
the report qualifies comparisons using the separate controls and cost basis.
Seven safe load-failure retries affect two independent-policy requests, with
baseline output parity and retry costs retained. All benchmark instances and
root disks are removed; the final 17-region audit is recorded with the results.
All 93 controlled prefix trials (51 L4, 42 L40S) restore complete prefixes with
output parity. The complete 42-case larger-model 8K matrix passes measured
geometry, physical budgets, reclaim/idle controls, and baseline output parity;
admission credit and the longer horizon do not improve that trace. Joint return
p95 remains about 1.3s versus static's 79ms, with 99% of return prefill repeated.
The 32K comparison also favors static: joint return p95 is 5.01s versus
static's 116ms, and joint repeats 99.3% of return prefill. All 1,296 requests
match baseline output. See the [central report](../report/hybrid_report.pdf) for
trial ranges and limits.

The earlier 18-case controlled 3B campaign also passes. Long-prefix restore can beat
recompute (Qwen 3B ~32K: 1.43s vs6.62s), while the complete policy comparison
still favors the static baseline on this trace. Joint drops low-value Llama
offloads but its recency heuristic also drops valuable Qwen prefixes. See the
[controlled results](../benchmarks/results/l4_profile/campaign01/README.md) and
[report](../report/hybrid_report.pdf) for the limits of those conclusions.
