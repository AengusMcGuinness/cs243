# Primary trace campaign: mechanism audit

The joint policy removes expensive Llama Store writes, but the optimized
configuration creates more physical page churn and still has poor observed
SLO attainment. These are **diagnostic observations, not a correctness-qualified
performance result**: all 12 native/system cases validate, while strict client
comparison finds 116 output-hash mismatches among 518 common-success,
non-static comparisons. This audit does not attribute their cause.

The campaign used one L4 on `i-0e432f2c694e7ca2f` (`g6.4xlarge`, 16 visible
vCPUs), three prespecified source windows, and four treatments. Each treatment
received 263 offered requests across the windows. `joint-pooled` changes
staging allocation, CPU assembly, **and** local/global reclaim order relative
to `joint-fresh`; their separate effects cannot be identified from this matrix.

## Observed request outcomes

SLO-good means arrival-based TTFT ≤5 s and TPOT ≤0.1 s. Deadlines count against
all-offered SLO attainment. Dollar values below are **medians of the three
window-specific workload-window ratios**, all using the same estimated
$1.0573342466/host-hour. They exclude startup and are not an invoice. No pooled
latency percentile is calculated; successful-only latency comparisons cover
different request populations.

| Treatment | SLO-good in windows 1 / 2 / 3 | Completed / 263 | Deadlines | Median SLO-good / estimated workload dollar |
|---|---:|---:|---:|---:|
| Static | 23 / 12 / 8 | 188 | 75 | 107.37 |
| Independent | 9 / 8 / 8 | 168 | 95 | 69.63 |
| Joint, fresh | 11 / 8 / 6 | 185 | 78 | 70.96 |
| Joint, pooled | 7 / 12 / 7 | 186 | 77 | 58.60 |

Even the descriptive outcome is mixed: pooled joint completes one more request
than fresh joint and has one more SLO-good request in total, but loses four
SLO-good requests in window 1 relative to fresh joint and has a lower
window-median SLO-good/$ ratio. Three different windows are not three repeated
trials or evidence of statistical significance.

## Retained data versus useful reuse

The following are **sums of additive before/after counter deltas across the
three windows**, separately for each model. GiB means 2^30 bytes. PUT bytes
count acknowledged serialized payloads; restore bytes count decoded payload
loaded by the connector. Repeated movement of the same data counts repeatedly.
Prompt-source counters include processed/reprocessed work, not unique offered
prompt tokens or only successful client requests.

| Treatment / model | PUT GiB | Restore GiB | Computed prompt tokens | GPU-hit tokens | External-transfer tokens | Preemptions |
|---|---:|---:|---:|---:|---:|---:|
| Static / Llama | — | — | 794,485 | 89,632 | 0 | 5 |
| Static / Qwen | — | — | 809,931 | 293,616 | 0 | 0 |
| Independent / Llama | 80.66 | 2.79 | 818,241 | 100,144 | 18,272 | 66 |
| Independent / Qwen | 24.11 | 2.60 | 786,939 | 251,760 | 64,848 | 89 |
| Joint fresh / Llama | 0 | 0 | 862,929 | 100,992 | 0 | 85 |
| Joint fresh / Qwen | 23.68 | 5.05 | 737,787 | 223,408 | 142,352 | 87 |
| Joint pooled / Llama | 0 | 0 | 863,441 | 100,480 | 0 | 126 |
| Joint pooled / Qwen | 23.67 | 5.05 | 727,323 | 243,376 | 132,848 | 150 |

Thus joint control eliminates 80.66 GiB of Llama PUT traffic relative to this
independent composition. Qwen's processed-token cache fraction
`(GPU-hit + external) / (compute + GPU-hit + external)` rises from 26.61% for
static to 33.14% for fresh joint and 34.09% for pooled joint. Llama's fraction
is only 10.42% for pooled joint versus 10.14% for static. Better Qwen reuse
does not establish a system-level win: Llama still performs more observed
prefill work and both models experience substantially more preemptions.

## Allocator churn and admission pressure

Counts below are also sums across windows. A denied allocation or
`waiting_for_reclaim` event is an **attempt**, not a unique client request.
Native unmaps measure physical page-bundle turnover, not Store transfer bytes.

| Treatment | Initial growth denials, Llama / Qwen | Waiting-for-reclaim attempts, Llama / Qwen | Executed donor commands | Native unmaps, Llama / Qwen |
|---|---:|---:|---:|---:|
| Independent | 8,014 / 6,403 | 6,838 / 4,056 | 237 | 459 / 87 |
| Joint fresh | 10,744 / 7,301 | 9,184 / 5,101 | 219 | 361 / 101 |
| Joint pooled | 10,152 / 6,689 | 8,761 / 4,929 | 1,144 | 1,092 / 178 |

Pooled/global-first joint has 5.22× as many executed donor commands and 2.75×
as many physical unmaps as fresh/local-first joint. Its unmapped physical KV
volume is 72.23 GiB versus fresh joint's 26.84 GiB. It also records 2,907
post-global local-reuse fallbacks (1,181 Llama; 1,726 Qwen): invoking global
planning first does not eliminate local reuse. The old
`local_reuse_bytes_before_global` counter is a repeatedly assessed growth
estimate and must not be interpreted as bytes actually copied or reclaimed.

The shared lease audit records 25,311 / 32,330 / 38,012 cap-denied acquisition
attempts for independent / fresh joint / pooled joint. These include retries,
so their totals are not directly comparable to distinct requests. Store
admission rejects 3,084 objects in independent, 165 in fresh joint, and 168 in
pooled joint. Recorded native allocator/free/page-allocation failure counters,
native GET error/miss counters, validation failures, and native-read deadline
counters are zero. Independent records one lookup-to-pin miss. The 325 client
request deadlines therefore must not be relabeled as native GET timeouts.
These observations neither explain nor resolve the output-hash failures.

## Budgets and post-replay background work

All three static runs inspect 2,146,959,360 logical KV bytes per model, totaling
4,293,918,720 bytes (1 MiB below 4 GiB after block rounding). All nine adapter
runs reach, and do not exceed, 4 GiB in both peak committed and resident KV
audits. Store segments are 6 GiB, catalog admission is 5,153,960,755 bytes,
and per-engine staging is 2 GiB. These are deliberately tight matched budgets;
the experiment is not an optimized full-VRAM L4 deployment.

| Treatment | Maximum sampled GPU MiB across windows | Maximum sampled process-tree PSS MiB |
|---|---:|---:|
| Static | 18,468 | 6,156.3 |
| Independent | 18,724 | 17,191.7 |
| Joint fresh | 18,288 | 14,345.4 |
| Joint pooled | 18,284 | 13,867.7 |

Sampling is approximately 1 Hz and excludes startup; short peaks can be
missed. Process-tree PSS is not total machine RAM use.

The snapshots following replay add no untimed write drain. At `w1-independent`
after-trace capture, one object remains pending and Llama holds 294,019,360
staged PUT bytes (280.40 MiB). Other adapter after-trace snapshots report zero
pending objects and staged bytes. All nine report zero active read pins,
pending donor commands, and growth leases at that capture. Busy work is
reported, rather than used to reject an otherwise bounded case. A nonzero
campaign exit from the first checkpoint's verification problem is likewise
separate from native validity and client outcomes.

## Evidence and limits

Primary files are under
[`benchmarks/results/optimization_20261106/attempt02/`](../benchmarks/results/optimization_20261106/attempt02/):
`CONFIG.json`, `RUN_ORDER.json`, `HOST.json`, and each case's `CASE.json`,
`multi/MODE/model-fingerprints.json`, `geometry-*.json`, `hybrid_metrics_{before,after}_trace.json`,
`{llama,qwen}_metrics_{before,after}_trace.prom`, resource samples, and
`trace-replay/result.json`. The published analysis files are `SUMMARY.json`,
`SYSTEM_VALIDATION.json`, and `CLIENT_COMPARISON.json`.

SHA-256 provenance:

- Frozen CONFIG: `620f0f69a40cdb86de9d306c218e7a77f2cac1d322a6e807a0b729808b10f55f`.
- RUN_ORDER: `2037d1f96d8263ea612e81e0cad001f9aeb6398e6163e8024e973d802001a5c8`.
- HOST: `1cdcf6572ea0e18f1e6e44e274cf2ce93ba91b02edc859a4f2473c8171a8194c`.
- Published SUMMARY: `d7f859ec23e5aee7c1a07484b77c38563d3d9ea3722d98637c1cc77453e9ff33`.
- Published SYSTEM_VALIDATION: `a30d5164f13d4f13cb589c62a776e7cf3b593108841cf06b7447b619d66ff5f6`.
- Published CLIENT_COMPARISON: `90ade082ca3ea7a4affdf3e83db61d7d901707026dde6891329e55ce1caf699c`.
- Launch/cleanup INSTANCE record: `a5ee518270bf1fed451ea69e978272d58e02edc851a6585e6122c54ec6f96343`.
- Raw mechanism-input digest: `95137cc5723237c65b5fba11aa95d3128224c10222c480076b41a04c4be2ae78`.
  This hashes the canonical, sorted relative-path → file-SHA256 map for 153
  files: the three root metadata files; each case's CASE, replay result,
  fingerprints, initial two geometries, four engine Prometheus snapshots,
  GPU CSV and resource JSONL; and both catalog snapshots for each adapter case.
  Canonical JSON uses `sort_keys=True, separators=(',', ':')` before SHA-256.

Calibration coefficients were carried over from the earlier L4 study. The
native audit verifies their model mapping and page geometry; it does not
establish their accuracy on the 16-vCPU host and changed transfer path.
No correctness-qualified speedup, representative production-wide ranking,
or isolated benefit of pooled staging follows from this campaign.
