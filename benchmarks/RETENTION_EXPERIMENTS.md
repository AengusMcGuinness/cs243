# Retention follow-up protocol

Status: resumed preparation. No follow-up GPU result is available yet. The
existing report and campaign01 evidence describe the original policy.

The follow-up separates Store admission from the return-probability heuristic:

| Variant | Planner capacity | Recency time constant | Modes |
|---|---|---|---|
| legacy | Immediately free bytes | 60 s | baseline, independent, joint |
| headroom | Free + safely replaceable whole objects | 60 s | independent, joint |
| horizon | Immediately free bytes | 600 s | joint |
| combined | Free + safely replaceable whole objects | 600 s | joint |

There are 42 physical cases per model pair: three trials, each with a fresh
burst treatment and a matched-duration fresh idle control. Variant order is
blocked; mode order is randomized within trials. This limitation must accompany
comparisons. Later variants explicitly reference the same measured static
baseline; shared baseline files are not additional trials. All variants use the
same source and transfer path. The 600-second time constant is a trace-tuned
sensitivity setting, not a learned predictor or evidence of generalization.

The prepared-host runner is `run_retention_experiments.py`. It records plans
and environment settings, checkpoints through `BENCH_CASE_CHECKPOINT`, checks
actual geometry and physical budgets with `validate_campaign.py`, and then
checks request parity and SLO/cost evidence with `evaluate_hybrid.py`. It refuses
to call a comparison valid unless both gates pass. A failed case stays intact;
successful cases can resume from their manifests with identical source/config.

## L4 comparison

Reuse the pinned BF16 Llama 3.2 3B and Qwen 2.5 3B snapshots and calibrated costs
from campaign01. Keep 4 GiB aggregate GPU KV, 6 GiB Store, and a 22,000 MiB
whole-GPU ceiling. Use the same 32 moderate requests/model, six Qwen 8K warm
requests at concurrency two, and 16 Llama 8K burst requests at concurrency four.
Set the same layouts, block size 16, synchronous scheduling, packed restores,
two-GiB staging, native hard caps, and geometry inspection as campaign01.

Example, after exporting those prepared-host environment settings:

```bash
python benchmarks/run_retention_experiments.py run \
  --output /home/ubuntu/results/retention-l4 \
  --costs benchmarks/calibration/l4-3b-8k.json --return-horizon-s 600 \
  --gpu-kv-bytes 4294967296 --gpu-total-limit-mib 22000 \
  --store-bytes 6442450944 --hourly-cost ACTUAL_HOST_EBS_IPV4_RATE
```

Use `plan` instead of `run` to seal all 42 cases without starting servers.

## L40S larger-model comparison

Use one `g6e.4xlarge` (16 vCPUs, 128 GiB host RAM, 48 GB L40S), subject to
verified regional G/VT Spot quota and live capacity. Run sequentially after the
L4 host is terminated so the combined Spot vCPU usage stays within 16.

Pinned snapshots:

- `meta-llama/Llama-3.1-8B-Instruct`, revision
  `0e9e39f249a16976918f6564b8830bc894c89659`.
- `Qwen/Qwen2.5-7B-Instruct`, revision
  `a09a35458c702b33eeacc393d103063234e8bc28`.

First validate complete snapshots and record fingerprints, then run native CUDA
checks and single-model cold/local/DRAM length sweeps with three trials per
length. Use 8 GiB staging for Llama's approximately 4 GiB 32K KV prefix.
Use `BENCH_GET_TIMEOUT_S=30` for these long-prefix sweeps so a five-second
deadline cannot turn a slow full restore into an unlabelled recomputation.
Every trial must still show complete restoration and zero recomputations.
`validate_restore_sweep.py` checks every full block and its payload size against
the inspected worker geometry, as well as output equality and zero load failures.
`calibrate_costs.py` rejects partial restores even when outputs match. Historical
uninspected archives require an explicit recorded `--block-size` fallback.
Derive new model-specific 8K costs from these L40S measurements, rather than applying
L4/3B costs to larger models.

A candidate paired budget is 6 GiB GPU KV plus 12 GiB Store, with a 45,000 MiB
whole-GPU ceiling. Confirm measured startup and restore headroom before sealing
the campaign. The six Qwen 7B 8K prefixes require about 2.63 GiB KV, so the old
2 GiB/model static allocation would invalidate the idle control. Keep request
counts, concurrency and the 1,000 ms TTFT SLO fixed across modes on this host.
If preflight requires a budget change, record it before any compared trial.

The larger-host follow-up also includes a separately sealed 32K trace, using
the same two models with 8 GiB GPU KV and 12 GiB Store. Two Qwen 32,736-token
prefixes fit a static 4-GiB share. Warm/return concurrency is one to bound the
temporary GPU restore slab; eight Llama 32K burst requests run at concurrency
two. Use independently measured 32K costs, the longer horizon, and reclaimable
Store admission for three modes, three trials, and burst/idle pairs (18 cases).
Both larger-host traces use a maximum of eight scheduled sequences, which
covers the client concurrency and limits graph memory. Keep that cap identical
across modes. A baseline preflight must verify weights, KV and temporary memory
fit before comparisons. The 8K and 32K traces have different budgets/workloads;
compare policies within each trace.

## Evidence and cleanup

Measure post-burst ready Qwen bytes, full contiguous prefix reuse, physical
unmaps, demotion cost, restore/recompute counters, p95 TTFT, SLO-good requests
per dollar, and peak GPU/host memory. A Store GET count does not establish that
the warmed data survived the burst. Keep complete request sets and failures.
The opt-in prefix audit records exact prompt-to-block identities when a request
finishes. Each catalog snapshot reports total ready blocks and the contiguous
Store prefix per prompt. A hole terminates that contiguous prefix; pending PUTs
do not count. These are Store-only measurements and exclude GPU-resident blocks.

Every disposable host needs terminate-on-shutdown, encrypted root storage with
delete-on-termination, an absolute expiry timer, and the idle guard. Archive
each completed case and partial final results to the private project S3 bucket.
After local retrieval, terminate the host and verify its root volume is gone.
Leave unrelated account resources alone. Commit and push code/report/results
checkpoints during execution; weights and credentials stay outside Git.
