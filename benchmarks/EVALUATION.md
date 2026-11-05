# Hybrid evaluation campaign

The adapter now has 43 passing CPU tests and real L4 correctness probes for both
models, with acknowledged native Store restores and exact full-set output parity.
CUDA multi-group corruption/miss/null-destination checks also pass. See
`results/hybrid_l4_adapter/`. These small-model probes are slower than baseline;
they establish integration correctness, not a latency or joint-policy benefit.
The older native composition results remain in `results/hybrid_l4_g6x/`.
The first two-model adapter probe lost all Qwen Store entries to Llama's global
LRU churn. Model retention floors corrected that failure in the subsequent
probe, which physically reclaimed Qwen pages and restored all 64 bundles on
return. Retention floors apply to both adapter policies; keep their configured
values matched in policy comparisons.

## Model downloads

Use the exact revisions in [weights/README.md](../weights/README.md). Both local
snapshots are complete, structurally validated, and fingerprinted. The GPU host
downloaded the same revisions and produced matching fingerprints. Evidence is
in `results/hybrid_setup/model_verification.json`. In the latest continuation,
shell networking and authenticated GitHub reads work; AWS uses the AWS MCP connector.

After downloads, run `prepare_hybrid.py` through the runners to fingerprint all
weight shards and tokenizer/config files. Do not substitute revisions silently.
Hugging Face credentials should stay outside Git and benchmark output.

## Plan and execution

`evaluate_hybrid.py plan` creates the experiment schedule without starting
servers or AWS resources. `run` invokes the prepared-host shell runners, and
`summarize` assesses their retained output. Use the same arguments for all three
actions; the saved plan rejects a changed configuration.

Required settings specify the aggregate GPU KV bytes, common total GPU memory
limit in MiB, actual hourly host/EBS/IPv4 cost estimate, and TTFT SLO. Choose
budgets from a GPU calibration run; the previous nominal settings alone do not
establish matching capacity. For example, with these four values already set:

```bash
python3 benchmarks/evaluate_hybrid.py plan \
  --output /home/ubuntu/results/hybrid_campaign \
  --gpu-kv-bytes "$GPU_KV_BYTES" \
  --gpu-total-limit-mib "$GPU_TOTAL_LIMIT_MIB" \
  --hourly-cost "$HOURLY_COST_USD" --ttft-slo-ms "$TTFT_SLO_MS"
```

Replace `plan` with `run` only on the prepared host. Start with `--suite
correctness`; use a new output directory for each suite. Do not launch the full
campaign before Llama's cold/restored output parity and Store GETs pass, and
Qwen's sparse boundary states have been validated. The adapter currently
requires synchronous scheduling; the driver enables it in every compared mode.

Three trials of the full suite produce 75 runs:

- Pressure correctness for Llama and Qwen in baseline, kvcached, Mooncake,
  independent adapter, and joint policy modes.
- A targeted burst and fresh matched idle-gap control in each mode. The idle
  gap uses that mode/trial's measured burst duration; mode order is randomized
  using the saved seed. Treatment precedes control to measure that gap.
- Qwen default and shared-long phases in every mode.

Server startup, cleanup, and fingerprinting are included in each runner's wall
time estimate. Request-phase throughput is separate. Account for other instance
idle/setup time when reporting the total experiment bill. Do not replace the
actual hourly price with the historical Spot price.

`BENCH_LLAMA_MODEL`, `BENCH_QWEN_MODEL`, `BENCH_MAX_MODEL_LEN`, `BENCH_VENV`, and
`BENCH_WEIGHTS` support additional model/context cases. Keep those in separate
campaign directories and verify that the connector supports their actual cache
geometry before calling them larger-model evidence.

## Measurements and validity

Every case retains its raw requests, runner log, configuration, command, exit
code, measured wall time, and estimated host cost. `resource_monitor.py` records
whole-GPU memory and the servers/Master process tree's proportional-set RAM
(PSS) once per second. RSS is also retained but may double-count shared pages.
Missing PSS or GPU measurements invalidate a comparison. Sampled peaks are lower
bounds on instantaneous peaks; startup peaks are not captured by this monitor.

The assessor recomputes p95 TTFT and SLO misses from request records, includes
failed requests as SLO misses, checks full request sets for parity, and rejects
pressure cases with zero adapter restores. Incomplete Store writes at the final
snapshot also invalidate a run. Baseline references can be assessed after the
entire randomized trial finishes; no request is hidden by comparing only the
intersection of successful request indices.

Requested flags alone are insufficient proof of matching budgets or geometry.
After inspecting actual worker cache configurations, Store capacity metrics,
native allocator telemetry, and memory traces, place a `validation.json` in each
run directory with evidence references and these verified fields:

```json
{
  "matched_geometry_verified": true,
  "matched_gpu_and_store_budgets_verified": true,
  "cross_model_reclaim_verified": true,
  "evidence": ["worker geometry artifact", "Store metric snapshot", "native reclaim trace"]
}
```

Set fields only when their evidence exists. `cross_model_reclaim_verified` is
required for adapter burst treatments. Native manager page releases do not by
themselves prove a physical CUDA unmap. The optional native mapping patch now
exposes separate confirmed counters; the CUDA smoke test checks their meaning.
The evaluator leaves a run invalid while evidence is absent. An `OK` status or
a lower return latency alone is insufficient.

The generated `evaluation.json` retains invalid cases and their reasons. It
does not pool timings across GPU hosts or claim calibrated prediction costs.
The policy cost defaults remain placeholders until measured. A performance
claim requires all planned cases to complete and pass validity checks.
