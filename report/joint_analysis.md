# Joint Failure Analysis: Why Hybrid Loses to Static

Cross-reference of `dylan-is-cool:report/analysis_issues.md`, `hybrid-diagnosis:DIAGNOSIS.md`,
and `failures:FAILURE.md`. Every claim below is verified against repo code or measured data.
Sources are pinned to files and line numbers. Claims that could not be verified are labeled
**UNPROVEN**; claims that were wrong in one of the input reports are labeled **CORRECTED**.

---

## Verified facts (pre-analysis)

| Fact | Source | Value |
|---|---|---|
| Burst concurrency | `manifest.json` `BENCH_BURST_CONCURRENCY` | **4**, not 16 |
| Burst requests | `manifest.json` `BENCH_BURST_REQUESTS` | 16 total, 4 at a time |
| Active Llama KV during burst | 4 × 8,192 tokens × 112 KiB/token | ~3.5 GiB |
| Calibration wired in | `hybrid-config.json` `costs_are_calibrated: true` + `model_costs` entries | Confirmed |
| Qwen demote threshold | `calibration/l4-3b-8k.json`: 178.01 / (258.63 − 51.39) | p > 0.859 |
| Qwen age threshold (H=60s) | −60 × ln(0.859) | **9.12 s** |
| Joint: Qwen pages dropped during burst | `hybrid_metrics_after_skewed.json` counters | 24 of 24 |
| Joint: Qwen pages demoted during burst | same | 0 |
| Independent: Llama bytes demoted | `hybrid_metrics_after_skewed.json` | **11.44 GiB** into 6 GiB store |
| Independent: Qwen pages saved / dropped | same | 10 saved, 13 dropped |
| Joint: Qwen GPU mapped after burst | `models` list in `after_skewed` | **432 MiB** |
| Joint: Qwen blocks restored | `after_return` counters | 446 blocks (return-phase churn, not burst retention) |
| Load failures in joint L4 | `LOAD_RETRY_READOUT.json` | 0 native GET failures; 7 timeout events in independent only |
| `_reads >= 2` behavior | `core.py:368` | Returns `None` → recompute, not a queue |

---

## Ranked issues

### 1. Joint's recency rule discards all Qwen pages — the proximate cause

**Status: PROVEN by measured counters + calibration math.**

`core.py:514`:
```python
worth_saving = c.probability * (c.prefill_ms - c.restore_ms) > c.demote_ms
```
With calibrated L4 values (`l4-3b-8k.json`):
- Qwen: `p × (258.63 − 51.39) > 178.01` → requires `p > 0.859`
- With `H = 60s`: `p = exp(−age/60)` crosses 0.859 at **age = 9.12 s**
- Qwen's warm pages are older than 9.12 s when Llama's burst forces reclaim

Measured result: `hybrid_metrics_after_skewed.json` shows **24 Qwen pages evicted, 24 dropped, 0 demoted** in trial r1 joint. The rule works as written — this is a policy design failure, not a bug.

The 600s horizon variant cuts repeated return prefill from 84.4% to 28.4%, confirming the horizon is causal for Qwen demotions. But joint return p95 stays at ~2.87s even at 600s — so fixing the probability alone is insufficient.

**For Llama**: `p × (68.90 − 37.16) > 126.99` requires `p > 4.0`. Demotion is never profitable for Llama at any age. Calibration is correct; the synchronous implementation cost makes the inequality unsatisfiable.

---

### 2. Independent mode: Llama snapshots its own evictions, filling the Store

**Status: PROVEN by measured counters.**

`connector.py:evict()` runs for every eviction — not just cross-model reclaim. In independent mode, Llama saves its own burst blocks.

Measured (`hybrid_metrics_after_skewed.json`, independent trial r1):
- Llama demoted: **11.44 GiB** (6,685 blocks) into a **6 GiB** Store
- Store was overfilled multiple times; LRU eviction thrashed
- Qwen reclaimed: 23 pages — 10 saved, **13 dropped** because Store was full from Llama
- Synchronous snapshots serialized with Llama's compute: burst time **22s → 42.8s**

Joint avoids this only because its recency rule never marks Llama pages worth saving (issue 1 above) — not by design. DIAGNOSIS D2 fix (`retain_own_evictions=0`, implemented on `hybrid-diagnosis`) is a one-line behavioral gate that removes most synchronous snapshot cost from independent mode.

---

### 3. Workload asymmetry: static never pays restore cost

**Status: PROVEN by geometry.**

Qwen warm set: 6 prompts × 8,192 tokens × 36 KiB/token = **1.73 GiB**. Static share = 2 GiB. Warm set fits. Llama's burst cannot touch Qwen's 2 GiB slice. Qwen's return requests hit GPU cache directly → 91ms p95.

Joint pools 4 GiB. Llama's burst (3.5 GiB active KV at concurrency 4) forces Qwen reclaim. Qwen must restore from DRAM → 2,978ms p95.

The 32x regression is a regime comparison — restore vs. no-restore — not a tuning problem. No controller fix closes this gap without either (a) preventing Qwen reclaim via a floor, or (b) prefetching Qwen blocks back before returns. Neither is implemented.

**CORRECTED** (from `analysis_issues.md`): stated burst needed 14.68 GiB (16 concurrent). Actual concurrency is 4; active KV is ~3.5 GiB. A floor is therefore applicable to this workload. But with a 4 GiB budget, the maximum floor that leaves Llama enough room is **~512 MiB per model**, not 1 GiB.

---

### 4. 432 MiB of Qwen GPU survives the burst — but it's not usable warm context

**Status: PROVEN.**

`models` list in `after_skewed` for joint trial r1: Qwen has **452,984,832 bytes = 432 MiB** mapped after Llama's burst. So DIAGNOSIS is correct that not every byte of Qwen's allocation disappeared.

But the return metrics show 446 Qwen blocks restored during the **return phase**, not from burst-time retention. `after_return` counters show 2,657 more Qwen evictions during return. The 432 MiB is fragmented residual from Qwen's own burst, not a preserved warm prefix set. The 446 restored blocks come from return-phase self-churn: Qwen and Llama evict each other's blocks as Qwen reclaims GPU memory back.

**DIAGNOSIS D3** is correct: Qwen returns into ~450 MiB of GPU, two concurrent 8,192-token Qwen prompts need ~576 MiB (16,384 × 36 KiB), causing eviction churn during the return itself.

---

### 5. The controller never decides whether lending is worth doing

**Status: CODE VERIFIED, causal contribution UNPROVEN.**

`control.py:plan()` triggers reclaim whenever `additional_bytes > 0`. It minimizes donor loss per released byte via `choose()`. It does not:
- Estimate the recipient's queuing benefit from the extra GPU memory
- Compare recipient benefit against donor loss
- Choose to queue the recipient instead of reclaiming from the donor

In this workload, Llama's burst gains ~0.71s (3.2% of 22s) from borrowing Qwen's memory. The donor loses 32× TTFT. That trade is not evaluated anywhere in the control path. A "queue instead of lend" option is architecturally absent.

---

### 6. Synchronous snapshot blocks the eviction critical path

**Status: CODE VERIFIED, magnitude from calibration.**

`connector.py:evict()` line 702: `collective_rpc(worker_snapshot, ...)` blocks until complete.

`connector.py:snapshot()` lines 245–272:
1. `torch.cuda.synchronize()` — fence
2. `torch.stack([...]).cpu()` — blocking D2H across all selected blocks
3. `torch.cuda.synchronize()` — second fence
4. `tier.submit(...)` — async (not on critical path)

GPU blocks freed only after (line 707: `self.original_evict(block_ids)`).

Calibrated cost: `demote_cost_semantics: "synchronous reset boundary; async write drain excluded"`. Measured demote_ms: 127ms (Llama), 178ms (Qwen) per page. This is the cost of the synchronous RPC + D2H, not I/O.

Impact: for independent mode this serializes with Llama's burst compute across 97+ pages. For joint mode this affects only the 0 Qwen pages actually demoted (issue 1 means all are dropped), so it's not the primary explanation for joint's return p95.

**Write-through demotion** (copy while block still GPU-resident, unmap becomes cheap) would address this. Requires: dedicated CUDA stream for D2H, block-generation tracking, preallocated pinned slabs. FAILURE.md correctly notes this is not "180 lines" — it needs producer ordering, stable block generation, reserved host capacity, and completion tracking. Wasted-copy fraction also needs measurement.

---

### 7. `_reads >= 2` returns None, not a queue — and caused zero failures in joint

**Status: PROVEN.**

**CORRECTED** (from `analysis_issues.md`): stated the cap "causes queueing." It does not.

`core.py:368`:
```python
if self._reads >= 2:
    return None
```
`get_many()` returning `None` → `connector.py:337` raises `ValueError` → recompute path. It is a **fail-fast gate**, not a queue.

`LOAD_RETRY_READOUT.json`: 7 timeout events across 2 requests in independent mode only. Joint L4 runs: **zero** load failures, **zero** native GET failures. The cap is not an established explanation for joint's 84.4% recompute — that is from the recency rule dropping all Qwen pages (issue 1).

---

### 8. Return profiling breakdown is from a different experiment

**Status: CORRECTED.**

**CORRECTED** (from `analysis_issues.md`): the 1.50s read/validation + 1.42s CPU assembly + 0.14s H2D breakdown is from an instrumented **Qwen 7B / L40S / 32K** diagnostic run, not from the L4 3B 8K return comparison. FAILURE.md explicitly states these spans overlap and cannot be summed. They are not the numbers explaining the L4 p95.

The L4 3B 8K return path is slower than the isolated restore benchmark for a different reason: the isolated benchmark (`benchmarks/restore_sweep.py`) resets GPU state and drains writes outside the timed window. It does not reflect full-workload restore cost with concurrent engines competing for staging budget.

The qualitative point — restore is dominated by CPU staging cost, not PCIe bandwidth — remains plausible from the instrumented L40S profile. But the L4 numbers need their own instrumented run.

---

### 9. Recency estimate is unvalidated

**Status: CODE FACT, predictive quality UNPROVEN.**

`connector.py:572`: `probability = math.exp(-age / c.get("return_horizon_s", 60))`

This is not trained, not calibrated against observed return frequencies, not validated on held-out traces. It is a heuristic that assumes return probability decays exponentially with idle time.

In this workload, every Qwen warm request returns. The heuristic predicts low probability after 9.12s and correctly reflects the marginal-cost inequality (issue 1) — but the probability estimate is structurally wrong for any workload where idle models reliably return after a burst.

---

### 10. Local-first allocation can bypass global victim ranking

**Status: CODE FACT, causal contribution UNPROVEN.**

`connector.py:628–629`:
```python
additional = self.growth_bytes(num_blocks, reuse_cached=True)
self.control.plan(additional)
```
When initial `acquire_growth` fails, the fallback recomputes `additional` counting local evictable blocks. If local slots cover the need, `additional = 0` → `plan(0)` → no cross-model donor queued. The local LRU eviction then runs without global ranking.

This can produce evictions that bypass the joint policy's `choose()` entirely. Impact on the measured runs has not been ablated.

---

### 11. Six-request p95 is statistically weak

**Status: PROVEN limitation.**

Return phase: 6 requests per trial, 3 trials. p95 of a 6-element sample is essentially the maximum. The multi-second loss vs. 90ms hit is large enough to be unambiguous. Precise p95 values, equivalence claims, or tight confidence intervals are not supported by this sample size. The 32K comparison has only 2 return requests per case.

---

### 12. Missing baselines make the comparison incomplete

**Status: PROVEN structural gap, no measured data.**

No run isolates elasticity from retention. The comparison is:
- Static allocation (no elasticity, no retention)
- Independent (elasticity + retention, badly)
- Joint (elasticity + retention, less badly)

Missing:
- Elastic + drop-only (elasticity without retention cost)
- Static + tiered (retention without elasticity)

Without elastic/drop-only, it is impossible to attribute the regression to the retention mechanism vs. the elasticity mechanism. FAILURE.md P0 requirement.

---

## Summary table

| # | Issue | Status | Root cause? | Fix available? |
|---|---|---|---|---|
| 1 | Recency rule drops all Qwen pages after 9.12s | **PROVEN** | Yes — 84.4% recompute | Longer horizon helps but insufficient alone |
| 2 | Llama snapshots own blocks, fills Store (independent) | **PROVEN** | Yes — independent burst slow + Qwen crowded | `retain_own_evictions=0`, implemented on `hybrid-diagnosis` |
| 3 | Workload asymmetry: static never restores | **PROVEN** | Yes — explains 32x gap | Needs floor or prefetch; not implemented |
| 4 | 432 MiB Qwen survives but causes return-phase churn | **PROVEN** | Partial — explains 446 restores | GPU floor (~512 MiB) may help |
| 5 | Controller never weighs recipient benefit vs. donor loss | **Code verified** | Structural | Requires new decision layer |
| 6 | Synchronous D2H snapshot on eviction critical path | **Code verified** | For independent mode; not joint's return p95 | Write-through (non-trivial, not 180 lines) |
| 7 | `_reads >= 2` fails not queues; zero failures in joint | **PROVEN** | Not a cause of joint's regression | Increase cap if ever a bottleneck |
| 8 | Profiling breakdown is from wrong experiment (L40S 7B 32K) | **CORRECTED** | — | Run instrumented L4 3B 8K return case |
| 9 | Recency heuristic untrained and unvalidated | **Code fact** | Contributes via issue 1 | Calibrate against observed return frequencies |
| 10 | Local-first allocation can bypass global ranking | **Code fact** | Unproven | Instrument and ablate |
| 11 | 6-request p95 insufficient for precise tail claims | **Stat fact** | — | More requests and trials |
| 12 | No elastic/drop-only or static/tiered baseline | **Structural gap** | Cannot attribute cause | Add before final report |

---

## What was wrong in the input reports

| Claim | Source | Correction |
|---|---|---|
| Burst is 16 concurrent → 14.68 GiB, floor useless | `analysis_issues.md` | Concurrency is 4; active KV ≈ 3.5 GiB; floor applies but max ~512 MiB |
| Calibration may not be wired in (Issue 5, rated 9/10) | `analysis_issues.md` | Calibration is wired in; `costs_are_calibrated: true` confirmed in sealed config |
| `_reads >= 2` causes queueing under concurrent requests | `analysis_issues.md` | Returns `None` → recompute; zero failures in joint runs |
| 1.50s+1.42s+0.14s breakdown explains L4 3B 8K p95 | `analysis_issues.md` | Those figures are from L40S 7B 32K; spans overlap and cannot be summed |
| 1.43s restore is 15× slower than 91ms (matched comparison) | `analysis_issues.md` | 1.43s is 32K; 91ms is 8K; not a matched-path comparison |
| Mooncake shared memory is a config change | `analysis_issues.md` | No same-host shared-memory transport in Mooncake 0.3.13; transports are tcp/rdma/nvlink/cxl |
| Fragmentation explains joint's 84.4% recompute | `analysis_issues.md` | Joint saved 0 Qwen pages; nothing to fragment; recompute is from dropped pages |
| 35–45% latency improvement forecast | `analysis_issues.md` | Unmeasured; large fraction of workload recomputes so transfer-only percentage doesn't apply |
