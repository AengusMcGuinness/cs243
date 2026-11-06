# Core Issues: Why Joint Policy Underperforms Static

**Root cause**: Static wins because Qwen's warm set (1.73 GiB) fits its fixed 2 GiB GPU slice. Static never evicts Qwen's blocks during Llama's burst — Qwen returns to GPU hits at 91ms p95 TTFT. Joint pools all 4 GiB, Llama reclaims Qwen's pages, Qwen must restore from DRAM on return — 2,978ms p95 TTFT. The comparison is **restore vs. no-restore**, not fast-restore vs. slow-restore.

---

## Issues Ordered by Impact

### 1. Demotion is synchronous on the engine thread — Score 9/10

**What happens**: `EngineState.evict()` (`connector.py:702`) calls `collective_rpc(worker_snapshot)` on the engine thread and blocks until complete. Inside `snapshot()` (`connector.py:245–272`), two `torch.cuda.synchronize()` fences sandwich a blocking `.cpu()` D2H transfer. GPU blocks are not freed until after this completes (`connector.py:707`).

**Why it matters**: Calibrated L4 costs: `demote_ms_per_page = 127ms` (Llama), `178ms` (Qwen). The `choose()` decision function (`core.py:514`) evaluates `p * (prefill_ms - restore_ms) > demote_ms`. With synchronous demotion on the critical path, the inequality becomes hard to satisfy. For Llama at 8K: `p * 31.7ms > 127ms` requires `p > 4.0` — impossible. Even when joint correctly demotes Qwen blocks, the RPC serializes with the burst's compute.

**Fix**: Write-through demotion — copy blocks to DRAM while still GPU-resident on a dedicated CUDA stream, so reclaim becomes a cheap unmap. Preallocated pinned slabs replace per-restore `torch.empty(..., pin_memory=True)` at `connector.py:420`. Estimated ~180 lines, no external API changes.

---

### 2. No GPU floor — donor gives everything — Score 8.5/10

**What happens**: `connector.py:99` sets `model_floor_bytes` to 0 by default. `control.py:117` computes `floors = {model: max(0, resident - self.floor_bytes) for model, ...}`. With floor = 0, Llama can reclaim all of Qwen's GPU allocation. Qwen's warm set (1.73 GiB) is entirely evicted during the burst.

**Why it matters**: With a 1 GiB floor per model, Qwen retains ~1 GiB of hot GPU prefixes during Llama's burst. Return requests hit GPU cache instead of paying 1.43s restore cost. Floor support exists in code and is tested (`test_hybrid.py:151–179`). Setting `model_floor_bytes` in config is sufficient — no code changes needed.

**Limitation**: Llama's 16-concurrent burst needs ~14.68 GiB (8,192 tokens × 112 KiB × 16). No floor protects Qwen when burst demand far exceeds the shared 4 GiB budget. Floor helps for moderate bursts (≤4 concurrent), not for the full 16-concurrent case in the current workload.

---

### 3. Victim selection is prefix-unaware — Score 8/10

**What happens**: `Candidate` dataclass (`core.py:465–477`) has no prefix-position field. `choose()` (`core.py:521`) scores by `loss / gpu_bytes` (joint) or `-age_s` (independent) — no head/tail/chain awareness. kvcached selects eviction victims by LRU page, with no knowledge of prefix chains. A single physical page can hold block 5 of a 10-block prefix while blocks 0–4 and 6–9 remain on GPU.

**Why it matters**: `get_num_new_matched_tokens()` (`connector.py:289–293`) breaks on first Store miss:
```python
for key in keys:
    if key not in ready:
        break
```
If block 3 is evicted and demoted but block 4 is not in Store (still on GPU but orphaned because block 3 broke the chain), matching stops at position 3. Blocks 4–10 in Store are stranded — zero benefit. This explains the 84.4% repeated prefill under joint: blocks are saved to DRAM but don't form contiguous usable prefixes from position 0.

`prefix_manifests` table (`core.py:99–103`) exists but is audit-only behind `config["audit_prefixes"]` — never used for victim selection.

**Fix**: Augment `Candidate` with prefix position metadata. Prefer evicting tail blocks first, keeping heads. Rank Store candidates by "fragment value" (head block = highest priority). Estimated ~350 lines. The 600s horizon experiment confirms direction: repeated prefill drops from 84.4% to 28.4% when prefixes are retained longer.

---

### 4. Restore path is slow and serialized — Score 8/10

**What happens**:
- Concurrent restore cap: `core.py:368` enforces `if self._reads >= 2: return None` — only 2 concurrent restores per engine.
- All-or-nothing validation: `connector.py:359–366` requires all blocks' checksums to pass before any GPU write.
- Per-restore pinned allocation: `connector.py:420` calls `torch.empty(..., pin_memory=True)` on every restore — OS page-pinning on every request.
- TCP transport: `connector.py:160` hardcodes `"tcp"` for Mooncake even on same-host — goes through TCP loopback stack.

**Why it matters**: Isolated 32K Qwen restore = 1.43s. Under joint scheduling with concurrent requests, the `_reads >= 2` cap causes queuing. Measured breakdown: 1.50s read/validation + 1.42s CPU assembly + 0.14s H2D = ~3s p95. Even the isolated restore (1.43s) is 15x slower than static's 91ms — the restore path itself cannot match GPU-resident access.

**Fixes** (ordered by effort):
1. Switch Mooncake transport from `"tcp"` to shared memory — config change only.
2. Raise `_reads` limit from 2 to 4–6 — 2-line change.
3. Implement pinned buffer pool — ~150 lines.
4. Layer-by-layer overlapped restore — ~400 lines, higher risk, breaks all-or-nothing guarantee.

Combined expected improvement: ~35–45% latency reduction (~1.6s p95). Still far from 91ms — restore path cannot match no-restore.

---

### 5. Calibrated costs may not be used — Score 9/10 (if uncalibrated)

**What happens**: `connector.py:573–574` falls back to config defaults `prefill_ms_per_page=10, restore_ms_per_page=2, demote_ms_per_page=1` if not set in config. Actual calibrated L4 values are ~10–100x higher: `demote=127–178ms, prefill=69–259ms, restore=37–51ms`.

**Why it matters**: `choose()` (`core.py:514`) uses these values directly to decide demote vs. drop:
```python
worth_saving = c.probability * (c.prefill_ms - c.restore_ms) > c.demote_ms
```
With default `demote_ms=1`, almost every block is "worth saving." With calibrated `demote_ms=127`, Llama blocks are correctly dropped. If experiments ran with uncalibrated defaults, joint policy made decisions using fabricated costs — potentially explaining most of the regression without any other issue.

**Fix**: Verify configs used in retention runs include model-specific calibrated costs. Zero code changes if calibration files exist and just weren't wired in.

---

### 6. Workload does not exercise symmetric pressure — Score 8/10

**What happens**: Qwen's warm set (1.73 GiB) fits within its static share (2 GiB). Static never experiences Qwen-side pressure. Joint must restore Qwen after Llama reclaims its pages. The comparison is structurally asymmetric: static pays no restore cost, joint always does.

**Why it matters**: With 16-token outputs, per-request TTFT improvement from lending is minimal. Lending benefits throughput when the recipient is memory-bound and generates long outputs. The current trace doesn't trigger this: Llama gets borrowed memory but only generates 16 tokens, so the extra GPU capacity is barely used.

**Fix for evaluation**: Increase Qwen input length so its warm set exceeds 2 GiB static share — forces static to also experience memory pressure. Use 256–512 token outputs. This creates genuine symmetric pressure and makes lending's benefit measurable.

---

## Summary Table

| Issue | Score | Effort to Fix | Addresses Root Cause? |
|---|---|---|---|
| Calibration not applied | 9/10 | Config change | Partial — fixes decision quality |
| Synchronous demotion on critical path | 9/10 | ~180 lines | Partial — reduces burst cost |
| No GPU floor for donor | 8.5/10 | Config change | Partial — only for moderate bursts |
| Prefix-unaware victim selection | 8/10 | ~350 lines | Yes — fixes 84.4% recompute |
| Restore path serialization | 8/10 | Config + ~300 lines | No — restore still slower than GPU hit |
| Workload asymmetry | 8/10 | Workload redesign | Yes — exposes real lending benefit |

No single fix closes the gap to static's 91ms. Fundamental issue: static never pays restore cost. Joint always does. Floor + write-through demotion + prefix-aware selection together can reduce p95 from 2,978ms toward ~300–500ms. Matching static requires preventing reclaim of Qwen's hot pages entirely during burst — which at 16 concurrent Llama requests exceeds the shared 4 GiB budget and may be physically impossible without increasing total GPU memory budget.
