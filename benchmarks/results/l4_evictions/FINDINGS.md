# Where Qwen's cached prefixes go during a Llama burst

These runs repeat the 0.65-budget targeted probe from
[`../l4_followup/TARGETED.md`](../l4_followup/TARGETED.md) with kvcached
eviction counters added on the `cpu-offload` branch of `kvcache/`. Each
cached-prefix block that kvcached drops is now logged with the reason it was
dropped:

- `shrink`: an explicit lower memory limit reclaims pages
- `shortage`: this engine cannot allocate new blocks
- `cap`: the retained-prefix limit
- `engine`: vLLM requests the eviction

Setup:

- One `g6.2xlarge` L4 Spot host in `us-east-1b`.
- `run_multi_remote.sh kvcached` with `BENCH_GPU_UTILIZATION=0.65` and
  `BENCH_MAX_CACHED_TOKENS=200000`.
- The control uses `BENCH_SKIP_SKEWED=1 BENCH_IDLE_WAIT_S=44`.
- Single runs.

| Run | Qwen return prefix-hit tokens | Qwen return TTFT p50 | Peak GPU MiB | Qwen drops by reason |
| --- | ---: | ---: | ---: | --- |
| [Llama burst](burst/multi/kvcached/) | 4,096 of 98,304 | 154.2 ms | 14,708 | `shortage`: 232 blocks |
| [44 s idle control](idle44/multi/kvcached/) | 65,536 of 98,304 | 98.6 ms | 10,962 | none |

These reproduce the earlier result: 7,168 vs 65,536 hit tokens, and 151.4 vs
98.0 ms.

## Finding

**The loss is not a cross-model reclaim.** Qwen recorded no `shrink`
evictions, and it recorded no evictions during the Llama burst
(22:18:49–22:19:33 UTC). All 232 dropped Qwen blocks were `shortage`
evictions during Qwen's own return phase (22:19:38–22:19:43).

Llama's burst fills the shared elastic budget, and Llama then keeps those
pages, including its own idle cached prefixes. Llama also recorded about 33,000
`shortage` evictions of its own blocks during the burst. When Qwen's return
requests arrive, too little memory is free, so Qwen evicts its own cached
prefixes in LRU order. The return prompts arrive in the same order as the warm
phase, so the LRU victims are the prefixes the next return requests need.

**kvcached never forces one engine to give pages to another.** `shrink` runs
only after an explicit limit change (`resize` / `set_memory_limit` in
`kv_cache_manager.py`, driven by `kvctl` or the controller). No limit is
changed in this workload, so co-located engines compete for free pages on a
first-come, first-served basis.

## Implications

- **Cross-model reclaim needs a limit change.** The design's cross-model reclaim
  scenario needs a workload that lowers Qwen's limit during the Llama burst.
  This workload does not exercise `shrink`.
- **The measured loss has a cross-model fix.** When Qwen is short, Llama's idle
  cached blocks hold the shared budget. Reclaiming or demoting those blocks,
  rather than evicting Qwen's soon-to-be-reused prefixes, is a joint
  cross-model decision.
- **Repeat before generalizing.** These are single runs.

The `tokens=` field in these raw logs overstates Qwen's counts, because it
multiplies every Qwen cache group by the 1,024-token attention block. It has
been removed. Use `blocks=`.
