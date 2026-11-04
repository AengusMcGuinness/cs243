# Where Qwen's cached prefixes go during a Llama burst

These runs repeat the 0.65-budget targeted probe from
[`../l4_followup/TARGETED.md`](../l4_followup/TARGETED.md) with kvcached
eviction counters added on the `cpu-offload` branch of `kvcache/`. Each
cached-prefix block that kvcached drops is now logged with the reason it was
dropped:

- `shrink`: a lowered memory limit reclaims pages
- `shortage`: this engine cannot allocate new blocks
- `cap`: the retained-prefix limit
- `engine`: vLLM requests the eviction

Setup:

- One `g6.2xlarge` L4 Spot host in `us-east-1b`.
- `run_multi_remote.sh` with `BENCH_GPU_UTILIZATION=0.65` and
  `BENCH_MAX_CACHED_TOKENS=200000`.
- The idle control uses `BENCH_SKIP_SKEWED=1 BENCH_IDLE_WAIT_S=44`.
- The reclaim runs use `BENCH_RECLAIM_QWEN_LIMIT=256M BENCH_RECLAIM_DELAY_S=2`:
  `kvctl` lowers Qwen's limit 2 s into the Llama burst and restores it before
  Qwen's return.
- The kvcached conditions were run three times in rotated order: the first
  directories, then `rep2/`, then `rep3/`.
- The `hybrid/` runs enable kvcached and Mooncake together, with nothing
  connecting them: three reclaim runs and one idle control.

| Condition | Qwen return prefix-hit tokens | Qwen return TTFT p50 | Llama burst tok/s | Qwen evictions |
| --- | ---: | ---: | ---: | --- |
| 44 s idle control | 65,536 | 98.6 ms | — | none |
| Llama burst | 7,168 | 150.6 ms | 273 | `shortage` during return (220 blocks) |
| Llama burst + reclaim | 0 | 176.5 ms | 279 | `shrink` during burst (236 blocks) |
| Burst + reclaim, Mooncake also on | 0 | 223.9 ms | 70 | `shrink` during burst (236 blocks) |
| Idle control, Mooncake also on (1 run) | 65,536 | 103.8 ms | — | none |

The table reports medians of three runs, except where noted. 98,304 tokens are
queried on return. 65,536 is the most that can be reused, because Qwen's
1,024-token blocks cover one full block of each 1,536-token prompt.

## Without a control plane, there is no cross-model reclaim

In the burst runs, Qwen recorded no `shrink` evictions and no evictions during
the burst. Its drops were all `shortage` evictions during its own return
phase. Llama fills the shared budget during the burst and keeps those pages
afterward, including its own idle cached prefixes. When Qwen's return requests
need new blocks, Qwen evicts its own cached prefixes in LRU order, which are the
prefixes its next requests need.

kvcached reclaims pages only after an explicit limit change (`kvctl`, or
`set_memory_limit` from a controller). Prism's control plane makes those
changes, but it is not in the open-source repository, and none of the earlier
benchmarks used one.

## Forced reclaim drops the whole cache at once

Lowering Qwen's limit during the burst makes kvcached evict all 236 of Qwen's
cached blocks within a second. All of them are `shrink` evictions. Qwen's
memory falls from 3.0 GiB to 0.25 GiB, and Llama's grows from 1.7 GiB to
6.1 GiB. Restoring the limit does not restore the cache, so Qwen reuses
nothing and returns at 176.5 ms, against 98.6 ms when idle. This is the
eviction a CPU-retention path would intercept. It is a hand-timed reclaim of
nearly all of Qwen's memory, not a reproduction of Prism's policy.

## Enabling Mooncake as well does not preserve the cache

With both systems on, Qwen asked Mooncake for all 98,304 prompt tokens on
return and found none. Its TTFT rose to 223.9 ms, and Llama's burst ran at
70 tok/s, a quarter of its kvcached-only speed. Mooncake's store was already
86–87% full (5.5 of 6.4 GB) after Qwen's warm-up, because it holds every block
both models compute. During the burst it evicted about 17,500 more entries.
These most likely included Qwen's copies, but the Master's counters do not
record which model's entries were evicted.

Use `blocks=` in the logs. The first burst run (`burst/`) also logs a
`tokens=` field that overstates Qwen's counts. That field has since been
removed.
