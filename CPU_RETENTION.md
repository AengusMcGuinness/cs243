# CPU retention of reclaimed KV cache blocks

Status: prototype, `cpu-offload` branch. Save and restore work end to end on
one L4 GPU. Measurements are in progress.

## The problem in one paragraph

Several models share one GPU through kvcached. Each model keeps the KV cache
of finished requests (its "cached prefixes") so that a later request with the
same prompt prefix can skip recomputing it. When memory is moved from an idle
model to a busy one, kvcached lowers the idle model's memory limit and **throws
away** that model's cached prefixes to meet it. When the idle model's users
return, every prefix must be recomputed. In our measurements this costs Qwen
98.6 → 176.5 ms time to first token, and costs Llama about 34 → 170 ms.

## The idea

Copy those blocks to CPU memory at the moment kvcached evicts them. When a
later request needs one of them, copy it back instead of recomputing it.

```
                     GPU (kvcached elastic pool)            CPU memory
                ┌──────────────────────────────────┐   ┌─────────────────┐
  limit lowered │ idle model's cached prefix blocks │──▶│  saved blocks   │  save on shrink
  (kvctl /      │   evicted, reason = "shrink"      │   │  (pinned, keyed │
   controller)  └──────────────────────────────────┘   │  by block hash) │
                ┌──────────────────────────────────┐   │                 │
  request       │ prefix lookup misses on GPU       │◀──│                 │  restore on miss
  returns       │ → allocate block, copy back,      │   └─────────────────┘
                │   register as a normal cached hit │
                └──────────────────────────────────┘
```

kvcached decides *how much* GPU memory each model gets. This adds a decision
about *what happens to the cache* when memory is taken away. Today the answer
is always "discard". Mooncake can store blocks in CPU memory, but it copies
every block as it is computed and knows nothing about kvcached's evictions.

## How it fits into kvcached and vLLM

All of the code is in `kvcache/kvcached/integration/vllm/`. It is off unless
`KVCACHED_CPU_OFFLOAD=1`.

| Step | Where | What happens |
| --- | --- | --- |
| Find the KV tensors | `model_runner_v2.py` (`allocate_kv_cache`) and `interfaces.py` (`alloc_kv_cache`) | When kvcached creates each layer's GPU KV tensor, it registers the tensor with `cpu_offload`. With vLLM 0.30, `model_runner_v2.py` is the path that runs. |
| Save | `patches.py` (`_evict_block_ids`) | Every cached-prefix eviction passes through this function with a reason. If the reason is `shrink`, the blocks are copied to CPU before they are freed. |
| Store | `cpu_offload.py` | A dict mapping block hash to per-layer copies in pinned CPU memory, plus counters for blocks, bytes and time. |
| Restore | `cpu_offload.py` (`_restore_before_lookup`, `restore_many`) and `native_block_pool.py` (`restore_prefix`) | Just before vLLM looks up a new request's prefix, the request's blocks that are missing on the GPU but saved in the CPU store are allocated together and copied back with one copy per layer. They are registered exactly like blocks left by a finished request, so vLLM's lookup then finds them on the GPU. |
| Restore fallback | `native_block_pool.py` (`get_cached_block`) and `patches.py` (`_restore_from_cpu`) | If a lookup still misses on the GPU, the block is restored on its own. |
| Count evictions | `patches.py` (`_record_eviction`) | Logs `Prefix eviction: reason=... blocks=...`, which shows where cache loss comes from. |

A block is identified by vLLM's own prefix hash (token IDs plus the parent
block's hash) plus its KV cache group, so a restored block can only match the
exact prefix it was computed for.

## Running it

All runs use the scripts in `benchmarks/`.

```sh
# Two models: Llama warms its cache, Qwen bursts, kvctl reclaims Llama's
# memory 2 s into the burst, then Llama's prompts return.
BENCH_IDLE_MODEL=llama BENCH_CPU_OFFLOAD=1 BENCH_RECLAIM_LIMIT=256M \
BENCH_GPU_UTILIZATION=0.65 BENCH_MAX_CACHED_TOKENS=200000 \
  bash benchmarks/run_multi_remote.sh kvcached

# Leave out BENCH_CPU_OFFLOAD for the "drop" baseline. Replace the reclaim
# with BENCH_SKIP_SKEWED=1 BENCH_IDLE_WAIT_S=44 for the best case.

# One Llama engine: time to first token by prompt length when the prefix is
# recomputed, hit on the GPU, or restored after a forced shrink.
BENCH_CPU_OFFLOAD=1 bash benchmarks/run_restore_sweep.sh
```

The unit tests are in `kvcache/tests/test_cpu_offload.py`.

## Limitations of the prototype

- **It saves every evicted block.** There is no decision about which blocks are
  worth keeping.
- **The save is synchronous.** Llama's 3.4 GB took 2.3 s with pageable memory,
  and the save now uses pinned memory.
- **Restores are synchronous.** They run on the scheduler thread when a request
  is admitted, at about 0.12 ms per block, instead of overlapping with other work.
- **A restore needs GPU blocks.** It allocates them like any new block,
  evicting least-recently-used unreferenced cached blocks when memory is short.
  When nothing can be evicted, the prefix is recomputed, and a counter records it.
- **Only attention layers are supported,** so Llama is the idle model in our
  experiments. Qwen3.5's Mamba state is not saved.
- **The CPU store is unbounded and in-process.** Mooncake would replace it for
  capacity, SSD tiers and sharing across engines.
- **It requires one GPU and one local worker.** The block pool and the KV
  tensors must be in the same process.
- **Reclaim is triggered by hand** with `kvctl`. kvcached has no control plane
  that does this automatically.

## Next: decide what to save, restore or recompute

Retention is not automatically a win. Copying a block back over PCIe costs
time, and for short prefixes or small models, recomputing can be faster. The
planned contribution is a cost model that decides per prefix:

- `restore_cost ≈ bytes / measured PCIe bandwidth + per-copy overhead`
- `recompute_cost ≈ measured prefill time for that prefix length`
- At eviction, save only if `P(reuse) × (recompute_cost − restore_cost) > save_cost`.
- At lookup, restore only if restoring still beats recomputing under current
  bandwidth.

`run_restore_sweep.sh` measures both costs against prompt length. Lowering the
effective bandwidth, to stand in for a slower or remote tier, shows how the
crossover point moves.

Related work narrows the claim. Cake ("Compute or Load KV Cache? Why Not
Both?"), LMCache and CachedAttention already weigh loading against
recomputing. What is specific to this project is making that decision when
another model's reclaim forces the eviction: the busy model competes for the
same GPU and PCIe link, and the decision can be combined with which model to
shrink.
