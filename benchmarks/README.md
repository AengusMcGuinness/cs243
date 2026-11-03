# KV cache benchmark protocol

This directory contains the client, remote launch scripts, raw output, and a
summary generator for the comparison in
[`HYBRID_KV_CACHE_DESIGN.md`](../HYBRID_KV_CACHE_DESIGN.md).

## Tested stack

- Models: the exact local snapshots in `../weights/`, pinned in
  [`weights/README.md`](../weights/README.md). The duplicate Llama
  `original/consolidated.00.pth` was not copied to EC2; the safetensors snapshot
  was used for serving.
- Common serving engine: vLLM `0.30.0`, PyTorch `2.13.0+cu130`, bfloat16,
  maximum model length 4,096, and vLLM V1 Model Runner V2.
- kvcached: this submodule checkout `04ccd1da` (`0.1.6`), installed editable,
  `ENABLE_KVCACHED=true`, `KVCACHED_AUTOPATCH=1`. Qwen also sets
  `KVCACHED_CONTIGUOUS_LAYOUT=false` for its linear-attention hybrid cache.
- Mooncake: `mooncake-transfer-engine-cuda13==0.3.13.post1` with vLLM's
  `MooncakeStoreConnector`, `kv_both`, a local Master, TCP plus `P2PHANDSHAKE`,
  and a 6 GiB embedded DRAM Store. The checked-out Mooncake source is newer
  (`d750cdda`, post `0.3.14-rc1`); the published wheel was used so the benchmark
  does not claim to measure that source commit.
- Primary host: one EC2 `g6.2xlarge` L4 (24 GiB VRAM, 30 GiB RAM) Spot instance
  in `us-east-1b`. Raw data is under [`results/l4/`](results/l4/). Earlier
  exploratory data on a `g5.xlarge` A10G is under `results/default/`; do not
  pool timings across the two GPU types.

## Workloads and metrics

`serve_compare.py` makes OpenAI-compatible streaming completion requests. It
records the duration from send to first nonempty text chunk (TTFT), end-to-end
duration, actual input/output tokens, failures, and total completed output
tokens divided by wall time. Raw request records are included in each JSON.
Temperature is zero, EOS is ignored, and output length is fixed by
`max_tokens`. The client runs on the same EC2 host and calls localhost.

| Scenario | Requests | Concurrency | Prompt/output tokens | Purpose |
| --- | ---: | ---: | --- | --- |
| `default/unique` | 96 | 8 | 512 / 64 | Distinct prompts, low reuse |
| `default/shared` | 96 | 8 | ~512 / 64 | Common prefix; Llama can reuse it locally |
| `default/shared_long` (Qwen) | 96 | 8 | ~1,024 / 64 | Cross Qwen3.5's 544-token hybrid cache block |
| `pressure/reuse` | 64, twice | 4 | 1,536 / 16 | Revisit prefixes after a 1 GiB GPU KV limit |
| `multi/both` | 96 per model | 8 per model | 512 / 64 | Two models serving concurrently |
| `multi/warm-qwen` | 64 Qwen | 4 | 1,536 / 16 | Populate Qwen prefix cache before Llama burst |
| `multi/skewed` | 192 Llama | 96 | 3,500 / 64 | Burst on one model while the other is idle |
| `multi/return-qwen` | 64 Qwen | 4 | 1,536 / 16 | Revisit identical Qwen prompts after Llama may reclaim GPU pages |

The 512-token `shared` phase is **not a Qwen reuse test**: vLLM selected a
544-token cache block for this hybrid model, so no complete shared block fits.
Use `shared_long` to assess Qwen prefix reuse. The `shared` phase can hit
vLLM's local GPU prefix cache; it does not by itself prove that Mooncake served
a GET. Confirm GET activity in the Mooncake Master log and the pressure case.

The single-model default runs set `--gpu-memory-utilization 0.85` for baseline
and Mooncake, or `KVCACHED_GPU_UTILIZATION=0.85` for kvcached. Pressure runs use
`--kv-cache-memory-bytes 1G`; Qwen pressure runs also set `--max-num-seqs 64`
for every mode because this hybrid-attention model needs one Mamba cache block
per decode sequence and kvcached exposed fewer blocks under the 1 GiB cap.
Inspect the engine log to confirm each mode honors the intended limit.
Multi-model baseline/Mooncake use static 0.42/0.42
GPU fractions; kvcached shares one elastic 0.85 budget. All multi-model modes
set Qwen `--max-num-seqs 64`, above its maximum client concurrency of 8. The
`warm-qwen → skewed-llama → return-qwen` sequence is needed to test whether
Qwen's completed prefixes survive a cross-model GPU reclaim; `both` and
`skewed` by themselves only test co-location and capacity. Startup time includes
model load and any cold compilation. Results are single runs and exploratory;
repeat and randomize run order before a general performance ranking.

## Reproduce on a prepared Ubuntu GPU host

Copy both model directories except Llama's `original/` duplicate, the checked
out `kvcache/` source, and the six benchmark scripts/configs to `/home/ubuntu`.
Install the versions above into `/home/ubuntu/cs243-venv`, then install
`kvcache/` editable with `--no-build-isolation` and run its
`tools/dev_copy_pth.py`. The scripts expect these absolute paths.

```bash
bash /home/ubuntu/run_one_remote.sh baseline llama default
bash /home/ubuntu/run_one_remote.sh kvcached llama default
bash /home/ubuntu/run_one_remote.sh mooncake llama default
bash /home/ubuntu/run_one_remote.sh baseline qwen default
bash /home/ubuntu/run_multi_remote.sh kvcached
```

Run the systems separately on one GPU. `run_one_remote.sh` starts and stops its
own vLLM server and Mooncake Master when needed. `run_multi_remote.sh` starts
both model servers in separate processes on that GPU. Copy
`/home/ubuntu/results/` off a Spot host after each completed run, because Spot
interruption can erase its root volume. Generate a table with:

```bash
python3 benchmarks/summarize.py benchmarks/results/l4 > benchmarks/results/l4/SUMMARY.md
```

