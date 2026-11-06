# L4 restore profiling, 2026-11-05 UTC

Fresh g6.2xlarge (8 vCPU, 32 GiB host RAM, NVIDIA L4). vLLM 0.30.0,
PyTorch 2.13.0+cu130, kvcached 0.1.6 at 04ccd1da, Mooncake CUDA13
0.3.13.post1. Pinned original Llama-3.2-1B snapshot, 1GiB GPU KV target,
6GiB native Store segment, identical 64 x 1536-token two-pass workload.

| Runtime | Restore payload GB | Restore wall GB/s | Catalog pin+unpin s | Return wall s | Return p95 TTFT ms |
|---|---:|---:|---:|---:|---:|
| profile02: original path | 2.030 | 0.167 | 7.101 | 23.435 | 2046.5 |
| profile04: request leases + packed pinned copy | 1.686 | 0.470 | 0.200 | 15.823 | 1006.9 |
| profile05: bounded parallel GET + validation | 1.482 | 0.661 | 0.285 | 13.423 | 709.8 |

All 128 requests succeeded and cold/return hashes match in each run. These are
single diagnostic trials. Asynchronous publication changes how many prefixes
are restored, so the table is not an equal-restored-byte latency comparison.
Whole restore rate uses actual restored payload divided by timed restore-request
spans, not extra end-to-end latency over a different baseline. Timings are
inclusive and overlap; do not add parent/child or concurrent thread spans.

The original measured native reads took 0.882s (2.31GB/s of encoded objects),
checksums 1.238s, CPU assembly 0.625s, CUDA H2D 0.264s, and final fences 0.006s.
Catalog per-block transactions dominated. The earlier inferred 170MB/s did not
measure TCP or PCIe bandwidth. The native library enables its memcpy path in
this same-host TCP environment, so replacing TCP was not justified by this data.

Direct microbench: 96 x 512KiB native reads achieve 3.62GB/s sequential and
7.31GB/s with four threads; native get_batch is slower at 1.52GB/s. Pinned
48MiB H2D achieves 13.41GB/s. Legacy unpack of one 48MiB object is 0.567GB/s,
but real serving uses smaller blocks and separately measured catalog work.
These microbench numbers do not establish an end-to-end serving speedup.

Packed CUDA correctness smoke (profile05/cuda-smoke) passes multi-group/dtype
round-trip, strided neighboring-block isolation, missing/null/corrupt fallback,
and model isolation. It preserves checksums and explicit completion fences.

Raw requests, summaries, metrics and configuration are retained here. Full
traces/logs/catalogs are in private S3 runs/profile{02,04,05}-results.tar.gz in
bucket cs243-hybrid-060795944533-us-east-1. profile03 was an output-directory
ownership setup failure and is not performance evidence.

## Completed follow-up

All 51 controlled prefix trials restored every full block with exact output
parity. Isolated restore first beats recompute at the sampled median 4K Llama 1B
case and at or below 1K for both 3B models. Qwen 3B ~32K median: 1.43s restore
versus 6.62s cold. Tracing was enabled for the 1B diagnostic sweep and disabled
for the 3B sweeps; each within-model comparison uses the same configuration.

The full controlled campaign completed 18 valid cases and 1,512 requests across
three randomized trials. See campaign01/README.md. Joint avoids low-value
Llama offloads but still loses static baseline return latency and SLO/$ on
this trace. The seven-page report explains retention/admission limitations.

Resource cleanup is confirmed in resource-audit-final.json: no benchmark
instances remain in any enabled region, and the owned root volume is deleted.
Raw catalogs/logs and runtime archives remain in private S3; code, report and
request-level evidence are committed. The 16-vCPU Spot request remains open.
