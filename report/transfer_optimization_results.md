# Transfer-path optimization: independent CUDA readout

The paired L4 diagnostic shows **4.0–18.4% lower warm latency** for pooled
staging plus direct buffer assembly, depending on geometry and size. This is a
measurement of pinned assembly, H2D, scatter, and completion fencing. It is
**not** a 3.5× GPU speedup or an end-to-end serving result.

Source: [complete CUDA diagnostic](../benchmarks/results/optimization_20261106/attempt02/gpu_checks/staging-cuda.json),
SHA-256 `53a88d932d2ef8cdd289bc4cde11328a92f8ae7e630ae52ea67bef6cc829f4b6`.
The [instance record](../benchmarks/results/optimization_20261106/attempt02/INSTANCE.json)
identifies the primary host as `g6.4xlarge`, 16 visible vCPUs, 64 GiB RAM, and
one NVIDIA L4. These results exclude the interrupted attempt01 host. Workers
use PyTorch `2.13.0+cu130`, NumPy `2.3.5`, and one CPU Torch thread each.

## Warm results

Each case has nine randomized paired trials after two warmups. Three persistent
processes isolate the variants' CUDA contexts and pinned allocators. Old means
fresh pinned allocation plus NumPy assembly; new means the pooled slab plus
direct buffer copies, without startup prewarm. Values are milliseconds;
parentheses show full trial ranges, not confidence intervals.

| Geometry | Actual MiB | Old warm median (range) | New warm median (range) | Latency reduction |
|---|---:|---:|---:|---:|
| Llama 3B, BLNHC | 63.0000 | 13.544 (13.506–13.883) | 12.905 (12.718–12.977) | 4.72% |
| Llama 3B, BLNHC | 255.5000 | 52.376 (52.187–52.876) | 50.291 (50.095–50.409) | 3.98% |
| Llama 3B, BLNHC | 1023.7500 | 213.105 (212.916–214.736) | 198.640 (197.548–199.944) | 6.79% |
| Qwen 3B, LBNHC | 63.5625 | 17.726 (17.643–18.059) | 14.905 (14.668–15.220) | 15.92% |
| Qwen 3B, LBNHC | 255.9375 | 70.375 (68.888–71.204) | 57.399 (56.523–59.135) | 18.44% |
| Qwen 3B, LBNHC | 1023.7500 | 281.428 (280.233–282.602) | 237.855 (236.707–238.906) | 15.48% |

Reduction is `1 − new_median / old_median`; speedup is a different quantity.
The corresponding speedups span 1.041–1.226×. All 54 matched warm pairs favor
the new path, with per-pair reductions spanning 3.59–19.68%. One host and nine
trials per case do not establish broader workload behavior.

Most of the observed difference is in CPU assembly. At 1023.75 MiB, Llama's
assembly median falls from 123.05 to 108.58 ms; Qwen's falls from 188.26 to
144.55 ms. H2D medians remain approximately 79.73 ms in both variants, and
scatter remains approximately 8.9–9.1 ms. Warm fresh pinned acquisition already
takes only 0.020–0.023 ms, versus 0.032–0.038 ms for pool acquisition. PyTorch's
pinned allocator already caches fresh allocations. This experiment changes
pooling and assembly together, so it does not causally isolate their effects;
the timing breakdown supports assembly as the dominant measured improvement.

## First use and explicit startup prewarm

These are single first-call observations per isolated worker, not medians.
Startup prewarm is charged separately and touches the entire retained slab.

| Geometry / actual MiB | Old first call | New first call | Prewarmed first call | Prewarm startup | Startup + prewarmed first call |
|---|---:|---:|---:|---:|---:|
| Llama / 63.0000 | 59.00 | 58.51 | 22.07 | 41.59 | 63.66 |
| Llama / 255.5000 | 201.40 | 198.93 | 52.31 | 164.27 | 216.58 |
| Llama / 1023.7500 | 800.45 | 786.43 | 202.01 | 653.93 | 855.95 |
| Qwen / 63.5625 | 64.44 | 61.76 | 25.08 | 41.02 | 66.10 |
| Qwen / 255.9375 | 218.68 | 207.77 | 59.84 | 163.83 | 223.67 |
| Qwen / 1023.7500 | 868.83 | 824.40 | 242.88 | 655.76 | 898.64 |

Prewarm moves pinned allocation off the first request's path; it does not
eliminate that work. Adding startup to the first call is slower than either
unprewarmed first call in every case. Warm prewarmed medians differ from ordinary
pooled medians by roughly −1.3% to +0.5%, so this sample shows no substantial
additional steady-state benefit from prewarming. Host prewarm also does not
remove every first-use cost: prewarmed first calls still exceed warm medians.

## Correctness, bounds, and scope

- All six cases are complete: 216 total calls comprise 18 first calls, 36
  warmups, and 162 warm calls. Every call records full destination-byte equality
  and unchanged neighboring guard blocks. All three payload hashes match within
  every case; medians were independently recomputed from the raw rows.
- Llama uses 28 BF16 tensor entries of shape `[8,16,256]`; Qwen uses 36 of
  `[2,16,256]`, with one cache group and their inspected BLNHC/LBNHC layouts.
  Requested 64/256/1024 MiB round down to whole 16-token KV blocks. All compared variants
  transfer identical bytes and use identical scattered indices and guards.
- No chunks were used. Every optimized pool allocates once and retains exactly
  the case payload size, at most 1023.75 MiB. This validates the live slab bound
  for these fixed-size cases; it does not exercise pool growth or prove a bound
  on PyTorch's cached, freed pinned allocations.
- The maximum reported per-worker CUDA allocation is 2.148 GiB, reservation
  2.150 GiB, and process high-water RSS 3.504 GiB. These exclude other workers
  when quoted individually. The 8-GiB CLI caps check planned explicit working
  allocations; they are not operating-system limits on aggregate RSS, contexts,
  or allocator caches. RSS can include setup and untimed verification.
- Timings exclude native Store GET, checksums, catalog operations, demotion,
  model compute, and request scheduling. They include the actual packed restore
  method's transfer work after payload validation. Byte verification and equal
  destination initialization are outside the timed region for every variant.
  Stage spans overlap and must not be added as a latency decomposition.

The earlier [64-MiB](../benchmarks/results/optimization_20261106/staging_cpu_64mib.json)
and [256-MiB](../benchmarks/results/optimization_20261106/staging_cpu_256mib.json)
CPU diagnostics show 3.57× and 3.34× warm assembly speedups respectively. They
used unpinned CPU heap allocations, different synthetic segment shapes, a
different host, PyTorch `2.15.0+cpu`, and no H2D or scatter. Their first-use gains
were only about 1.1×. Those results motivated the optimization; the matched L4
measurements above are the relevant evidence for its CUDA transfer-path value.
Neither diagnostic establishes a serving-level or representative-trace win.
