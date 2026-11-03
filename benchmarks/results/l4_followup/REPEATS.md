# L4 follow-up: balanced two-model repeats

All trials ran on one AWS g6.2xlarge Spot host (NVIDIA L4, 23,034 MiB
reported VRAM) with the pinned weights and software in
[../../README.md](../../README.md). The first set is in [multi/](multi/);
additional sets are in [repeats/r2/](repeats/r2/) and
[repeats/r3/](repeats/r3/). Run order was balanced:

| Set | First | Second | Third |
| --- | --- | --- | --- |
| r1 | baseline | kvcached | Mooncake |
| r2 | Mooncake | baseline | kvcached |
| r3 | kvcached | Mooncake | baseline |

The table shows the median and observed range across three trials. Joint
throughput for the concurrent phase is the 12,288 completed output tokens
across both clients divided by the larger of their two client wall times.
The clients start within milliseconds; this is an approximate makespan
measure. All 4,608 requests in the nine runs succeeded (512 per run).

| Mode | Idle GPU MiB median (range) | Concurrent joint output tok/s median (range) | Llama burst output tok/s median (range) | Llama burst TTFT p95 ms median | Qwen return TTFT p50 ms median (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 17,902 (17,514–17,902) | 648.4 (646.6–656.0) | 276.7 (274.9–280.0) | 18,049.5 | 89.6 (88.4–91.2) |
| kvcached | 5,706 (5,706–6,190) | 646.6 (642.2–648.1) | 270.2 (268.0–270.8) | 19,022.3 | 182.5 (180.7–182.8) |
| Mooncake | 17,902 (17,512–17,902) | 599.9 (598.8–602.0) | 148.5 (146.0–149.4) | 52,400.8 | 127.1 (114.4–128.4) |

This workload has little reusable Llama prefix traffic and a Qwen return
after a Llama burst. The large Mooncake burst cost is repeatable under
this configuration; it does not establish behavior for workloads with
external Store hits. The Qwen return result for default kvcached reflects
its 16,000-token per-model retained-prefix cap. The 64 warm prompts
contain 98,304 input tokens, so most cannot remain cached under that
cap. A targeted 200,000-token-cap run is saved in [targeted/](targeted/).

The highest kvcached GPU peak among the three default runs was 11,836 MiB,
well below the L4's reported 23,034 MiB. These runs do not prove that a
Llama burst reclaimed Qwen's physical pages. No cross-model demotion or
restoration gain should be inferred from them. The experimental
kvcached-plus-Mooncake run was made once and is listed in
[SUMMARY.md](SUMMARY.md); it is excluded from these medians.
