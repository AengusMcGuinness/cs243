# Targeted Qwen prefix retention and cross-model burst probe

These runs used both pinned models on the same L4 host. They kept the
two-model script's concurrent phase and Qwen warm/return prompts identical.
The kvcached default retained-prefix limit is 16,000 tokens per model;
the Qwen warm phase contains 64 × 1,536 = 98,304 input tokens. The
200,000-token limit is an experimental setting, not the default.

| kvcached setting | Llama burst | Idle gap | Peak GPU MiB | Qwen return TTFT p50 ms | Return output tok/s | Qwen local prefix-hit tokens on return |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| default limit, GPU utilization 0.85 | yes | — | 11,836 | 182.8 | 176.8 | not captured |
| 200,000 tokens, GPU utilization 0.85 | yes | — | 19,150 | 99.5 | 277.4 | not captured |
| 200,000 tokens, GPU utilization 0.65 | no | 0 s | 10,962 | 99.3 | 278.5 | 65,536 |
| 200,000 tokens, GPU utilization 0.65 | yes | — | 14,674 | 151.4 | 189.8 | 7,168 |
| 200,000 tokens, GPU utilization 0.65 | no | 44 s | 10,962 | 98.0 | 280.1 | 65,536 |

The Llama burst took 44.3 seconds in the instrumented 0.65 treatment.
The 44-second idle control uses the same model processes, prefix limit,
GPU budget, and Qwen prompts. Its full 65,536 cached hit tokens rule out
elapsed time alone as the explanation for the treatment's drop to 7,168
hit tokens. The Llama burst is the distinguishing intervention. The
separate immediate-return control showed the same full hit count.

In each instrumented run, Qwen prefix-hit counters were read after warm
and after return; the reported value is the difference. The queried-token
delta on return was 98,304 for both treatment and controls. No request
failed; Qwen warm/return output hashes matched within each run. The
0.65 treatment was also run once without counter instrumentation; it
returned at 151.8 ms median TTFT, consistent with the instrumented 151.4
ms result. Raw metrics, request hashes, server logs, and memory traces
are in [targeted/](targeted/).

This demonstrates burst-associated loss of reusable Qwen prefixes under a
configured elastic GPU budget. The available counters do not identify
which physical pages were unmapped or prove a GPU-to-DRAM demotion. A
hybrid implementation needs explicit page-reclaim and Store-transfer
telemetry before claiming that its policy preserves those prefixes.
