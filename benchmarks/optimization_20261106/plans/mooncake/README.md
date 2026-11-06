# Fixed Mooncake trace composition

These three plans were fixed before GPU measurements. They replace the old
handwritten warm/burst/return workload with published request timing, lengths,
and prefix-block equality. They are a **sampled composition of two production
streams on proxy models**, not an unmodified production multi-model replay.

The source is the [Mooncake FAST'25 trace release](https://github.com/kvcache-ai/Mooncake/tree/d750cddafa4b62387ca135949595008c51e05815/FAST25-release),
already present in the repository's pinned submodule. Its README describes
conversation and tool/agent requests sampled from one hour of online service.
The files expose relative millisecond arrivals, input/output token counts, and
remapped prefix hashes for 512-token blocks. They contain no prompt text or
original model identities. Source attribution is to Qin et al., *Mooncake*;
see the upstream FAST'25 paper and README. The repository's
[Apache-2.0 license](https://github.com/kvcache-ai/Mooncake/blob/d750cddafa4b62387ca135949595008c51e05815/LICENSE)
is retained in the submodule; the trace README specifies no separate data license.

| Source file | Rows | SHA-256 |
| --- | ---: | --- |
| `conversation_trace.jsonl` | 12,031 | `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df` |
| `toolagent_trace.jsonl` | 23,608 | `48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71` |

Every source row passes `ceil(input_length / 512)` hash coverage, and every
repeated hash has the same depth and parent in its own stream. Reconstruction
uses deterministic valid, non-special token IDs per source, proxy model, and
hash ID. Equal published blocks become equal token sequences; model namespaces
remain separate. A partial final block takes the corresponding prefix of that
same block's synthesized contents. Sharing below the published 512-token
resolution is unknown and is not invented. Generated token content does not
reproduce original linguistic semantics or model-dependent inference cost.

The conversation stream maps to BF16 Llama-3.2-3B-Instruct; the tool/agent
stream maps to BF16 Qwen2.5-3B-Instruct. This assignment and superposition are
experimental choices. The trace does not establish the original models or the
cross-model demand correlation of a real deployment.

All windows span 900 source seconds. Starts are 0, 1,200, and 2,400 seconds;
time scale 3 compresses each into 300 replay seconds. Seed 243 and sampling
modulus 64 select whole groups identified by each request's first up to two
published hashes. This preserves returns inside selected groups, but these
derived groups are not supplied session IDs. Group sizes differ, so actual
retention is about 1% of requests rather than exactly 1/64. Sampling and cold
starts change cache demand and reuse. No GPU outcome was used to select them.

| Window | Source requests | Replayed (Llama/Qwen) | Retained | Input clipped | Output clipped | Repeated full blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–900 s | 8,190 | 75 (33/42) | 0.916% | 26/75 (34.7%) | 5/75 (6.7%) | 37.3% |
| 1,200–2,100 s | 9,240 | 82 (37/45) | 0.887% | 20/82 (24.4%) | 2/82 (2.4%) | 32.3% |
| 2,400–3,300 s | 9,622 | 106 (62/44) | 1.102% | 20/106 (18.9%) | 4/106 (3.8%) | 38.1% |

Input caps are 15,360 tokens and output caps 1,024, keeping their sum within
the 16,416-token serving context. Every original/effective length and removed
token count is recorded. Repeated-block fractions describe previously observed
complete 512-token blocks among retained, clipped requests; they are potential
reuse, not measured GPU/Store hits. Three different source windows are workload
samples, not three independent repetitions of an identical trace.

Regenerate into a fresh directory:

```sh
python3 benchmarks/trace_prepare.py mooncake \
  --source conversation=mooncake/FAST25-release/traces/conversation_trace.jsonl \
  --source toolagent=mooncake/FAST25-release/traces/toolagent_trace.jsonl \
  --model-map conversation=llama --model-map toolagent=qwen \
  --starts 0 1200 2400 --duration-s 900 --time-scale 3 \
  --input-cap 15360 --output-cap 1024 --sample-modulus 64 --seed 243 \
  --output /tmp/mooncake-fixed-plans
```

`trace_replay.py` consumes one plan and an endpoint JSON mapping aliases to
`base_url`, served `model`, and local `tokenizer`. For example:

```sh
python3 benchmarks/trace_replay.py --plan PLAN.json --endpoints ENDPOINTS.json \
  --output NEW_RESULTS_DIR --label static --workers 16 --max-pending 64 \
  --request-deadline-s 120 --ttft-slo-s 5 --tpot-slo-s .1
```

Prompts are prepared before timing. Arrivals remain open-loop; bounded-client
overload and arrival-relative deadlines produce explicit failures. The main
SLO counts every offered request and requires first visible text within 5 s
and average decode time per generated token within 100 ms. A 1 s TTFT
sensitivity is also recorded. TTFT includes client queueing. Output length is
forced with `ignore_eos` and checked against final server usage. Decode timing
extends through stream completion, including generated special tokens hidden
from visible text. Line-buffered per-request records survive interrupted runs.

Use identical plan hashes, model/tokenizer fingerprints, prompt hashes, client
limits, and SLOs across policies. `trace_compare.py --plans ... --required-labels
... --output ... RESULT.json ...` checks the complete declared client matrix,
recomputes summaries, and reports shared-success output parity and its coverage.
Native geometry, physical GPU caps, staging bounds, and failure fallbacks still
need separate system checks. A failed baseline request cannot establish output
parity for a corresponding success in another policy.

The campaign reuses the previously measured L4/3B cost coefficients from
`benchmarks/calibration/l4-3b-8k.json`; it does not recalibrate them for the
current 16-vCPU host or the optimized transfer path. Both joint variants use
the same coefficients, horizon, and Store admission policy, isolating the
implementation/reclaim-order comparison while retaining that calibration
limitation.

The separate BurstGPT adapter supports production arrivals, model labels, and
lengths from [HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT), commit
`d895a53bb7b8ec137d0d2fe203b335835a78c10a`, under CC-BY-4.0. Cite Wang et al.,
*BurstGPT*, KDD 2025, DOI `10.1145/3711896.3737413`. The full 50,853,373-byte
`BurstGPT_1.csv` hash is
`46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a`.
That file lacks prefix identity, so its adapter uses unique synthesized prompts
and supports no claim about production prefix reuse. Raw BurstGPT data is kept
outside Git; only the parser and tests are included here.
