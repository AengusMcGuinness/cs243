# Prepared parity diagnostic; no GPU experiment has been run

The primary twelve-case campaign completed, but strict visible-output hashes
disagree in 116 of 518 common-success comparisons across all nine adapter
cases. Native budget/geometry/source checks pass. The discrepancy's cause is
unresolved. These captures are intended to distinguish request construction,
response aggregation, batching effects, and KV restoration problems. Baseline
variation alone **cannot exonerate the hybrid implementation**, and the
original correctness gate must remain failed until explained.

The new [harness](diagnose_trace_parity.py) only sends requests to existing
endpoints and writes local evidence. It does not allocate AWS resources,
start/stop servers, change scheduling/cache settings, flush caches, or alter
the primary client/runtime. This protocol is prepared, not executed on a GPU.
Eight CPU tests pass via
`python3 -m pytest -q tests/test_trace_parity_diagnostic.py`, covering exact
payloads, selected offsets, raw SSE/token preservation, partial-stream deadlines,
and required API schema fields. These validate the capture tool, not model
correctness or a GPU cache path.

## Exact inputs and initial cases

Use the sealed primary
[window2 plan](../benchmarks/optimization_20261106/plans/mooncake/window2.json),
SHA-256 `8780c3686f419cb22b9899b1deda8e9efe9725a2e0dc9fcee59e56e8beb020e8`.
Do not substitute a resampled plan or regenerate text from a tokenizer's
decoded strings. Seed 243 refers to prompt reconstruction; the original
generation payload does not set a request seed.

| Scenario | Selected requests | Input/output tokens | Relative arrival |
| --- | --- | --- | --- |
| `llama-alone` | `conversation:3676` | 9,555 / 13 | 0 s |
| `llama-pair` | `conversation:3676`, `conversation:3683` | 9,555 / 13; 8,478 / 303 | 0; 0.9996666666666747 s |
| `qwen-alone` | `toolagent:9024` | 898 / 198 | 0 s |

The pair retains the original relative offsets, after subtracting the first
selected request's offset. The two Llama prompts share the first published
512-token block and diverge afterward. This subset removes other trace
traffic and is a mechanism diagnostic, not a replacement production replay.

Every scenario defaults to three sequential repetitions, with the paired
requests submitted concurrently at their relative arrivals. A one-second gap
starts after all requests in the previous repetition return. There is no
implicit reset: later repetitions can use warmed prefixes. Run a scenario on
a freshly started server to obtain a declared initial state; a label does not
prove a cold cache. Keep both models resident and record the idle model when
matching the primary memory footprint. A timeout's server cancellation/drain
is not proved by a client disconnect; inspect server queues before another
controlled comparison.

The harness reconstructs prompts through the unchanged
`benchmarks.trace_workload.prompt_tokens`: sorted tokenizer vocabulary IDs
minus `all_special_ids`, per-block seeded reconstruction, and integer-token
prompts. It requires the exact primary model/tokenizer fingerprints and all
three primary prompt hashes from `w2-static/trace-replay/result.json` before
sending any request. Local tokenizer files must exist. There is no silent
model/path/vocabulary substitution. The primary bindings are:

- `llama`: `/home/ubuntu/weights/Llama-3.2-3B-Instruct`.
- `qwen`: `/home/ubuntu/weights/Qwen2.5-3B-Instruct`.

The exact payload sets only `model`, the original integer `prompt`, the exact
`max_tokens`, `temperature: 0`, `ignore_eos: true`, `stream: true`, and
`stream_options: {include_usage: true}`. It leaves the original server/model
generation defaults in place. Do not add sampling seeds, penalties, top-p,
special-token settings, cache salt, or echo while claiming an exact replay.

## Two capture modes

First use `--capture exact`. This preserves the primary payload and captures
the entire SSE response and concatenated visible completion. It does not ask
for additional token instrumentation.

Then, in a separately labeled experiment, use `--capture tokens`. Official
[vLLM v0.30.0 request/response definitions](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/protocol.py)
and [streaming implementation](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/openai/completion/serving.py)
support `return_token_ids`, `logprobs`, and `return_tokens_as_token_ids`.
This mode requests delta token IDs and five candidate logprobs with
unambiguous token-ID labels, retaining visible text. It first saves each
used endpoint's OpenAPI schema and refuses unadvertised fields. No prompt
logprobs or echo are requested. These additions can affect execution and
batching, so instrumented captures are not exact primary-payload trials.

The parser preserves empty visible-text chunks carrying generated special
tokens, returned prompt IDs, token deltas, logprob chunks, final usage, finish
reasons, and streamed errors. Raw bytes survive parse failures. Text is not
retokenized to infer generated IDs. Missing requested token data makes a
token capture incomplete rather than silently downgrading it to exact mode.

## Running against already prepared endpoints

Use the primary `trace-endpoints.json` structure, with explicit `base_url`,
`model`, and `tokenizer` for both aliases. The endpoint URLs may be local
forwarded ports; the model/tokenizer bindings must match the primary result.
Prepare an operator-supplied JSON evidence file describing the existing
servers: vLLM 0.30.0, exact startup commands/configuration, model file/revision
identity, GPU/driver, allocator/adapter source hashes, scheduling settings,
cache state/history, and both models' residency. Attach startup logs and native
inspection snapshots outside the harness. The harness hashes and copies this
file; it does not independently verify its assertions or change servers.

From the repository root, replace the uppercase paths with actual files:

```sh
python3 report/diagnose_trace_parity.py \
  --reference PRIMARY_W2_STATIC_RESULT.json \
  --endpoints EXISTING_ENDPOINTS.json \
  --server-provenance SERVER_EVIDENCE.json \
  --label static-initial-state-A --scenario llama-alone --capture exact \
  --repeats 3 --output NEW_OUTPUT_DIRECTORY
```

Use `--prepare-only` to verify reconstruction and write provenance without
HTTP requests. Otherwise each request has an arrival-relative deadline of
120 seconds, at most two requests are in flight, and output directories must
be new. Captures are bounded to 16 MiB with a 1-MiB line bound. A deadline,
HTTP error, truncated stream, bad usage count, or incomplete instrumentation
returns a nonzero exit status and preserves partial evidence. No automatic
retry adds unrecorded requests.

For the initial diagnostic, run all three scenarios in exact mode on static
and the relevant hybrid configuration, then the same scenarios in token mode
as needed. Keep cold/repeated state and run order explicit. Restart between
configurations/scenarios when testing cold behavior, through the existing
server workflow rather than this harness. Preserve settings until a separate,
declared cache-off or controlled-batching comparison is warranted. This is
twelve requests per configuration/capture mode at three repetitions (three
alone + six paired + three Qwen), not a throughput benchmark. The schedule
and `requests.jsonl` are authoritative.

## Evidence and interpretation

Each run preserves the sealed plan, primary reference result, endpoints,
server evidence, verified integer prompts, local package versions, harness
and prompt-generator hashes, and the schedule. Each request saves:

- Exact request bytes and their hash; actual send time and dispatch lateness.
- Full SSE payload bytes, response headers/status, and receive offsets/times.
- Parsed full events, exact UTF-8 completion bytes, generated token IDs when
  requested, logprobs, usage, and parse/server errors.
- Capture validity and raw/visible hashes, including failed partial captures.

The summary lists observed hashes beside the original static hash; it does
not declare cache correctness, reproduce a performance win, or automatically
relax parity when a baseline varies. Check capture validity before comparing
hashes. Compare actual prompt IDs, the first divergent generated token and
its candidate scores, and raw events versus visible aggregation. A matching
visible hash can still hide special-token differences.

If exact repeated static requests vary, reproduce that under fixed batching
and investigate the first differing token; then test whether hybrid behavior
is consistent with that same mechanism. If instrumenting changes the output,
retain both outcomes. If hybrid differs while matched static is stable, compare
cache-disabled recompute with GPU-local hits and proven Store restores;
verify the restored KV tensors/positions before generation. A zero-restore
counter can exclude a restore explanation only for that observed request;
it does not establish that all allocator or scheduling paths are correct.

Do not use successful-only latency or a newly observed numeric variation to
reinterpret the failed primary correctness gate as passed. Further half-rate
performance runs should wait until the discrepancy has a reproducible,
evidence-backed explanation.
