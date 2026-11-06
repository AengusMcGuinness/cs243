# Output parity audit of the completed primary trace campaign

Audit date: 2026-11-06. This is a read-only examination of attempt02's twelve
completed cases. No serving code, workloads, or AWS resources were changed.

**The primary campaign does not establish output correctness.** There are
116 unequal visible-output hashes among 518 comparisons in which both static
and a hybrid policy completed the same request. Every nonstatic case fails the
client parity gate. The evidence does not distinguish ordinary numerical
variation from an error in the native cache, connector, or restore path. Passing
the physical-memory validator does not resolve this separate semantic check.
The proposed six-case lower-arrival-rate performance campaign should wait for
the correctness controls below.

## Evidence and scope

The complete recovered archive was inspected at
`/home/aengus/.cache/cs243/optimization-attempt02/final/results/optimization-trace`.
Its frozen serving source is in the sibling `final/runtime-source` directory.
The repository copy is
[`benchmarks/results/optimization_20261106/attempt02`](../benchmarks/results/optimization_20261106/attempt02).
Relevant files are `CLIENT_COMPARISON.json` and each case's
`multi/{baseline,independent,joint}/trace-replay/result.json`, `trace-plan.json`,
server logs, and before/after metric snapshots. The native audit is recorded
separately in `SYSTEM_VALIDATION.json`.

Within each window, all four modes have identical plan SHA256, client settings,
model/tokenizer fingerprints, exact reconstructed-prompt hashes, and fidelity
metadata. Every successful request passed the client's prompt/output token-count
checks. Static completed 188 of 263 offered requests. Across the three nonstatic
policies, 539 of 789 offered requests completed; 518 have a successful static
counterpart. The other successful requests have no completed reference output.
The 518 comparisons cover 181 distinct `(window, request ID)` pairs; the 116
mismatches cover 55 such pairs, comprising 32 Llama and 23 Qwen requests.
Comparisons against three policies reuse the same static outputs and are not
518 independent experimental trials.

| Window | Policy | Common successful requests | Unequal output hashes | Llama unequal/common | Qwen unequal/common |
|---|---|---:|---:|---:|---:|
| 1 | independent | 53 | 9 | 4/11 | 5/42 |
| 1 | joint-fresh | 56 | 15 | 5/14 | 10/42 |
| 1 | joint-pooled | 56 | 13 | 5/14 | 8/42 |
| 2 | independent | 60 | 22 | 16/17 | 6/43 |
| 2 | joint-fresh | 67 | 18 | 11/22 | 7/45 |
| 2 | joint-pooled | 65 | 17 | 10/21 | 7/44 |
| 3 | independent | 51 | 6 | 3/17 | 3/34 |
| 3 | joint-fresh | 54 | 7 | 3/21 | 4/33 |
| 3 | joint-pooled | 56 | 9 | 5/21 | 4/35 |
| **Total** | | **518** | **116 (22.39%)** | **62/158 (39.24%)** | **54/360 (15.00%)** |

These descriptive length breakdowns count the same policy/reference comparisons.
They do not control for model, prefix reuse, schedule, or preemption:

| Effective prompt length | Unequal/common |
|---|---:|
| 1–2,048 tokens | 21/131 |
| 2,049–8,192 | 28/162 |
| 8,193–15,359 | 38/105 |
| 15,360 (cap or exact source length) | 29/120 |

| Requested/generated output length | Unequal/common |
|---|---:|
| 1–128 tokens | 22/116 |
| 129–512 | 83/312 |
| 513–1,024 | 11/90 |

## What the harness actually compares

The frozen [`trace_replay.py`](../benchmarks/trace_replay.py) sends an integer
token-ID list to `/v1/completions`, selecting the endpoint's actual model path.
Prompts are reconstructed once before timing using the sealed row, seed 243, and
the model's sorted vocabulary with special IDs removed. The payload specifies
`temperature=0`, `ignore_eos=true`, the exact sealed `max_tokens`, `stream=true`,
and final usage reporting. There is no explicit per-request sampling seed;
engine initialization logs report seed 0. All modes use BF16 vLLM 0.30.0, synchronous
scheduling, chunked prefill, and FlashAttention 2 in the inspected initialization
logs. Local prefix caching is enabled even for static.

The client waits for `[DONE]`, a nonempty visible-text chunk, and final usage;
usage must match the complete input and requested output lengths. It concatenates
the received `choices[0].text` values, encodes the resulting string as UTF8, and
records its SHA256. Chunk boundaries are not included in that hash. The
[`trace_compare.py`](../benchmarks/trace_compare.py) gate matches request IDs and
compares this hash only when both records are successful. No clear payload,
prompt-selection, length, or hash-construction discrepancy was found that would
invalidate the comparison.

However, the hash represents visible decoded text, not generated token IDs.
There is no retained raw response text, raw token sequence, per-token log
probability, greedy margin, or partial output for deadline failures. Consequently
the archive cannot reveal whether divergence begins on the first generated
token, is a late near-tie, changes only detokenization, or follows a particular
restore/preemption event. A tokenizer fingerprint and payload checksum do not
prove that the right KV tensor values reached the right GPU destinations.

The baseline provides **zero identical completed `(model, full prompt hash,
requested output length)` repeats**, within or across the three windows. There
are ten repeated-full-prompt groups containing 23 completed baseline requests
when output length is ignored, but every request within each group has a
different requested output length. Their full-output hashes are therefore not a
repeatability test; a prefix-of-output comparison would require the missing text
or token IDs. No measured baseline nondeterminism rate is available.

## Logs, fallback, and work after a client deadline

Only one `Hybrid restore failed` event appears across the eighteen hybrid model
logs: window2 independent, Llama, 04:21:55 UTC. It raises
`ValueError("Store batch miss or timeout")`; the scheduler reports two requests
rescheduled with 16,947 tokens affected. The case's counter deltas are
`recomputations_total=1` and `read_pin_missing_rejections_total=1`. Those messages
do not identify whether a Store miss, timeout, or read-pin race was the root
cause. The eight other hybrid cases have neither this restore-failure message
nor a positive recomputation counter, yet all have unequal output hashes.
Absence of an exception does not establish semantic restore correctness.

Four API-server `EngineDeadError` tracebacks occur after explicit engine shutdown
and `MPClient: complete`: window1 independent/Qwen, window1 joint-fresh/Llama,
window2 joint-pooled/Qwen, and window2 independent/Qwen. Their context is runner
cleanup, not an observed serving-time crash. No CUDA OOM/device-assert error was
found. Allocation-pressure warnings and native preemption are frequent; the
native validator checks allocation/budget invariants, not output equivalence.

All twelve cases' post-trace Prometheus snapshots report zero running and zero
waiting requests for both models. All hybrid cases report zero active read pins,
pending control commands, and growth leases. Window1 independent retains one
pending catalog object; the other hybrid snapshots have zero pending objects.
This is metadata state, not evidence of a still-running generation request.

| Window | Policy | Scheduler preemptions | Server generation tokens beyond client-completed tokens |
|---|---|---:|---:|
| 1 | static | 1 | 4,077 |
| 1 | independent | 37 | 3,190 |
| 1 | joint-fresh | 51 | 3,267 |
| 1 | joint-pooled | 70 | 3,119 |
| 2 | static | 2 | 1,689 |
| 2 | independent | 61 | 3,044 |
| 2 | joint-fresh | 57 | 2,460 |
| 2 | joint-pooled | 107 | 2,896 |
| 3 | static | 2 | 6,261 |
| 3 | independent | 57 | 6,637 |
| 3 | joint-fresh | 64 | 8,728 |
| 3 | joint-pooled | 99 | 7,485 |

Token and preemption counts above are after-minus-before metric deltas. Server
length-finished counts match client-completed counts; server abort counters are
zero. The positive token differences show generation work outside completed
client outputs, consistent with partial/deadline requests. Aggregate counters
cannot assign those tokens to individual failed requests or establish the delay
between socket cancellation and engine cancellation. Zero post-trace queues
establish quiescence at that later snapshot, not instantaneous cancellation at
every 120-second client deadline. Retain the all-offered SLO denominator and
include this wasted/partial work in resource accounting.

## Smallest decisive next GPU controls

Start with window2 Llama `conversation:3676`: **9,555 input tokens and 13 output
tokens**, source offset 3 s. Its static visible hash is
`5da57468bdebbf2dfbe8dd0f9824b330ecfe06b422fdfaab3f3fd606b04bf9b4`;
all three hybrid modes produce
`0c90a4d24960754946e70f389e8443581d589450ec071aaca6393222e966ee4d`.
It finishes at approximately 5.89–5.99 s after replay start, before the first Qwen
arrival at 12 s and well before the sole restore-failure exception. It overlaps
Llama `conversation:3683` (8,478 input/303 output), arriving 0.9996666666666747 s
after it. Their first 512 reconstructed tokens match and the next source block
differs. This is a compact two-request reproducer, not proof that cache restore
was or was not involved; the archive lacks per-request load events.

Also retain the short Qwen case `toolagent:9024`: **898 input/198 output**.
Its static and joint-fresh hashes begin `2f5e094cd7f3`, while independent begins
`5567ab636dc7` and joint-pooled begins `35dc6d739ca0`. These exact reconstructed
prompts can be regenerated from the sealed window2 plan
`8780c3686f419cb22b9899b1deda8e9efe9725a2e0dc9fcee59e56e8beb020e8`.
Their original content is synthetic, so any text is a correctness diagnostic,
not a natural-language quality evaluation.

Before resuming performance-only work, on one controlled L4 host:

1. Capture exact prompt and generated **token IDs**, raw SSE/text, final usage,
   model/config/source hashes, and per-token top alternatives/log probabilities
   with the greedy winner's margin. Preserve the original generation settings;
   record any diagnostic option that changes execution. Do not treat IDs
   reconstructed by re-tokenizing output text as original generated IDs.
2. Repeat each short case cold and alone at least three times with external
   cache disabled. Repeat the two Llama arrivals at their original relative
   spacing, and compare with a serial run. Keep weights, dtype, backend,
   compilation/graph settings and tokenizer fixed. This measures the missing
   same-engine repeatability and batch/scheduling control.
3. Compare native allocation without external loads, ordinary resident-prefix
   hits, and a **verified forced demote/restore** under the same request batch.
   Use fresh namespaces for cold controls. For the forced load, require matching
   catalog/prompt keys, the expected nonzero restored-block count, and zero
   fallback; otherwise label the trial a failed manipulation. Run fresh and
   pooled restore separately only after the no-load control passes.
4. Snapshot KV tensor bytes for the same completed prefix before demotion and
   after restoration, synchronizing GPU work. Compare every restored logical
   block/layer/head group at its actual destination, accounting for layout.
   Payload checksums alone are insufficient. At the first token divergence,
   compare logits on the **same preceding token prefix** (teacher forcing) so
   later differences are not confused with the consequences of an earlier token.

If cache-disabled repeats already diverge, quantify that control before
interpreting the trace hash gate, then locate the first logit/token difference.
If identical fixed-prefix execution changes only after a verified restore, or
KV bytes differ, fix and revalidate the cache path before making performance
claims. Neither outcome can be inferred from the current hash-only archive.

## Reproduce the core counts without GPUs

From the repository root, the following reads the saved cases only:

```bash
python3 - <<'PY'
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import json

root = Path('benchmarks/results/optimization_20261106/attempt02/cases')
data = {case.name: json.loads(next((case / 'multi').glob(
    '*/trace-replay/result.json')).read_text()) for case in root.iterdir()}
common = mismatched = repeated_pairs = 0
for window in (1, 2, 3):
    base = data[f'w{window}-static']
    reference = {r['id']: r for r in base['requests']}
    repeats = defaultdict(list)
    for r in base['requests']:
        if r['ok']:
            repeats[(r['target'], base['prompt_hashes'][r['id']],
                     r['output_tokens'])].append(r)
    repeated_pairs += sum(len(list(combinations(g, 2))) for g in repeats.values())
    for label in ('independent', 'joint-fresh', 'joint-pooled'):
        result = data[f'w{window}-{label}']
        for field in ('plan_sha256', 'client', 'model_tokenizers',
                      'prompt_hashes', 'fidelity'):
            assert result[field] == base[field], (window, label, field)
        both = [r for r in result['requests'] if r['ok'] and reference[r['id']]['ok']]
        bad = [r for r in both if r['output_sha256'] != reference[r['id']]['output_sha256']]
        print(window, label, 'unequal/common', len(bad), len(both))
        common += len(both)
        mismatched += len(bad)
print('total unequal/common', mismatched, common)
print('eligible identical baseline repeat pairs', repeated_pairs)
assert (mismatched, common, repeated_pairs) == (116, 518, 0)
PY
```
