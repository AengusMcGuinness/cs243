# Baseline implementation audit

Paper reread: PRISM arXiv:2505.04021v3, sections 3–7 and Appendix A,
2026-11-14. The existing static/elastic/local/PRISM results are ablations,
not substitutes for the four named baselines in section 7.1.

The next ports use the same SGLang backend, BF16 weights, tokenized requests,
absolute per-slot SLOs, and memory ledger as the controlled PRISM experiment.
They are labelled `*-port` until the missing mechanisms below are implemented
and verified. The CPU-preloaded activation profile has now been measured on the L4 host.
A first MuxServe probe exposed a fixed-engine startup-state bug; it served no
measured requests and is preserved as an invalid attempt.

| Method | Implemented policy | Remaining differences |
|---|---|---|
| S-Partition | Native fixed per-model KV allocations, weights always resident | Shared OS compute scheduling; no hardware MIG partitions |
| MuxServe port | Resident models, shared heterogeneous KV pages, round-robin prefill admission, adaptive cache quotas every 8 s | Native continuous decode rather than separate MPS prefill/decode jobs; throughput-profiled placement still pending |
| QLM port | Model request groups, normal-quantile waiting-time estimator, mixed-integer virtual-queue assignment with HiGHS, swap costs, GPU-validated CPU-KV preemption | One head group per model; CPU-preloaded reusable engines; no k-means clustering; one-second MILP control interval is an explicit adaptation |
| ServerlessLLM port | FCFS startup requests, explicit CPU/disk/PCIe locality objective, exclusive residency, inactive model unloading | Single host has identical checkpoint locality on every GPU; shared Prism loader rather than ServerlessLLM's checkpoint format and distributed live migration |

QLM's published formulation can be infeasible when no ordering meets every SLO.
The port retains requests and minimizes positive lateness in that case. It allows
empty queue positions, as the paper specifies, rather than forcing every GPU slot
to contain a real group. Solver time limits and optimality gaps are recorded.
Estimator inputs must come from measured GPU profiles and a declared workload
history, not the future generated outputs of the evaluated request.

The QLM scheduling tests compare two-GPU assignments against exhaustive search.
Other tests check late-work conservation, swap-locality choices, uncertainty in
waiting-time estimates, quota conservation and live-allocation protection.
These tests establish policy properties, not end-to-end fidelity or performance.

## Primary sources

- [PRISM paper](https://arxiv.org/abs/2505.04021), local PDF SHA256
  `c49dbf2101f5f6bef7e0cc0d98e02cd1ef508f009d9593881c7befea5c281fca`.
- [PRISM artifact](https://github.com/Multi-LLM/prism-research/tree/595ec1f170e75a43897a7a2ad58ac5a9820aa2e8).
- [MuxServe paper, Algorithms 1–3](https://arxiv.org/html/2404.02015v2),
  [public scheduler](https://github.com/EfficientLLMSys/MuxServe/blob/9fb0fa555bb4051bee612b72938e5d85796dffec/muxserve/muxsched/scheduler.py).
  PRISM's modified MuxServe++ port is not in the public artifact.
- [QLM paper, sections 4–7](https://arxiv.org/html/2407.00047v2),
  [paper-referenced code](https://github.com/QLM-project/QLM/tree/eea5b622e2c4c6abd705876880f50014c4d9d0d1).
- [ServerlessLLM OSDI 2024 paper](https://www.usenix.org/system/files/osdi24-fu.pdf),
  [paper-era scheduler](https://github.com/ServerlessLLM/ServerlessLLM/blob/5fcbb441231d4c4cac6c62d0f2c5f6979a46ffff/serverless_llm/serve/schedulers/storage_aware_scheduler.py).

These ports are original implementations of the referenced mechanisms; no
upstream source files are copied into this repository.

The forced eviction test verifies full output parity, unchanged output budgets,
resumed token counts, and preservation of the original first-token timestamp.
The recompute transport is not the paper’s asynchronous CPU KV swap.

Startup repairs mark fixed engines activated only after their constructor has
completed and limit TorchInductor compilation fan-out to one worker per process.
The latter is recorded in each runtime environment; no kernel algorithm changes.

The first forced-preemption probe completed 3/3 requests with full output parity,
but correctly failed its eviction assertion: the control RPC ran before the
replay's one-second scheduled start. The revised probe waits for an actual decode
token event before evicting. This first result does not validate preemption.

The recorded original-SLO smoke results are in `results/baseline-smoke-results.json`.
All three ports completed 52/52 requests; none met TPOT. These are runtime smoke
results, not final comparative evidence. QLM and ServerlessLLM also incurred
substantial queue time. The smoke profiler used serial throughput. Before the
full comparison, `hardware-profile` measures ten simultaneous requests (the
fixed maximum QLM group size), with 128 input and 256 output tokens, separately
for each architecture. This follows QLM section 6's batched hardware profiling;
the original serial profile remains available. No evaluation outputs are used.
The conservative 4096-token decode upper bound remains, following the paper's
maximum-output rule. First-token timing is preserved across KV recomputation,
so eviction delays cannot disappear from TPOT.

The CPU-KV transport passed its first forced GPU validation on November 14.
It copies each running request's KV tensors before the native allocator frees
them, stores them in host tmpfs outside the results directory, and restores the
exact tensors into SGLang's chunk cache on reactivation. The last generated token
is then fed through the normal extension path. Original tokens, output budget,
first-token time, and decode timestamps are preserved. Already-retracted requests
with no resident KV use an explicitly logged recompute fallback. Chunked-prefill
transitions still drain when the native backend cannot safely hand them off.
The full QLM campaign only enables this path after a forced-eviction GPU test
confirms KV offload/restore, exact output parity, and complete token timing.

An opt-in MPS runtime is also staged for a separate 60-second MuxServe smoke
probe. It uses an isolated control pipe, verifies actual CUDA client connections
after engine warmup, and shuts down its controller after its own serving
processes exit. It refuses to start if another controller is present. The main
comparison enables it only after all probe requests succeed. This adds concurrent
model execution but does not implement MuxServe's separate prefill/decode CUDA
contexts or dynamically profiled SM partitions; that limitation remains explicit.
See NVIDIA's [MPS environment-variable documentation](https://docs.nvidia.com/deploy/mps/latest/appendix-environment-variables.html)
for the process-start scope of active-thread limits. No changing a Python variable
at each decode step is misrepresented as changing an existing CUDA context's SM allocation.

GPU evidence: `results/qlm-cpu-kv-validation.json` records 3/3 successful requests,
exact 1,024-token reference/resume parity, 131 KV tokens (3,756,032 bytes) offloaded
and restored, and all 1,023 decode timestamps retained. The request was evicted
after four generated tokens; the roughly 3.27-second eviction interval remains
in TPOT. This validates the tested path, not arbitrary concurrent preemption.

The MPS probe completed 52/52 requests with eight verified CUDA client processes.
`results/mps-smoke-validation.json` records the controller/client evidence.
The full MuxServe-port comparison now uses this MPS option. The batched hardware
profile is committed in `results/baseline-batched-profile.json`; all three
architectures completed ten simultaneous 128-input/256-output-token requests.

The first full MuxServe attempt stopped before serving requests because the MPS
guard counted two exited zombie processes left by container PID 1 as live
controllers. The guard now checks process state, ignores only confirmed zombies,
and continues to reject live or unknown MPS processes. This lifecycle-only fix
does not change scheduling. The failed attempt is retained and will be retried.

The first full preemptive QLM run completed client accounting (314 successes,
364 timeouts), but is invalid for comparison. The pinned frontend does not send
`FinishReq` to the global tracker on client cancellation. Its model queue retained
ten running IDs after the engine became idle, blocking later head groups. The
repair retires cancelled IDs, filters late Redis/backend delivery using per-case
tombstones, and preserves timeout failures in all denominators. CPU tests cover
the actual upstream tracker; figure sweeps require a forced GPU timeout followed
by successful new admission and an empty final controller decision. This is a
runtime correctness repair, not a change to QLM scheduling or SLO thresholds.

The forced GPU cancellation test passed: 617 tokens were generated before the
10-second client timeout; the follow-up 16-token request succeeded, exactly one
controller cancellation was recorded, and the final virtual-queue head set was
empty. See `results/cancellation-gpu-validation.json`. Figure sweeps started
after this gate. The first full ServerlessLLM port run completed 678/678 requests
with no cancellations; its scale-1 TTFT and TPOT attainments were both zero.

## Controller cadence correction before Figure 5

The first full time-sharing runs inherited the public Prism controller's fixed
five-second interval, including a separate idle-branch sleep. This introduced
extra dispatch and swap delay that is not a baseline-paper mechanism. The pinned
[ServerlessLLM control loop](https://github.com/ServerlessLLM/ServerlessLLM/blob/5fcbb441231d4c4cac6c62d0f2c5f6979a46ffff/serverless_llm/serve/schedulers/storage_aware_scheduler.py)
explicitly sleeps one second. The pinned [QLM queue loop](https://github.com/QLM-project/QLM/blob/eea5b622e2c4c6abd705876880f50014c4d9d0d1/qlm/queue/queue.py)
continuously reorders and dispatches, without that fixed five-second sleep.

Before any Figure 5 case ran, both time-sharing ports changed to a one-second
control interval. For ServerlessLLM this follows its source; for QLM it is an
explicit bounded-MILP adaptation, not a recovered paper parameter or a value
chosen from a performance sweep. Prism retains its public five-second global
placement interval. Both action and idle branches use the selected interval.
The actual environment and method records expose it.

`baseline_cadence.run_full` repeats both full 600-second original-SLO runs in
`results/baseline-cadence` before Figure 5, including CPU-KV QLM preemption. The
previous five-second-driver measurements remain under `baseline-full` as distinct
diagnostics: repaired QLM completed 597/678 with 81 recorded cancellations;
ServerlessLLM completed 678/678. Neither met its scale-1 targets. MuxServe uses
its GPU-local scheduler and is unaffected; its full MPS run completed 678/678,
with 17.7% TTFT attainment and 0% TPOT attainment. No SLO has been recalibrated.

## Final-token timing repair

The first one-second QLM full run exposed two penultimate-token eviction cases
with a missing native finish timestamp. Both were counted as failures. The
CPU-KV resume path now records its final resumed token and finish clocks before
stream serialization; the first-token clock and eviction stall remain included.
The one-second full QLM run and all initial Figure 5 cases are being repeated
under this consistent runtime, with their previous attempts preserved. See
`results/final-token-timing-repair.json` and the protocol for the exact scope.

A subsequent full QLM attempt crashed during eviction and is explicitly
invalidated. The port now filters already-completed native batch members before
retraction and preserves restored requests evicted again while still waiting.
The common runtime rejects serving-process death, so connection failures after
a crash cannot become a valid SLO comparison. A new forced CPU-KV probe passed
exact reference/resume parity. The repaired full trace completed 678/678 with
166 CPU-KV offload/restore pairs. Its native-clock audit passed and observed one
resumed final-token completion and one finished-batch filtering event. Both
scale-1 attainments remained zero; mean TTFT was 4.713 s and mean TPOT 38.920 ms.
The missing offline audit dependency was installed before Figure 5 resumed;
completed summaries are audited again on resume rather than bypassing the gate.

## Replica-state repair

The first four-GPU ServerlessLLM point exposed a controller bookkeeping error:
deactivation selected the first active replica instead of the replica on the
target GPU. The GPU released the correct weights, but the wrong instance state
was marked inactive. The port now selects by GPU and validates uniqueness.
The failed point and interrupted follow-on MuxServe replay are retained, and
the same four-GPU condition is retried with unchanged SLOs and workload.
Earlier full two-GPU baseline logs contain no mismatched instance/GPU
deactivation; see `results/baseline-replica-historical-audit.json`.

## Warm-request routing source check

The pinned ServerlessLLM `RoundRobinRouter._load_balancer_loop` waits one second
before reading ready instances for each queued request; its autoscaler also
polls every second. Thus an immediate warm-routing path was not established by
that source. Our port instead admits the current queued IDs at each one-second
global decision and uses native continuous batching. It does not reproduce the
upstream serial router or Ray actors. This remains a routing/concurrency
adaptation, not an exact backend reproduction. No policy or SLO was changed
after this check; `results/serverless-routing-source-audit.json` records the
pinned source and finding.
