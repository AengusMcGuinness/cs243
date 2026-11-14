# Fresh Qwen campaign, November 14

Branch: `prism-qwen-benchmarks`. This campaign preserves the earlier measurements
and writes current GPU evidence under `results/qwen-rerun-20261114-reserve86` on the retained
four-L4 host. The fixed stop deadline remains **2026-11-15 01:53:51 UTC**; polling
time is not added to the authorized window. No additional EC2 instance is used.

The first attempt used runtime memory fraction 0.85. Its QLM trial completed,
but static initialization stalled while preserving a 2.28 GiB runtime reserve:
4.50 GiB was free and the pending fixed KV pool needed 2.26 GiB. The replacement
attempt uses 0.86 for **all** methods, reducing that reserve to 2.128 GiB. The
explicit native setting remains 19 GiB and the logical weights-plus-KV budget
remains 16 GiB. Models, arrivals and SLOs are unchanged. All method comparisons
restart under this common setting. The first QLM result and stalled attempt
remain historical evidence, separately from the replacement comparisons.

The paper was reread at arXiv:2505.04021v3, especially Algorithms 1/2, sections
7.1–7.5 and Appendix A. The public PRISM repository remains pinned at
`595ec1f170e75a43897a7a2ad58ac5a9820aa2e8`. Its example launchers disable CUDA
graphs; this rerun retains that setting rather than changing a common runtime
optimization for one competitor.

## Models and scaling

The eight-instance profile is three Qwen2.5-1.5B-Instruct, one
Qwen2.5-0.5B-Instruct, and four SmolLM2-135M instances, all BF16. Immutable model
revisions, weight hashes, per-token KV sizes, the 16 GiB/GPU logical budget,
real residency ballast and per-slot offered-rate multipliers remain recorded by
the controlled profile. It preserves the conditional analytic scaling design;
it does **not** establish equal observed KVPR, concurrency, or compute/memory
bottlenecks against H100. The reference H100 measurements are unavailable.

The two-model probes use Qwen0.5B in place of 3B models. Figures 6/8 enforce a
declared 3.6 GiB weights-plus-KV budget, including 1.2 GiB charged weight per
alias. This is a synthetic memory-pressure experiment, not a recovered paper
setting. Figure 14 uses the native allocator with an 8 GiB setting and actual
weights, without the serialized logical-budget adapter. Both methods receive
the same declared configuration; physical usage and failures are measured.

## Predeclared comparison

All five methods first replay the full bundled 600-second trace at the unchanged
absolute public-artifact SLOs. No L4 SLO calibration is performed. Subsequently,
the predeclared paper-style SLO-factor sweeps retain factors 1/5/10; the fixed
factor 5 is the historical artifact default and is labelled as such.

The prior explicit 128-running-request backend limit is removed **for every
method**, and every comparison uses a client limit of 8192 with the same
120-second intended-arrival timeout. PRISM dispatches Algorithm 2's full accepted
set, subject to physical memory bounds. Timeout failures remain in attainment
denominators. The static, MuxServe, QLM and ServerlessLLM implementations retain
their disclosed differences in [BASELINES.md](BASELINES.md); the latter three
remain common-backend ports. QLM uses CPU-KV preemption; MuxServe uses MPS.

The generated [protocol](results/qwen-rerun-20261114/protocol.json) has 102 unique
inference trials and ten explicitly shared Figure 5 panel settings. It adds
five-repeat activation measurements for each smaller architecture. Activation
measurements expose all four L4s so the parallel loading service can use the
whole host; PCIe connectivity does not reproduce the H100 NVLink topology. Dedicated
serial static/elastic parity, measured prefill/activation/batched profiles, and
a forced timeout/recovery check precede comparisons. Cases finish in matched
groups, with ordering based on declared inputs, not observed gains.

The first activation attempt failed before producing a measurement because the
native 2 MiB allocator cannot align SmolLM's 384-byte KV cell. Activation tests
now use the same validated three-page grouping as the inference comparisons,
with a 19 GiB logical capacity and actual model weights without ballast. Their
timings include this allocator/accounting adapter. This repair changes only
activation measurements; the completed original-SLO inference trials are retained.

After 64 inference trials, the campaign stopped because a ServerlessLLM controller
call raced with intentional process teardown after replay. The harness now records
the teardown start on the monotonic clock and excludes only errors emitted after
that boundary with a still-live server; measured errors remain fatal. This changes
post-run validation, not inference or scheduling. The affected trial is preserved
and rerun, and every excluded teardown event remains in an explicit audit file.

The 32x arrival-rate static case later exhausted physical GPU memory during
decode (296 MiB allocation requested with 238.5 MiB free). Its server crash is
retained as an invalid trial, not a zero-attainment curve or a PRISM win. From
that point the runner uses `--continue-on-invalid`: verified failure checkpoints
remain visible while independent declared conditions continue unchanged. Missing
or invalid trials still prevent the full-completion shutdown gate from passing.
This orchestration change does not reduce load, alter memory limits, or recalibrate SLOs.

Every completed or invalid trial retains its request IDs, output tokens, native
token clocks, source hashes, SLO table, memory samples and policy events. Each
trial is compressed and uploaded to S3 with a verified size/hash metadata record.
A fixed-deadline check stops new trials early enough to preserve completed work.
Exact concurrent output parity is checked separately from descriptive metrics.

The local `prism-qwen-results.service` downloads verified checkpoints, rebuilds
the separate `report/prism_qwen_figures` gallery/PDF, and commits/pushes generated
evidence after the first completed trial, then roughly every three trials or ten
minutes when new evidence exists. It requires this workstation to remain awake
and on `prism-qwen-benchmarks`; it stops on branch changes, upload/download errors,
or conflicting evidence. It does not wake an AI agent or automatically repair
GPU failures. The remote experiment and budget stop run independently.

The remote finalizer preserves metadata on campaign success or failure. It
shuts down the host early only when all 102 inference trials, all 45 activation
observations, correctness checks, and verified checkpoints are complete. A
partial/failed campaign cannot trigger that completion-based shutdown. The
independent fixed budget cutoff always remains active.

Figures 1/12/13 still require unavailable production-trace exposure; Figures 3/4
are conceptual redraws; Figures 9/11 cannot be measured at the paper's scale or
production setting on this host. Those gaps must remain visible in the report.

Run inside the prepared container after the fresh architecture preflight:

```bash
python3 -m benchmarks.prism.qwen_rerun profile --out results/qwen-rerun-20261114-reserve86 \
  --deadline-utc 2026-11-15T01:53:51Z --checkpoint-bucket cs243-hybrid-060795944533-us-east-1
python3 -m benchmarks.prism.qwen_rerun run --stage original --out results/qwen-rerun-20261114-reserve86 \
  --deadline-utc 2026-11-15T01:53:51Z --checkpoint-bucket cs243-hybrid-060795944533-us-east-1
python3 -m benchmarks.prism.qwen_rerun activation --out results/qwen-rerun-20261114-reserve86 \
  --deadline-utc 2026-11-15T01:53:51Z --checkpoint-bucket cs243-hybrid-060795944533-us-east-1
python3 -m benchmarks.prism.qwen_rerun run --out results/qwen-rerun-20261114-reserve86 \
  --deadline-utc 2026-11-15T01:53:51Z --checkpoint-bucket cs243-hybrid-060795944533-us-east-1
```
