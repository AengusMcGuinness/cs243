# CS243

The new **[Prism reproduction](benchmarks/prism/README.md)** is on
`prism-benchmarks`: pinned original runtime/allocator, a four-L4 AWS setup,
and a tested replay/calibration harness. The first unchanged-SLO GPU comparison
has completed; it has not reproduced the paper's advantage. Baseline adaptations
and further measurements are in progress. The earlier hybrid-cache work below
is a separate experiment.

The [PRISM measurement atlas (PDF)](report/prism_l4_atlas.pdf) collects the
current figure adaptations and explicitly marks missing experiments. Its
coverage count describes the saved snapshot, not the live campaign.

Workspace for comparing two KV cache systems and developing a final class project.

**Start here: [four-page project report (PDF)](report/midterm_report.pdf).**
It explains the problem, implemented design, measured negative result, actual
CUDA optimizations, and the completed twelve-case trace evaluation. Work is on
`optimize-representative-workloads`. The primary campaign finished November 6;
all results were recovered and its L4 instance and root disk are gone.
The 117-test CPU suite and native CUDA checks pass, but the trace comparison
fails exact output parity in 116 of 518 common-success comparisons. Its
performance observations are provisional: static met the SLO for 43/263 offered
requests, versus 26/263 for optimized hybrid. No serving-level win is established.
Read the [final trace readout](report/trace_campaign_results.md) for counts,
limitations, validation failures, and reproduction instructions.

The longer [engineering report](report/hybrid_report.pdf) preserves the
November 5 L4/L40S studies and includes the November 6 optimization readout.
The earlier validated studies remain separate from the new parity failure.

For the class submission, read the **[four-page ICML midterm report](report/midterm_report.pdf)**
([LaTeX source](report/midterm_report.tex)). It summarizes the research question,
implemented design, matched L4 evaluation, and remaining research plan.
The [architecture diagram](report/figures/midterm_architecture.svg) is also
available separately as editable vector artwork.
Rebuild both figures and the PDF with `bash report/build_midterm.sh`.

Read the [aggressive failure review](https://github.com/AengusMcGuinness/cs243/blob/failures/FAILURE.md)
for why the old benchmark does not demonstrate useful memory lending and its
comparison with `dylan-is-cool:report/analysis_issues.md`. The
[experiment audit](report/experiment_audit.md),
[Mooncake/Prism architecture audit](report/architecture_fidelity_audit.md), and
[CUDA optimization readout](report/transfer_optimization_results.md) separate
verified findings from hypotheses. The [new protocol and preservation record](benchmarks/optimization_20261106/README.md)
contains the experiment details.
The [adaptive half-rate protocol](report/SUPPLEMENTAL_TRACE_PROTOCOL.md) is
prepared but unrun. Output discrepancies must be diagnosed before proceeding
with that performance comparison. A separate [raw-output diagnostic protocol](report/TRACE_PARITY_PROTOCOL.md)
and capture tool are prepared; their eight CPU checks pass, but no GPU diagnostic
has been run yet.

The [hybrid implementation](hybrid_cache/README.md) combines elastic GPU pages,
Mooncake DRAM retention, and a cross-model reclaim controller. Its L4 validation
records are in [hybrid results](benchmarks/results/hybrid_l4_adapter/).
The completed [controlled 3B campaign](benchmarks/results/l4_profile/campaign01/README.md)
and updated [report](report/hybrid_report.pdf) include restore profiling,
break-even sweeps, 18 repeated policy cases, and verified resource cleanup.

Most changed lines under `benchmarks/results/` are generated measurements,
request records, and telemetry. GitHub collapses these artifacts by default;
they remain available for inspecting or reproducing the report's claims.

- `kvcache/` contains the [kvcached](https://github.com/AengusMcGuinness/kvcached) repository.
- `mooncake/` contains the [Mooncake](https://github.com/kvcache-ai/Mooncake) repository.

Both directories are Git submodules. Clone this workspace with:

```sh
git clone --recurse-submodules https://github.com/AengusMcGuinness/cs243.git
```

If you already cloned it, run `git submodule update --init --recursive` to fetch both repositories.

The [`weights/`](weights/README.md) directory holds local model snapshots and
download instructions. Model files are excluded from Git. The
[`terraform/`](terraform/README.md) directory provisions a shared Spot GPU EC2
host with three individual SSH accounts for benchmarking.
