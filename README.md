# CS243

Workspace for comparing two KV cache systems and developing a final class project.

**Start here: [four-page project report (PDF)](report/midterm_report.pdf).**
It explains the problem, implemented design, measured negative result, actual
CUDA optimizations, and the new trace evaluation. Work continues on
`optimize-representative-workloads`; the twelve-case primary trace campaign is
running on one L4 with automatic archival and termination. Its outcomes remain
pending in the report. The 117-test CPU suite and native CUDA checks pass.

The longer [engineering report](report/hybrid_report.pdf) preserves the
November 5 L4/L40S studies. Those earlier campaigns are complete and their
resources were removed; they are separate from the active November 6 work.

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
contains the active experiment details.
The [adaptive half-rate protocol](report/SUPPLEMENTAL_TRACE_PROTOCOL.md) is
prepared for a separate paired comparison; it has not been run.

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
