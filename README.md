# CS243

Workspace for comparing two KV cache systems and developing a final class project.

**Start here: [Hybrid KV Cache — implementation and results report (PDF)](report/hybrid_report.pdf).**
This is the central overview of the architecture, optimizations, measured L4/L40S
results, limitations, and further research suggested by the measurements.
All planned experiments are complete, and benchmark instances and root disks
are removed. Historical probes and controlled comparisons are labeled separately.

For the class submission, read the **[four-page ICML midterm report](report/midterm_report.pdf)**
([LaTeX source](report/midterm_report.tex)). It summarizes the research question,
implemented design, matched L4 evaluation, and remaining research plan.
The [architecture diagram](report/figures/midterm_architecture.svg) is also
available separately as editable vector artwork.
Rebuild both figures and the PDF with `bash report/build_midterm.sh`.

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
