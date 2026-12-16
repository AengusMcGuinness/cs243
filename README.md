# Keeping the KV Cache Alive: Mooncake-Style Retention and Disaggregation for Prism

**CS2430: Advanced Computer Networks (Harvard University, Fall 2026)**
Dylan Bruckner, Aengus McGuinness, Christine Tian

**Start here:** **[Final Project Report (PDF)](final_report/report.pdf)** ([LaTeX source](final_report/report.tex))

We extend [Prism](https://arxiv.org/abs/2505.04021v3) with asynchronous [Mooncake](https://arxiv.org/abs/2407.00079v5)-style KV-cache retention and a cross-model cache-eviction valve, and evaluate both colocated serving and prefill/decode disaggregation on a four-GPU NVIDIA L4 node (`g6.12xlarge`) over PCIe and TCP. On prefill-heavy short-answer workloads, KV retention raises combined TTFT+TPOT SLO attainment by 12.6–21.4 percentage points at 2×–4× load; on longer outputs, faster prefills expose decode congestion under Prism's TTFT-only scheduler; and inside disaggregated pools, Prism with our shared store outperforms static partitioning and unmanaged elastic memory (`kvcached`-only) in 24 of 26 paired comparisons at 2× and 4× load.

## Repository Layout

- **[`final_report/`](final_report/)** — Final 6-page report (`report.pdf`, `report.tex`, `references.bib`), architecture/pipeline TikZ diagrams, and matplotlib figure scripts (`figures/make_figures.py`).
  - Rebuild figures and PDF:
    ```sh
    python3 final_report/figures/make_figures.py
    bash final_report/build.sh
    ```
- **[`prism_repro/`](prism_repro/)** — L4 reproduction of Prism ([`ref/`](prism_repro/ref/README.md)), flag-gated patches for Prism bug fixes, asynchronous Mooncake Store KV retention, the memory valve, and the disaggregated prefill/decode proxy ([`kvstore/`](prism_repro/kvstore/README.md)), plus archived raw run logs ([`runs/`](prism_repro/runs/README.md)).
- **[`experiments/`](experiments/)** — Final paired evaluation summaries and regeneration scripts:
  - [`SUMMARY.md`](experiments/SUMMARY.md) — Overview of final Phase 2 (colocated) and Phase 3 (disaggregated) results
  - [`phase2/RESULTS.md`](experiments/phase2/RESULTS.md) & [`phase2/RESULTS_extras.md`](experiments/phase2/RESULTS_extras.md) — Colocated short-answer, long-output, multi-turn, and ablation tables
  - [`phase3/RESULTS.md`](experiments/phase3/RESULTS.md) — Disaggregated pool-sharing comparisons and `kvcached`-only starvation analysis
  - [`REPORT_NOTES.md`](experiments/REPORT_NOTES.md) — Detailed causal analyses and methodology notes
- **[`conductor/`](conductor/)** — C++ KV-event and prefix-index service with unit/end-to-end tests.
- **[`terraform/`](terraform/README.md)** — AWS `g6.12xlarge` (4× L4) provisioning and run-management scripts.
- **[`report/`](report/)**, **[`hybrid_cache/`](hybrid_cache/README.md)**, **[`benchmarks/`](benchmarks/)** — Archived November midterm report ([`report/midterm_report.pdf`](report/midterm_report.pdf)) and earlier prototype benchmarks.

## Cloning

`kvcache/` ([kvcached](https://github.com/AengusMcGuinness/kvcached)) and `mooncake/` ([Mooncake](https://github.com/kvcache-ai/Mooncake)) are Git submodules:

```sh
git clone --recurse-submodules https://github.com/AengusMcGuinness/cs243.git
```

If already cloned, fetch submodules with `git submodule update --init --recursive`. Model weights are excluded from Git (see [`weights/README.md`](weights/README.md)).
