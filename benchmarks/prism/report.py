"""Summarize actual native runs and plot paper-style sweeps without imputing results."""

import argparse
import collections
import json
from pathlib import Path

from benchmarks.prism.metrics import parity


def collect(root):
    cases = []
    for path in sorted(Path(root).rglob("case.json")):
        if (path.parent / "invalidation.json").exists():
            raise ValueError(f"Invalidated experiment cannot enter strict report: {path.parent}")
        if not (path.parent / "summary.json").exists():
            continue
        case = json.loads(path.read_text())
        summary = json.loads((path.parent / "summary.json").read_text())
        meta = json.loads((path.parent / "plan.meta.json").read_text())
        rows = [json.loads(line) for line in (path.parent / "requests.jsonl").read_text().splitlines()]
        if len(rows) != meta["requests"]:
            raise ValueError(f"Missing offered-request records in {path.parent}")
        cases.append({"case": case, "summary": summary, "plan": meta, "requests": rows})
    if not cases:
        raise ValueError("No completed GPU runs; cannot create benchmark figures")
    return cases


def comparisons(cases):
    groups = collections.defaultdict(list)
    for item in cases:
        case = item["case"]
        groups[(case.get("model_profile", "llama-provisional"), case["models"], case["gpus"], case["replication"],
                json.dumps(item["summary"].get("effective_slos", {}), sort_keys=True),
                case["repeat"], item["plan"]["plan_sha256"])].append(item)
    checks = []
    for key, group in groups.items():
        static = next((c for c in group if c["case"]["mode"] == "static"), None)
        if static:
            for item in group:
                if item is not static:
                    checks.append({"baseline": static["case"]["name"], "candidate": item["case"]["name"],
                                   **parity(static["requests"], item["requests"])})
    return checks


def plot(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    profiles = sorted({c["case"].get("model_profile", "llama-provisional") for c in cases})
    if not any(c["case"]["name"].startswith(("rate-", "slo-", "gpu-")) for c in cases):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for axis, metric in zip(axes, ("ttft_attainment", "tpot_attainment")):
            names = [c["case"]["name"] for c in cases]
            values = [100 * c["summary"][metric] if c["summary"][metric] is not None else 0 for c in cases]
            axis.bar(range(len(names)), values)
            axis.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=7)
            axis.set_ylim(0, 101)
            axis.set_ylabel(metric.replace("_", " ") + " (%)")
            axis.axhline(99, linestyle=":", color="gray", linewidth=1)
        fig.suptitle("Measured L4 adaptation: " + ", ".join(profiles))
        fig.tight_layout()
        fig.savefig(output.with_suffix(".pdf"))
        fig.savefig(output.with_suffix(".png"), dpi=180)
        plt.close(fig)
        return

    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for column, (prefix, key, label) in enumerate([
        ("rate-", "replication", "Request replication factor"),
        ("slo-", "slo_scale", "SLO scale over fixed authors' reference"),
        ("gpu-", "gpus", "L4 GPUs")]):
        for row, metric in enumerate(("ttft_attainment", "tpot_attainment")):
            axis = axes[row, column]
            visible = False
            for mode in ("static", "elastic", "local", "prism"):
                points = collections.defaultdict(list)
                for item in cases:
                    case = item["case"]
                    if case["name"].startswith(prefix) and case["mode"] == mode:
                        points[case[key]].append(item["summary"][metric])
                if points:
                    x = sorted(points)
                    y = [sum(points[v]) / len(points[v]) * 100 for v in x]
                    axis.plot(x, y, marker="o", label=mode)
                    visible = True
            axis.axhline(99, linestyle=":", color="gray", linewidth=1)
            axis.set_ylim(0, 101)
            axis.set_xlabel(label)
            axis.grid(alpha=.2)
            if column == 0:
                axis.set_ylabel(("TTFT" if row == 0 else "TPOT") + " attainment (%)")
            if not visible:
                axis.text(.5, .5, "Not measured", ha="center", transform=axis.transAxes)
            elif row == 0:
                axis.legend(fontsize=8)
    fig.suptitle("Scaled Prism artifact on L4: " + ", ".join(profiles))
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = collect(args.results)
    checks = comparisons(cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"claims": "Exploratory scaled artifact results; not the original paper benchmarks",
               "parity_checks": checks,
               "cases": [{k: v for k, v in c.items() if k != "requests"} for c in cases],
               "limitations": ["Original production traces and four named paper baselines are not included",
                               "Source artifact scheduler predates the paper v3 algorithms",
                               "Static equal partitions and physical memory headroom require GPU validation",
                               "Parity covers common successful requests; failures remain in attainment denominators"]}
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    if not checks or any(not c["passed"] for c in checks):
        raise ValueError("No validated matched parity comparison; figures withheld, audit JSON written")
    plot(cases, args.out)


if __name__ == "__main__":
    main()
