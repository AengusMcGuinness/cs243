#!/usr/bin/env python3
"""Summarize alternating-burst runs.

Usage: python benchmarks/summarize_alternating.py [--json OUT] RUN_ROOT [RUN_ROOT ...]
RUN_ROOT is a diagnose_case.sh output directory (it holds multi/<mode>/).
"""
import json
import statistics
import sys
from pathlib import Path


def ttfts(path):
    if not path.exists():
        return []
    return [r["ttft_s"] for r in json.loads(path.read_text()).get("requests", [])
            if r.get("ok") and r.get("ttft_s") is not None]


def mean(xs):
    return statistics.mean(xs) if xs else None


def row(root):
    run = next(p for p in (root / "multi").iterdir() if p.is_dir())
    groups = {"llama_burst": [], "qwen_burst": [], "llama_light": [], "qwen_light": []}
    durations = {"llama": [], "qwen": []}
    for f in sorted(run.glob("c*-*.json")):
        if f.name.endswith(".phases.json"):
            continue
        _, model, kind = f.stem.split("-")
        groups[f"{model}_{kind}"] += ttfts(f)
    for f in run.glob("c*-burst_duration_s.txt"):
        durations[f.name.split("-")[1]].append(float(f.read_text()))
    status = (run / "status.txt").read_text().strip() if (run / "status.txt").exists() else "MISSING"
    out = {"run": root.name, "status": status,
           "llama_burst_s": sum(durations["llama"]) or None,
           "qwen_burst_s": sum(durations["qwen"]) or None}
    for k, v in groups.items():
        out[f"{k}_ttft_mean_s"] = mean(v)
        out[f"{k}_n"] = len(v)
    bursts = groups["llama_burst"] + groups["qwen_burst"]
    out["burst_ttft_mean_s"] = mean(bursts)
    out["all_ttft_mean_s"] = mean(sum(groups.values(), []))
    return out


def main():
    args = sys.argv[1:]
    out = None
    if args[:1] == ["--json"]:
        out, args = Path(args[1]), args[2:]
    rows = [row(Path(a)) for a in args]
    cols = ["run", "status", "llama_burst_s", "qwen_burst_s", "llama_burst_ttft_mean_s",
            "qwen_burst_ttft_mean_s", "llama_light_ttft_mean_s", "qwen_light_ttft_mean_s",
            "burst_ttft_mean_s", "all_ttft_mean_s"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    if out:
        out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
