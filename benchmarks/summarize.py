#!/usr/bin/env python3
"""Summarize results/ (copied back from the GPU host) into one Markdown report."""

import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results")
MODES = ["baseline", "kvcached", "mooncake", "hybrid"]


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def text(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def peak_mib(run):
    try:
        with open(run / "gpu_memory_mib.csv") as f:
            return max(int(row[1]) for row in csv.reader(f) if len(row) == 2 and row[1].strip())
    except (OSError, ValueError):
        return None


def fmt(v, digits=1):
    return "—" if v is None else f"{v:,.{digits}f}"


def row(label, s):
    if not s:
        return f"| {label} | failed | | | | |"
    return (f"| {label} | {fmt(s['output_tokens_per_s'])} | {fmt(s['ttft_p50_ms'])} | "
            f"{fmt(s['ttft_p95_ms'])} | {fmt(s['e2e_p50_ms'])} | {s['failed']} |")


HEADER = ("| Run | Output tok/s | TTFT p50 ms | TTFT p95 ms | E2E p50 ms | Failed |\n"
          "|---|---:|---:|---:|---:|---:|")
lines = []
for scenario in ["default", "pressure"]:
    lines.append(f"## Single model: {scenario}\n")
    lines.append("| Run | Status | Startup s | Idle GPU MiB | Peak GPU MiB |\n|---|---|---:|---:|---:|")
    for model in ["llama", "qwen"]:
        for mode in MODES:
            run = root / scenario / f"{mode}-{model}"
            if not run.exists():
                continue
            startup = text(run / "startup_s.txt")
            lines.append(f"| {mode}-{model} | {text(run / 'status.txt') or '?'} | "
                         f"{fmt(float(startup)) if startup else '—'} | "
                         f"{text(run / 'idle_gpu_mib.txt') or '—'} | {fmt(peak_mib(run), 0)} |")
    lines.append("")
    phases = ["unique", "shared", "shared_long"] if scenario == "default" else ["reuse"]
    for phase in phases:
        lines.append(f"### {scenario} / {phase}\n\n{HEADER}")
        for model in ["llama", "qwen"]:
            if phase == "shared_long" and model != "qwen":
                continue
            for mode in MODES:
                data = load(root / scenario / f"{mode}-{model}" / f"{phase}.json")
                if not (root / scenario / f"{mode}-{model}").exists():
                    continue
                if phase == "shared_long" and data is None:
                    lines.append(f"| {mode}-{model} | not run | | | | |")
                    continue
                if phase == "reuse" and data and "summary_round1" in data:
                    lines.append(row(f"{mode}-{model} round 1", data["summary_round1"]))
                    lines.append(row(f"{mode}-{model} round 2", data["summary"]))
                else:
                    lines.append(row(f"{mode}-{model}", data and data["summary"]))
        lines.append("")

lines.append("## Two models on one GPU\n")
lines.append("| Mode | Status | Idle GPU MiB | Peak GPU MiB |\n|---|---|---:|---:|")
for mode in MODES:
    run = root / "multi" / mode
    if run.exists():
        lines.append(f"| {mode} | {text(run / 'status.txt') or '?'} | "
                     f"{text(run / 'idle_gpu_mib.txt') or '—'} | {fmt(peak_mib(run), 0)} |")
lines.append("")
for tag in ["both-llama", "both-qwen", "warm-qwen", "skewed-llama", "return-qwen"]:
    lines.append(f"### {tag}\n\n{HEADER}")
    for mode in MODES:
        run = root / "multi" / mode
        if run.exists():
            data = load(run / f"{tag}.json")
            lines.append(row(mode, data and data["summary"]))
    lines.append("")

print("\n".join(lines))
