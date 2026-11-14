#!/usr/bin/env python3
"""Plot KV memory and per-model throughput over time for a static and a kvcached run.

Usage: plot_memtime.py STATIC_RUN KVCACHED_RUN --out fig.png [--static-kv-gib 3]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"m1": "#2a6fdb", "m2": "#e07b39"}


def load_requests(run):
    lines = (run / "requests.jsonl").read_text().splitlines()
    return json.loads(lines[0])["start"], [json.loads(l) for l in lines[1:]]


def throughput(reqs, start, model, width=10.0):
    """Output tokens/s per model in sliding buckets, by completion time."""
    done = [(r["end"] - start, r["output_tokens"]) for r in reqs if r["model"] == model and r.get("ok")]
    if not done:
        return [], []
    horizon = max(t for t, _ in done)
    xs, ys, t = [], [], 0.0
    while t <= horizon:
        xs.append(t + width / 2)
        ys.append(sum(n for e, n in done if t <= e < t + width) / width)
        t += width / 2
    return xs, ys


def kv_series(run, start):
    rows = [json.loads(l) for l in (run / "memory.jsonl").read_text().splitlines()]
    out = {"t": [r["t"] - start for r in rows]}
    for m in ("m1", "m2"):
        out[m] = [r["kvcached"].get(m, {}).get("charged_bytes", 0) / 2**30 for r in rows]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("static", type=Path)
    p.add_argument("kvcached", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--static-kv-gib", type=float, default=3.0)
    a = p.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, sharey="row")
    for col, (run, label) in enumerate(((a.static, "Static partition"), (a.kvcached, "kvcached"))):
        start, reqs = load_requests(run)
        ax = axes[0][col]
        if col == 0:
            for m in ("m1", "m2"):
                ax.axhline(a.static_kv_gib, color=COLORS[m], lw=2, ls="-" if m == "m1" else "--", label=m)
        else:
            kv = kv_series(run, start)
            kv_max = max(max(kv["m1"]), max(kv["m2"]))
            for m in ("m1", "m2"):
                ax.plot(kv["t"], kv[m], color=COLORS[m], lw=1.8, label=m)
        ax.set_title(label)
        ax.set_ylabel("KV cache (GiB)")
        ax.legend(frameon=False)
        ax = axes[1][col]
        for m in ("m1", "m2"):
            ax.plot(*throughput(reqs, start, m), color=COLORS[m], lw=1.8, label=m)
        ax.set_ylabel("Output tok/s")
        ax.set_xlabel("Time (s)")
    axes[0][0].set_ylim(0, 1.1 * max(a.static_kv_gib, kv_max))
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print(a.out)


if __name__ == "__main__":
    main()
