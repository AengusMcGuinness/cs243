#!/usr/bin/env python3
"""Initial model placement with Prism's Algorithm 1 (KV pressure ratio).

w_j   = token_rate_j * kv_bytes_per_token_j / tpot_slo_j   (weighted token rate)
KVPR  = sum of w_j on a GPU / shared_kv of that GPU
shared_kv = GPU memory left for KV after the weights of the models placed there.
Models are placed in descending w_j, each on the GPU that minimizes the resulting KVPR,
subject to --per-gpu models per GPU (all of a GPU's models must fit for the static
baseline). token_rate counts input plus output tokens per second in the trace.

Usage: place.py TRACE --base base.json --gpus 2 --per-gpu 3 [--tpot-scale 2]
Prints one line per GPU: "g0 l0 q1 l2".
"""
import argparse
import json

KV = {"l": 114688, "q": 36864}          # bytes per token: Llama-3.2-3B, Qwen2.5-3B
WEIGHTS = {"l": 6.43e9, "q": 6.17e9}
GPU_FOR_WEIGHTS_AND_KV = 21.0e9          # L4 after ~1 GB runtime overhead per engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--base", required=True, help="slo.py base output (P95 TPOT per model)")
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--per-gpu", type=int, default=3)
    p.add_argument("--tpot-scale", type=float, default=2.0)
    a = p.parse_args()
    base = json.load(open(a.base))
    reqs = [json.loads(l) for l in open(a.trace)]
    dur = max(r["t"] for r in reqs) or 1
    tokens = {}
    for r in reqs:
        tokens[r["model"]] = tokens.get(r["model"], 0) + r["input_len"] + r["output_len"]
    w = {m: tokens[m] / dur * KV[m[0]] / (a.tpot_scale * base[m]["tpot_p95_s"]) for m in tokens}
    gpus = {f"g{i}": [] for i in range(a.gpus)}

    def kvpr(models):
        shared = GPU_FOR_WEIGHTS_AND_KV - sum(WEIGHTS[m[0]] for m in models)
        return sum(w[m] for m in models) / shared

    for m in sorted(w, key=lambda m: -w[m]):
        open_gpus = [g for g in gpus if len(gpus[g]) < a.per_gpu]
        best = min(open_gpus, key=lambda g: kvpr(gpus[g] + [m]))
        gpus[best].append(m)
    for g, ms in gpus.items():
        print(g, " ".join(ms), f"# KVPR {kvpr(ms):.3g}", flush=True)


if __name__ == "__main__":
    main()
