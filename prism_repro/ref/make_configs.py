#!/usr/bin/env python3
"""Model configs for the authors' Prism server, scaled to L4.

The paper's 8-model, 2-GPU experiment (benchmark/multi-model/trace.py e2e path) uses
3x Llama-3.1-8B, 1x Llama-3.2-3B and 4x Llama-3.2-1B, placed model_1-4 on GPU 0 and
model_5-8 on GPU 1 (experiments_1/model_configs/swap_8_2gpus.json). We scale by
memory share (H100-80GB -> L4-24GB): 8B -> Qwen2.5-1.5B, 3B and 1B -> Qwen2.5-0.5B.
Weights then take ~37% / 22% of each L4 (~46% / 31% with per-worker overhead) vs.
51% / 29% of each H100 in the paper.

Modes:
  static   S-Partition: fixed KV pool per model, split by the trace's token rate
           (Appendix A.3: "divides memory according to the steady request rate").
  elastic  kvcached ballooning only (MuxServe++-like: no eviction, no scheduler).
  prism    full Prism.
  solo     one model alone on a GPU, for the SLO baselines.

Usage: make_configs.py TRACE_JSON OUT_DIR [--static-kv-gb 4,5]
"""
import argparse
import json
from pathlib import Path

BIG, SMALL = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
MODELS = {  # model_k: (hf path, gpu); paper slot in comments
    "model_1": (BIG, 0),    # Llama-3.1-8B
    "model_2": (SMALL, 0),  # Llama-3.2-3B
    "model_3": (SMALL, 0),  # Llama-3.2-1B
    "model_4": (BIG, 0),    # Llama-3.1-8B
    "model_5": (BIG, 1),    # Llama-3.1-8B
    "model_6": (SMALL, 1),  # Llama-3.2-1B
    "model_7": (SMALL, 1),  # Llama-3.2-1B
    "model_8": (SMALL, 1),  # Llama-3.2-1B
}
RANKS = [2, 14, 3, 10, 5, 19, 23, 24]  # trace.py's selected_ranks, model_1..model_8


def entry(name, path, gpu, pool_gb):
    return {"model_name": name, "model_path": path, "tp_size": 1,
            "init_placements": [{"gpu_ids": [gpu], "on": True, "max_memory_pool_size": pool_gb}]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace_json", help="prism_trace.json from read_trace.py")
    p.add_argument("out_dir")
    p.add_argument("--static-kv-gb", default="4,5", help="total static KV per GPU (GiB); 8,9 and 6,7 ran GPU 0 out of memory on L4 (prefill activations)")
    p.add_argument("--elastic-cap-gb", type=float, default=10)
    p.add_argument("--min-static-gb", type=float, default=0.3)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    reqs = json.load(open(a.trace_json))["requests"]
    tokens = {f"model_{i + 1}": sum(r["input_len"] + r["output_len"] for r in reqs if r["rank"] == k)
              for i, k in enumerate(RANKS)}
    budget = [float(x) for x in a.static_kv_gb.split(",")]
    static = []
    for g in (0, 1):
        names = [m for m, (_, gpu) in MODELS.items() if gpu == g]
        total = sum(tokens[m] for m in names)
        spare = budget[g] - a.min_static_gb * len(names)
        for m in names:
            gb = round(a.min_static_gb + spare * tokens[m] / total, 2)
            static.append(entry(m, MODELS[m][0], g, gb))
    json.dump(static, open(out / "static.json", "w"), indent=1)
    shared = [entry(m, path, g, a.elastic_cap_gb) for m, (path, g) in MODELS.items()]
    json.dump(shared, open(out / "elastic.json", "w"), indent=1)
    json.dump(shared, open(out / "prism.json", "w"), indent=1)
    # 4-GPU colocated layout, the baseline for prefill/decode disaggregation on 4 L4s
    # (kvstore/run_pd.sh, whose pools each use prism.json on 2 GPUs): the paper's
    # 2-GPU pairs split so each GPU has one big model at most.
    four = {"model_1": 0, "model_2": 0, "model_4": 1, "model_3": 1,
            "model_5": 2, "model_6": 2, "model_7": 3, "model_8": 3}
    json.dump([entry(m, MODELS[m][0], four[m], a.elastic_cap_gb) for m in MODELS],
              open(out / "prism4.json", "w"), indent=1)
    for m, (path, _) in MODELS.items():
        json.dump([entry(m, path, 0, a.elastic_cap_gb)], open(out / f"solo_{m}.json", "w"), indent=1)
    for e in static:
        print("static", e["model_name"], e["init_placements"][0])


if __name__ == "__main__":
    main()
