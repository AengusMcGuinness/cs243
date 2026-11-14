#!/usr/bin/env python3
"""Build a request trace from Chatbot Arena logs (lmsys/chatbot_arena_conversations),
the public counterpart of Prism's Arena-Chat trace.

Each Arena battle sends one prompt to two models at time `tstamp`. Every (battle, model)
pair becomes one request to that model, with the prompt's length and that model's
response length (in Llama-3 tokens). The --models most-requested Arena models are mapped,
by popularity rank, to our engines (--targets, in order), so the trace keeps Arena's
skewed popularity, burstiness and idle gaps per model. Prism scales load by multiplying
request counts while keeping the traffic pattern; here we take a --window-hours slice
of the busiest period and compress it to --duration seconds, so the compression factor
sets the load. Output: one JSON line per request {t, model, input_len, output_len}.

Usage:
  arena_trace.py --targets l0,q0,l1,q1,l2,q2,l3,q3 --window-hours 24 --duration 600 \
      --rate-scale 1.0 --out trace.jsonl
"""
import argparse
import json
import random
from collections import Counter

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "lmsys/chatbot_arena_conversations"


def load_battles():
    path = hf_hub_download(REPO, "data/train-00000-of-00001-cced8514c7ed782a.parquet",
                           repo_type="dataset")
    return pd.read_parquet(path)


def token_len(text, tok):
    return len(tok.encode(text, add_special_tokens=False)) if tok else max(1, len(text) // 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", required=True, help="our model keys, most popular first")
    p.add_argument("--window-hours", type=float, default=24)
    p.add_argument("--duration", type=float, default=600, help="seconds after compression")
    p.add_argument("--rate-scale", type=float, default=1.0,
                   help="multiply request counts (each request duplicated or sampled)")
    p.add_argument("--max-input", type=int, default=2048)
    p.add_argument("--max-output", type=int, default=1024)
    p.add_argument("--tokenizer", default=None, help="local tokenizer dir (default: chars/4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--stats", action="store_true", help="print per-model trace statistics")
    a = p.parse_args()
    rng = random.Random(a.seed)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    df = load_battles()
    rows = []
    for _, b in df.iterrows():
        for side in ("a", "b"):
            conv = b[f"conversation_{side}"]
            user = next((m["content"] for m in conv if m["role"] == "user"), "")
            reply = next((m["content"] for m in conv if m["role"] == "assistant"), "")
            rows.append((float(b["tstamp"]), b[f"model_{side}"], user, reply))
    targets = a.targets.split(",")
    popular = [m for m, _ in Counter(r[1] for r in rows).most_common(len(targets))]
    mapping = dict(zip(popular, targets))
    rows = sorted(r for r in rows if r[1] in mapping)

    # Busiest window of the requested length (by request count).
    span = a.window_hours * 3600
    best, j = (0, 0), 0
    for i in range(len(rows)):
        while rows[i][0] - rows[j][0] > span:
            j += 1
        if i - j + 1 > best[1] - best[0]:
            best = (j, i + 1)
    window = rows[best[0]:best[1]]
    t0 = window[0][0]
    squeeze = a.duration / span

    out = []
    for ts, model, user, reply in window:
        copies = int(a.rate_scale) + (rng.random() < a.rate_scale % 1)
        for _ in range(copies):
            out.append({"t": (ts - t0) * squeeze + (rng.random() * 2.0 if copies > 1 else 0.0),
                        "model": mapping[model], "arena_model": model,
                        "input_len": min(a.max_input, max(1, token_len(user, tok))),
                        "output_len": min(a.max_output, max(1, token_len(reply, tok)))})
    out.sort(key=lambda r: r["t"])
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} requests over {a.duration:.0f} s "
          f"({len(out) / a.duration:.2f} req/s); window starts {pd.to_datetime(t0, unit='s')}")
    if a.stats:
        for m in targets:
            mine = [r for r in out if r["model"] == m]
            if not mine:
                continue
            gaps = [y["t"] - x["t"] for x, y in zip(mine, mine[1:])]
            mean = sum(gaps) / len(gaps) if gaps else 0
            cv = (sum((g - mean) ** 2 for g in gaps) / len(gaps)) ** 0.5 / mean if mean else 0
            print(f"  {m:4s} <- {mine[0]['arena_model']:22s} {len(mine):5d} req, "
                  f"rate {len(mine) / a.duration:.3f}/s, gap CV {cv:.2f}, "
                  f"idle gaps >10s: {sum(g > 10 for g in gaps)}, "
                  f"in/out median {sorted(r['input_len'] for r in mine)[len(mine)//2]}/"
                  f"{sorted(r['output_len'] for r in mine)[len(mine)//2]}")


if __name__ == "__main__":
    main()
