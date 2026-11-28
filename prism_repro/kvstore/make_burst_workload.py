#!/usr/bin/env python3
"""Alternating-burst workload: models that share a GPU take turns needing its memory.

This is the midpoint experiment's scenario (vLLM + kvcached: one model warms its prefix
cache, another bursts and takes its memory, the first one's requests return), on
Prism's 8 models:
  - group A = model_1, model_4, model_5, model_7 and group B = model_2, model_3,
    model_6, model_8. In both GPU layouts we run (prism4.json colocated, prism.json per
    disaggregated pool) every GPU hosts models of both groups, so a group's burst
    takes memory from the idle group's models on the same GPU.
  - Phases of PHASE_S seconds alternate A, B, A, B, ... Only the phase's group gets
    requests (Poisson, RATE per model per second). With phases longer than Prism's idle
    threshold (50 s), the idle group is deactivated during the other group's phase and
    loses its cached prefixes; without retention they are recomputed when it returns.
  - Each request asks a new question about one of its model's DOCS long documents
    (3k-10k tokens), picked by Zipf(ZIPF) popularity, so a returning group reuses the
    document prefixes it computed in its earlier phases. Outputs are short
    (OUT_MIN-OUT_MAX tokens), as in the midpoint's 16-token outputs.

Output: a JSON list of {model, arrival, prompt, prompt_len, output_len, phase, doc},
sorted by arrival, which benchmark/multi-model/trace.py replays when PRISM_ARRIVALS
points to it (patch_kvstore.py #16).

  make_burst_workload.py SHAREGPT_JSON TOKENIZER OUT_JSON [--seed 0] [--phase-s 60]
      [--phases 10] [--rate 1.2] [--docs 20] [--zipf 0.8] [--out-min 16 --out-max 64]
"""
import argparse
import json
import random

from transformers import AutoTokenizer

GROUPS = [["model_1", "model_4", "model_5", "model_7"], ["model_2", "model_3", "model_6", "model_8"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sharegpt"); p.add_argument("tokenizer"); p.add_argument("out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--phase-s", type=float, default=60.0)
    p.add_argument("--phases", type=int, default=10)
    p.add_argument("--rate", type=float, default=1.2, help="requests per second per busy model")
    p.add_argument("--docs", type=int, default=20, help="documents per model")
    p.add_argument("--doc-min", type=int, default=3000)
    p.add_argument("--doc-max", type=int, default=10000)
    p.add_argument("--zipf", type=float, default=0.8)
    p.add_argument("--out-min", type=int, default=16)
    p.add_argument("--out-max", type=int, default=64)
    a = p.parse_args()

    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    data = json.load(open(a.sharegpt))
    rng.shuffle(data)
    texts, questions = [], []
    for c in data:
        for m in c.get("conversations") or []:
            v = (m.get("value") or "").strip()
            if not v:
                continue
            texts.append(v)
            if m.get("from") == "human" and 20 <= len(v) <= 600:
                questions.append(v)
        if len(texts) > 200000 and len(questions) > 30000:
            break
    tpos = 0

    def make_doc(n_tokens):
        nonlocal tpos
        parts, n = [], 0
        while n < n_tokens:
            t = texts[tpos % len(texts)]; tpos += 1
            parts.append(t); n += len(tok(t).input_ids)
        return tok.decode(tok("\n\n".join(parts)).input_ids[:n_tokens])

    models = [m for g in GROUPS for m in g]
    docs = {m: [make_doc(rng.randint(a.doc_min, a.doc_max)) for _ in range(a.docs)] for m in models}
    weights = [1.0 / (i + 1) ** a.zipf for i in range(a.docs)]
    qpos = rng.randrange(len(questions))

    out = []
    for ph in range(a.phases):
        t0 = ph * a.phase_s
        for m in GROUPS[ph % 2]:
            t = t0 + rng.expovariate(a.rate)
            while t < t0 + a.phase_s:
                d = rng.choices(range(a.docs), weights)[0]
                qpos += 1
                msgs = [{"role": "system", "content": "You are a helpful assistant. Use the following document "
                                                      "to answer the user's questions.\n\n" + docs[m][d]},
                        {"role": "user", "content": questions[qpos % len(questions)]}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                out.append({"model": m, "arrival": round(max(t, 0.001), 4), "prompt": text,
                            "prompt_len": len(tok(text).input_ids),
                            "output_len": rng.randint(a.out_min, a.out_max), "phase": ph, "doc": d})
                t += rng.expovariate(a.rate)
    out.sort(key=lambda r: r["arrival"])
    json.dump(out, open(a.out, "w"))
    lens = sorted(r["prompt_len"] for r in out)
    print(f"{len(out)} requests over {a.phases} phases of {a.phase_s:.0f}s; prompt tokens p50 "
          f"{lens[len(lens) // 2]} mean {sum(lens) / len(lens):.0f} max {lens[-1]}")


if __name__ == "__main__":
    main()
