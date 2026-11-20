#!/usr/bin/env python3
"""Long-context, document-grounded multi-turn prompts for Prism's 8-model Arena trace.

Keeps the trace's arrivals, model assignment and output lengths (Prism paper's e2e
trace, as ../ref/make_workload.py does) and gives each request a prompt from a session
over a long document, the setting where prefix reuse is expensive to lose:

  - Each model has a pool of DOCS documents of 3k-10k tokens (ShareGPT text concatenated
    into long passages). A new session picks one by Zipf(ZIPF) popularity, so popular
    documents are shared across sessions (as with RAG over a hot corpus).
  - The prompt is the chat template over: a system message with the document, then the
    session's turns (ShareGPT questions; earlier answers truncated to ANS tokens).
  - Per (model, replica) stream, in arrival order: with probability P_CONT the request
    continues an open session of that model whose last turn is at least THINK s old;
    otherwise it starts a new session. Sessions close at MAX_TOKENS.
  - Replicas get their own sessions but share the model's document pool.

With --out-min/--out-max the trace's output lengths are replaced by uniform draws
(short answers: retrieval QA, classification, tool calls), stored as output_len.

Output: "{trace index}:{replica}" -> {prompt, prompt_len, doc, session, turn}, the format
patch_prism.py #4 reads through PRISM_PROMPTS. Different --seed values give independent
prompt assignments over the same arrivals.

  make_longctx_workload.py TRACE_JSON SHAREGPT_JSON TOKENIZER OUT_JSON [--seed 0]
"""
import argparse
import json
import random
from collections import Counter

from transformers import AutoTokenizer

SELECTED_RANKS = [2, 14, 3, 10, 5, 19, 23, 24]  # trace.py generate_e2e_benchmark_reqs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace"); p.add_argument("sharegpt"); p.add_argument("tokenizer"); p.add_argument("out")
    p.add_argument("--replicas", type=int, default=6)
    p.add_argument("--docs", type=int, default=12, help="documents per model")
    p.add_argument("--doc-min", type=int, default=3000)
    p.add_argument("--doc-max", type=int, default=10000)
    p.add_argument("--zipf", type=float, default=1.0)
    p.add_argument("--p-cont", type=float, default=0.6)
    p.add_argument("--think-s", type=float, default=5.0)
    p.add_argument("--ans", type=int, default=150, help="max tokens kept of each earlier answer")
    p.add_argument("--max-tokens", type=int, default=12000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-min", type=int, default=0,
                   help="if > 0, replace the trace's output lengths with uniform [out-min, out-max] (short answers)")
    p.add_argument("--out-max", type=int, default=0)
    a = p.parse_args()

    rng = random.Random(a.seed)
    orng = random.Random(a.seed + 1000)  # output lengths: separate stream, so prompts match the same seed without it
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    data = json.load(open(a.sharegpt))
    rng.shuffle(data)
    texts, questions, answers = [], [], []
    for c in data:
        msgs = c.get("conversations") or []
        for m in msgs:
            v = (m.get("value") or "").strip()
            if not v:
                continue
            texts.append(v)
            if m.get("from") == "human" and 20 <= len(v) <= 600:
                questions.append(v)
            elif m.get("from") == "gpt" and len(v) >= 200:
                answers.append(v)
        if len(texts) > 400000 and len(questions) > 60000:
            break
    tpos = 0

    def make_doc(n_tokens):
        nonlocal tpos
        parts, n = [], 0
        while n < n_tokens:
            t = texts[tpos % len(texts)]; tpos += 1
            k = len(tok(t).input_ids)
            parts.append(t); n += k
        ids = tok("\n\n".join(parts)).input_ids[:n_tokens]
        return tok.decode(ids)

    def trunc(text, n):
        ids = tok(text).input_ids
        return text if len(ids) <= n else tok.decode(ids[:n])

    docs = {m: [make_doc(rng.randint(a.doc_min, a.doc_max)) for _ in range(a.docs)] for m in range(len(SELECTED_RANKS))}
    weights = [1.0 / (i + 1) ** a.zipf for i in range(a.docs)]
    qpos = rng.randrange(len(questions))

    def next_q():
        nonlocal qpos
        qpos += 1
        return questions[qpos % len(questions)]

    apos = rng.randrange(len(answers))

    def next_a():
        nonlocal apos
        apos += 1
        return answers[apos % len(answers)]

    def render(sess):
        msgs = [{"role": "system", "content": "You are a helpful assistant. Use the following document "
                                              "to answer the user's questions.\n\n" + sess["doc_text"]}]
        for q, ans in sess["turns"]:
            msgs.append({"role": "user", "content": q})
            if ans is not None:
                msgs.append({"role": "assistant", "content": ans})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return text, len(tok(text).input_ids)

    reqs = json.load(open(a.trace))["requests"]
    out, sid, turn_hist, doc_hist = {}, 0, Counter(), Counter()
    for rep in range(a.replicas):
        for mi, rank in enumerate(SELECTED_RANKS):
            open_s = []
            for j, r in sorted(((j, r) for j, r in enumerate(reqs) if r["rank"] == rank), key=lambda x: x[1]["t"]):
                t = r["t"]
                ok = [s for s in open_s if s["last"] + a.think_s <= t]
                sess = None
                if ok and rng.random() < a.p_cont:
                    s = rng.choice(ok)
                    prev_q = s["turns"][-1][0]
                    s["turns"][-1] = (prev_q, trunc(next_a(), a.ans))  # a real assistant reply, truncated
                    s["turns"].append((next_q(), None))
                    text, n = render(s)
                    if n > a.max_tokens:
                        open_s.remove(s)
                    else:
                        sess = s
                if sess is None:
                    d = rng.choices(range(a.docs), weights)[0]
                    sess = {"id": sid, "doc": d, "doc_text": docs[mi][d], "turns": [(next_q(), None)], "last": t}
                    sid += 1
                    text, n = render(sess)
                    open_s.append(sess)
                sess["last"] = t
                turn = len(sess["turns"]) - 1
                out[f"{j}:{rep}"] = {"prompt": text, "prompt_len": n, "doc": f"{mi}/{sess['doc']}",
                                     "session": sess["id"], "turn": turn}
                if a.out_min > 0:
                    out[f"{j}:{rep}"]["output_len"] = orng.randint(a.out_min, a.out_max)
                turn_hist[min(turn, 5)] += 1
                doc_hist[sess["doc"]] += 1
    json.dump(out, open(a.out, "w"))
    lens = sorted(v["prompt_len"] for v in out.values())
    print(f"{len(out)} prompts, {sid} sessions; prompt tokens p50 {lens[len(lens)//2]} "
          f"mean {sum(lens)/len(lens):.0f} p90 {lens[int(.9*len(lens))]} max {lens[-1]}; "
          f"turns {dict(sorted(turn_hist.items()))}; doc popularity {dict(sorted(doc_hist.items()))}")


if __name__ == "__main__":
    main()
