#!/usr/bin/env python3
"""Multi-turn prompts for Prism's 8-model Arena trace.

The authors' trace (real_trace.pkl) keeps real arrival times, models and lengths, but
every prompt is "Hello " repeated prompt_len times. With prefix caching on, that makes
every request share a prefix with every other, so cache reuse would be unrealistically
high; with it off (as in the paper) there is nothing to reuse. This script keeps the
trace's arrivals, model and output length and replaces each prompt with a turn of a real
ShareGPT conversation, rendered with the models' chat template. A later turn's prompt
starts with the earlier turn's prompt, so prefix caching can reuse it the way it would
for a user continuing a chat.

How requests become conversations, per (model, replica) stream, in arrival order:
  - With probability --p-continue, the request continues an open conversation of that
    model whose last turn arrived at least --think-s trace seconds earlier, picked at
    random; otherwise (or if none is eligible) it starts a new conversation.
  - A conversation closes when it runs out of turns or its next prompt would exceed
    --max-tokens.
  - Each replica gets its own conversations (replicas are different users), and a
    replica's prompts don't depend on how many replicas exist.
  - History uses the dataset's assistant replies; the model's own output is not fed
    back (outputs are fixed-length with ignore_eos, as in the authors' benchmark).

  make_workload.py TRACE_JSON SHAREGPT_JSON TOKENIZER OUT_JSON [--replicas 16]

TRACE_JSON is read_trace.py's output; its request order matches real_trace.pkl, which
is what the benchmark patch (patch_prism.py #4) indexes by. OUT_JSON maps
"{trace index}:{replica}" -> {prompt, prompt_len, conv, turn}.
"""
import argparse
import json
import random
from collections import Counter

from transformers import AutoTokenizer

SELECTED_RANKS = [2, 14, 3, 10, 5, 19, 23, 24]  # trace.py generate_e2e_benchmark_reqs


def load_conversations(path, rng):
    convs = []
    for c in json.load(open(path)):
        turns = []  # [(user, assistant)]
        msgs = c.get("conversations") or []
        for k in range(0, len(msgs) - 1, 2):
            u, a = msgs[k], msgs[k + 1]
            if u.get("from") != "human" or a.get("from") != "gpt" or not u["value"].strip():
                break
            turns.append((u["value"], a["value"]))
        if turns:
            convs.append(turns)
    rng.shuffle(convs)
    return convs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace"); p.add_argument("sharegpt"); p.add_argument("tokenizer"); p.add_argument("out")
    p.add_argument("--replicas", type=int, default=16)
    p.add_argument("--p-continue", type=float, default=0.5)
    p.add_argument("--think-s", type=float, default=5.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    pool = iter(load_conversations(a.sharegpt, rng))
    reqs = json.load(open(a.trace))["requests"]

    def render(turns, n):  # prompt for turn n (0-based): history + user message n
        msgs = []
        for u, r in turns[:n]:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
        msgs.append({"role": "user", "content": turns[n][0]})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return text, len(tok(text).input_ids)

    def new_conv(t):
        while True:  # skip conversations whose first turn is already too long
            turns = next(pool)
            text, n = render(turns, 0)
            if n <= a.max_tokens:
                return {"id": id(turns), "turns": turns, "next": 1, "last": t}, text, n

    out, turn_hist, conv_ids = {}, Counter(), {}
    for rep in range(a.replicas):
        for rank in SELECTED_RANKS:
            open_convs = []
            for j, r in sorted(((j, r) for j, r in enumerate(reqs) if r["rank"] == rank), key=lambda x: x[1]["t"]):
                t = r["t"]
                ok = [c for c in open_convs if c["last"] + a.think_s <= t]
                text = None
                if ok and rng.random() < a.p_continue:
                    c = rng.choice(ok)
                    text, n = render(c["turns"], c["next"])
                    if n > a.max_tokens:
                        open_convs.remove(c); text = None
                    else:
                        turn = c["next"]; c["next"] += 1; c["last"] = t
                        if c["next"] == len(c["turns"]):
                            open_convs.remove(c)
                if text is None:
                    c, text, n = new_conv(t); turn = 0
                    if len(c["turns"]) > 1:
                        open_convs.append(c)
                cid = conv_ids.setdefault(c["id"], len(conv_ids))
                out[f"{j}:{rep}"] = {"prompt": text, "prompt_len": n, "conv": cid, "turn": turn}
                turn_hist[turn] += 1

    json.dump(out, open(a.out, "w"))
    lens = sorted(v["prompt_len"] for v in out.values())
    print(f"{len(out)} prompts, {len(conv_ids)} conversations; prompt tokens "
          f"p50 {lens[len(lens)//2]} mean {sum(lens)/len(lens):.0f} max {lens[-1]}; "
          f"turn index histogram {dict(sorted(turn_hist.items())[:8])}")


if __name__ == "__main__":
    main()
