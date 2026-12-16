"""Paired prismfix-vs-ours table (TTFT, TPOT, both SLOs, cached share) for a queue_shortans.sh run dir.
  paired_table.py RESULTS_DIR"""
import json, os, sys, numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from attain import requests
R = sys.argv[1]; b = json.load(open(os.path.join(R, "base.json")))
def m(run):
    rs = requests(run); n = len(rs); t = p = both = 0; pt = ct = 0
    for r in rs:
        if not r["success"]: continue
        a = r["ttft"] < 5 * b[r["model"]]["ttft_s"]; c = r["tpot"] * 1000 < 2 * b[r["model"]]["tpot_ms"]
        t += a; p += c; both += a and c
        if r.get("prompt_tokens", -1) >= 0: pt += r["prompt_tokens"]; ct += r["cached_tokens"]
    return {"TTFT attainment": t/n, "TPOT attainment": p/n, "both SLOs met": both/n, "cached": ct/pt}
print("| Load | Metric | prismfix | Ours | Ours − prismfix [95% CI] | p (paired t) | Ours better |\n|---|---|---|---|---|---|---|")
for L in (2, 3, 4):
    seeds = [s for s in range(4) if all(os.path.exists(os.path.join(R, f"lc-{x}-r{L}-s{s}", "status.txt")) and open(os.path.join(R, f"lc-{x}-r{L}-s{s}", "status.txt")).read().startswith("OK") for x in ("prismfix", "ours"))]
    P = [m(os.path.join(R, f"lc-prismfix-r{L}-s{s}")) for s in seeds]; O = [m(os.path.join(R, f"lc-ours-r{L}-s{s}")) for s in seeds]
    for k in P[0]:
        x = np.array([d[k] for d in P]); y = np.array([d[k] for d in O]); d = y - x
        h = stats.t.ppf(0.975, len(d)-1) * d.std(ddof=1) / np.sqrt(len(d))
        f = (lambda v: f"{v*100:.1f}%") if k == "cached" else (lambda v: f"{v:.3f}")
        print(f"| {L}× ({len(d)} seeds) | {k} | {f(x.mean())} | {f(y.mean())} | {d.mean():+.3f} [{d.mean()-h:+.3f}, {d.mean()+h:+.3f}] | {stats.ttest_rel(y, x).pvalue:.2g} | {(d>0).sum()}/{len(d)} |")
print()
o = m(os.path.join(R, "lc-ours-r2-s2")); print("ours r2-s2 (unpaired; prismfix hung, bound 0.998):", {k: round(v, 3) for k, v in o.items()})
