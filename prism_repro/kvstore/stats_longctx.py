#!/usr/bin/env python3
"""Prism-paper metrics for queue_longctx.sh, with paired statistics over workload seeds.

  stats_longctx.py RESULTS_DIR [--base RESULTS_DIR/base.json] [--plot fig.png]

Metrics (Prism paper Sec. 7.1): TTFT and TPOT SLO attainment, the share of requests whose
TTFT (TPOT) is under 5x (2x) that model's solo P95 on the same workload. Failed requests
count as misses. A run that hung and was ended has no per-request output and is
reported as missing.

For each load: per-system mean and 95% CI over seeds (t distribution), and the paired
difference ours - prism over the seeds where both ran (mean, 95% CI, paired t-test p,
wins). The SLO-scale sweep recomputes TTFT attainment at scales 1-10 from the same runs
(the paper re-runs Prism per scale, since its scheduler uses the SLO; this is the
fixed-run approximation).
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from attain import attainment  # noqa: E402

SYSTEMS = ["prism", "prismfix", "ours", "oursq", "nocond", "nostore"]
LABEL = {"prism": "Prism (authors' code)", "ours": "Prism + KV stack + conductor",
         "oursq": "ours + requeue on prefill OOM",
         "prismfix": "Prism + our bug fixes (no store/valve/conductor)",
         "nocond": "ours without conductor", "nostore": "ours without store (fixes + valve)"}


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--base")
    p.add_argument("--plot")
    a = p.parse_args()
    b = json.load(open(a.base or os.path.join(a.dir, "base.json")))
    res, status = {}, {}
    for run in sorted(glob.glob(os.path.join(a.dir, "lc-*"))):
        m = re.match(r"lc-([a-z]+)-r(\d+)-s(\d+)$", os.path.basename(run))
        if not m:
            continue
        sysn, load, seed = m.group(1), int(m.group(2)), int(m.group(3))
        st = open(os.path.join(run, "status.txt")).read().split()[0] if os.path.exists(os.path.join(run, "status.txt")) else "NONE"
        status[(sysn, load, seed)] = st
        try:
            _, n, t, pt = attainment(run, b, 5, 2)
            sweep = [attainment(run, b, s, 2)[2] for s in range(1, 11)]
        except SystemExit:
            continue
        acts = open(os.path.join(run, "actions.txt")).read() if os.path.exists(os.path.join(run, "actions.txt")) else ""
        migs = sorted(set(re.findall(r"deactivate (model_\d+) on GPU \d+ and activate", acts)))
        res[(sysn, load, seed)] = {"ttft": t, "tpot": pt, "n": n, "sweep": sweep, "migrated": ",".join(migs) or "-"}

    # Runs that hung (ended by timeout or by hand) have no per-request records. Requests
    # that never completed are misses, so completed/total from the benchmark's progress
    # bar is an upper bound on that run's TTFT and TPOT attainment.
    bound = {}
    for run in sorted(glob.glob(os.path.join(a.dir, "lc-*"))):
        m = re.match(r"lc-([a-z]+)-r(\d+)-s(\d+)$", os.path.basename(run))
        if not m or (m.group(1), int(m.group(2)), int(m.group(3))) in res:
            continue
        try:
            prog = re.findall(r"(\d+)/(\d+) \[", open(os.path.join(run, "bench.log")).read())
        except OSError:
            prog = []
        if prog:
            done, tot = map(int, prog[-1])
            bound[(m.group(1), int(m.group(2)), int(m.group(3)))] = done / tot
    loads = sorted({k[1] for k in res} | {k[1] for k in bound})
    print("## Attainment by system and load (mean +- 95% CI over seeds; n = seeds with output)\n")
    print("| load | system | n | TTFT attainment | TPOT attainment | runs not OK |")
    print("|---|---|---|---|---|---|")
    for L in loads:
        for s in SYSTEMS:
            rows = [v for k, v in res.items() if k[0] == s and k[1] == L]
            if not rows:
                continue
            tm, tc = ci([r["ttft"] for r in rows]); pm, pc = ci([r["tpot"] for r in rows])
            bad = [f"s{k[2]}:{v}" for k, v in status.items() if k[0] == s and k[1] == L and v != "OK"]
            print(f"| {L}x | {LABEL[s]} | {len(rows)} | {tm:.3f} +- {tc:.3f} | {pm:.3f} +- {pc:.3f} | {' '.join(bad) or '-'} |")

    ref = "prismfix" if any(k[0] == "prismfix" for k in res) else "prism"
    print(f"\n## Paired difference vs. {LABEL[ref]}, over seeds (same workload seed and load)\n")
    print("| system | load | metric | pairs | mean diff | 95% CI | paired t p | wins |")
    print("|---|---|---|---|---|---|---|---|")
    for sysn in ("ours", "oursq"):
        for L in loads:
            seeds = sorted({k[2] for k in res if k[1] == L and k[0] == ref} & {k[2] for k in res if k[1] == L and k[0] == sysn})
            for metric in ("ttft", "tpot"):
                d = [res[(sysn, L, s)][metric] - res[(ref, L, s)][metric] for s in seeds]
                if not d:
                    continue
                mm, cc = ci(d)
                pv = stats.ttest_rel([res[(sysn, L, s)][metric] for s in seeds],
                                     [res[(ref, L, s)][metric] for s in seeds]).pvalue if len(d) > 1 else float("nan")
                print(f"| {sysn} | {L}x | {metric.upper()} | {len(d)} | {mm:+.3f} | [{mm - cc:+.3f}, {mm + cc:+.3f}] | {pv:.3g} | {sum(x > 0 for x in d)}/{len(d)} |")

    # Prism's controller migrates a model when GPUs differ >15x in free memory per smoothed
    # request count; whether a busy model gets moved off a shared GPU flips run to run and
    # moved attainment by ~0.07 in the multi-turn runs, so show it per run.
    print("\n## Per run (migrations Prism's controller made)\n")
    print("| run | TTFT | TPOT | migrated |")
    print("|---|---|---|---|")
    for k in sorted(res):
        v = res[k]
        print(f"| lc-{k[0]}-r{k[1]}-s{k[2]} | {v['ttft']:.3f} | {v['tpot']:.3f} | {v['migrated']} |")

    if bound:
        print("\n## Hung runs: attainment upper bound (completed / total requests)\n")
        print("| run | attainment <= |")
        print("|---|---|")
        for k in sorted(bound):
            print(f"| lc-{k[0]}-r{k[1]}-s{k[2]} | {bound[k]:.3f} |")
        print("\n## Per system and load, counting hung runs at their upper bound (TTFT)\n")
        print("| load | system | runs (hung) | mean TTFT attainment, hung at bound |")
        print("|---|---|---|---|")
        for L in loads:
            for s in SYSTEMS:
                vals = [v["ttft"] for k, v in res.items() if k[0] == s and k[1] == L]
                hb = [v for k, v in bound.items() if k[0] == s and k[1] == L]
                if vals or hb:
                    print(f"| {L}x | {LABEL[s]} | {len(vals) + len(hb)} ({len(hb)}) | <= {np.mean(vals + hb):.3f} |")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for s, mk in (("prism", "o"), ("prismfix", "P"), ("ours", "s"), ("oursq", "D"), ("nocond", "^"), ("nostore", "v")):
            for i, metric in enumerate(("ttft", "tpot")):
                xs, ys, es = [], [], []
                for L in loads:
                    # hung runs enter at their upper bound (completed / total), so a system
                    # isn't represented only by the runs that survived
                    rows = ([v[metric] for k, v in res.items() if k[0] == s and k[1] == L]
                            + [v for k, v in bound.items() if k[0] == s and k[1] == L])
                    if rows:
                        m, c = ci(rows); xs.append(L); ys.append(m); es.append(0 if np.isnan(c) else c)
                if xs:
                    ax[i].errorbar(xs, ys, yerr=es, marker=mk, capsize=3, label=LABEL[s])
            mid = sorted(loads)[len(loads) // 2] if loads else None
            rows = [v["sweep"] for k, v in res.items() if k[0] == s and k[1] == mid]
            if rows:
                arr = np.array(rows); m = arr.mean(0)
                ax[2].plot(range(1, 11), m, marker=mk, label=LABEL[s])
        ax[0].set_title("TTFT SLO attainment (5x solo P95)"); ax[1].set_title("TPOT SLO attainment (2x solo P95)")
        fig.text(0.01, 0.005, "Mean and 95% CI over workload seeds; runs that hung enter at their upper bound "
                 "(completed / total requests). Right: from the same runs, runs with output only.", fontsize=7)
        ax[2].set_title(f"TTFT attainment vs SLO scale ({mid}x load)")
        for i in (0, 1):
            ax[i].set_xlabel("load (trace replication)"); ax[i].set_ylim(0, 1.02)
        ax[2].set_xlabel("TTFT SLO scale"); ax[2].set_ylim(0, 1.02)
        ax[0].set_ylabel("attainment"); ax[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(a.plot, dpi=150)
        print(f"\nwrote {a.plot}")


if __name__ == "__main__":
    main()
