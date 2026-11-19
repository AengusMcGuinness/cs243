#!/usr/bin/env python3
"""Group KV-retention runs by variant and load; mean and range over valid runs.

  aggregate_kv.py --base base.json RESULTS_DIR

A run is valid if status.txt says OK (>= 99% of requests succeeded). DEGRADED and
failed runs are listed with their cause-relevant counts but kept out of the means.
Variant = run name without the trailing -b/-c repeat suffix and the -rN load.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from attain import attainment, requests  # noqa: E402
from summarize_kv import STALL_S, kvstats  # noqa: E402

LABEL = {"none": "no store", "local": "local CPU store (sync)", "mooncake": "Mooncake (sync save)",
         "mcasync": "Mooncake (async save)", "mcdeact": "Mooncake, deactivation only",
         "fixonly": "activation fix only", "drop": "fix + valve, no store (prefixes dropped)",
         "offload": "fix + valve + Mooncake async (prefixes offloaded)",
         "offpf": "fix + valve + Mooncake async + prefetch",
         "offpf4": "fix + valve + Mooncake async + prefetch (waits for first 4 only)",
         "fixd": "activation fix"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--base", required=True)
    a = p.parse_args()
    b = json.load(open(a.base))
    groups, bad = {}, []
    for run in sorted(glob.glob(os.path.join(a.dir, "prism-*"))):
        name = os.path.basename(run)
        m = re.match(r"prism-([a-z]+)-(idle20-)?r(\d+)(-(?:b|c|d|d2|L|L2|V|V2))?$", name)
        if not m:
            continue
        variant, idle, load, sfx = m.group(1), m.group(2), int(m.group(3)), m.group(4) or ""
        if sfx.startswith("-V"):
            variant += "+direct+lock+retry"  # round 7: + valve retry on KV alloc failure
        elif sfx.startswith("-L"):
            variant += "+direct+lock"  # round 6: + per-GPU activation lock
        elif sfx.startswith("-d") or variant == "fixd":
            variant += "+direct"  # round 5: PRISM_DIRECT_LOAD=1
        elif variant == "offpf":
            variant += "4"        # round 4's prefetch run waited only for the first 4 requests
        st_path = os.path.join(run, "status.txt")
        st = open(st_path).read().strip() if os.path.exists(st_path) else "NO_STATUS"
        key = (load, ("idle20 " if idle else "") + variant)
        if not st.startswith("OK"):
            bad.append((name, st))
            continue
        rs = requests(run)
        _, n, t, _ = attainment(run, b, 5, 2)
        ok = [r for r in rs if r["success"]]
        tt = np.array([r["ttft"] for r in ok])
        pt = sum(r["prompt_tokens"] for r in ok if r.get("prompt_tokens", -1) >= 0)
        ct = sum(r["cached_tokens"] for r in ok if r.get("prompt_tokens", -1) >= 0)
        k = kvstats(run)
        groups.setdefault(key, []).append(dict(
            name=name, att=t, p50=np.median(tt), mean=tt.mean(), p95=np.percentile(tt, 95),
            stalled=int((tt > STALL_S).sum()) + n - len(ok), cached=ct / pt,
            restored=k.get("restored_tokens", 0), sched_save=k.get("save_s", 0), restore_s=k.get("restore_s", 0)))
    print("load | variant | valid runs | TTFT attainment mean (range) | P50 TTFT | mean TTFT | P95 TTFT | stalled req | cached | restored tok/run | sched-thread save s | restore s")
    for (load, var), rows in sorted(groups.items()):
        f = lambda k: np.mean([r[k] for r in rows])
        atts = [r["att"] for r in rows]
        base = var.split()[-1]
        retry = base.endswith("+retry")
        lock = base.endswith("+lock") or retry
        direct = base.endswith("+direct") or lock
        base = base.replace("+direct", "").replace("+lock", "").replace("+retry", "")
        label = (LABEL.get(base, base) + (", direct load" if direct else "") + (", activation lock" if lock else "")
                 + (", alloc retry" if retry else "")
                 + (" (idle 20 s)" if "idle20" in var else ""))
        print(f"{load}x | {label} | {len(rows)} | {np.mean(atts):.3f} ({min(atts):.3f}-{max(atts):.3f}) | "
              f"{f('p50'):.3f} | {f('mean'):.3f} | {f('p95'):.3f} | {f('stalled'):.0f} | {f('cached'):.1%} | "
              f"{f('restored'):.0f} | {f('sched_save'):.1f} | {f('restore_s'):.1f}")
    print("\nnot valid (excluded):")
    for name, st in bad:
        print(f"  {name}: {st}")


if __name__ == "__main__":
    main()
