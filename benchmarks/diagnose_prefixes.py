#!/usr/bin/env python3
"""Per-prompt block map of the idle model's warm prefixes in the Store.

Usage: python benchmarks/diagnose_prefixes.py RUN_DIR [PHASE]
RUN_DIR is a run_multi_remote.sh output directory with catalog_<PHASE>.sqlite
snapshots (BENCH_CATALOG_SNAPSHOTS=1). PHASE defaults to after_skewed: the
Store contents just before the warm prompts return.

For each audited prompt this prints how many of its blocks are in the Store,
where the first missing block is (a prefix hit cannot extend past it), and a
compact map: '#' stored, '.' missing, one character per block.
"""
import json
import sqlite3
import sys
from pathlib import Path


def main():
    run = Path(sys.argv[1])
    phase = sys.argv[2] if len(sys.argv) > 2 else "after_skewed"
    db = sqlite3.connect(run / f"catalog_{phase}.sqlite")
    ready = {key for (key,) in db.execute("SELECT key FROM objects WHERE state='ready'")}
    rows = []
    for owner, digest, tokens, block_size, raw in db.execute(
            "SELECT owner,prompt_digest,prompt_tokens,block_size,keys FROM prefix_manifests"):
        keys = json.loads(raw)
        present = [k in ready for k in keys]
        first_gap = next((i for i, p in enumerate(present) if not p), len(present))
        runs, start = [], None
        for i, p in enumerate(present + [False]):
            if p and start is None:
                start = i
            elif not p and start is not None:
                runs.append((start, i - start))
                start = None
        rows.append(dict(owner=owner[:8], prompt=digest[:8], blocks=len(keys), stored=sum(present),
                         first_missing=first_gap, stored_runs=len(runs),
                         map="".join("#" if p else "." for p in present)))
    for r in rows:
        print(f"{r['owner']} {r['prompt']} stored {r['stored']:4d}/{r['blocks']:<4d} "
              f"first missing block {r['first_missing']:4d}  stored runs {r['stored_runs']:3d}")
        m = r["map"]
        print("   " + " ".join(m[i:i + 64] for i in range(0, len(m), 64)))
    json.dump(rows, open(run / f"prefix_map_{phase}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
