#!/bin/bash
# Short checks that prefix caching + multi-turn prompts work in each mode.
#   bash smoke_mt.sh REF_DIR BASE_JSON
REF=$(readlink -f "$1"); C=$REF/configs
export OUT=$HOME/smoke_mt PRISM_PROMPTS=$REF/prompts.json RADIX=1 TIME_SCALE=0.2 PRISM_SLO_BASE=$(readlink -f "$2")
source "$HOME/prism-exp/prism-venv/bin/activate"
bash "$REF/run_ref.sh" static static 2,3 $C/static.json 1 &
bash "$REF/run_ref.sh" elastic elastic 0,1 $C/elastic.json 1
wait
bash "$REF/run_ref.sh" prism prism 0,1 $C/prism.json 1
python3 "$REF/attain.py" cache $OUT/static $OUT/elastic $OUT/prism
for m in static elastic prism; do
  python3 - $OUT/$m <<'PY'
import sys, json, glob, collections
f = sorted(glob.glob(sys.argv[1] + "/*output_requests*.json"))[-1]
rs = json.load(open(f))
bad = collections.Counter(r["error"][:80] for r in rs if not r["success"])
print(sys.argv[1].split("/")[-1], len(rs), "requests,", sum(r["success"] for r in rs), "ok", dict(bad))
PY
done
echo SMOKE_DONE
