#!/usr/bin/env bash
# Six paired half-rate cases on one NEW host. No primary runtime files change.
set -euo pipefail
repo=${BENCH_REPO_ROOT:-/home/ubuntu/cs243}
venv=${BENCH_VENV:-/home/ubuntu/cs243-venv}
out=${BENCH_OUT_ROOT:-/home/ubuntu/results/optimization-supplement}
bucket=${BENCH_ARCHIVE_BUCKET:-cs243-hybrid-060795944533-us-east-1}
prefix=${BENCH_ARCHIVE_PREFIX:-runs/optimization-20261106/attempt03}
helper=$repo/report/supplemental_trace.py
ready=${BENCH_OPT_READY_MARKER:-/home/ubuntu/CS243_OPT_READY}
mkdir -p "$out"
active_pid=''

finalize() {
  original=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n $active_pid ]] && kill -0 "$active_pid" 2>/dev/null; then
    kill -TERM -- -"$active_pid" 2>/dev/null
    for ((n=0; n<15; n++)); do kill -0 "$active_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- -"$active_pid" 2>/dev/null
    wait "$active_pid" 2>/dev/null
  fi
  timeout --kill-after=10 240 "$venv/bin/python" "$helper" final --repo "$repo" \
    --root "$out" --exit-code "$original" --bucket "$bucket" --key-prefix "$prefix" \
    > "$out/final-checkpoint.log" 2>&1
  checkpoint_rc=$?
  printf 'campaign_exit=%s final_checkpoint_exit=%s s3_prefix=%s\n' \
    "$original" "$checkpoint_rc" "$prefix" > "$out/FINAL_STATUS.txt"
  sudo systemctl start --no-block cs243-expiry.service || sudo /sbin/shutdown -h now
  exit "$original"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
: "${BENCH_HOURLY_COST:?observed NEW host hourly cost required}"
: "${BENCH_DEADLINE_EPOCH:?existing absolute NEW host deadline epoch required}"
: "${SUPPLEMENT_PRIMARY_CONFIG:?exact original CONFIG.json required}"
: "${SUPPLEMENT_PRIMARY_STATE:?all 12 original cases terminal proof required}"
: "${SUPPLEMENT_PRIMARY_TERMINATION:?observed primary-instance termination record required}"
: "${SUPPLEMENT_HOST_RECORD:?observed NEW instance identity/type record required}"
[[ $BENCH_DEADLINE_EPOCH =~ ^[0-9]+$ ]] || exit 2
printf '%s\n' "$prefix" > "$out/ARCHIVE_PREFIX.txt"
ready_deadline=$((SECONDS+300))
while [[ ! -f $ready ]]; do
  if ((SECONDS >= ready_deadline)); then echo READY_MARKER_TIMEOUT >&2; exit 3; fi
  sleep 2
done
"$venv/bin/python" "$helper" init --repo "$repo" --root "$out" \
  --primary-config "$SUPPLEMENT_PRIMARY_CONFIG" --primary-state "$SUPPLEMENT_PRIMARY_STATE" \
  --primary-termination "$SUPPLEMENT_PRIMARY_TERMINATION" --host-record "$SUPPLEMENT_HOST_RECORD" \
  --hourly-cost "$BENCH_HOURLY_COST" --deadline-epoch "$BENCH_DEADLINE_EPOCH" \
  > "$out/initialization.log" 2>&1
mapfile -t case_ids < <("$venv/bin/python" - "$out/RUN_ORDER.json" <<'PY'
import json, sys
for case in json.load(open(sys.argv[1]))['cases']: print(case['id'])
PY
)
status=0
for case_id in "${case_ids[@]}"; do
  remaining=$((BENCH_DEADLINE_EPOCH-$(date +%s)))
  if ((remaining < 1500)); then
    printf 'Final archive reserve before %s; %s seconds left\n' "$case_id" "$remaining" >> "$out/skipped-deadline.txt"
    status=1
    break
  fi
  "$venv/bin/python" "$helper" start --repo "$repo" --root "$out" --case-id "$case_id" \
    > "$out/cases/$case_id/launch.json"
  setsid timeout --signal=TERM --kill-after=45 1200 "$venv/bin/python" - \
    "$out/cases/$case_id/launch.json" "$repo" <<'PY' > "$out/cases/$case_id/case.log" 2>&1 &
import json, os, sys
case = json.load(open(sys.argv[1]))
environment = os.environ.copy()
environment.update(case['environment'])
os.chdir(sys.argv[2])
os.execvpe('bash', ['bash', 'benchmarks/run_multi_remote.sh', case['mode']], environment)
PY
  active_pid=$!
  set +e
  wait "$active_pid"
  case_rc=$?
  set -e
  active_pid=''
  if ((case_rc)); then status=1; fi
  printf '%s\n' "$case_rc" > "$out/cases/$case_id/runner-exit-code.txt"
  set +e
  timeout --kill-after=10 180 "$venv/bin/python" "$helper" case --repo "$repo" --root "$out" \
    --case-id "$case_id" --exit-code "$case_rc" --bucket "$bucket" --key-prefix "$prefix" \
    > "$out/cases/$case_id/checkpoint.log" 2>&1
  checkpoint_rc=$?
  set -e
  if ((checkpoint_rc)); then
    status=1
    printf '%s checkpoint exit %s\n' "$case_id" "$checkpoint_rc" >> "$out/checkpoint-failures.txt"
  fi
done
exit "$status"
