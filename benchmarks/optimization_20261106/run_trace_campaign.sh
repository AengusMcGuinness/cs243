#!/usr/bin/env bash
# Autonomous fixed 12-case campaign. Always checkpoint and request termination.
set -euo pipefail
repo=${BENCH_REPO_ROOT:-/home/ubuntu/cs243}
venv=${BENCH_VENV:-/home/ubuntu/cs243-venv}
out=${BENCH_OUT_ROOT:-/home/ubuntu/results/optimization-trace}
bucket=${BENCH_ARCHIVE_BUCKET:-cs243-hybrid-060795944533-us-east-1}
prefix=${BENCH_ARCHIVE_PREFIX:-runs/optimization-20261106/trace-$(date -u +%Y%m%dT%H%M%SZ)}
helper=$repo/benchmarks/optimization_20261106/checkpoint.py
ready=${BENCH_OPT_READY_MARKER:-/home/ubuntu/CS243_OPT_READY}
mkdir -p "$out"
active_pid=''

finalize() {
  original=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n $active_pid ]] && kill -0 "$active_pid" 2>/dev/null; then
    kill -TERM -- -"$active_pid" 2>/dev/null
    for ((n=0; n<15; n++)); do
      kill -0 "$active_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- -"$active_pid" 2>/dev/null
    wait "$active_pid" 2>/dev/null
  fi
  timeout --kill-after=10 240 "$venv/bin/python" "$helper" final --repo "$repo" \
    --root "$out" --results-parent /home/ubuntu/results --exit-code "$original" \
    --bucket "$bucket" --key-prefix "$prefix" > "$out/final-checkpoint.log" 2>&1
  checkpoint_rc=$?
  printf 'campaign_exit=%s final_checkpoint_exit=%s s3_prefix=%s\n' \
    "$original" "$checkpoint_rc" "$prefix" > "$out/FINAL_STATUS.txt"
  sudo systemctl start --no-block cs243-expiry.service || sudo /sbin/shutdown -h now
  exit "$original"
}
trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

: "${BENCH_HOURLY_COST:?set observed launch host/EBS/IPv4 hourly cost}"
deadline=${BENCH_DEADLINE_EPOCH:-}
if [[ -z $deadline ]]; then
  timer_deadline=$(systemctl show cs243-expiry.timer --property=NextElapseUSecRealtime --value)
  deadline=$(date -u -d "$timer_deadline" +%s)
fi
[[ $deadline =~ ^[0-9]+$ ]] || { echo 'Absolute deadline epoch is missing/invalid' >&2; exit 2; }
printf '%s\n' "$prefix" > "$out/ARCHIVE_PREFIX.txt"

# Freeze order, plans, source hashes and all policy settings before any case.
"$venv/bin/python" "$helper" init --repo "$repo" --root "$out" \
  --hourly-cost "$BENCH_HOURLY_COST" --deadline-epoch "$deadline" > "$out/initialization.log" 2>&1

# The marker means root's separate GPU/correctness checks have finished. This
# script performs no GPU probes and cannot wait indefinitely for that signal.
ready_deadline=$((SECONDS + 300))
while [[ ! -f $ready ]]; do
  if ((SECONDS >= ready_deadline)); then echo READY_MARKER_TIMEOUT >&2; exit 3; fi
  sleep 2
done

status=0
mapfile -t case_ids < <("$venv/bin/python" - "$out/RUN_ORDER.json" <<'PY'
import json, sys
for case in json.load(open(sys.argv[1]))['cases']:
    print(case['id'])
PY
)
for case_id in "${case_ids[@]}"; do
  remaining=$((deadline - $(date +%s)))
  # Leave at least five minutes for final evidence and shutdown. Starting a
  # new case requires at least ten minutes for startup, trace, and drain.
  if ((remaining < 900)); then
    printf 'Deadline reserve reached before %s: %s seconds remain\n' "$case_id" "$remaining" \
      >> "$out/skipped-deadline.txt"
    status=1
    break
  fi
  case_timeout=$((remaining - 300))
  ((case_timeout <= 1200)) || case_timeout=1200
  "$venv/bin/python" "$helper" start --repo "$repo" --root "$out" --case-id "$case_id" \
    > "$out/cases/$case_id/launch.json"
  # execve receives the frozen structured environment, avoiding shell eval.
  setsid timeout --signal=TERM --kill-after=45 "$case_timeout" \
    "$venv/bin/python" - "$out/cases/$case_id/launch.json" "$repo" <<'PY' \
      > "$out/cases/$case_id/case.log" 2>&1 &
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
