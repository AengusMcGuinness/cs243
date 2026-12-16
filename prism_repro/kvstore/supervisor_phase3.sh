#!/usr/bin/env bash
# Supervisor for queue_dylan_phase3.sh.
# Runs under setsid nohup (not tmux) so it survives tmux/session deaths.
# Restarts the queue after 30s on unexpected exit, until DONE marker exists.
#
# Usage:
#   setsid nohup bash supervisor_phase3.sh [KVD_DIR] >> ~/pd_phase3/supervisor.log 2>&1 &
#   disown
#
# The queue's pass-2 skip rule (run_pd.sh skips final statuses) makes restarts safe.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
KVD=${1:-$HERE}
OUT=${OUT:-$HOME/pd_phase3}
DONE_MARKER="$OUT/DONE"
SUPERVISOR_LOG="$OUT/supervisor.log"
MAX_RESTARTS=${MAX_RESTARTS:-20}

mkdir -p "$OUT"

slog() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] SUPERVISOR: $*" >> "$SUPERVISOR_LOG"; }

slog "started (pid=$$, ppid=$PPID, queue=$KVD/queue_dylan_phase3.sh)"

# Protect supervisor from OOM killer.
echo -1000 | sudo tee /proc/$$/oom_score_adj >/dev/null 2>&1 \
  && slog "oom_score_adj=-1000 on supervisor pid=$$" \
  || slog "WARNING: could not set oom_score_adj (not root?)"

restarts=0
while [ ! -f "$DONE_MARKER" ] && [ "$restarts" -lt "$MAX_RESTARTS" ]; do
  slog "launching queue (attempt $((restarts + 1)))"

  # Run queue. Its exit code and any signal are captured.
  # Protect queue from OOM killer too (runs in a subshell of this bash).
  set +e
  bash "$KVD/queue_dylan_phase3.sh" "$KVD" &
  QPID=$!
  echo -1000 | sudo tee /proc/$QPID/oom_score_adj >/dev/null 2>&1 \
    && slog "oom_score_adj=-1000 on queue pid=$QPID" \
    || slog "WARNING: could not set oom_score_adj on queue pid=$QPID"
  wait $QPID
  rc=$?
  set -e

  # Check if queue completed normally (ALL_DONE logged = success).
  if grep -q 'ALL_DONE' "$OUT/queue.log" 2>/dev/null; then
    slog "queue completed normally (rc=$rc). Writing DONE marker."
    echo "DONE at $(date -u '+%Y-%m-%d %H:%M:%S') rc=$rc" > "$DONE_MARKER"
    break
  fi

  # Queue died unexpectedly.
  if [ $rc -gt 128 ]; then
    sig=$((rc - 128))
    slog "queue KILLED by signal $sig (exit code $rc)"
  else
    slog "queue EXITED with code $rc"
  fi

  restarts=$((restarts + 1))
  if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
    slog "GIVING UP after $MAX_RESTARTS restarts"
    break
  fi

  slog "waiting 30s before restart ($restarts/$MAX_RESTARTS)"
  sleep 30
done

slog "supervisor exiting (restarts=$restarts, done=$([ -f "$DONE_MARKER" ] && echo yes || echo no))"
