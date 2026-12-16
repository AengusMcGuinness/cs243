#!/usr/bin/env bash
# Shared watchdog and process-cleanup functions for run_pd.sh and run_ref.sh.
#
# Usage:
#   source guard.sh
#   guard_init "$OUT"                   # creates pid/bpid files
#   record_pid $!                       # after setsid'd child
#   record_bpid $!                      # after background benchmark
#   guard_start_watchdog SECONDS        # starts watchdog timer
#   guard_stop                          # normal exit: cancel watchdog, kill all
#
# The caller sets GUARD_PORTS (space-separated ports to verify after cleanup),
# GUARD_OUT (output dir), and optionally defines guard_watchdog_hook() (called
# by the watchdog to write status before killing — e.g. to compute bounds).
#
# Design notes:
# - PIDs are stored in $GUARD_OUT/pids.txt so the watchdog subshell (which
#   can't see the parent's bash arrays) can read them.
# - Every setsid'd child is a process-group leader; kill -SIG -- -$p works.
# - The benchmark PID (bpid.txt) is a direct PID, not a process group leader.
# - The watchdog subshell's stdout/stderr are detached (>/dev/null) so its
#   sleep never holds a pipe open.  Any output goes to watchdog.log.
# - The sleep inside the subshell is backgrounded and waited with a TERM trap,
#   so guard_stop can kill it cleanly without leaving an orphan sleep process.

GUARD_OUT=
GUARD_WDPID=

guard_init() {
  GUARD_OUT=$1
  : > "$GUARD_OUT/pids.txt"
  : > "$GUARD_OUT/bpid.txt"
}

record_pid() {
  echo "$1" >> "$GUARD_OUT/pids.txt"
}

record_bpid() {
  echo "$1" > "$GUARD_OUT/bpid.txt"
}

# kill_tracked SIG: send SIG to every process group in pids.txt plus BPID.
kill_tracked() {
  local sig=$1
  while read -r p; do
    [ -n "$p" ] && kill "$sig" -- -"$p" 2>/dev/null
  done < "$GUARD_OUT/pids.txt"
  local bp; bp=$(cat "$GUARD_OUT/bpid.txt" 2>/dev/null)
  [ -n "${bp:-}" ] && kill "$sig" "$bp" 2>/dev/null
}

# verify_ports_clean PORT...: kill anything still LISTENING on these ports.
# Only targets listeners (-sTCP:LISTEN), never connected clients, and never
# the caller's own process tree ($$, its parents, or the queue supervisor).
verify_ports_clean() {
  # Build ancestor set to protect: walk up from $$ to PID 1.
  local _ancestors=" "
  local _p=$$
  while [ "$_p" -gt 1 ]; do
    _ancestors+="$_p "
    _p=$(awk '{print $4}' /proc/$_p/stat 2>/dev/null || echo 1)
  done
  for port in "$@"; do
    local pids
    pids=$(lsof -ti "tcp:$port" -sTCP:LISTEN 2>/dev/null) || true
    for pid in $pids; do
      if [[ "$_ancestors" == *" $pid "* ]]; then
        echo "guard: SKIPPING ancestor pid=$pid on port $port" >> "$GUARD_OUT/cleanup.log"
        continue
      fi
      echo "guard: straggler LISTEN on port $port pid=$pid, killing" >> "$GUARD_OUT/cleanup.log"
      kill -KILL "$pid" 2>/dev/null || true
    done
  done
}

# guard_start_watchdog SECONDS: start the background watchdog timer.
# The subshell's stdout/stderr are detached so its sleep never holds a caller's
# pipe open.  The sleep is backgrounded inside the subshell with a TERM trap
# so guard_stop can kill both the subshell and its sleep cleanly.
guard_start_watchdog() {
  local seconds=$1
  (
    # Detach from caller's stdout/stderr/stdin.  Any watchdog output goes to
    # watchdog.log so it doesn't hold a | tee or $() pipe open.
    exec </dev/null
    exec >"$GUARD_OUT/watchdog.log" 2>&1

    # Sleep in background so TERM on this subshell can interrupt it.
    sleep "$seconds" &
    _SLEEP=$!
    trap 'kill $_SLEEP 2>/dev/null; exit 0' TERM
    wait $_SLEEP 2>/dev/null || exit 0  # killed = normal exit

    # Timer expired: the run is hung.
    # Let caller write HUNG status (e.g. with attainment bounds).
    if type guard_watchdog_hook >/dev/null 2>&1; then
      guard_watchdog_hook "$seconds"
    else
      echo "HUNG watchdog=${seconds}s" > "$GUARD_OUT/status.txt"
    fi
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
      > "$GUARD_OUT/gpu_hung.txt" 2>/dev/null
    # TERM → wait → KILL → verify ports.
    kill_tracked -TERM
    sleep 10
    kill_tracked -KILL
    verify_ports_clean ${GUARD_PORTS:-}
    # Unblock the parent's `wait $BPID`.
    kill -TERM "$$" 2>/dev/null
  ) &
  GUARD_WDPID=$!
}

# guard_stop: normal-exit cleanup.  Cancel watchdog, kill children, verify.
guard_stop() {
  if [ -n "${GUARD_WDPID:-}" ]; then
    # Kill the watchdog subshell's children (the sleep) first, then itself.
    pkill -P "$GUARD_WDPID" 2>/dev/null || true
    kill "$GUARD_WDPID" 2>/dev/null
    wait "$GUARD_WDPID" 2>/dev/null
  fi
  kill_tracked -TERM; sleep 5; kill_tracked -KILL
  verify_ports_clean ${GUARD_PORTS:-}
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
    > "$GUARD_OUT/gpu_after_stop.txt" 2>/dev/null
}
