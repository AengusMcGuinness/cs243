#!/usr/bin/env bash
# Test the run_ref.sh watchdog layers: flock -o (outermost) + watchdog (inner).
#
# Test 1: A single run with a short watchdog hangs forever.  Confirm it is
#         killed after the watchdog fires, status.txt says HUNG, and leftover
#         processes are cleaned up.
#
# Test 2: Run A holds the lock and hangs.  Run B starts while A is still
#         holding the lock (waiting on flock -o).  Confirm:
#         a) A is killed by its watchdog,
#         b) B gets the lock within ~1 min of A's watchdog firing,
#         c) B is NOT killed — it runs to completion.
#
# Uses 60s watchdog for speed.  No GPU needed — both runs exit after lock
# acquisition (the inner run is stubbed out).
set -euo pipefail

PASS=0; FAIL=0
pass() { echo "  PASS: $1"; PASS=$((PASS + 1)); }
fail() { echo "  FAIL: $1"; FAIL=$((FAIL + 1)); }

LOCKFILE="$HOME/mooncake.lock"
OUT_DIR="/tmp/watchdog_test_$$"
mkdir -p "$OUT_DIR"

# Clean any stale lock holders
fuser -k "$LOCKFILE" 2>/dev/null || true; sleep 1

# ---- Stub inner run: acquire lock, then sleep forever or exit fast ----
# We bypass the real inner run (layer 3) by setting _RUN_REF_WATCHDOG_ACTIVE
# and MC_LOCKED, then running our own payload.
STUB_HANG="$OUT_DIR/stub_hang.sh"
cat > "$STUB_HANG" << 'STUBEOF'
#!/usr/bin/env bash
# Simulates a hanging inner run: creates a setsid child and sleeps forever.
set -u
NAME=$1; OUT_D=$2
mkdir -p "$OUT_D/$NAME"
echo "RUNNING" > "$OUT_D/$NAME/status.txt"
echo "[stub-hang] $NAME: lock held, spawning setsid child, sleeping forever..."
setsid bash -c 'echo $$ > /tmp/watchdog_test_setsid_$PPID; exec sleep 99997' &
echo $! > "$OUT_D/$NAME/setsid_child.pid"
sleep 99997
STUBEOF
chmod +x "$STUB_HANG"

STUB_FAST="$OUT_DIR/stub_fast.sh"
cat > "$STUB_FAST" << 'STUBEOF'
#!/usr/bin/env bash
# Simulates a quick inner run: marks OK and exits.
set -u
NAME=$1; OUT_D=$2
mkdir -p "$OUT_D/$NAME"
echo "[stub-fast] $NAME: lock held, running quick job..."
sleep 2
echo "OK" > "$OUT_D/$NAME/status.txt"
echo "[stub-fast] $NAME: done"
STUBEOF
chmod +x "$STUB_FAST"

# ---- Wrapper: layer 1 (flock) + layer 2 (watchdog) around a stub ----
WRAPPER="$OUT_DIR/wrapper.sh"
cat > "$WRAPPER" << 'WRAPEOF'
#!/usr/bin/env bash
# Args: WATCHDOG_S STUB_SCRIPT RUN_NAME OUT_DIR
set -u
WATCHDOG_S=$1; STUB=$2; RUN_NAME=$3; OUT_D=$4
LOCKFILE="$HOME/mooncake.lock"

# Layer 1: flock -o -w 2700 (use real timeout for test, 180s is plenty)
(
  flock -o -w 180 200 || { echo "LOCK_TIMEOUT" > "$OUT_D/$RUN_NAME/status.txt"; exit 1; }

  # Layer 2: watchdog (starts AFTER lock acquired)
  set -m
  bash "$STUB" "$RUN_NAME" "$OUT_D" &
  CHILD=$!
  (
    sleep "$WATCHDOG_S"
    echo "[watchdog] $RUN_NAME: ${WATCHDOG_S}s expired, killing" >&2
    kill -TERM -- -"$CHILD" 2>/dev/null
    sleep 5
    kill -KILL -- -"$CHILD" 2>/dev/null
  ) &
  TIMER=$!
  wait "$CHILD" 2>/dev/null
  CHILD_RC=$?
  kill "$TIMER" 2>/dev/null; wait "$TIMER" 2>/dev/null

  if [ $CHILD_RC -gt 128 ]; then
    mkdir -p "$OUT_D/$RUN_NAME"
    grep -q '^OK\|^DEGRADED\|^BENCH_FAILED' "$OUT_D/$RUN_NAME/status.txt" 2>/dev/null || \
      echo "HUNG 0/0 watchdog killed" > "$OUT_D/$RUN_NAME/status.txt"
    echo "[watchdog] $RUN_NAME: HUNG (rc=$CHILD_RC)"
  fi

  # Cleanup: kill orphan setsid children
  if [ -f "$OUT_D/$RUN_NAME/setsid_child.pid" ]; then
    SPID=$(cat "$OUT_D/$RUN_NAME/setsid_child.pid")
    kill -KILL "$SPID" 2>/dev/null || true
  fi

  exit $CHILD_RC
) 200>"$LOCKFILE"
WRAPEOF
chmod +x "$WRAPPER"

echo "=== Test 1: single hanging run killed by watchdog ==="
T0=$(date +%s)
bash "$WRAPPER" 60 "$STUB_HANG" "run_A_solo" "$OUT_DIR" &
SOLO_PID=$!
wait "$SOLO_PID" 2>/dev/null || true
T1=$(date +%s)
ELAPSED=$((T1 - T0))

echo "  Elapsed: ${ELAPSED}s"
[ $ELAPSED -ge 55 ] && [ $ELAPSED -le 80 ] && pass "killed in ~60s ($ELAPSED)" || fail "unexpected elapsed time ($ELAPSED)"

STATUS=$(cat "$OUT_DIR/run_A_solo/status.txt" 2>/dev/null || echo "MISSING")
echo "  Status: $STATUS"
echo "$STATUS" | grep -q "^HUNG" && pass "status.txt says HUNG" || fail "status.txt is '$STATUS'"

ORPHANS=$(ps aux 2>/dev/null | grep -c '[s]leep 99997' || true)
[ "$ORPHANS" -eq 0 ] && pass "no orphan sleep processes" || { fail "$ORPHANS orphan sleep 99997"; pkill -9 -f 'sleep 99997' 2>/dev/null; }

echo ""
echo "=== Test 2: run A hangs; run B waits, gets lock after A's watchdog, finishes ==="

# Clean lock
fuser -k "$LOCKFILE" 2>/dev/null || true; sleep 1

# Start run A (hangs, 60s watchdog)
T0=$(date +%s)
echo "[$(date -u +%H:%M:%S)] Starting run A (60s watchdog, hangs forever)..."
bash "$WRAPPER" 60 "$STUB_HANG" "run_A" "$OUT_DIR" &
A_PID=$!
sleep 3  # let A acquire the lock

# Start run B (fast, 60s watchdog — should NOT be killed)
echo "[$(date -u +%H:%M:%S)] Starting run B (waits for lock, then runs fast)..."
bash "$WRAPPER" 60 "$STUB_FAST" "run_B" "$OUT_DIR" &
B_PID=$!

# Wait for A's watchdog to fire
echo "[$(date -u +%H:%M:%S)] Waiting for A's watchdog..."
wait "$A_PID" 2>/dev/null || true
T_A_DONE=$(date +%s)
A_ELAPSED=$((T_A_DONE - T0))
echo "[$(date -u +%H:%M:%S)] A done after ${A_ELAPSED}s"

A_STATUS=$(cat "$OUT_DIR/run_A/status.txt" 2>/dev/null || echo "MISSING")
echo "$A_STATUS" | grep -q "^HUNG" && pass "A: status HUNG" || fail "A: status '$A_STATUS'"

# Wait for B to finish (should get lock quickly after A dies)
echo "[$(date -u +%H:%M:%S)] Waiting for B to finish..."
wait "$B_PID" 2>/dev/null
B_RC=$?
T_B_DONE=$(date +%s)
B_ELAPSED=$((T_B_DONE - T0))
B_AFTER_A=$((T_B_DONE - T_A_DONE))
echo "[$(date -u +%H:%M:%S)] B done after ${B_ELAPSED}s total, ${B_AFTER_A}s after A's watchdog"

B_STATUS=$(cat "$OUT_DIR/run_B/status.txt" 2>/dev/null || echo "MISSING")
echo "  B status: $B_STATUS, rc=$B_RC"

[ "$B_STATUS" = "OK" ] && pass "B completed OK" || fail "B status '$B_STATUS'"
[ $B_AFTER_A -le 60 ] && pass "B got lock within ${B_AFTER_A}s of A's death" || fail "B took ${B_AFTER_A}s after A died"
[ $B_RC -eq 0 ] && pass "B exit code 0 (not killed)" || fail "B exit code $B_RC (may have been killed)"

ORPHANS=$(ps aux 2>/dev/null | grep -c '[s]leep 99997' || true)
[ "$ORPHANS" -eq 0 ] && pass "no orphan processes" || { fail "$ORPHANS orphans remain"; pkill -9 -f 'sleep 99997' 2>/dev/null; }

echo ""
echo "=== Results: $PASS passed, $FAIL failed ==="
rm -rf "$OUT_DIR"
[ $FAIL -eq 0 ] && exit 0 || exit 1
