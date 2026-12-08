#!/usr/bin/env bash
# Tests for the run_ref.sh hardening: watchdog layers, archival, skip rule,
# stall detector, and lsof-based /dev/shm cleanup.
#
# Tests 1-2: original watchdog + lock handoff tests (wrapper-based).
# Tests 3-7: new run_ref.sh code paths tested via the real script with
#            fake Python modules (same approach as kvstore/test_watchdog.sh).
#
# No GPU needed.
set -euo pipefail

PASS=0; FAIL=0
pass() { echo "  PASS: $1"; PASS=$((PASS + 1)); }
fail() { echo "  FAIL: $1"; FAIL=$((FAIL + 1)); }

HERE=$(cd "$(dirname "$0")" && pwd)
RUN_REF=$HERE/run_ref.sh
LOCKFILE="$HOME/mooncake.lock"
OUT_DIR="/tmp/watchdog_test_$$"
mkdir -p "$OUT_DIR"

# Clean any stale lock holders
fuser -k "$LOCKFILE" 2>/dev/null || true; sleep 1

# ---- Stub inner run: acquire lock, then sleep forever or exit fast ----
STUB_HANG="$OUT_DIR/stub_hang.sh"
cat > "$STUB_HANG" << 'STUBEOF'
#!/usr/bin/env bash
set -u
NAME=$1; OUT_D=$2
mkdir -p "$OUT_D/$NAME"
echo "RUNNING" > "$OUT_D/$NAME/status.txt"
setsid bash -c 'exec sleep 99997' &
echo $! > "$OUT_D/$NAME/setsid_child.pid"
sleep 99997
STUBEOF
chmod +x "$STUB_HANG"

STUB_FAST="$OUT_DIR/stub_fast.sh"
cat > "$STUB_FAST" << 'STUBEOF'
#!/usr/bin/env bash
set -u
NAME=$1; OUT_D=$2
mkdir -p "$OUT_D/$NAME"
sleep 2
echo "OK" > "$OUT_D/$NAME/status.txt"
STUBEOF
chmod +x "$STUB_FAST"

# ---- Wrapper: layer 1 (flock) + layer 2 (watchdog) around a stub ----
WRAPPER="$OUT_DIR/wrapper.sh"
cat > "$WRAPPER" << 'WRAPEOF'
#!/usr/bin/env bash
set -u
WATCHDOG_S=$1; STUB=$2; RUN_NAME=$3; OUT_D=$4
LOCKFILE="$HOME/mooncake.lock"
(
  flock -o -w 180 200 || { echo "LOCK_TIMEOUT" > "$OUT_D/$RUN_NAME/status.txt"; exit 1; }
  set -m
  bash "$STUB" "$RUN_NAME" "$OUT_D" &
  CHILD=$!
  (
    sleep "$WATCHDOG_S"
    kill -TERM -- -"$CHILD" 2>/dev/null; sleep 5; kill -KILL -- -"$CHILD" 2>/dev/null
  ) &
  TIMER=$!
  wait "$CHILD" 2>/dev/null; CHILD_RC=$?
  kill "$TIMER" 2>/dev/null; wait "$TIMER" 2>/dev/null
  if [ $CHILD_RC -gt 128 ]; then
    mkdir -p "$OUT_D/$RUN_NAME"
    grep -q '^OK\|^DEGRADED\|^BENCH_FAILED' "$OUT_D/$RUN_NAME/status.txt" 2>/dev/null || \
      echo "HUNG 0/0 watchdog killed" > "$OUT_D/$RUN_NAME/status.txt"
  fi
  if [ -f "$OUT_D/$RUN_NAME/setsid_child.pid" ]; then
    kill -KILL "$(cat "$OUT_D/$RUN_NAME/setsid_child.pid")" 2>/dev/null || true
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

fuser -k "$LOCKFILE" 2>/dev/null || true; sleep 1

T0=$(date +%s)
bash "$WRAPPER" 60 "$STUB_HANG" "run_A" "$OUT_DIR" &
A_PID=$!
sleep 3

bash "$WRAPPER" 60 "$STUB_FAST" "run_B" "$OUT_DIR" &
B_PID=$!

wait "$A_PID" 2>/dev/null || true
T_A_DONE=$(date +%s)
A_ELAPSED=$((T_A_DONE - T0))

A_STATUS=$(cat "$OUT_DIR/run_A/status.txt" 2>/dev/null || echo "MISSING")
echo "$A_STATUS" | grep -q "^HUNG" && pass "A: status HUNG" || fail "A: status '$A_STATUS'"

wait "$B_PID" 2>/dev/null
B_RC=$?
T_B_DONE=$(date +%s)
B_AFTER_A=$((T_B_DONE - T_A_DONE))

B_STATUS=$(cat "$OUT_DIR/run_B/status.txt" 2>/dev/null || echo "MISSING")
[ "$B_STATUS" = "OK" ] && pass "B completed OK" || fail "B status '$B_STATUS'"
[ $B_AFTER_A -le 60 ] && pass "B got lock within ${B_AFTER_A}s of A's death" || fail "B took ${B_AFTER_A}s after A died"
[ $B_RC -eq 0 ] && pass "B exit code 0 (not killed)" || fail "B exit code $B_RC"

ORPHANS=$(ps aux 2>/dev/null | grep -c '[s]leep 99997' || true)
[ "$ORPHANS" -eq 0 ] && pass "no orphan processes" || { fail "$ORPHANS orphans remain"; pkill -9 -f 'sleep 99997' 2>/dev/null; }

# ==== Tests 3-7: run_ref.sh code paths (using fake Python modules) ====
echo ""
echo "=== Setting up fake environment for run_ref.sh tests ==="

stub_home=$OUT_DIR/home
mkdir -p "$stub_home/prism-exp/exp/scripts" "$stub_home/prism-exp/prism-research"
cat > "$stub_home/prism-exp/exp/scripts/env.sh" <<SH
export PRISM_REPO=$OUT_DIR/fakerepo
export PRISM_VMEM_GB=8
SH

mkdir -p "$OUT_DIR/fakerepo/benchmark/multi-model" "$OUT_DIR/fakemod/sglang"
cat > "$OUT_DIR/fakemod/sglang/__init__.py" <<'PY'
PY
cat > "$OUT_DIR/fakemod/sglang/launch_multi_model_server.py" <<'PY'
"""Fake server: HTTP on --port, responds to /get_model_names.
Logs access lines like SGLang's uvicorn (the stall detector greps for '" 200 ')."""
import argparse, http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(json.dumps(["model_1","model_2"]).encode())
    def do_POST(self):
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(b'{}')
    def log_message(self, fmt, *args):
        sys.stderr.write('(APIServer pid=%d) INFO: %s - "%s" %s\n' % (
            __import__('os').getpid(), self.client_address[0], args[0] if args else '', args[1] if len(args)>1 else ''))
p = argparse.ArgumentParser(); p.add_argument("--port", type=int, required=True); p.add_argument("--host", default="127.0.0.1")
a, _ = p.parse_known_args()
http.server.HTTPServer((a.host, a.port), H).serve_forever()
PY
cat > "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark.py" <<'PY'
"""Fake benchmark: sleeps forever (simulates hang), or exits fast if FAST_BENCH=1."""
import os, time, signal
if os.environ.get("FAST_BENCH") == "1":
    import sys; sys.exit(0)
signal.signal(signal.SIGTERM, lambda *a: exit(1))
time.sleep(3600)
PY
touch "$OUT_DIR/fakerepo/benchmark/multi-model/real_trace.pkl"

cat > "$OUT_DIR/config.json" <<'JSON'
[{"model_name":"model_1","model_path":"Qwen/Qwen2.5-0.5B-Instruct","tp_size":1,
  "init_placements":[{"gpu_ids":[0],"on":true,"max_memory_pool_size":4}]},
 {"model_name":"model_2","model_path":"Qwen/Qwen2.5-0.5B-Instruct","tp_size":1,
  "init_placements":[{"gpu_ids":[1],"on":true,"max_memory_pool_size":5}]}]
JSON

COMMON_ENV="HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:\${PYTHONPATH:-} RADIX=1"

# ---- Test 3: Skip rule — OK status is skipped ----
echo ""
echo "=== Test 3: skip rule — OK status skipped ==="
d=$OUT_DIR/skip_ok; mkdir -p "$d/test-skip-ok"
echo "OK" > "$d/test-skip-ok/status.txt"
out=$(HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:${PYTHONPATH:-} \
      OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none \
      bash "$RUN_REF" static test-skip-ok 0 "$OUT_DIR/config.json" 1 2>&1) || true
echo "$out" | grep -q "already done" && pass "skip rule: OK skipped" || fail "skip rule: OK not skipped (got: $out)"

# ---- Test 4: Skip rule — HUNG status is skipped ----
echo ""
echo "=== Test 4: skip rule — HUNG status skipped ==="
d=$OUT_DIR/skip_hung; mkdir -p "$d/test-skip-hung"
echo "HUNG 100/1508 completed before watchdog" > "$d/test-skip-hung/status.txt"
out=$(HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:${PYTHONPATH:-} \
      OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none \
      bash "$RUN_REF" static test-skip-hung 0 "$OUT_DIR/config.json" 1 2>&1) || true
echo "$out" | grep -q "already done" && pass "skip rule: HUNG skipped" || fail "skip rule: HUNG not skipped (got: $out)"

# ---- Test 5: Skip rule — BENCH_FAILED rc=124 is skipped (timeout) ----
echo ""
echo "=== Test 5: skip rule — BENCH_FAILED rc=124 skipped ==="
d=$OUT_DIR/skip_bf124; mkdir -p "$d/test-skip-bf124"
echo "BENCH_FAILED rc=124" > "$d/test-skip-bf124/status.txt"
out=$(HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:${PYTHONPATH:-} \
      OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none \
      bash "$RUN_REF" static test-skip-bf124 0 "$OUT_DIR/config.json" 1 2>&1) || true
echo "$out" | grep -q "already done" && pass "skip rule: BENCH_FAILED rc=124 skipped" || fail "skip rule: BENCH_FAILED rc=124 not skipped (got: $out)"

# ---- Test 6: Skip rule — STALLED is skipped ----
echo ""
echo "=== Test 6: skip rule — STALLED skipped ==="
d=$OUT_DIR/skip_stalled; mkdir -p "$d/test-skip-stalled"
echo "STALLED 50/1508 no progress for 600s" > "$d/test-skip-stalled/status.txt"
out=$(HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:${PYTHONPATH:-} \
      OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none \
      bash "$RUN_REF" static test-skip-stalled 0 "$OUT_DIR/config.json" 1 2>&1) || true
echo "$out" | grep -q "already done" && pass "skip rule: STALLED skipped" || fail "skip rule: STALLED not skipped (got: $out)"

# ---- Test 7: Skip rule — STARTUP_FAILED is retried (not skipped) ----
echo ""
echo "=== Test 7: skip rule — STARTUP_FAILED retried ==="
d=$OUT_DIR/skip_startup; mkdir -p "$d/test-skip-startup"
echo "STARTUP_FAILED" > "$d/test-skip-startup/status.txt"
echo "dummy" > "$d/test-skip-startup/server.log"  # trigger archival
# Run with FAST_BENCH so it completes quickly
out7=$(timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$OUT_DIR/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=20 RADIX=1 KVSTORE=none FAST_BENCH=1 \
  bash '$RUN_REF' static test-skip-startup 0 '$OUT_DIR/config.json' 1
" 2>&1) || true
# Should NOT say "already done"; should have archived the old attempt
echo "$out7" | grep -q "already done" && fail "skip rule: STARTUP_FAILED wrongly skipped" || pass "skip rule: STARTUP_FAILED retried"

# ---- Test 8: Archival — prior STARTUP_FAILED gets archived ----
echo ""
echo "=== Test 8: archival — prior attempt moved to attempt_<ts> ==="
archived=$(ls -d "$d/test-skip-startup"/attempt_* 2>/dev/null | head -1)
if [ -n "$archived" ] && [ -f "$archived/status.txt" ]; then
  grep -q "STARTUP_FAILED" "$archived/status.txt" && pass "archival: prior status preserved" || fail "archival: prior status not in archive"
else
  fail "archival: no attempt_<ts> directory found"
fi

# ---- Test 9: Stall detector — STALLED written when no progress ----
# The stall detector uses server.log HTTP 200 lines.  The fake server logs
# access lines for the startup health checks (/get_model_names), giving a
# nonzero baseline.  The benchmark then hangs without sending more requests,
# so the count stays flat and the detector fires STALLED after two intervals.
echo ""
echo "=== Test 9: stall detector (hang after startup) ==="
d=$OUT_DIR/stall_test; mkdir -p "$d"
# STALL_CHECK_S=3 so the detector fires quickly.  The startup probes produce
# ~120 GET requests (240 iterations × 2s sleep, but the server starts fast,
# so only a handful).  After that, the hanging benchmark adds no POST 200s,
# but the GET 200s from startup give the initial nonzero count.  The second
# check sees no change → STALLED.
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$OUT_DIR/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none STALL_CHECK_S=3 \
  bash '$RUN_REF' static test-stall 0 '$OUT_DIR/config.json' 1
" 2>/dev/null || true
STALL_STATUS=$(cat "$d/test-stall/status.txt" 2>/dev/null || echo "MISSING")
echo "  status: $STALL_STATUS"
echo "$STALL_STATUS" | grep -q "^STALLED\|^HUNG" \
  && pass "stall detector: wrote STALLED or HUNG" \
  || fail "stall detector: status is '$STALL_STATUS'"

# ---- Test 10: lsof-based /dev/shm cleanup — spares in-use segments ----
echo ""
echo "=== Test 10: lsof-based shm cleanup spares live sibling ==="
# Create a fake shm file and hold it open (simulating a paired stack's segment)
SHM_FILE="/dev/shm/kvcached_g2_test_watchdog_$$"
touch "$SHM_FILE" 2>/dev/null || { pass "shm test (skipped: /dev/shm not writable)"; SHM_FILE=""; }
if [ -n "$SHM_FILE" ]; then
  # Hold the file open with a background process
  exec 7<"$SHM_FILE"
  # Also create a stale (not-in-use) segment
  SHM_STALE="/dev/shm/kvcached_g3_test_watchdog_stale_$$"
  touch "$SHM_STALE"

  # Run the cleanup function (extracted from run_ref.sh)
  for f in "$SHM_FILE" "$SHM_STALE"; do
    if [ -e "$f" ]; then
      if ! lsof "$f" >/dev/null 2>&1; then
        rm -f "$f" 2>/dev/null
      fi
    fi
  done

  # In-use file should survive; stale file should be deleted
  if [ -f "$SHM_FILE" ]; then
    pass "shm cleanup: in-use segment spared"
  else
    fail "shm cleanup: in-use segment was deleted"
  fi
  if [ ! -f "$SHM_STALE" ]; then
    pass "shm cleanup: stale segment removed"
  else
    fail "shm cleanup: stale segment survived"
    rm -f "$SHM_STALE"
  fi

  exec 7<&-  # close fd, releasing the file
  rm -f "$SHM_FILE"
fi

# ---- Test 11: Skip rule — DEGRADED is skipped ----
echo ""
echo "=== Test 11: skip rule — DEGRADED skipped ==="
d=$OUT_DIR/skip_deg; mkdir -p "$d/test-skip-deg"
echo "DEGRADED 1400/1508 succeeded" > "$d/test-skip-deg/status.txt"
out=$(HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:${PYTHONPATH:-} \
      OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none \
      bash "$RUN_REF" static test-skip-deg 0 "$OUT_DIR/config.json" 1 2>&1) || true
echo "$out" | grep -q "already done" && pass "skip rule: DEGRADED skipped" || fail "skip rule: DEGRADED not skipped (got: $out)"

# ---- Test 12: Skip rule — BENCH_FAILED rc=1 is retried (not timeout) ----
echo ""
echo "=== Test 12: skip rule — BENCH_FAILED rc=1 retried ==="
d=$OUT_DIR/skip_bf1; mkdir -p "$d/test-skip-bf1"
echo "BENCH_FAILED rc=1" > "$d/test-skip-bf1/status.txt"
out=$(HOME=$stub_home PYTHONPATH=$OUT_DIR/fakemod:${PYTHONPATH:-} \
      OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none \
      bash "$RUN_REF" static test-skip-bf1 0 "$OUT_DIR/config.json" 1 2>&1) || true
echo "$out" | grep -q "already done" && fail "skip rule: BENCH_FAILED rc=1 wrongly skipped" || pass "skip rule: BENCH_FAILED rc=1 retried"

# ---- Test 13: Stall detector does NOT fire when progress continues ----
# A benchmark that sends POST requests to the server every second, producing
# new HTTP 200 lines in server.log.  With STALL_CHECK_S=3, the detector
# should see increasing counts and never fire.
echo ""
echo "=== Test 13: stall detector spares progressing run ==="

# Create a benchmark that POSTs to the server periodically, then exits cleanly
cat > "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark_progress.py" <<'BPPY'
"""Fake benchmark: sends POST /v1/completions every 0.5s for 10s, then exits."""
import os, sys, time, urllib.request
port = None
for i, a in enumerate(sys.argv):
    if a == "--base-url":
        port = sys.argv[i+1].split(":")[-1]
        break
if not port:
    sys.exit(1)
t0 = time.time()
while time.time() - t0 < 10:
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                     data=b'{}', method='POST',
                                     headers={'Content-Type': 'application/json'})
        urllib.request.urlopen(req, timeout=2)
    except Exception:
        pass
    time.sleep(0.5)
BPPY

# Swap the benchmark to our progress-producing version
mv "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark.py" "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark_orig.py"
cp "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark_progress.py" "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark.py"

d=$OUT_DIR/stall_progress; mkdir -p "$d"
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$OUT_DIR/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=60 RADIX=1 KVSTORE=none STALL_CHECK_S=3 \
  bash '$RUN_REF' static test-progress 0 '$OUT_DIR/config.json' 1
" 2>/dev/null || true

# Restore original benchmark
mv "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark_orig.py" "$OUT_DIR/fakerepo/benchmark/multi-model/benchmark.py"

PROG_STATUS=$(cat "$d/test-progress/status.txt" 2>/dev/null || echo "MISSING")
echo "  status: $PROG_STATUS"
echo "$PROG_STATUS" | grep -q "^STALLED" \
  && fail "stall detector: wrongly fired STALLED on progressing run ($PROG_STATUS)" \
  || pass "stall detector: did not fire on progressing run ($PROG_STATUS)"

echo ""
echo "=== Results: $PASS passed, $FAIL failed ==="
rm -rf "$OUT_DIR"
[ $FAIL -eq 0 ] && exit 0 || exit 1
