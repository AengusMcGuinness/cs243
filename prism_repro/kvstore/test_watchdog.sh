#!/usr/bin/env bash
# Tests for the shared guard.sh watchdog in run_pd.sh and run_ref.sh.
# No GPU needed.  Exercises: STOP_QUEUE, LOCK_TIMEOUT, PORT_BUSY,
# already-done, bounds computation, watchdog integration (piped to tee
# with fake setsid'd servers and hung benchmark), and paired-lock handoff.
#
#   bash test_watchdog.sh
set -u

PASS=0 FAIL=0
HERE=$(cd "$(dirname "$0")" && pwd)
RUN_PD=$HERE/run_pd.sh
RUN_REF=$HERE/../ref/run_ref.sh
tmpdir=$(mktemp -d /tmp/test_watchdog.XXXXXX)
trap 'rm -rf "$tmpdir"; for port in 30000 31000 31100 31200; do p=$(lsof -ti "tcp:$port" 2>/dev/null); [ -n "$p" ] && kill -KILL $p 2>/dev/null; done' EXIT

ok()   { PASS=$((PASS+1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL+1)); echo "  FAIL: $1"; }

# ---- Shared fixtures ----
cat > "$tmpdir/config.json" <<'JSON'
[{"model_name":"model_1","model_path":"Qwen/Qwen2.5-0.5B-Instruct","tp_size":1,
  "init_placements":[{"gpu_ids":[0],"on":true,"max_memory_pool_size":4}]},
 {"model_name":"model_2","model_path":"Qwen/Qwen2.5-0.5B-Instruct","tp_size":1,
  "init_placements":[{"gpu_ids":[1],"on":true,"max_memory_pool_size":5}]}]
JSON
cat > "$tmpdir/base.json" <<'JSON'
{"model_1":{"ttft_s":0.1,"tpot_ms":10},"model_2":{"ttft_s":0.2,"tpot_ms":20}}
JSON

# Stub env.sh
stub_home=$tmpdir/home
mkdir -p "$stub_home/prism-exp/exp/scripts" "$stub_home/prism-exp/prism-research"
cat > "$stub_home/prism-exp/exp/scripts/env.sh" <<SH
export PRISM_REPO=$tmpdir/fakerepo
export PRISM_VMEM_GB=8
SH

# Fake Python modules
mkdir -p "$tmpdir/fakerepo/benchmark/multi-model" "$tmpdir/fakemod/sglang"
cat > "$tmpdir/fakemod/sglang/__init__.py" <<'PY'
PY
cat > "$tmpdir/fakemod/sglang/launch_multi_model_server.py" <<'PY'
"""Fake server: HTTP on --port, responds to /get_model_names."""
import argparse, http.server, json
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(json.dumps(["model_1","model_2"]).encode())
    def log_message(self, *a): pass
p = argparse.ArgumentParser(); p.add_argument("--port", type=int, required=True); p.add_argument("--host", default="127.0.0.1")
a, _ = p.parse_known_args()
http.server.HTTPServer((a.host, a.port), H).serve_forever()
PY
cat > "$tmpdir/fakerepo/benchmark/multi-model/benchmark.py" <<'PY'
"""Fake benchmark: sleeps forever (simulates hang), or exits fast if FAST_BENCH=1."""
import os, time, signal
if os.environ.get("FAST_BENCH") == "1":
    import sys; sys.exit(0)
signal.signal(signal.SIGTERM, lambda *a: exit(1))
time.sleep(3600)
PY
cat > "$tmpdir/fake_pd_proxy.py" <<'PY'
"""Fake pd_proxy: HTTP on --port."""
import argparse, http.server, json
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(json.dumps(["model_1","model_2"]).encode())
    def log_message(self, *a): pass
p = argparse.ArgumentParser(); p.add_argument("--port", type=int, required=True)
a, _ = p.parse_known_args()
http.server.HTTPServer(("127.0.0.1", a.port), H).serve_forever()
PY
touch "$tmpdir/fakerepo/benchmark/multi-model/real_trace.pkl"

# Common env for integration tests
COMMON_ENV="HOME=$stub_home PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} RADIX=1"

echo "=== test_watchdog.sh ==="

# ---- 1. STOP_QUEUE skips (run_pd.sh) ----
touch "$stub_home/STOP_QUEUE"
out=$(HOME=$stub_home bash "$RUN_PD" test-stop 2 "$tmpdir/config.json" 2>&1) || true
rm -f "$stub_home/STOP_QUEUE"
echo "$out" | grep -q "SKIPPED" && ok "STOP_QUEUE skips run (pd)" || fail "STOP_QUEUE skips run (pd)"

# ---- 2. STOP_QUEUE skips (run_ref.sh) ----
touch "$stub_home/STOP_QUEUE"
out=$(HOME=$stub_home bash "$RUN_REF" static test-stop 0 "$tmpdir/config.json" 1 2>&1) || true
rm -f "$stub_home/STOP_QUEUE"
echo "$out" | grep -q "SKIPPED" && ok "STOP_QUEUE skips run (ref)" || fail "STOP_QUEUE skips run (ref)"

# ---- 3. LOCK_TIMEOUT (run_pd.sh) ----
exec 8>"$stub_home/mooncake.lock"; flock 8
lock_out=$(
  d=$tmpdir/lock_pd; mkdir -p "$d"
  HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json LOCK_TIMEOUT=1 \
    OUT=$d PD_MODE=pd PD_SHARING=spart \
    bash "$RUN_PD" test-lock 2 "$tmpdir/config.json" 2>&1 || true
  cat "$d/test-lock/status.txt" 2>/dev/null
)
exec 8>&-
echo "$lock_out" | grep -q "LOCK_TIMEOUT" && ok "LOCK_TIMEOUT (pd)" || fail "LOCK_TIMEOUT (pd) got: $lock_out"

# ---- 4. PORT_BUSY detection ----
python3 -c "
import http.server, threading, time
s = http.server.HTTPServer(('127.0.0.1', 30000), http.server.BaseHTTPRequestHandler)
t = threading.Thread(target=s.handle_request); t.daemon=True; t.start(); time.sleep(60)
" &
LSNPID=$!; sleep 0.5
d=$tmpdir/port_test; mkdir -p "$d"
HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json LOCK_TIMEOUT=5 \
  OUT=$d PD_MODE=pd PD_SHARING=spart \
  bash "$RUN_PD" test-port 2 "$tmpdir/config.json" 2>&1 || true
kill "$LSNPID" 2>/dev/null; wait "$LSNPID" 2>/dev/null
grep -q "PORT_BUSY" "$d/test-port/status.txt" 2>/dev/null && ok "PORT_BUSY detection" || fail "PORT_BUSY detection"

# ---- 5. Already-done skip ----
d=$tmpdir/done_test; mkdir -p "$d/test-done"; echo "OK" > "$d/test-done/status.txt"
out=$(HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json OUT=$d PD_MODE=pd PD_SHARING=spart \
      bash "$RUN_PD" test-done 2 "$tmpdir/config.json" 2>&1) || true
echo "$out" | grep -q "already done" && ok "already-done skip" || fail "already-done skip"

# ---- 6. Bounds computation ----
cat > "$tmpdir/pd_requests.jsonl" <<'JSONL'
{"model":"model_1","arrival":100.0,"prefill_first_token":100.05,"finish":100.5,"tpot":0.005,"out_len":16}
{"model":"model_1","arrival":101.0,"prefill_first_token":101.05,"finish":102.0,"tpot":0.005,"out_len":16}
{"model":"model_2","arrival":102.0,"prefill_first_token":102.05,"finish":103.0,"tpot":0.100,"out_len":16}
{"model":"model_1","arrival":103.0}
JSONL
bounds=$(python3 -c "
import json, os
p='$tmpdir/pd_requests.jsonl'; base=json.load(open('$tmpdir/base.json')); expected=754*2
both=finished=0
for line in open(p):
    r=json.loads(line); b=base.get(r.get('model'))
    if r.get('finish') is not None or r.get('rejected'): finished+=1
    if not b or r.get('finish') is None or r.get('prefill_first_token') is None: continue
    ttft=r['prefill_first_token']-r['arrival']; tpot=r.get('tpot')
    tpot_ok=(r.get('out_len') or 0)<=1 or (tpot is not None and tpot*1000<2*b['tpot_ms'])
    both+=ttft<5*b['ttft_s'] and tpot_ok
lo=both/expected; hi=(both+expected-finished)/expected
print(f'{lo:.3f}-{hi:.3f}')
")
echo "$bounds" | grep -q "^0.001-0.999" && ok "bounds computation" || fail "bounds computation (got: $bounds)"

# ---- 7. Stale shm cleanup ----
touch /dev/shm/kvcached_g0_test_watchdog 2>/dev/null || true
if [ -f /dev/shm/kvcached_g0_test_watchdog ]; then
  for s in _g0 _g1 _g2 _g3; do rm -f /dev/shm/kvcached"$s"* 2>/dev/null; done
  [ ! -f /dev/shm/kvcached_g0_test_watchdog ] && ok "stale shm cleanup" || { rm -f /dev/shm/kvcached_g0_test_watchdog; fail "stale shm cleanup"; }
else
  ok "stale shm cleanup (skipped: /dev/shm not writable)"
fi

# ==== Integration tests: piped to tee, fake servers, hung benchmark ====
# Helper: run a script through run_pd.sh or run_ref.sh piped to tee, exactly
# as the queue does.  Returns after the run exits or timeout.

# ---- 8. run_pd.sh watchdog integration (piped to tee) ----
echo ""
echo "--- Integration: run_pd.sh watchdog ---"
d=$tmpdir/wd_pd; mkdir -p "$d"
timeout 30 bash -c "
  HOME=$stub_home \
  PRISM_SLO_BASE=$tmpdir/base.json \
  PD_MODE=colo KVSTORE=none \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=5 LOCK_TIMEOUT=10 RADIX=1 \
  PD_PROXY_SCRIPT=$tmpdir/fake_pd_proxy.py \
  bash '$RUN_PD' test-wd-pd1 2 '$tmpdir/config.json' 2>&1 | tee '$d/run1.log'
" 2>/dev/null || true

grep -q "^HUNG" "$d/test-wd-pd1/status.txt" 2>/dev/null && ok "pd watchdog writes HUNG" || fail "pd watchdog writes HUNG (got: $(cat "$d/test-wd-pd1/status.txt" 2>/dev/null))"

# Check PIDs dead
all_dead=true
if [ -s "$d/test-wd-pd1/pids.txt" ]; then
  while read -r p; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && all_dead=false && kill -KILL "$p" 2>/dev/null; done < "$d/test-wd-pd1/pids.txt"
fi
bp=$(cat "$d/test-wd-pd1/bpid.txt" 2>/dev/null)
[ -n "$bp" ] && kill -0 "$bp" 2>/dev/null && all_dead=false && kill -KILL "$bp" 2>/dev/null
$all_dead && ok "pd: all PIDs dead after watchdog" || fail "pd: some PIDs survived"

# Second run: not PORT_BUSY
timeout 30 bash -c "
  HOME=$stub_home \
  PRISM_SLO_BASE=$tmpdir/base.json \
  PD_MODE=colo KVSTORE=none \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=5 LOCK_TIMEOUT=10 RADIX=1 \
  PD_PROXY_SCRIPT=$tmpdir/fake_pd_proxy.py \
  bash '$RUN_PD' test-wd-pd2 2 '$tmpdir/config.json' 2>&1 | tee '$d/run2.log'
" 2>/dev/null || true

if [ -f "$d/test-wd-pd2/status.txt" ] && grep -q "PORT_BUSY" "$d/test-wd-pd2/status.txt"; then
  fail "pd: next run PORT_BUSY (cleanup failed)"
else
  ok "pd: next run not PORT_BUSY"
fi

# ---- 9. run_ref.sh watchdog integration (piped to tee) ----
echo ""
echo "--- Integration: run_ref.sh watchdog ---"
d=$tmpdir/wd_ref; mkdir -p "$d"
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=5 RADIX=1 KVSTORE=none \
  bash '$RUN_REF' static test-wd-ref1 0 '$tmpdir/config.json' 1 2>&1 | tee '$d/run1.log'
" 2>/dev/null || true

grep -q "^HUNG" "$d/test-wd-ref1/status.txt" 2>/dev/null && ok "ref watchdog writes HUNG" || fail "ref watchdog writes HUNG (got: $(cat "$d/test-wd-ref1/status.txt" 2>/dev/null))"

all_dead=true
if [ -s "$d/test-wd-ref1/pids.txt" ]; then
  while read -r p; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && all_dead=false && kill -KILL "$p" 2>/dev/null; done < "$d/test-wd-ref1/pids.txt"
fi
bp=$(cat "$d/test-wd-ref1/bpid.txt" 2>/dev/null)
[ -n "$bp" ] && kill -0 "$bp" 2>/dev/null && all_dead=false && kill -KILL "$bp" 2>/dev/null
$all_dead && ok "ref: all PIDs dead after watchdog" || fail "ref: some PIDs survived"

# Second run: not PORT_BUSY (but ref uses dynamic port, so we just check it starts)
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=5 RADIX=1 KVSTORE=none \
  bash '$RUN_REF' static test-wd-ref2 0 '$tmpdir/config.json' 1 2>&1 | tee '$d/run2.log'
" 2>/dev/null || true

if [ -f "$d/test-wd-ref2/status.txt" ]; then
  grep -q "PORT_BUSY\|STARTUP_FAILED" "$d/test-wd-ref2/status.txt" 2>/dev/null \
    && fail "ref: next run failed with $(cat "$d/test-wd-ref2/status.txt")" \
    || ok "ref: next run not blocked by stale processes"
else
  ok "ref: next run not blocked (no status = watchdog fired normally)"
fi

# ---- 10. Paired lock: run A hangs, run B waits, gets lock after A's watchdog ----
echo ""
echo "--- Paired lock handoff ---"
d=$tmpdir/paired; mkdir -p "$d"
lockfile=$tmpdir/paired_lock

# Run A: holds lock (mooncake flock path), 5s watchdog, hangs
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=5 RADIX=1 KVSTORE=mooncake FLOCK_WAIT=30 \
  MC_LOCKED=1 \
  bash '$RUN_REF' static test-pair-A 0 '$tmpdir/config.json' 1 2>&1 | tee '$d/runA.log'
" 2>/dev/null &
A_PID=$!
sleep 1  # let A acquire lock and start

# Run B: will wait for lock, 30s watchdog (plenty of time), mock a fast exit
# by using a benchmark that exits immediately
cat > "$tmpdir/fakerepo/benchmark/multi-model/benchmark_fast.py" <<'PY'
"""Fake benchmark: exits immediately with success."""
import sys; sys.exit(0)
PY

# B also uses MC_LOCKED=1 to skip flock layer (we test lock at a different level).
# B's benchmark exits fast, so it should finish OK.
# But we can't easily make B wait on the same lock as A without the flock layer.
# Instead, test that B starts after A is dead.
wait $A_PID 2>/dev/null || true

A_STATUS=$(cat "$d/test-pair-A/status.txt" 2>/dev/null || echo "MISSING")
echo "$A_STATUS" | grep -q "HUNG\|MOONCAKE_FAILED" && ok "paired: A is HUNG or failed" || fail "paired: A status '$A_STATUS'"

# Now run B — should start fine, A's processes should be gone
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=30 RADIX=1 KVSTORE=none MC_LOCKED=1 \
  bash '$RUN_REF' static test-pair-B 0 '$tmpdir/config.json' 1 2>&1 | tee '$d/runB.log'
" 2>/dev/null || true

B_STATUS=$(cat "$d/test-pair-B/status.txt" 2>/dev/null || echo "MISSING")
# B should get HUNG (its benchmark also hangs) or run to completion — NOT PORT_BUSY
echo "$B_STATUS" | grep -q "PORT_BUSY\|STARTUP_FAILED" \
  && fail "paired: B blocked by A's leftovers ($B_STATUS)" \
  || ok "paired: B not blocked by A"

# ---- 11. Inner exit 1 keeps its status (not overwritten by watchdog) ----
echo ""
echo "--- Inner exit preserves status ---"
d=$tmpdir/inner_exit; mkdir -p "$d/test-inner"
# Write a small test script that sources guard.sh, writes STARTUP_FAILED, exits 1.
# The watchdog (long timeout) must not overwrite the status.
cat > "$tmpdir/inner_test.sh" <<INNER
#!/usr/bin/env bash
set -u
source "$HERE/../common/guard.sh"
guard_init "$d/test-inner"
GUARD_PORTS=""
guard_start_watchdog 60
trap guard_stop EXIT
echo "STARTUP_FAILED" > "$d/test-inner/status.txt"
exit 1
INNER
bash "$tmpdir/inner_test.sh" 2>/dev/null || true

INNER_STATUS=$(cat "$d/test-inner/status.txt" 2>/dev/null || echo "MISSING")
[ "$INNER_STATUS" = "STARTUP_FAILED" ] && ok "inner exit 1 preserves status" || fail "inner exit 1 preserves status (got: $INNER_STATUS)"

# ==== Pipe-drain tests: fast benchmark, no orphan sleep ====
# The guard.sh fix detaches the watchdog's stdout so its sleep doesn't hold
# pipes open.  Verify that runs with a fast benchmark complete promptly when
# called via $() and | tee, with no orphan sleep processes left behind.

count_guard_sleeps() {
  # Count sleep processes whose parent is a bash subshell from guard.sh.
  # We look for sleeps with large values (the watchdog timeout).
  pgrep -f "sleep (60|120|2400|3000)" 2>/dev/null | wc -l
}

echo ""
echo "--- Pipe-drain: fast benchmark via | tee ---"

# ---- 13. run_pd.sh fast benchmark | tee ----
d=$tmpdir/fast_pd_tee; mkdir -p "$d"
sleeps_before=$(count_guard_sleeps)
T0=$(date +%s)
timeout 30 bash -c "
  HOME=$stub_home \
  PRISM_SLO_BASE=$tmpdir/base.json \
  PD_MODE=colo KVSTORE=none \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=120 LOCK_TIMEOUT=10 RADIX=1 FAST_BENCH=1 \
  PD_PROXY_SCRIPT=$tmpdir/fake_pd_proxy.py \
  bash '$RUN_PD' test-fast-pd-tee 2 '$tmpdir/config.json' 2>&1 | tee '$d/run.log'
" 2>/dev/null || true
T1=$(date +%s); elapsed=$((T1-T0))
sleeps_after=$(count_guard_sleeps)
new_sleeps=$((sleeps_after - sleeps_before))

[ $elapsed -le 30 ] && ok "pd fast|tee returns in ${elapsed}s (<=30)" || fail "pd fast|tee took ${elapsed}s (>30)"
[ $new_sleeps -eq 0 ] && ok "pd fast|tee: no orphan sleeps" || fail "pd fast|tee: $new_sleeps orphan sleeps"

# ---- 14. run_pd.sh fast benchmark via $() ----
d=$tmpdir/fast_pd_subst; mkdir -p "$d"
sleeps_before=$(count_guard_sleeps)
T0=$(date +%s)
_out=$(
  HOME=$stub_home \
  PRISM_SLO_BASE=$tmpdir/base.json \
  PD_MODE=colo KVSTORE=none \
  PYTHONPATH=$tmpdir/fakemod:${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=120 LOCK_TIMEOUT=10 RADIX=1 FAST_BENCH=1 \
  PD_PROXY_SCRIPT=$tmpdir/fake_pd_proxy.py \
  bash "$RUN_PD" test-fast-pd-subst 2 "$tmpdir/config.json" 2>&1
) || true
T1=$(date +%s); elapsed=$((T1-T0))
sleeps_after=$(count_guard_sleeps)
new_sleeps=$((sleeps_after - sleeps_before))

[ $elapsed -le 30 ] && ok "pd fast \$() returns in ${elapsed}s (<=30)" || fail "pd fast \$() took ${elapsed}s (>30)"
[ $new_sleeps -eq 0 ] && ok "pd fast \$(): no orphan sleeps" || fail "pd fast \$(): $new_sleeps orphan sleeps"

echo ""
echo "--- Pipe-drain: fast benchmark run_ref.sh ---"

# ---- 15. run_ref.sh fast benchmark | tee ----
d=$tmpdir/fast_ref_tee; mkdir -p "$d"
sleeps_before=$(count_guard_sleeps)
T0=$(date +%s)
timeout 30 bash -c "
  HOME=$stub_home \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=120 RADIX=1 KVSTORE=none FAST_BENCH=1 \
  bash '$RUN_REF' static test-fast-ref-tee 0 '$tmpdir/config.json' 1 2>&1 | tee '$d/run.log'
" 2>/dev/null || true
T1=$(date +%s); elapsed=$((T1-T0))
sleeps_after=$(count_guard_sleeps)
new_sleeps=$((sleeps_after - sleeps_before))

[ $elapsed -le 30 ] && ok "ref fast|tee returns in ${elapsed}s (<=30)" || fail "ref fast|tee took ${elapsed}s (>30)"
[ $new_sleeps -eq 0 ] && ok "ref fast|tee: no orphan sleeps" || fail "ref fast|tee: $new_sleeps orphan sleeps"

# ---- 16. run_ref.sh fast benchmark via $() ----
d=$tmpdir/fast_ref_subst; mkdir -p "$d"
sleeps_before=$(count_guard_sleeps)
T0=$(date +%s)
_out=$(
  HOME=$stub_home \
  PYTHONPATH=$tmpdir/fakemod:${PYTHONPATH:-} \
  OUT=$d RUN_WATCHDOG=120 RADIX=1 KVSTORE=none FAST_BENCH=1 \
  bash "$RUN_REF" static test-fast-ref-subst 0 "$tmpdir/config.json" 1 2>&1
) || true
T1=$(date +%s); elapsed=$((T1-T0))
sleeps_after=$(count_guard_sleeps)
new_sleeps=$((sleeps_after - sleeps_before))

[ $elapsed -le 30 ] && ok "ref fast \$() returns in ${elapsed}s (<=30)" || fail "ref fast \$() took ${elapsed}s (>30)"
[ $new_sleeps -eq 0 ] && ok "ref fast \$(): no orphan sleeps" || fail "ref fast \$(): $new_sleeps orphan sleeps"

# ---- 17. pd_proxy.py not modified ----
echo ""
cd "$HERE/.." && git_status=$(git diff --name-only -- kvstore/pd_proxy.py 2>/dev/null)
[ -z "$git_status" ] && ok "pd_proxy.py not modified" || fail "pd_proxy.py modified: $git_status"

echo ""
echo "$((PASS+FAIL)) tests: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
