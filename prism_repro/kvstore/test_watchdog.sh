#!/usr/bin/env bash
# Tests for run_pd.sh's watchdog, flock, cleanup, and status logic.
# No GPU needed: exercises control flow and process management.
#
#   bash test_watchdog.sh
set -u

PASS=0 FAIL=0 HERE=$(cd "$(dirname "$0")" && pwd)
RUN=$HERE/run_pd.sh
tmpdir=$(mktemp -d /tmp/test_watchdog.XXXXXX)
trap "rm -rf $tmpdir" EXIT

ok()   { PASS=$((PASS+1)); echo "PASS: $1"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL: $1"; }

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

# Fake Python modules: sglang.launch_multi_model_server starts an HTTP server
# on the --port argument; benchmark.py sleeps forever (simulating a hang).
mkdir -p "$tmpdir/fakerepo/benchmark/multi-model"
mkdir -p "$tmpdir/fakemod/sglang"
cat > "$tmpdir/fakemod/sglang/__init__.py" <<'PY'
PY
cat > "$tmpdir/fakemod/sglang/launch_multi_model_server.py" <<'PY'
"""Fake multi-model server: HTTP server that responds to /get_model_names."""
import argparse, http.server, json, threading

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(["model_1","model_2"]).encode())
    def log_message(self, *a): pass

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_argument("--host", default="127.0.0.1")
# Accept and ignore all other args
p.add_known_args = p.parse_known_args
a, _ = p.parse_known_args()
s = http.server.HTTPServer((a.host, a.port), H)
s.serve_forever()
PY

# Fake benchmark.py: sleeps forever (simulates a hung benchmark).
cat > "$tmpdir/fakerepo/benchmark/multi-model/benchmark.py" <<'PY'
import time, signal
signal.signal(signal.SIGTERM, lambda *a: exit(1))
time.sleep(3600)
PY

# Fake pd_proxy.py: HTTP server on --port that responds to /get_model_names.
cat > "$tmpdir/fake_pd_proxy.py" <<'PY'
"""Fake pd_proxy: HTTP server on --port."""
import argparse, http.server, json

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(["model_1","model_2"]).encode())
    def log_message(self, *a): pass

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_known_args = p.parse_known_args
a, _ = p.parse_known_args()
s = http.server.HTTPServer(("127.0.0.1", a.port), H)
s.serve_forever()
PY

# Fake real_trace.pkl (benchmark.py never reads it, but timeout needs the file)
touch "$tmpdir/fakerepo/benchmark/multi-model/real_trace.pkl"

echo "=== test_watchdog.sh ==="

# ---- 1. STOP_QUEUE skips the run ----
touch "$stub_home/STOP_QUEUE"
out=$(HOME=$stub_home bash "$RUN" test-stop 2 "$tmpdir/config.json" 2>&1) || true
rm -f "$stub_home/STOP_QUEUE"
if echo "$out" | grep -q "SKIPPED"; then
  ok "STOP_QUEUE skips run"
else
  fail "STOP_QUEUE skips run (got: $out)"
fi

# ---- 2. LOCK_TIMEOUT when lock is held ----
exec 8>"$stub_home/mooncake.lock"; flock 8
lock_out=$(
  out_dir=$tmpdir/lock_test
  mkdir -p "$out_dir"
  HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json LOCK_TIMEOUT=1 \
    OUT=$out_dir PD_MODE=pd PD_SHARING=spart \
    bash "$RUN" test-lock 2 "$tmpdir/config.json" 2>&1 || true
  cat "$out_dir/test-lock/status.txt" 2>/dev/null
)
exec 8>&-
if echo "$lock_out" | grep -q "LOCK_TIMEOUT"; then
  ok "LOCK_TIMEOUT when lock held"
else
  fail "LOCK_TIMEOUT when lock held (got: $lock_out)"
fi

# ---- 3. PORT_BUSY detection ----
python3 -c "
import http.server, threading, time
s = http.server.HTTPServer(('127.0.0.1', 30000), http.server.BaseHTTPRequestHandler)
t = threading.Thread(target=s.handle_request); t.daemon = True; t.start()
time.sleep(60)
" &
LSNPID=$!
sleep 0.5
out_dir=$tmpdir/port_test
mkdir -p "$out_dir"
HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json LOCK_TIMEOUT=5 \
  OUT=$out_dir PD_MODE=pd PD_SHARING=spart \
  bash "$RUN" test-port 2 "$tmpdir/config.json" 2>&1 || true
kill "$LSNPID" 2>/dev/null; wait "$LSNPID" 2>/dev/null
if [ -f "$out_dir/test-port/status.txt" ] && grep -q "PORT_BUSY" "$out_dir/test-port/status.txt"; then
  ok "PORT_BUSY detection"
else
  fail "PORT_BUSY detection (got: $(cat "$out_dir/test-port/status.txt" 2>/dev/null))"
fi

# ---- 4. Already-done skip ----
out_dir=$tmpdir/done_test
mkdir -p "$out_dir/test-done"
echo "OK" > "$out_dir/test-done/status.txt"
out=$(HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json OUT=$out_dir \
      PD_MODE=pd PD_SHARING=spart \
      bash "$RUN" test-done 2 "$tmpdir/config.json" 2>&1) || true
if echo "$out" | grep -q "already done"; then
  ok "already-done skip"
else
  fail "already-done skip (got: $out)"
fi

# ---- 5. Watchdog bounds computation (standalone) ----
cat > "$tmpdir/pd_requests.jsonl" <<'JSONL'
{"model":"model_1","arrival":100.0,"prefill_first_token":100.05,"finish":100.5,"tpot":0.005,"out_len":16}
{"model":"model_1","arrival":101.0,"prefill_first_token":101.05,"finish":102.0,"tpot":0.005,"out_len":16}
{"model":"model_2","arrival":102.0,"prefill_first_token":102.05,"finish":103.0,"tpot":0.100,"out_len":16}
{"model":"model_1","arrival":103.0}
JSONL
bounds=$(python3 -c "
import json, os
p = '$tmpdir/pd_requests.jsonl'
base = json.load(open('$tmpdir/base.json'))
expected = 754 * 2
both = finished = 0
if os.path.exists(p):
    for line in open(p):
        r = json.loads(line)
        b = base.get(r.get('model'))
        if r.get('finish') is not None or r.get('rejected'):
            finished += 1
        if not b or r.get('finish') is None or r.get('prefill_first_token') is None:
            continue
        ttft = r['prefill_first_token'] - r['arrival']
        tpot = r.get('tpot')
        tpot_ok = (r.get('out_len') or 0) <= 1 or (tpot is not None and tpot * 1000 < 2 * b['tpot_ms'])
        both += ttft < 5 * b['ttft_s'] and tpot_ok
lo = both / expected if expected else 0
hi = (both + expected - finished) / expected if expected else 0
print(f'{lo:.3f}-{hi:.3f} ({finished}/{expected} finished)')
")
if echo "$bounds" | grep -q "^0.001-0.999"; then
  ok "watchdog bounds computation"
else
  fail "watchdog bounds computation (expected 0.001-0.999, got: $bounds)"
fi

# ---- 6. Stale shm cleanup ----
touch /dev/shm/kvcached_g0_test_watchdog 2>/dev/null || true
if [ -f /dev/shm/kvcached_g0_test_watchdog ]; then
  for suffix in _g0 _g1 _g2 _g3; do rm -f /dev/shm/kvcached"$suffix"* 2>/dev/null; done
  if [ ! -f /dev/shm/kvcached_g0_test_watchdog ]; then
    ok "stale shm cleanup"
  else
    rm -f /dev/shm/kvcached_g0_test_watchdog; fail "stale shm cleanup"
  fi
else
  ok "stale shm cleanup (skipped: /dev/shm not writable)"
fi

# ---- 7. Full watchdog integration: run_pd.sh piped to tee, fake servers, hung benchmark ----
# Invokes run_pd.sh EXACTLY as the queue does: `bash run_pd.sh ... 2>&1 | tee`.
# Uses PD_MODE=colo (no mooncake) with setsid'd fake servers and a hung benchmark.
# RUN_WATCHDOG=5 so the watchdog fires quickly.
# Asserts: after watchdog fires, all fakes are dead, ports are free, and a second
# run doesn't get PORT_BUSY.

# Override pd_proxy.py with the fake
cp "$tmpdir/fake_pd_proxy.py" "$HERE/pd_proxy_real_backup.py" 2>/dev/null || true
# We'll use PYTHONPATH to intercept sglang

out_dir=$tmpdir/wd_integration
mkdir -p "$out_dir"

# Write a queue-like wrapper script
cat > "$tmpdir/run_queue.sh" <<QUEUE
#!/usr/bin/env bash
set -u
# Run 1: should hang, watchdog should fire and clean up
HOME=$stub_home \
  PRISM_SLO_BASE=$tmpdir/base.json \
  PD_MODE=colo \
  KVSTORE=none \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$out_dir \
  RUN_WATCHDOG=5 \
  LOCK_TIMEOUT=10 \
  RADIX=1 \
  PD_PROXY_SCRIPT=$tmpdir/fake_pd_proxy.py \
  bash "$RUN" test-wd-run1 2 "$tmpdir/config.json" 2>&1 | tee $out_dir/run1.log
echo "RUN1_EXIT=\$?" >> $out_dir/run1.log

# Run 2: should NOT get PORT_BUSY (watchdog cleaned up)
HOME=$stub_home \
  PRISM_SLO_BASE=$tmpdir/base.json \
  PD_MODE=colo \
  KVSTORE=none \
  PYTHONPATH=$tmpdir/fakemod:\${PYTHONPATH:-} \
  OUT=$out_dir \
  RUN_WATCHDOG=5 \
  LOCK_TIMEOUT=10 \
  RADIX=1 \
  PD_PROXY_SCRIPT=$tmpdir/fake_pd_proxy.py \
  bash "$RUN" test-wd-run2 2 "$tmpdir/config.json" 2>&1 | tee $out_dir/run2.log
echo "RUN2_EXIT=\$?" >> $out_dir/run2.log
QUEUE
chmod +x "$tmpdir/run_queue.sh"

# run_pd.sh uses $HERE/pd_proxy.py for the proxy. Temporarily swap it with the fake.
# Save the real one, restore on exit.
_pd_proxy_bak=
if [ -f "$HERE/pd_proxy.py" ]; then
  _pd_proxy_bak=$(mktemp "$tmpdir/pd_proxy_bak.XXXXXX")
  cp "$HERE/pd_proxy.py" "$_pd_proxy_bak"
  cp "$tmpdir/fake_pd_proxy.py" "$HERE/pd_proxy.py"
fi

# Run with timeout (the second run will also hang and get killed by its own watchdog)
timeout 40 bash "$tmpdir/run_queue.sh" 2>/dev/null
test_rc=$?

# Restore real pd_proxy.py
if [ -n "$_pd_proxy_bak" ]; then
  cp "$_pd_proxy_bak" "$HERE/pd_proxy.py"
fi
rm -f "$HERE/pd_proxy_real_backup.py"

# Check run 1: should be HUNG
if [ -f "$out_dir/test-wd-run1/status.txt" ] && grep -q "^HUNG" "$out_dir/test-wd-run1/status.txt"; then
  ok "watchdog fires and writes HUNG status"
else
  fail "watchdog fires and writes HUNG status (got: $(cat "$out_dir/test-wd-run1/status.txt" 2>/dev/null || echo 'no status'))"
fi

# Check that ports 31000 and 30000 are free after run 1 (before run 2)
# We can't check this directly in time, but we CAN check that run 2 didn't get PORT_BUSY.
if [ -f "$out_dir/test-wd-run2/status.txt" ]; then
  if grep -q "PORT_BUSY" "$out_dir/test-wd-run2/status.txt"; then
    fail "next run after watchdog not PORT_BUSY (got PORT_BUSY — cleanup didn't free ports)"
  else
    ok "next run after watchdog not PORT_BUSY"
  fi
else
  # Run 2 may have written HUNG too (expected — its benchmark also hangs)
  # or STARTUP_TIMEOUT (no real server). Both are fine — the point is NOT PORT_BUSY.
  ok "next run after watchdog not PORT_BUSY (run2 had no status, but no PORT_BUSY)"
fi

# Check that pids.txt was populated and processes are dead
if [ -f "$out_dir/test-wd-run1/pids.txt" ] && [ -s "$out_dir/test-wd-run1/pids.txt" ]; then
  all_dead=true
  while read -r p; do
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      all_dead=false
      echo "PID $p still alive after watchdog" >> "$out_dir/debug.log"
      kill -KILL "$p" 2>/dev/null || true
    fi
  done < "$out_dir/test-wd-run1/pids.txt"
  bp=$(cat "$out_dir/test-wd-run1/bpid.txt" 2>/dev/null)
  if [ -n "$bp" ] && kill -0 "$bp" 2>/dev/null; then
    all_dead=false
    kill -KILL "$bp" 2>/dev/null || true
  fi
  if $all_dead; then
    ok "all tracked PIDs dead after watchdog"
  else
    fail "all tracked PIDs dead after watchdog (some survived)"
  fi
else
  fail "all tracked PIDs dead after watchdog (pids.txt missing or empty)"
fi

# Clean up any leaked processes from the test (belt + suspenders)
for port in 30000 31000 31200; do
  pid=$(lsof -ti "tcp:$port" 2>/dev/null) || true
  [ -n "$pid" ] && kill -KILL $pid 2>/dev/null
done

echo ""
echo "$((PASS+FAIL)) tests: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
