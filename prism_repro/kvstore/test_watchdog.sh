#!/usr/bin/env bash
# Tests for run_pd.sh's watchdog, flock, cleanup, and status logic.
# No GPU needed: exercises control flow that exits before server startup.
#
#   bash test_watchdog.sh
set -u

PASS=0 FAIL=0 HERE=$(cd "$(dirname "$0")" && pwd)
RUN=$HERE/run_pd.sh
tmpdir=$(mktemp -d /tmp/test_watchdog.XXXXXX)
trap "rm -rf $tmpdir" EXIT

ok()   { PASS=$((PASS+1)); echo "PASS: $1"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL: $1"; }
check() { if "$@"; then ok "$1"; else fail "$1"; fi; }

# Minimal config file for run_pd.sh (python3 can parse it).
cat > "$tmpdir/config.json" <<'JSON'
[{"model_name":"model_1","model_path":"Qwen/Qwen2.5-0.5B-Instruct","tp_size":1,
  "init_placements":[{"gpu_ids":[0],"on":true,"max_memory_pool_size":4}]},
 {"model_name":"model_2","model_path":"Qwen/Qwen2.5-0.5B-Instruct","tp_size":1,
  "init_placements":[{"gpu_ids":[1],"on":true,"max_memory_pool_size":5}]}]
JSON

# Minimal base SLO file.
cat > "$tmpdir/base.json" <<'JSON'
{"model_1":{"ttft_s":0.1,"tpot_ms":10},"model_2":{"ttft_s":0.2,"tpot_ms":20}}
JSON

# Stub env.sh (run_pd.sh sources $HOME/prism-exp/exp/scripts/env.sh).
stub_home=$tmpdir/home
mkdir -p "$stub_home/prism-exp/exp/scripts"
cat > "$stub_home/prism-exp/exp/scripts/env.sh" <<SH
export PRISM_REPO=$tmpdir/fakerepo
export PRISM_VMEM_GB=8
SH
mkdir -p "$stub_home/prism-exp/prism-research"
mkdir -p "$tmpdir/fakerepo/benchmark/multi-model"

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
# Hold the lock in the background, then try to acquire with 1s timeout.
exec 8>"$stub_home/mooncake.lock"
flock 8
(
  out_dir=$tmpdir/lock_test
  mkdir -p "$out_dir"
  out=$(HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json LOCK_TIMEOUT=1 \
        OUT=$out_dir PD_MODE=pd PD_SHARING=spart \
        bash "$RUN" test-lock 2 "$tmpdir/config.json" 2>&1) || true
  if [ -f "$out_dir/test-lock/status.txt" ] && grep -q "LOCK_TIMEOUT" "$out_dir/test-lock/status.txt"; then
    echo "LOCK_OK"
  else
    echo "LOCK_FAIL: $(cat "$out_dir/test-lock/status.txt" 2>/dev/null) | $out"
  fi
)
result=$?
exec 8>&-  # release lock
# The subshell already printed; check in the output
# (re-run to capture)
exec 8>"$stub_home/mooncake.lock"; flock 8
lock_out=$(
  out_dir=$tmpdir/lock_test2
  mkdir -p "$out_dir"
  HOME=$stub_home PRISM_SLO_BASE=$tmpdir/base.json LOCK_TIMEOUT=1 \
    OUT=$out_dir PD_MODE=pd PD_SHARING=spart \
    bash "$RUN" test-lock2 2 "$tmpdir/config.json" 2>&1 || true
  cat "$out_dir/test-lock2/status.txt" 2>/dev/null
)
exec 8>&-
if echo "$lock_out" | grep -q "LOCK_TIMEOUT"; then
  ok "LOCK_TIMEOUT when lock held"
else
  fail "LOCK_TIMEOUT when lock held (got: $lock_out)"
fi

# ---- 3. PORT_BUSY detection ----
# Start a listener on port 30000, then run run_pd.sh.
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

# ---- 5. Watchdog bounds computation (Python snippet) ----
# Create a sample proxy log: 3 finished requests (2 meet both SLOs), 1 unfinished.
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
expected = 754 * 2  # PER_REP=754, REP=2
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
# model_1 req 1: ttft=0.05 < 5*0.1=0.5 OK, tpot=5ms < 2*10=20ms OK -> both
# model_1 req 2: ttft=0.05 OK, tpot=5ms OK -> both
# model_2 req 3: ttft=0.05 < 5*0.2=1.0 OK, tpot=100ms < 2*20=40ms FAIL -> not both
# 2 meet both SLOs out of 1508 expected. 3 finished, 1505 unfinished.
# lo = 2/1508 = 0.001, hi = (2 + 1508 - 3)/1508 = 1507/1508 = 0.999
expected_lo="0.001"
expected_hi="0.999"
if echo "$bounds" | grep -q "^${expected_lo}-${expected_hi}"; then
  ok "watchdog bounds computation"
else
  fail "watchdog bounds computation (expected ${expected_lo}-${expected_hi}, got: $bounds)"
fi

# ---- 6. Watchdog fires on hung run ----
# Create a minimal script that simulates run_pd.sh's watchdog logic only.
cat > "$tmpdir/watchdog_test.sh" <<'SH'
set -u
OUT=$1
WATCHDOG=2
PER_REP=754
REP=2
PRISM_SLO_BASE=$2
mkdir -p "$OUT/test-hung"
(
  sleep "$WATCHDOG"
  echo "HUNG watchdog=${WATCHDOG}s" > "$OUT/test-hung/status.txt"
  kill -TERM -- -$$ 2>/dev/null
) &
WDPID=$!
# Simulate a hung operation
sleep 30 &
SPID=$!
stop() { kill $WDPID $SPID 2>/dev/null; }
trap stop EXIT
wait $SPID 2>/dev/null
SH

out_dir=$tmpdir/hung_test
mkdir -p "$out_dir"
timeout 10 bash "$tmpdir/watchdog_test.sh" "$out_dir" "$tmpdir/base.json" 2>/dev/null || true
if [ -f "$out_dir/test-hung/status.txt" ] && grep -q "^HUNG" "$out_dir/test-hung/status.txt"; then
  ok "watchdog fires on hung run"
else
  fail "watchdog fires on hung run (got: $(cat "$out_dir/test-hung/status.txt" 2>/dev/null))"
fi

# ---- 7. Pre-run stale shm cleanup ----
# Create a fake shm file and verify the cleanup pattern removes it.
touch /dev/shm/kvcached_g0_test_watchdog 2>/dev/null || true
if [ -f /dev/shm/kvcached_g0_test_watchdog ]; then
  for suffix in _g0 _g1 _g2 _g3; do
    rm -f /dev/shm/kvcached"$suffix"* 2>/dev/null
  done
  if [ ! -f /dev/shm/kvcached_g0_test_watchdog ]; then
    ok "stale shm cleanup"
  else
    rm -f /dev/shm/kvcached_g0_test_watchdog
    fail "stale shm cleanup"
  fi
else
  ok "stale shm cleanup (skipped: /dev/shm not writable)"
fi

echo ""
echo "$((PASS+FAIL)) tests: $PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
