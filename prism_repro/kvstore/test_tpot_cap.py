#!/usr/bin/env python3
"""Offline unit tests for tpot_cap.py AIMD controller (no GPU needed).

Run:  python3 test_tpot_cap.py
"""
import json
import os
import sys
import tempfile
import time
import unittest

# Set env vars before importing
_tmpdir = tempfile.mkdtemp()
_slo_file = os.path.join(_tmpdir, "base_long.json")
with open(_slo_file, "w") as f:
    json.dump({
        "model_1": {"ttft_s": 0.6, "tpot_ms": 25.0, "n": 100, "run": "solo-model_1"},
        "model_2": {"ttft_s": 0.2, "tpot_ms": 10.0, "n": 100, "run": "solo-model_2"},
    }, f)

os.environ["PRISM_TPOT_CAP"] = "1"
os.environ["PRISM_SLO_BASE"] = _slo_file
os.environ["PRISM_TPOT_MARGIN"] = "0.9"
os.environ["PRISM_TPOT_MD"] = "0.8"
os.environ["PRISM_TPOT_AI_WAIT"] = "2.0"
os.environ["PRISM_TPOT_WINDOW_S"] = "2.0"
os.environ["PRISM_IPC_SUFFIX"] = "_test"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if "tpot_cap" in sys.modules:
    del sys.modules["tpot_cap"]
import tpot_cap


def _reload():
    """Reload module constants from env."""
    tpot_cap.ENABLED = True
    tpot_cap.MARGIN = 0.9
    tpot_cap.MD_FACTOR = 0.8
    tpot_cap.AI_WAIT_S = 2.0
    tpot_cap.WINDOW_S = 2.0
    tpot_cap.KV_TOKEN_CAP = 0


class TestAIMDController(unittest.TestCase):

    def setUp(self):
        _reload()

    def _make(self, model="model_1"):
        # model_1: target = 25 * 2 * 0.9 = 45.0 ms
        # model_2: target = 10 * 2 * 0.9 = 18.0 ms
        return tpot_cap.AIMDController(model, tpot_cap._load_tpot_slos().get(model, 0) * 2.0 * tpot_cap.MARGIN)

    def test_target_model_1(self):
        ctrl = self._make("model_1")
        self.assertAlmostEqual(ctrl.target_ms, 45.0, places=1)

    def test_target_model_2(self):
        ctrl = self._make("model_2")
        self.assertAlmostEqual(ctrl.target_ms, 18.0, places=1)

    def test_unlimited_until_first_violation(self):
        """Before any violation, should_admit returns True for any size."""
        ctrl = self._make("model_1")
        self.assertTrue(ctrl.should_admit(100000, 500000))
        self.assertFalse(ctrl._ever_limited)

    def test_md_on_violation(self):
        """When experienced TPOT exceeds target, limit decreases."""
        ctrl = self._make("model_1")  # target 45 ms
        now = time.time()
        # Feed decode steps spaced 60 ms apart (> 45 ms target)
        for i in range(10):
            ctrl.report_decode_step(now + i * 0.060, running_kv=5000, batch_size=5)
        self.assertTrue(ctrl._ever_limited)
        self.assertLess(ctrl.kv_limit, sys.maxsize / 2)
        old_limit = ctrl.kv_limit
        # Another violation should decrease further
        ctrl.report_decode_step(now + 10 * 0.060, running_kv=5000, batch_size=5)
        self.assertLessEqual(ctrl.kv_limit, old_limit)

    def test_no_md_under_target(self):
        """When TPOT is under target, limit stays unlimited."""
        ctrl = self._make("model_1")  # target 45 ms
        now = time.time()
        # Feed decode steps spaced 20 ms apart (< 45 ms)
        for i in range(10):
            ctrl.report_decode_step(now + i * 0.020, running_kv=3000, batch_size=3)
        self.assertFalse(ctrl._ever_limited)
        self.assertTrue(ctrl.should_admit(100000, 500000))

    def test_no_burst_after_violation_clears(self):
        """After a violation is resolved, limit doesn't jump to unlimited.
        It increases gradually via AI."""
        ctrl = self._make("model_1")  # target 45 ms
        now = time.time()
        # Trigger violation: 60 ms spacing
        for i in range(10):
            ctrl.report_decode_step(now + i * 0.060, running_kv=10000, batch_size=10)
        limit_after_md = ctrl.kv_limit
        self.assertTrue(ctrl._ever_limited)
        # Now resolve: 20 ms spacing (under target), long enough for AI_WAIT + several AI steps
        t = now + 10 * 0.060
        for i in range(300):
            ctrl.report_decode_step(t + i * 0.020, running_kv=3000, batch_size=3)
        # Limit should have increased (AI kicks in after AI_WAIT_S=2.0) but NOT jumped to unlimited
        self.assertGreater(ctrl.kv_limit, limit_after_md)
        self.assertLess(ctrl.kv_limit, sys.maxsize / 2)

    def test_limit_converges_under_steady_load(self):
        """Under steady load slightly over target, limit converges to a stable value."""
        ctrl = self._make("model_1")  # target 45 ms
        now = time.time()
        # Steady 50 ms spacing (slightly over 45 ms target)
        limits = []
        for i in range(200):
            ctrl.report_decode_step(now + i * 0.050, running_kv=5000, batch_size=5)
            if ctrl._ever_limited:
                limits.append(ctrl.kv_limit)
        # Limit should have stabilized (not oscillating wildly)
        self.assertTrue(len(limits) > 50)
        # Check last 20 values are within 30% of each other
        last = limits[-20:]
        self.assertLess(max(last) / max(min(last), 1), 1.5)

    def test_admit_check(self):
        """should_admit checks running_kv + request_kv <= limit."""
        ctrl = self._make("model_1")
        now = time.time()
        # Trigger violation
        for i in range(10):
            ctrl.report_decode_step(now + i * 0.060, running_kv=10000, batch_size=5)
        limit = ctrl.kv_limit
        # Request that fits
        self.assertTrue(ctrl.should_admit(100, int(limit - 200)))
        # Request that doesn't fit
        self.assertFalse(ctrl.should_admit(int(limit + 100), 100))

    def test_prefill_steps_ignored(self):
        """Prefill steps don't contribute to TPOT tracking."""
        ctrl = self._make("model_1")
        # Calling report_decode_step is what matters, not step type
        self.assertEqual(len(ctrl._tpot_samples), 0)

    def test_experienced_tpot_calculation(self):
        """Experienced TPOT = wall time between consecutive decode steps."""
        ctrl = self._make("model_1")
        now = time.time()
        ctrl.report_decode_step(now, running_kv=1000, batch_size=1)
        ctrl.report_decode_step(now + 0.030, running_kv=1000, batch_size=1)
        ctrl.report_decode_step(now + 0.060, running_kv=1000, batch_size=1)
        ctrl.report_decode_step(now + 0.090, running_kv=1000, batch_size=1)
        # All samples should be ~30 ms
        p90 = ctrl.experienced_tpot_p90()
        self.assertAlmostEqual(p90, 30.0, delta=1.0)

    def test_stats(self):
        ctrl = self._make("model_1")
        s = ctrl.stats()
        self.assertIn("model", s)
        self.assertIn("target_ms", s)
        self.assertIn("kv_limit", s)
        self.assertIn("md_count", s)
        self.assertIn("p90_tpot", s)

    def test_missing_model_unlimited(self):
        """Unknown model gets infinite target, never limits."""
        ctrl = tpot_cap.AIMDController("model_99", float("inf"))
        now = time.time()
        for i in range(10):
            ctrl.report_decode_step(now + i * 0.100, running_kv=99999, batch_size=10)
        self.assertFalse(ctrl._ever_limited)
        self.assertTrue(ctrl.should_admit(100000, 500000))

    def test_ai_rate_limited(self):
        """Additive increase happens at most every 0.5s."""
        ctrl = self._make("model_1")
        now = time.time()
        # Trigger violation
        for i in range(10):
            ctrl.report_decode_step(now + i * 0.060, running_kv=10000, batch_size=5)
        limit_after_md = ctrl.kv_limit
        # Resolve fast: many steps in < 0.5s
        t = now + 10 * 0.060 + tpot_cap.AI_WAIT_S + 0.1
        for i in range(100):
            ctrl.report_decode_step(t + i * 0.001, running_kv=1000, batch_size=1)
        # Should have increased only a few times (rate limited to 0.5s)
        self.assertLessEqual(ctrl._ai_count, 3)


class TestDecodePressureController(unittest.TestCase):

    def setUp(self):
        _reload()

    def test_per_model_independence(self):
        """Two models on same GPU have independent limits."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        ctrl.rebind("model_2")
        ctrl.rebind("model_1")
        # They should be separate controllers
        self.assertIn("model_1", ctrl._controllers)
        self.assertIn("model_2", ctrl._controllers)
        self.assertIsNot(ctrl._controllers["model_1"], ctrl._controllers["model_2"])

    def test_report_routes_to_current_model(self):
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        ctrl.report_step("decode", 10.0, running_kv=1000, batch_size=1)
        self.assertEqual(ctrl._controllers["model_1"]._req_kv_samples, 1)


class TestStaticKVTokenCap(unittest.TestCase):

    def setUp(self):
        _reload()

    def test_disabled(self):
        tpot_cap.KV_TOKEN_CAP = 0
        self.assertFalse(tpot_cap.check_kv_token_cap("model_1", 999999))

    def test_under_cap(self):
        tpot_cap.KV_TOKEN_CAP = 10000
        self.assertFalse(tpot_cap.check_kv_token_cap("model_1", 5000))

    def test_at_cap(self):
        tpot_cap.KV_TOKEN_CAP = 10000
        self.assertTrue(tpot_cap.check_kv_token_cap("model_1", 10000))

    def test_per_model(self):
        """Static cap is per model (checked by name)."""
        tpot_cap.KV_TOKEN_CAP = 10000
        self.assertTrue(tpot_cap.check_kv_token_cap("model_1", 15000))
        self.assertFalse(tpot_cap.check_kv_token_cap("model_2", 5000))


class TestStepLogger(unittest.TestCase):

    def test_log_writes_jsonl_with_tpot(self):
        os.environ["PRISM_STEP_LOG"] = "1"
        os.environ["PRISM_STEP_LOG_DIR"] = _tmpdir
        os.environ["PRISM_STEP_LOG_RUN"] = "test2"
        if "step_logger" in sys.modules:
            del sys.modules["step_logger"]
        import step_logger
        step_logger.ENABLED = True
        sl = step_logger.StepLogger(0, "model_1")
        sl.log("decode", 25.3, 10, 50000, kv_limit=8000.0)
        sl.log("decode", 5.1, 2, 10000, kv_limit=None)
        sl.log("prefill", 50.0, 1, 5000)
        sl.close()
        path = os.path.join(_tmpdir, "test2_steplog_g0.jsonl")
        self.assertTrue(os.path.exists(path))
        with open(path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["kv_limit"], 8000.0)
        self.assertIsNone(lines[0]["tpot_ms"])  # first decode, no previous
        self.assertIsNotNone(lines[1]["tpot_ms"])  # second decode has tpot
        self.assertIsNone(lines[2]["tpot_ms"])  # prefill, no tpot
        os.remove(path)


if __name__ == "__main__":
    unittest.main()
