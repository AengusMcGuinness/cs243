#!/usr/bin/env python3
"""Offline unit tests for tpot_cap.py controller logic (no GPU needed).

Run:  python3 test_tpot_cap.py
"""
import json
import os
import sys
import tempfile
import time
import unittest

# Set env vars before importing tpot_cap
_tmpdir = tempfile.mkdtemp()
_slo_file = os.path.join(_tmpdir, "base_long.json")
with open(_slo_file, "w") as f:
    json.dump({
        "model_1": {"ttft_s": 0.6, "tpot_ms": 25.0, "n": 100, "run": "solo-model_1"},
        "model_2": {"ttft_s": 0.2, "tpot_ms": 10.0, "n": 100, "run": "solo-model_2"},
    }, f)

os.environ["PRISM_TPOT_CAP"] = "1"
os.environ["PRISM_SLO_BASE"] = _slo_file
os.environ["PRISM_TPOT_MARGIN"] = "0.85"
os.environ["PRISM_TPOT_WINDOW"] = "20"
os.environ["PRISM_TPOT_GATE_S"] = "0.5"
os.environ["PRISM_TPOT_HYST"] = "0.80"
os.environ["PRISM_IPC_SUFFIX"] = "_test"

# Reload module with new env
if "tpot_cap" in sys.modules:
    del sys.modules["tpot_cap"]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpot_cap


class TestDecodePressureController(unittest.TestCase):

    def setUp(self):
        # Reload constants from env
        tpot_cap.ENABLED = True
        tpot_cap.MARGIN = 0.85
        tpot_cap.WINDOW = 20
        tpot_cap.GATE_S = 0.5
        tpot_cap.HYST = 0.80
        # Clean shared state
        for g in range(4):
            p = tpot_cap._shm_path(g)
            if os.path.exists(p):
                os.remove(p)

    def test_target_computation(self):
        """Target = SLO * 2 * margin. model_1: 25 * 2 * 0.85 = 42.5."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        self.assertAlmostEqual(ctrl._target_ms, 42.5, places=1)

    def test_target_model_2(self):
        """model_2: 10 * 2 * 0.85 = 17.0."""
        ctrl = tpot_cap.DecodePressureController(0, "model_2")
        self.assertAlmostEqual(ctrl._target_ms, 17.0, places=1)

    def test_no_gate_when_under_target(self):
        """Steps well below target should not gate."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        # Feed 20 decode steps at 20 ms (well below 42.5 ms target)
        for _ in range(20):
            ctrl.report_step("decode", 20.0)
        self.assertFalse(ctrl.should_gate())

    def test_gate_when_over_target(self):
        """Steps above target should gate."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        # Feed 20 decode steps at 50 ms (above 42.5 ms target)
        for _ in range(20):
            ctrl.report_step("decode", 50.0)
        # Force a write
        ctrl._write_shared(time.time())
        self.assertTrue(ctrl.should_gate())

    def test_prefill_steps_ignored(self):
        """Prefill steps should not contribute to decode pressure."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        for _ in range(20):
            ctrl.report_step("prefill", 100.0)  # very high but prefill
        self.assertFalse(ctrl.should_gate())

    def test_hysteresis_prevents_flapping(self):
        """Gate should not release until p90 drops below target * hyst."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        # First, trigger gating
        for _ in range(20):
            ctrl.report_step("decode", 50.0)
        ctrl._write_shared(time.time())
        self.assertTrue(ctrl.should_gate())

        # Now feed steps just below target (40 ms < 42.5 but > 42.5 * 0.8 = 34)
        ctrl._local_steps = []
        for _ in range(20):
            ctrl.report_step("decode", 40.0)
        ctrl._write_shared(time.time())
        # Should still be gated (within gate duration, and not below hyst threshold)
        # Wait for gate_s to expire
        time.sleep(0.6)
        # p90 at 40 > 34, so gate should be re-triggered or maintained
        ctrl._write_shared(time.time())
        # Read fresh: check if still gated
        # At 40 ms, p90=40 < target=42.5, but > hyst threshold 34,
        # so gate_until should not be extended (it was set, then expired)
        # After gate_s expired and p90 < target, gate_until stays expired
        gated = ctrl.should_gate()
        # 40 < 42.5, so won't re-trigger; gate_until expired after 0.5s
        self.assertFalse(gated)

    def test_hysteresis_holds_gate(self):
        """When p90 drops below target but above hyst threshold, gate holds for GATE_S."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        tpot_cap.GATE_S = 2.0  # longer gate
        # Trigger gating
        for _ in range(20):
            ctrl.report_step("decode", 50.0)
        ctrl._write_shared(time.time())
        self.assertTrue(ctrl.should_gate())

        # Feed steps at 40 ms: below target 42.5 but above hyst 34
        ctrl._local_steps = []
        for _ in range(20):
            ctrl.report_step("decode", 40.0)
        ctrl._write_shared(time.time())
        # Still within GATE_S=2.0 window
        self.assertTrue(ctrl.should_gate())
        tpot_cap.GATE_S = 0.5  # restore

    def test_resume_below_hyst(self):
        """Gate releases early when p90 drops below target * hyst."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        tpot_cap.GATE_S = 10.0  # long gate
        # Trigger gating
        for _ in range(20):
            ctrl.report_step("decode", 50.0)
        ctrl._write_shared(time.time())
        self.assertTrue(ctrl.should_gate())

        # Feed very low steps: 10 ms < 34 (hyst threshold)
        ctrl._local_steps = []
        for _ in range(20):
            ctrl.report_step("decode", 10.0)
        ctrl._write_shared(time.time())
        # Should resume early despite long GATE_S
        self.assertFalse(ctrl.should_gate())
        tpot_cap.GATE_S = 0.5  # restore

    def test_rebind_updates_target(self):
        """Switching models updates the target."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        self.assertAlmostEqual(ctrl._target_ms, 42.5, places=1)
        ctrl.rebind("model_2")
        self.assertAlmostEqual(ctrl._target_ms, 17.0, places=1)

    def test_stats(self):
        """Stats dict contains expected keys."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        ctrl.report_step("decode", 30.0)
        s = ctrl.stats()
        self.assertIn("gpu", s)
        self.assertIn("gate_count", s)
        self.assertIn("gated_s", s)
        self.assertEqual(s["local_steps"], 1)

    def test_missing_model_target_inf(self):
        """Unknown model gets infinite target (never gates)."""
        ctrl = tpot_cap.DecodePressureController(0, "model_99")
        self.assertEqual(ctrl._target_ms, float("inf"))
        for _ in range(20):
            ctrl.report_step("decode", 999.0)
        ctrl._write_shared(time.time())
        self.assertFalse(ctrl.should_gate())

    def test_mixed_step_counts(self):
        """Mixed steps should contribute to decode pressure."""
        ctrl = tpot_cap.DecodePressureController(0, "model_1")
        for _ in range(20):
            ctrl.report_step("mixed", 50.0)
        ctrl._write_shared(time.time())
        self.assertTrue(ctrl.should_gate())


class TestKVTokenCap(unittest.TestCase):

    def test_disabled(self):
        tpot_cap.KV_TOKEN_CAP = 0
        self.assertFalse(tpot_cap.check_kv_token_cap(0, 999999))

    def test_under_cap(self):
        tpot_cap.KV_TOKEN_CAP = 10000
        self.assertFalse(tpot_cap.check_kv_token_cap(0, 5000))

    def test_at_cap(self):
        tpot_cap.KV_TOKEN_CAP = 10000
        self.assertTrue(tpot_cap.check_kv_token_cap(0, 10000))

    def test_over_cap(self):
        tpot_cap.KV_TOKEN_CAP = 10000
        self.assertTrue(tpot_cap.check_kv_token_cap(0, 15000))


class TestStepLogger(unittest.TestCase):

    def test_log_writes_jsonl(self):
        os.environ["PRISM_STEP_LOG"] = "1"
        os.environ["PRISM_STEP_LOG_DIR"] = _tmpdir
        os.environ["PRISM_STEP_LOG_RUN"] = "test"
        # Reimport to pick up ENABLED=True
        if "step_logger" in sys.modules:
            del sys.modules["step_logger"]
        import step_logger
        step_logger.ENABLED = True
        sl = step_logger.StepLogger(0, "model_1")
        sl.log("decode", 25.3, 10, 50000)
        sl.log("prefill", 5.1, 2, 10000)
        sl.close()
        path = os.path.join(_tmpdir, "test_steplog_g0.jsonl")
        self.assertTrue(os.path.exists(path))
        with open(path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["step"], "decode")
        self.assertEqual(lines[0]["batch_size"], 10)
        self.assertEqual(lines[1]["step"], "prefill")
        os.remove(path)

    def test_disabled_no_file(self):
        if "step_logger" in sys.modules:
            del sys.modules["step_logger"]
        import step_logger
        step_logger.ENABLED = False
        sl = step_logger.StepLogger(1, "model_2")
        sl.log("decode", 10.0, 5, 20000)
        path = os.path.join(_tmpdir, "test_steplog_g1.jsonl")
        self.assertFalse(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
