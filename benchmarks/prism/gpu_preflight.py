"""Validate every new architecture, static/elastic parity, and prefill estimates.

Measured serial, dedicated-GPU TTFT supplies a conservative prefill service-rate
estimate (includes framework/transport overhead). It is not an SLO calibration
or a kernel-only chunked-prefill benchmark. Preserve the raw request evidence.
"""

import argparse
import asyncio
import json
import statistics
from pathlib import Path

from benchmarks.prism.configure import command
from benchmarks.prism.controlled import configuration, write_runtime_spec
from benchmarks.prism.metrics import parity
from benchmarks.prism.replay import materialize, replay
from benchmarks.prism.runtime import server
from benchmarks.prism.slos import reference_slos


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    configs, plan = configuration()
    slos = reference_slos(8)
    rates = {}
    checks = []
    for name in ("model_1", "model_2", "model_3"):
        base = next(c for c in configs if c["model_name"] == name)
        rows = [{"id": f"{name}-{i}", "model": name, "prompt": "Hello ",
                 "input_tokens": (128, 512, 1024)[i % 3], "output_tokens": 16,
                 "offset_s": i * 4} for i in range(12)]
        results = {}
        for mode in ("static", "elastic"):
            out = output / f"{name}-{mode}"
            out.mkdir()
            config = [{**base, "init_placements": [{"gpu_ids": [0], "on": True,
                                                     "max_memory_pool_size": 4}]}]
            path = out / "models.json"
            path.write_text(json.dumps(config, indent=2) + "\n")
            spec = out / "controlled-spec.json"
            write_runtime_spec(spec, plan, slos, mode)
            env = {"PRISM_CONTROLLED_SPEC": str(spec.resolve()),
                   "PRISM_MEMORY_LEDGER": str((out / "memory-ledger").resolve()),
                   "PRISM_BENCH_EVENT_FILE": str((out / "events.jsonl").resolve())}
            tokens = materialize(rows, config)
            with server(command(path.resolve(), 1, mode), out, env=env):
                asyncio.run(replay(tokens, "http://127.0.0.1:30000", slos, out / "requests.jsonl", 1, duration=48))
            measured = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
            if len(measured) != len(rows) or not all(r["ok"] for r in measured):
                raise RuntimeError(f"Incomplete architecture preflight: {name}/{mode}")
            if any(r["client_lag_s"] > .05 for r in measured):
                raise RuntimeError("Dedicated prefill profile contaminated by client overload")
            results[mode] = measured
        check = {"model": name, **parity(results["static"], results["elastic"])}
        checks.append(check)
        if not check["passed"] or check["common_success_coverage"] != 1:
            raise RuntimeError(f"Static/elastic output parity failed: {check}")
        input_lengths = {r["id"]: r["input_tokens"] for r in rows}
        speed = statistics.median(input_lengths[r["id"]] / r["ttft_s"] for r in results["static"])
        repo = next(s["proposed_repo"] for s in plan["slots"] if s["slot"] == name)
        rates.update({s["slot"]: speed for s in plan["slots"] if s["proposed_repo"] == repo})
    record = {"status": "measured_dedicated_prefill", "tokens_per_s": rates,
              "estimate": "median prompt_tokens / serial dedicated HTTP TTFT; includes transport/framework overhead",
              "slo_policy": "Unchanged authors' per-slot targets; no recalibration", "parity": checks}
    (output / "prefill-profile.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
