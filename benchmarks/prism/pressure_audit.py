"""Report observed controlled-run KVPR, not an offered-output-token proxy."""

import argparse
import collections
import json
from pathlib import Path


def samples(events, spec, window=60, interval=10):
    events = sorted(events, key=lambda e: e["wall_s"])
    tokens = [e for e in events if e["kind"] == "paper_tokens"]
    if not tokens:
        raise ValueError("No observed token telemetry")
    first, last = tokens[0]["wall_s"], tokens[-1]["wall_s"]
    residents, history, output = {}, collections.deque(), []
    cursor, now = 0, first
    while now <= last + interval:
        while cursor < len(events) and events[cursor]["wall_s"] <= now:
            event = events[cursor]
            if event["kind"] == "controlled_residency":
                residents[f"{event['pid']}:{event['model']}"] = event
            elif event["kind"] == "controlled_release":
                residents.pop(event["owner"], None)
            elif event["kind"] == "paper_tokens":
                history.append(event)
            cursor += 1
        while history and history[0]["wall_s"] <= now - window:
            history.popleft()
        counts = collections.Counter()
        for event in history:
            counts[event["model"]] += event["input_tokens"] + event["decode_tokens"]
        for gpu in sorted({e["gpu"] for e in residents.values()}):
            weights = sum(e["weight_charge_bytes"] for e in residents.values() if e["gpu"] == gpu)
            shared = spec["capacity_bytes"] - weights
            current_models = {e["model"] for e in residents.values() if e["gpu"] == gpu}
            rates = {m: counts[m] / window for m in sorted(current_models)}
            numerator = sum(rate * spec["slots"][model]["scaled_kv_bytes_per_token"] /
                            spec["slots"][model]["tpot_s"] for model, rate in rates.items())
            output.append({"wall_s": now, "gpu": gpu, "window_s": window,
                           "observed_tokens_per_s": rates, "resident_weight_charge_bytes": weights,
                           "shared_kv_capacity_bytes": shared, "kvpr": numerator / shared if shared > 0 else None,
                           "capacity_basis": "enforced logical model-plus-KV budget; excludes runtime overhead"})
        now += interval
    return output


def audit(root):
    cases = []
    for path in sorted(Path(root).rglob("case.json")):
        spec_path = path.with_name("controlled-spec.json")
        if not spec_path.exists() or not path.with_name("summary.json").exists():
            continue
        spec = json.loads(spec_path.read_text())
        events = [json.loads(line) for line in path.with_name("events.jsonl").read_text().splitlines()]
        cases.append({"case": json.loads(path.read_text())["name"], "samples": samples(events, spec),
                      "source": str(path.with_name("events.jsonl").resolve())})
    if not cases:
        raise ValueError("No completed controlled GPU runs")
    return {"cases": cases, "original_observed_kvpr_match_established": False,
            "reason": "Original observed token rates/resident sets and usable reference capacity are unavailable",
            "warning": "Measured L4 KVPR alone does not establish the paper's compute, concurrency or latency regime"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.root), indent=2) + "\n")
