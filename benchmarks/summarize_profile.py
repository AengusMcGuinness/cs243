#!/usr/bin/env python3
"""Summarize measured inclusive stage timings; never sum overlapping stages."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(root):
    groups = defaultdict(list)
    for path in Path(root).glob("stages-*.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            groups[row["stage"]].append(row)
    result = {}
    for stage, rows in sorted(groups.items()):
        durations = [r["duration_ns"] / 1e6 for r in rows]
        seconds = sum(durations) / 1000
        total_bytes = sum(r.get("bytes", 0) for r in rows)
        result[stage] = {"calls": len(rows), "sum_inclusive_ms": sum(durations),
                         "p50_ms": percentile(durations, .5), "p95_ms": percentile(durations, .95),
                         "bytes": total_bytes,
                         "MB_per_active_second": total_bytes / seconds / 1e6 if seconds else None,
                         "failures": sum(bool(r.get("failed")) for r in rows)}
    return {"timing_semantics": "inclusive spans; parent/child and CPU/CUDA durations overlap",
            "stages": result}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = summarize(args.directory)
    data = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(data)
    print(data)


if __name__ == "__main__":
    main()
