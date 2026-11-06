#!/usr/bin/env python3
"""Prepare small immutable plans; use the exact same plan in every policy mode."""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.trace_workload import burstgpt_plan, mooncake_plan, write_plan


def pairs(values):
    result = {}
    for value in values:
        key, sep, item = value.partition("=")
        if not sep or not key or not item or key in result:
            raise ValueError("expected distinct NAME=VALUE arguments")
        result[key] = item
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["mooncake", "burstgpt"])
    p.add_argument("--source", action="append", required=True,
                   help="Mooncake NAME=PATH per stream; BurstGPT CSV=PATH")
    p.add_argument("--model-map", action="append", required=True,
                   help="SOURCE_NAME=PROXY_ALIAS (e.g. conversation=llama)")
    p.add_argument("--starts", type=float, nargs="+", required=True)
    p.add_argument("--duration-s", type=float, required=True)
    p.add_argument("--time-scale", type=float, default=1)
    p.add_argument("--input-cap", type=int)
    p.add_argument("--output-cap", type=int)
    p.add_argument("--sample-modulus", type=int, default=1)
    p.add_argument("--seed", type=int, default=243)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sources, mapping = pairs(a.source), pairs(a.model_map)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for trial, start in enumerate(a.starts, 1):
        kw = dict(start_s=start, duration_s=a.duration_s, time_scale=a.time_scale,
                  seed=a.seed, input_cap=a.input_cap, output_cap=a.output_cap)
        if a.kind == "mooncake":
            plan = mooncake_plan(sources, mapping, sample_modulus=a.sample_modulus, **kw)
        else:
            if set(sources) != {"CSV"} or a.sample_modulus != 1:
                p.error("BurstGPT requires --source CSV=PATH and sample modulus 1")
            plan = burstgpt_plan(sources["CSV"], mapping, **kw)
        output = a.output / f"window{trial}.json"
        write_plan(output, plan)
        rows.append({"plan": output.name, "sha256": plan["sha256"],
                     "start_s": start, "statistics": plan["statistics"]})
    (a.output / "selection.json").write_text(json.dumps({"args": vars(a) | {"output": str(a.output)},
                                                         "plans": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
