#!/usr/bin/env python3
"""Sample benchmark process-tree RAM and whole-GPU memory on a prepared host."""

import argparse
import json
from pathlib import Path
import subprocess
import time


def process_tree(roots, proc=Path("/proc")):
    processes = {}
    for directory in proc.iterdir():
        if not directory.name.isdigit():
            continue
        try:
            # comm can contain spaces and parentheses. Fields after its final
            # ')' begin with state, parent PID, and process group ID.
            fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            processes[int(directory.name)] = (int(fields[1]), int(fields[2]))
        except (OSError, ValueError, IndexError):
            continue
    selected = set(roots)
    while True:
        children = {pid for pid, (parent, group) in processes.items()
                    if parent in selected or group in roots}
        expanded = selected | children
        if expanded == selected:
            return selected & processes.keys()
        selected = expanded


def ram_sample(pids, proc=Path("/proc")):
    rss = pss = 0
    missing = []
    for pid in pids:
        try:
            fields = {}
            for line in (proc / str(pid) / "smaps_rollup").read_text().splitlines():
                if line.startswith(("Rss:", "Pss:")):
                    key, value, _ = line.split()
                    fields[key[:-1]] = int(value)
            rss += fields["Rss"]
            pss += fields["Pss"]
        except (OSError, KeyError, ValueError):
            missing.append(pid)
    return {"rss_kib": rss, "pss_kib": pss if not missing else None,
            "unreadable_pids": sorted(missing), "pids": sorted(pids)}


def sample(roots):
    result = {"unix_s": time.time(), **ram_sample(process_tree(set(roots)))}
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        result["gpus"] = [{"index": int(index), "name": name.strip(),
                           "used_mib": int(used), "total_mib": int(total)}
                          for line in output.splitlines()
                          for index, name, used, total in [line.split(",")]]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result["gpu_error"] = str(error)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--interval", type=float, default=1)
    args = p.parse_args()
    if args.interval <= 0:
        p.error("interval must be positive")
    with args.output.open("x", buffering=1) as destination:
        while process_tree(set(args.roots)):
            destination.write(json.dumps(sample(args.roots)) + "\n")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
