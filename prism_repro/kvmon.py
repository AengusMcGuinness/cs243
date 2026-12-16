#!/usr/bin/env python3
"""Sample each engine's KV-cache memory once per second (Prism Fig. 6 style).

With kvcached, each engine publishes a shared-memory segment (named by
KVCACHED_IPC_NAME); `charged_bytes` is the physical KV memory it holds. Without
kvcached (static partition) the KV pool is fixed, so we record per-process GPU
memory from nvidia-smi instead, which is also logged in kvcached mode.

Usage: kvmon.py --names m1,m2 --out memory.jsonl   (runs until killed)
"""
import argparse
import json
import subprocess
import time


def kvcached_bytes(names):
    try:
        from kvcached.cli.utils import get_segment_control
    except Exception:
        return {}
    out = {}
    for name in names:
        try:
            state = get_segment_control(name, observe=False)
            out[name] = {"charged_bytes": sum(g["charged_bytes"] for g in state["gpus"]),
                         "limit_bytes": sum(g["effective_limit_bytes"] for g in state["gpus"])}
        except Exception as exc:
            out[name] = {"error": str(exc)[:120]}
    return out


def gpu_processes():
    try:
        text = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout
        return {int(pid): int(mib) for pid, mib in (l.split(",") for l in text.strip().splitlines() if l)}
    except Exception:
        return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--interval", type=float, default=1.0)
    args = p.parse_args()
    names = args.names.split(",")
    with open(args.out, "a") as f:
        while True:
            f.write(json.dumps({"t": time.time(), "kvcached": kvcached_bytes(names),
                                "gpu_mib_by_pid": gpu_processes()}) + "\n")
            f.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
