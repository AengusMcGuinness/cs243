#!/usr/bin/env python3
"""Verify rsynced model snapshots; optionally hash their complete contents."""

import argparse
import json
from pathlib import Path

from prepare_hybrid import fingerprint, validate_snapshot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshots", nargs="+", type=Path)
    p.add_argument("--fingerprint", action="store_true")
    args = p.parse_args()
    for root in args.snapshots:
        result = {"path": str(root.resolve()), **validate_snapshot(root)}
        if args.fingerprint:
            result["sha256"] = fingerprint(root)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
