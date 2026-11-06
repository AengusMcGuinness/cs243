#!/usr/bin/env python3
"""Remove/corrupt acknowledged native objects between pressure-probe passes.

The catalog deliberately continues to advertise these objects. The serving
engine must detect failed loads and recompute, preserving every output hash.
Use only with a private benchmark namespace and no active client requests.
"""

import argparse
import json
from pathlib import Path
import socket
import sqlite3

from mooncake.store import MooncakeDistributedStore

from hybrid_metrics import wait_until_idle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["missing", "corrupt"], required=True)
    args = parser.parse_args()
    config = json.loads((args.run_dir / "hybrid-config.json").read_text())
    wait_until_idle(config["catalog"], 30)
    with sqlite3.connect(config["catalog"], timeout=5) as db:
        if db.execute("SELECT COALESCE(SUM(readers),0) FROM objects").fetchone()[0]:
            raise RuntimeError("cannot inject while native readers hold catalog pins")
        keys = [row[0] for row in db.execute("SELECT key FROM objects WHERE state='ready'")]
    if not keys:
        raise RuntimeError("no acknowledged objects to fault; this probe is not valid")
    mc = config["mooncake"]
    store = MooncakeDistributedStore()
    status = store.setup(socket.gethostbyname(socket.gethostname()), mc["metadata_server"],
                         0, 16 << 20, "tcp", "", mc["master_server_address"])
    if status != 0:
        raise RuntimeError(f"fault injector Store setup failed: {status}")
    changed = 0
    try:
        for key in keys:
            value = store.get(key) if args.mode == "corrupt" else None
            status = store.remove(key, force=True)
            if status != 0:
                raise RuntimeError(f"fault injector remove failed: {status}")
            if args.mode == "corrupt":
                if not isinstance(value, bytes) or not value:
                    raise RuntimeError("fault injector could not read an acknowledged object")
                status = store.put(key, value[:-1] + bytes([value[-1] ^ 1]))
                if status != 0:
                    raise RuntimeError(f"fault injector corrupt PUT failed: {status}")
            changed += 1
    finally:
        store.close()
    result = {"mode": args.mode, "native_objects_changed": changed,
              "catalog_entries_left_ready": True, "scope": "correctness fault injection"}
    (args.run_dir / "failure_injection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
