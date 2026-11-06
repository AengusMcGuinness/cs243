#!/usr/bin/env python3
"""Capture catalog counters without importing CUDA or the serving engine."""

import argparse
import json
from pathlib import Path
import sqlite3
import time


def snapshot(path):
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=2)
    try:
        db.execute("BEGIN")
        result = {"settings": db.execute("SELECT capacity,namespace FROM settings").fetchone(),
                  "occupied_and_reserved_bytes": db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0],
                  "objects_by_state": dict(db.execute("SELECT state,COUNT(*) FROM objects GROUP BY state")),
                  "counters": {f"{model}.{name}": value for model, name, value in db.execute("SELECT model,name,value FROM counters")},
                  "models": list(db.execute("SELECT model,resident,updated FROM models")),
                  "commands_by_state": dict(db.execute("SELECT state,COUNT(*) FROM commands GROUP BY state"))}
        result["active_read_pins"] = db.execute("SELECT COALESCE(SUM(readers),0) FROM objects").fetchone()[0]
        result["objects_by_owner"] = list(db.execute(
            "SELECT owner,state,COUNT(*),SUM(size) FROM objects GROUP BY owner,state"))
        if "model_floor_bytes" in {row[1] for row in db.execute("PRAGMA table_info(settings)")}:
            result["model_store_floor_bytes"] = db.execute("SELECT model_floor_bytes FROM settings").fetchone()[0]
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='native_samples'").fetchone():
            result["native_samples"] = {model: {"updated": updated, **json.loads(raw)}
                                        for model, updated, raw in db.execute(
                                            "SELECT model,updated,snapshot FROM native_samples")}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='budget_audit'").fetchone():
            cursor = db.execute("SELECT * FROM budget_audit")
            result["budget_audit"] = [dict(zip([c[0] for c in cursor.description], row)) for row in cursor]
            result["growth_leases"] = list(db.execute("SELECT * FROM growth_leases"))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prefix_manifests'").fetchone():
            ready = {row[0] for row in db.execute("SELECT key FROM objects WHERE state='ready'")}
            result["prefix_survival"] = []
            for owner, prompt, tokens, block_size, raw in db.execute("SELECT * FROM prefix_manifests"):
                keys = json.loads(raw)
                contiguous = 0
                for key in keys:
                    if key not in ready:
                        break
                    contiguous += 1
                result["prefix_survival"].append({"model": owner, "prompt_digest": prompt,
                    "prompt_tokens": tokens, "block_size": block_size, "expected_blocks": len(keys),
                    "store_ready_blocks": sum(key in ready for key in keys),
                    "store_contiguous_prefix_blocks": contiguous})
        return result
    finally:
        db.close()


def wait_until_idle(path, timeout_s, stable_s=.5):
    deadline = time.monotonic() + timeout_s
    idle_since = None
    while True:
        result = snapshot(path)
        staged = sum(value for name, value in result["counters"].items()
                     if name.endswith(".staging_bytes"))
        busy = (staged > 0 or result["objects_by_state"].get("pending", 0) > 0
                or result.get("active_read_pins", 0) > 0
                or result.get("commands_by_state", {}).get("pending", 0) > 0
                or bool(result.get("growth_leases")))
        now = time.monotonic()
        if busy:
            idle_since = None
        elif idle_since is None:
            idle_since = now
        if idle_since is not None and now - idle_since >= stable_s:
            return result
        if now >= deadline:
            raise TimeoutError("adapter writes did not drain before final metrics")
        time.sleep(min(.1, deadline - now))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog")
    p.add_argument("output", type=Path)
    p.add_argument("--wait-idle", type=float, default=0, metavar="SECONDS")
    a = p.parse_args()
    result = wait_until_idle(a.catalog, a.wait_idle) if a.wait_idle > 0 else snapshot(a.catalog)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
