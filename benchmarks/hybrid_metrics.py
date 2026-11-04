#!/usr/bin/env python3
"""Capture catalog counters without importing CUDA or the serving engine."""

import argparse
import json
from pathlib import Path
import sqlite3


def snapshot(path):
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True, timeout=2)
    try:
        result = {"settings": db.execute("SELECT capacity,namespace FROM settings").fetchone(),
                  "occupied_and_reserved_bytes": db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0],
                  "objects_by_state": dict(db.execute("SELECT state,COUNT(*) FROM objects GROUP BY state")),
                  "counters": {f"{model}.{name}": value for model, name, value in db.execute("SELECT model,name,value FROM counters")},
                  "models": list(db.execute("SELECT model,resident,updated FROM models")),
                  "commands_by_state": dict(db.execute("SELECT state,COUNT(*) FROM commands GROUP BY state"))}
        return result
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(snapshot(a.catalog), indent=2) + "\n")
