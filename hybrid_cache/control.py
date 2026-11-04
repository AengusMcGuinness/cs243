"""Shared-host page plans; each engine executes commands on its scheduler thread."""

from dataclasses import asdict
import json
import time

from .core import Candidate, Catalog, choose


class Control:
    def __init__(self, catalog: Catalog, gpu_bytes: int, policy: str, floor_bytes: int = 0):
        if gpu_bytes <= 0 or policy not in {"independent", "joint"} or floor_bytes < 0:
            raise ValueError("invalid GPU budget, policy, or model floor")
        self.catalog, self.gpu_bytes, self.policy, self.floor_bytes = catalog, gpu_bytes, policy, floor_bytes
        with catalog.transaction() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS control_settings (id INTEGER PRIMARY KEY,
                    gpu_bytes INTEGER, policy TEXT, floor_bytes INTEGER);
                CREATE TABLE IF NOT EXISTS models (model TEXT PRIMARY KEY, resident INTEGER,
                    updated REAL, pages TEXT);
                CREATE TABLE IF NOT EXISTS commands (id INTEGER PRIMARY KEY,
                    model TEXT, page TEXT, version TEXT, action TEXT, created REAL,
                    state TEXT DEFAULT 'pending', UNIQUE(model,page,version));
            """)
            db.execute("INSERT OR IGNORE INTO control_settings VALUES (1,?,?,?)",
                       (gpu_bytes, policy, floor_bytes))
            if db.execute("SELECT gpu_bytes,policy,floor_bytes FROM control_settings").fetchone() != (
                    gpu_bytes, policy, floor_bytes):
                raise ValueError("engines disagree on control configuration")

    def publish(self, model: str, resident: int, pages: list[Candidate]):
        if any(p.model != model for p in pages):
            raise ValueError("candidate belongs to a different model")
        with self.catalog.transaction() as db:
            db.execute("INSERT INTO models VALUES (?,?,?,?) ON CONFLICT(model) DO UPDATE SET "
                       "resident=excluded.resident,updated=excluded.updated,pages=excluded.pages",
                       (model, resident, time.time(), json.dumps([asdict(p) for p in pages])))

    def plan(self, additional_bytes: int) -> int:
        """Queue a globally ranked plan. This does not grant an allocation lease.

        kvcached's native physical allocator remains the final budget authority;
        the caller retries normal admission after donors process their commands.
        Stale telemetry is excluded and all commands are revalidated at execution.
        """
        with self.catalog.transaction() as db:
            models = list(db.execute("SELECT model,resident,updated,pages FROM models"))
            # Missing/stale engine data must not imply free memory.
            if not models or any(time.time() - updated > 3 for _, _, updated, _ in models):
                return 0
            need = sum(resident for _, resident, _, _ in models) + additional_bytes - self.gpu_bytes
            if need <= 0:
                return 0
            pages = [Candidate(**p) for _, _, _, raw in models for p in json.loads(raw)]
            used = db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0]
            floors = {model: max(0, resident - self.floor_bytes) for model, resident, _, _ in models}
            decisions = choose(pages, need, max(0, self.catalog.capacity - used), self.policy,
                               min_residence_s=0.2, model_reclaim_limits=floors)
            queued = 0
            for decision in decisions:
                p = decision.candidate
                queued += db.execute(
                    "INSERT OR IGNORE INTO commands(model,page,version,action,created) VALUES (?,?,?,?,?)",
                    (p.model, p.page, p.version, decision.action, time.time())).rowcount
            return queued

    def commands(self, model: str):
        with self.catalog.transaction() as db:
            return list(db.execute("SELECT id,page,version,action,created FROM commands "
                                   "WHERE model=? AND state='pending' ORDER BY id", (model,)))

    def ack(self, command_id: int, state: str):
        with self.catalog.transaction() as db:
            db.execute("UPDATE commands SET state=? WHERE id=? AND state='pending'", (state, command_id))

    def finish(self, model: str):
        with self.catalog.transaction() as db:
            db.execute("DELETE FROM models WHERE model=?", (model,))
            db.execute("UPDATE commands SET state='engine_exited' WHERE model=? AND state='pending'", (model,))
