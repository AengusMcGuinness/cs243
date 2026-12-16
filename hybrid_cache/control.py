"""Shared-host page plans; each engine executes commands on its scheduler thread."""

from dataclasses import asdict
import json
import time

from .core import Candidate, Catalog, choose


class Control:
    def __init__(self, catalog: Catalog, gpu_bytes: int, policy: str, floor_bytes: int = 0,
                 store_admission_mode: str = "reclaimable"):
        if (gpu_bytes <= 0 or policy not in {"independent", "joint"} or floor_bytes < 0
                or store_admission_mode not in {"free", "reclaimable"}):
            raise ValueError("invalid GPU budget, policy, or model floor")
        self.catalog, self.gpu_bytes, self.policy, self.floor_bytes = catalog, gpu_bytes, policy, floor_bytes
        self.store_admission_mode = store_admission_mode
        with catalog.transaction() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS control_settings (id INTEGER PRIMARY KEY,
                    gpu_bytes INTEGER, policy TEXT, floor_bytes INTEGER);
                CREATE TABLE IF NOT EXISTS models (model TEXT PRIMARY KEY, resident INTEGER,
                    updated REAL, pages TEXT);
                CREATE TABLE IF NOT EXISTS native_samples (model TEXT PRIMARY KEY,
                    updated REAL, snapshot TEXT);
                CREATE TABLE IF NOT EXISTS commands (id INTEGER PRIMARY KEY,
                    model TEXT, page TEXT, version TEXT, action TEXT, created REAL,
                    state TEXT DEFAULT 'pending', UNIQUE(model,page,version));
                CREATE TABLE IF NOT EXISTS growth_leases (model TEXT PRIMARY KEY, bytes INTEGER);
                CREATE TABLE IF NOT EXISTS budget_audit (id INTEGER PRIMARY KEY,
                    peak_committed_bytes INTEGER, denials INTEGER, peak_resident_bytes INTEGER);
                INSERT OR IGNORE INTO budget_audit VALUES (1,0,0,0);
            """)
            db.execute("INSERT OR IGNORE INTO control_settings VALUES (1,?,?,?)",
                       (gpu_bytes, policy, floor_bytes))
            if db.execute("SELECT gpu_bytes,policy,floor_bytes FROM control_settings").fetchone() != (
                    gpu_bytes, policy, floor_bytes):
                raise ValueError("engines disagree on control configuration")
            # Separate table preserves the old control_settings schema used by
            # metrics readers and rejects mixed policies across engine processes.
            db.execute("CREATE TABLE IF NOT EXISTS admission_settings "
                       "(id INTEGER PRIMARY KEY, mode TEXT)")
            db.execute("INSERT OR IGNORE INTO admission_settings VALUES (1,?)", (store_admission_mode,))
            if db.execute("SELECT mode FROM admission_settings WHERE id=1").fetchone() != (store_admission_mode,):
                raise ValueError("engines disagree on Store admission mode")

    def publish(self, model: str, resident: int, pages: list[Candidate], *, native: dict | None = None):
        if any(p.model != model for p in pages):
            raise ValueError("candidate belongs to a different model")
        with self.catalog.transaction() as db:
            db.execute("INSERT INTO models VALUES (?,?,?,?) ON CONFLICT(model) DO UPDATE SET "
                       "resident=excluded.resident,updated=excluded.updated,pages=excluded.pages",
                       (model, resident, time.time(), json.dumps([asdict(p) for p in pages])))
            db.execute("DELETE FROM growth_leases WHERE model=?", (model,))
            db.execute("UPDATE budget_audit SET peak_resident_bytes=MAX(peak_resident_bytes,"
                       "(SELECT COALESCE(SUM(resident),0) FROM models)) WHERE id=1")
            if native is not None:
                db.execute("INSERT INTO native_samples VALUES (?,?,?) ON CONFLICT(model) DO UPDATE SET "
                           "updated=excluded.updated,snapshot=excluded.snapshot",
                           (model, time.time(), json.dumps(native)))

    def acquire_growth(self, model, additional_bytes):
        """Atomically reserve physical growth until the engine publishes its result.

        No timeout releases a lease: an unresponsive allocator might still map
        pages. Only its scheduler's publish/finish acknowledges completion.
        """
        if additional_bytes < 0:
            raise ValueError("negative growth")
        with self.catalog.transaction() as db:
            models = list(db.execute("SELECT model,resident,updated FROM models"))
            if model not in {row[0] for row in models} or any(time.time() - row[2] > 3 for row in models):
                return False
            if db.execute("SELECT 1 FROM growth_leases WHERE model=?", (model,)).fetchone():
                raise RuntimeError("nested allocation lease")
            committed = sum(row[1] for row in models) + db.execute(
                "SELECT COALESCE(SUM(bytes),0) FROM growth_leases").fetchone()[0]
            if committed + additional_bytes > self.gpu_bytes:
                db.execute("UPDATE budget_audit SET denials=denials+1 WHERE id=1")
                return False
            db.execute("INSERT INTO growth_leases VALUES (?,?)", (model, additional_bytes))
            db.execute("UPDATE budget_audit SET peak_committed_bytes=MAX(peak_committed_bytes,?) WHERE id=1",
                       (committed + additional_bytes,))
            return True

    def plan(self, additional_bytes: int, *, requester: str | None = None,
             gain_ms_per_byte: float | None = None, others_only: bool = False) -> int:
        """Queue a globally ranked plan. This does not grant an allocation lease.

        With gain_ms_per_byte, another model's page is reclaimed only if its
        expected loss per byte is smaller: otherwise the requester waits.

        kvcached's native physical allocator remains the final budget authority;
        the caller retries normal admission after donors process their commands.
        Stale telemetry is excluded and all commands are revalidated at execution.
        """
        with self.catalog.transaction() as db:
            now = time.time()
            db.execute("UPDATE commands SET state='stale' WHERE state='pending' AND created<?", (now - 2,))
            models = list(db.execute("SELECT model,resident,updated,pages FROM models"))
            # Missing/stale engine data must not imply free memory.
            if not models or any(now - updated > 3 for _, _, updated, _ in models):
                return 0
            need = sum(resident for _, resident, _, _ in models) + additional_bytes - self.gpu_bytes
            if need <= 0:
                return 0
            pages = [Candidate(**p) for _, _, _, raw in models for p in json.loads(raw)]
            by_version = {(p.model, p.page, p.version): p for p in pages}
            pending = []
            for model, page, version, action in db.execute(
                    "SELECT model,page,version,action FROM commands WHERE state='pending'"):
                candidate = by_version.get((model, page, version))
                if candidate is not None:
                    pending.append((candidate, action))
            # A queued page is already part of the plan. Do not queue another
            # donor for the same shortage while its engine is waking up.
            need -= sum(p.gpu_bytes for p, _ in pending)
            pending_keys = {(p.model, p.page, p.version) for p, _ in pending}
            pages = [p for p in pages if (p.model, p.page, p.version) not in pending_keys]
            used = db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0]
            floors = {model: max(0, resident - self.floor_bytes) for model, resident, _, _ in models}
            for p, _ in pending:
                floors[p.model] = max(0, floors[p.model] - p.gpu_bytes)
            planned_store = sum(p.store_bytes for p, action in pending if action == "demote")
            available = None
            if self.store_admission_mode == "reclaimable":
                available = {model: max(0, self.catalog.admission_capacity(db, model) - planned_store)
                             for model in {p.model for p in pages}}
            decisions = choose(pages, need, max(0, self.catalog.capacity - used - planned_store), self.policy,
                               min_residence_s=0.2, model_reclaim_limits=floors,
                               store_available_by_model=available, requester=requester,
                               max_loss_ms_per_byte=gain_ms_per_byte, others_only=others_only)
            if gain_ms_per_byte is not None and sum(d.candidate.gpu_bytes for d in decisions) < need:
                db.execute("INSERT INTO counters VALUES (?,?,1) ON CONFLICT(model,name) "
                           "DO UPDATE SET value=value+1", (requester or "", "lend_declined_total"))
            queued = 0
            for decision in decisions:
                p = decision.candidate
                queued += db.execute(
                    "INSERT INTO commands(model,page,version,action,created) VALUES (?,?,?,?,?) "
                    "ON CONFLICT(model,page,version) DO UPDATE SET action=excluded.action,"
                    "created=excluded.created,state='pending' WHERE commands.state='stale'",
                    (p.model, p.page, p.version, decision.action, now)).rowcount
            return queued

    def pending_elsewhere(self, model: str) -> int:
        """Fresh reclaim commands queued for other models (donors still working)."""
        with self.catalog.transaction() as db:
            return db.execute("SELECT COUNT(*) FROM commands WHERE model!=? AND state='pending' "
                              "AND created>=?", (model, time.time() - 2)).fetchone()[0]

    def commands(self, model: str):
        with self.catalog.transaction() as db:
            return list(db.execute("SELECT id,page,version,action,created FROM commands "
                                   "WHERE model=? AND state='pending' ORDER BY id", (model,)))

    def ack(self, command_id: int, state: str):
        with self.catalog.transaction() as db:
            db.execute("UPDATE commands SET state=? WHERE id=? AND state='pending'", (state, command_id))

    def finish(self, model: str):
        with self.catalog.transaction() as db:
            db.execute("DELETE FROM growth_leases WHERE model=?", (model,))
            db.execute("DELETE FROM models WHERE model=?", (model,))
            db.execute("UPDATE commands SET state='engine_exited' WHERE model=? AND state='pending'", (model,))
