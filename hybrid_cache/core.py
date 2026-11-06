"""CPU-testable identity, capacity accounting, transfers, and reclaim policy.

The catalog is shared by all engines on a host. Pending writes consume budget;
only acknowledged writes are hits. A failed deletion retains its reservation.
Use a fresh catalog and namespace for each experiment, including repetitions.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
import sqlite3
import struct
import threading
import time
import uuid

from .profiling import recorder


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def block_key(namespace: str, identity: str, prefix_hash: bytes) -> str:
    if not namespace or len(identity) != 64 or not prefix_hash:
        raise ValueError("namespace, SHA-256 model identity, and prefix hash required")
    return "hybrid-v1/" + digest([namespace, identity, prefix_hash.hex()])


def pack(key: str, buffers: list[tuple[str, bytes]]) -> bytes:
    labels = [label for label, _ in buffers]
    if not buffers or len(set(labels)) != len(labels):
        raise ValueError("a nonempty bundle must have unique buffer labels")
    body = b"".join(data for _, data in buffers)
    header = json.dumps({"schema": 1, "key": key,
                         "buffers": [[label, len(data)] for label, data in buffers],
                         "sha256": hashlib.sha256(body).hexdigest()},
                        separators=(",", ":")).encode()
    return struct.pack(">I", len(header)) + header + body


def unpack(key: str, payload: bytes, expected: list[tuple[str, int]], *, zero_copy=False):
    if len(payload) < 4:
        raise ValueError("truncated bundle")
    size, = struct.unpack(">I", payload[:4])
    if size > 1024 * 1024 or size > len(payload) - 4:
        raise ValueError("invalid bundle header length")
    header = json.loads(payload[4:4 + size])
    profile = recorder()
    with profile.span("unpack_body_copy", bytes=len(payload) - 4 - size):
        body = memoryview(payload)[4 + size:] if zero_copy else payload[4 + size:]
    with profile.span("checksum", bytes=len(body)):
        checksum = hashlib.sha256(body).hexdigest()
    if (header.get("schema") != 1 or header.get("key") != key
            or header.get("buffers") != [[label, n] for label, n in expected]
            or len(body) != sum(n for _, n in expected)
            or checksum != header.get("sha256")):
        raise ValueError("bundle identity, groups, layout, length, or checksum mismatch")
    result, offset = [], 0
    with profile.span("unpack_slices", bytes=len(body)):
        for _, n in expected:
            result.append(body[offset:offset + n])
            offset += n
    return result


class Catalog:
    def __init__(self, path: str | Path, capacity: int, namespace: str, model_floor_bytes: int = 0):
        if capacity <= 0 or not namespace or not 0 <= model_floor_bytes <= capacity:
            raise ValueError("positive Store budget and namespace required")
        self.path, self.capacity, self.namespace = str(path), capacity, namespace
        self.model_floor_bytes = model_floor_bytes
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # This is a best-effort cache index, shared by scheduler and transfer
        # processes. WAL avoids an EBS fsync for every block/counter update and
        # lets telemetry readers proceed while another engine publishes KV.
        # Keep one connection open: otherwise closing the last short-lived
        # transaction connection checkpoints/deletes the WAL on every update.
        self._wal_anchor = sqlite3.connect(self.path, timeout=5, check_same_thread=False)
        self._wal_anchor.execute("PRAGMA journal_mode=WAL")
        with self.transaction() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, capacity INTEGER,
                    namespace TEXT, model_floor_bytes INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS objects (
                    key TEXT PRIMARY KEY, owner TEXT, size INTEGER, state TEXT,
                    ticket TEXT, touched REAL, readers INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS counters (model TEXT, name TEXT, value REAL,
                    PRIMARY KEY(model, name));
                CREATE INDEX IF NOT EXISTS objects_lru ON objects(state,readers,touched,key);
                CREATE INDEX IF NOT EXISTS objects_owner ON objects(owner);
                CREATE TABLE IF NOT EXISTS prefix_manifests (
                    owner TEXT, prompt_digest TEXT, prompt_tokens INTEGER,
                    block_size INTEGER, keys TEXT,
                    PRIMARY KEY(owner,prompt_digest));
            """)
            # Each benchmark uses a fresh namespace. Retain read compatibility
            # with an older zero-floor catalog when explicitly reopening one.
            if "model_floor_bytes" not in {row[1] for row in db.execute("PRAGMA table_info(settings)")}:
                db.execute("ALTER TABLE settings ADD COLUMN model_floor_bytes INTEGER NOT NULL DEFAULT 0")
            db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?, ?, ?)", (capacity, namespace, model_floor_bytes))
            if db.execute("SELECT capacity,namespace,model_floor_bytes FROM settings").fetchone() != (
                    capacity, namespace, model_floor_bytes):
                raise ValueError("engines disagree on Store budget or run namespace")

    @contextmanager
    def transaction(self, *, write=True):
        db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        try:
            db.execute("PRAGMA synchronous=NORMAL")
            # Read-only lookups use a WAL snapshot, without taking the writer
            # lock needed by reservations, pins, and capacity planning.
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            if db.in_transaction:
                db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def count(self, model: str, **values):
        with self.transaction() as db:
            for name, value in values.items():
                db.execute("INSERT INTO counters VALUES (?, ?, ?) ON CONFLICT(model,name) "
                           "DO UPDATE SET value=value+excluded.value", (model, name, value))

    def __del__(self):
        anchor = getattr(self, "_wal_anchor", None)
        if anchor is not None:
            anchor.close()

    def snapshot(self):
        with self.transaction(write=False) as db:
            return {"capacity_bytes": self.capacity,
                    "model_floor_bytes": self.model_floor_bytes,
                    "occupied_and_reserved_bytes": db.execute(
                        "SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0],
                    "objects_by_state": dict(db.execute(
                        "SELECT state, COUNT(*) FROM objects GROUP BY state")),
                    "counters": {f"{model}.{name}": value for model, name, value in
                                 db.execute("SELECT model,name,value FROM counters")}}

    def reserve(self, key: str, owner: str, size: int) -> str | None:
        if size <= 0 or size > self.capacity:
            return None
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM objects WHERE key=?", (key,)).fetchone():
                return None
            used = db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0]
            if used + size > self.capacity:
                return None
            ticket = uuid.uuid4().hex
            db.execute("INSERT INTO objects VALUES (?,?,?,'pending',?,?,0)",
                       (key, owner, size, ticket, time.time()))
            return ticket

    def publish(self, key: str, ticket: str) -> bool:
        with self.transaction() as db:
            return db.execute("UPDATE objects SET state='ready',touched=? "
                              "WHERE key=? AND ticket=? AND state='pending'",
                              (time.time(), key, ticket)).rowcount == 1

    def retire(self, key: str) -> tuple[str, str] | None:
        with self.transaction() as db:
            # Hide a bad/expired object immediately, even while a timed-out
            # native read still owns it. Deletion waits for the last pin.
            row = db.execute("SELECT key,ticket,readers FROM objects WHERE key=? AND state='ready'", (key,)).fetchone()
            if row:
                db.execute("UPDATE objects SET state='deleting' WHERE key=?", (key,))
            return row[:2] if row and row[2] == 0 else None

    def contains(self, keys: list[str]) -> set[str]:
        keys = list(dict.fromkeys(keys))
        if not keys:
            return set()
        with self.transaction(write=False) as db:
            return {row[0] for chunk in self._key_chunks(keys) for row in db.execute(
                # The known schema's primary-key index avoids SQLite choosing
                # a covering state index and scanning every ready object for
                # every chunk. Demand lookup must scale with requested keys.
                "SELECT key FROM objects INDEXED BY sqlite_autoindex_objects_1 "
                f"WHERE state='ready' AND key IN ({','.join('?' for _ in chunk)})",
                chunk)}

    @staticmethod
    def _key_chunks(keys):
        # Stay below SQLite's portable variable limit. Large prefixes need
        # many keys, but not one Python/SQLite round trip per token block.
        for start in range(0, len(keys), 500):
            yield keys[start:start + 500]

    def has_reservation(self, key: str) -> bool:
        with self.transaction(write=False) as db:
            return db.execute("SELECT 1 FROM objects WHERE key=?", (key,)).fetchone() is not None

    def pin(self, key: str) -> bool:
        with self.transaction() as db:
            return db.execute("UPDATE objects SET readers=readers+1,touched=? "
                              "WHERE key=? AND state='ready'", (time.time(), key)).rowcount == 1

    def unpin(self, key: str):
        with self.transaction() as db:
            db.execute("UPDATE objects SET readers=readers-1 WHERE key=? AND readers>0", (key,))
            return db.execute("SELECT key,ticket FROM objects WHERE key=? "
                              "AND state='deleting' AND readers=0", (key,)).fetchone()

    def pin_many(self, keys, max_bytes):
        return self.pin_many_status(keys, max_bytes) == "pinned"

    def pin_many_status(self, keys, max_bytes):
        """Atomically acquire the complete lease or explain its rejection.

        ``missing`` includes unacknowledged/deleting entries; ``staging_bytes``
        means the complete acknowledged batch exceeds this request's bound.
        No partial pins survive either rejection. The bool pin_many API remains
        available to callers which do not need the diagnostic distinction.
        """
        keys = list(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate read keys")
        with self.transaction() as db:
            rows = [row for chunk in self._key_chunks(keys) for row in db.execute(
                "SELECT size FROM objects INDEXED BY sqlite_autoindex_objects_1 "
                f"WHERE state='ready' AND key IN ({','.join('?' for _ in chunk)})",
                chunk)]
            if len(rows) != len(keys):
                return "missing"
            if sum(row[0] for row in rows) > max_bytes:
                return "staging_bytes"
            now = time.time()
            for chunk in self._key_chunks(keys):
                db.execute("UPDATE objects SET readers=readers+1,touched=? "
                           f"WHERE key IN ({','.join('?' for _ in chunk)})", [now, *chunk])
            return "pinned"

    def unpin_many(self, keys):
        keys = list(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate read keys")
        with self.transaction() as db:
            retired = {}
            for chunk in self._key_chunks(keys):
                placeholders = ','.join('?' for _ in chunk)
                db.execute("UPDATE objects SET readers=readers-1 WHERE readers>0 "
                           f"AND key IN ({placeholders})", chunk)
                retired.update(db.execute("SELECT key,ticket FROM objects "
                               "WHERE state='deleting' AND readers=0 "
                               f"AND key IN ({placeholders})", chunk))
            return [(key, retired[key]) for key in keys if key in retired]

    def deletion_candidate(self, incoming_owner: str | None = None) -> tuple[str, str] | None:
        with self.transaction() as db:
            row = db.execute("SELECT victim.key,victim.ticket FROM objects AS victim "
                             "JOIN (SELECT owner,SUM(size) AS used FROM objects WHERE state='ready' "
                             "GROUP BY owner) AS usage "
                             "ON usage.owner=victim.owner WHERE victim.state='ready' AND victim.readers=0 "
                             "AND (victim.owner=? OR usage.used-victim.size>=?) "
                             "ORDER BY victim.touched,victim.key LIMIT 1",
                             (incoming_owner, self.model_floor_bytes)).fetchone()
            if row:
                db.execute("UPDATE objects SET state='deleting' WHERE key=?", (row[0],))
            return row

    def admission_capacity(self, db, incoming_owner: str) -> int:
        """Planner hint including whole objects the admission path can replace.

        Use the planner's transaction so occupancy and reader pins agree. This
        does not reserve space: actual writes must still reserve atomically and
        wait for native deletion. Pending/deleting objects cannot supply credit.
        Simulate LRU removal to respect floors at whole-object granularity.
        """
        return self.admission_capacities(db, [incoming_owner])[incoming_owner]

    def admission_capacities(self, db, incoming_owners) -> dict[str, int]:
        """Compute every donor's admission hint in one catalog scan.

        Each owner's LRU/floor simulation is independent: the incoming owner
        can replace all its unpinned objects, while other owners retain their
        floors. Pending/deleting objects occupy bytes but never provide credit.
        These hints do not reserve capacity; queued demotions are still charged
        by the planner and actual writes reserve only after native deletion.
        """
        used = db.execute("SELECT COALESCE(SUM(size),0) FROM objects").fetchone()[0]
        retained = dict(db.execute("SELECT owner,SUM(size) FROM objects "
                                   "WHERE state='ready' GROUP BY owner"))
        own, protected = {}, {}
        for owner, size in db.execute("SELECT owner,size FROM objects "
                                      "WHERE state='ready' AND readers=0 ORDER BY touched,key"):
            own[owner] = own.get(owner, 0) + size
            if retained[owner] - size >= self.model_floor_bytes:
                retained[owner] -= size
                protected[owner] = protected.get(owner, 0) + size
        shared = max(0, self.capacity - used) + sum(protected.values())
        return {owner: shared - protected.get(owner, 0) + own.get(owner, 0)
                for owner in incoming_owners}

    def observe_prefix(self, owner, prompt_digest, prompt_tokens, block_size, keys):
        """Optional benchmark audit; records identity without retaining any KV."""
        with self.transaction() as db:
            db.execute("INSERT INTO prefix_manifests VALUES (?,?,?,?,?) "
                       "ON CONFLICT(owner,prompt_digest) DO NOTHING",
                       (owner, prompt_digest, prompt_tokens, block_size, json.dumps(keys)))

    def forget(self, key: str, ticket: str):
        with self.transaction() as db:
            db.execute("DELETE FROM objects WHERE key=? AND ticket=? AND readers=0", (key, ticket))


def status_ok(status) -> bool:
    # bool is an int subclass: False must never count as native status 0.
    return status is None or (type(status) is int and status == 0) or status is True


class Tier:
    """Bounded owned-buffer transfers. Background tasks never hold GPU addresses.

    Timed-out GETs keep their catalog read pin until the native call finishes.
    Failed native writes/deletes retain reservations until removal is acknowledged.
    """
    def __init__(self, store, catalog: Catalog, model: str, staging_bytes: int,
                 timeout_s: float = 1, workers: int = 2):
        if staging_bytes <= 0 or timeout_s <= 0:
            raise ValueError("positive staging budget and timeout required")
        self.store, self.catalog, self.model = store, catalog, model
        self.staging_bytes, self.timeout_s = staging_bytes, timeout_s
        self._staged = 0
        self._reads = 0
        self._lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hybrid-store")
        # Native Mooncake supports concurrent operations. Demand reads must not
        # sit behind queued best-effort PUTs or their client-side mutex.
        self.read_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hybrid-restore")
        self.copy_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hybrid-read-copy")

    def available_staging_bytes(self):
        with self._lock:
            return max(0, self.staging_bytes - self._staged)

    def _delete(self, key, ticket):
        try:
            # This namespace is owned exclusively by the catalog. Its reader
            # pins and completed PUTs govern lifetime; Mooncake's independent
            # time lease can otherwise reject safe eviction.
            ok = status_ok(self.store.remove(key, force=True))
            if ok:
                self.catalog.forget(key, ticket)
            else:
                self.catalog.count(self.model, delete_failures_total=1)
            return ok
        except Exception:
            self.catalog.count(self.model, delete_failures_total=1)
            return False

    def submit(self, payloads: dict[str, bytes], page_keys: dict[str, list[str]], *, already_retained=()):
        size = sum(map(len, payloads.values()))
        with self._lock:
            if self._staged + size > self.staging_bytes:
                self.catalog.count(self.model, staging_rejections_total=1,
                                   pages_dropped_total=len(page_keys))
                return None
            self._staged += size
        self.catalog.count(self.model, staging_bytes=size)

        def write():
            retained = set(already_retained)
            try:
                for key, payload in payloads.items():
                    if key in self.catalog.contains([key]):
                        retained.add(key)
                        continue
                    ticket = self.catalog.reserve(key, self.model, len(payload))
                    if ticket is None and self.catalog.has_reservation(key):
                        # Another writer already owns this key (or it awaits
                        # deletion). Evicting an unrelated victim cannot make
                        # that reservation succeed.
                        continue
                    # Remove at most one victim per object: avoid unbounded work
                    # and capacity thrashing when a block exceeds the budget.
                    if ticket is None and len(payload) <= self.catalog.capacity:
                        victim = self.catalog.deletion_candidate(self.model)
                        if victim and self._delete(*victim):
                            ticket = self.catalog.reserve(key, self.model, len(payload))
                    if ticket is None:
                        self.catalog.count(self.model, admission_rejections_total=1)
                        continue
                    try:
                        ok = status_ok(self.store.put(key, payload))
                        if ok and self.catalog.publish(key, ticket):
                            retained.add(key)
                            self.catalog.count(self.model, blocks_demoted_total=1,
                                               bytes_demoted_total=len(payload))
                        else:
                            self.catalog.count(self.model, put_failures_total=1)
                            self._delete(key, ticket)
                    except Exception:
                        self.catalog.count(self.model, put_failures_total=1)
                        self._delete(key, ticket)
                for keys in page_keys.values():
                    n = len(set(keys) & retained)
                    name = ("pages_demoted_total" if keys and n == len(set(keys)) else
                            "pages_partially_retained_total" if n else "pages_dropped_total")
                    self.catalog.count(self.model, **{name: 1})
                return retained
            finally:
                with self._lock:
                    self._staged -= size
                self.catalog.count(self.model, staging_bytes=-size)
        return self.executor.submit(write)

    def get(self, key: str, *, trace_id=None) -> bytes | None:
        # Bound queued timed-out reads as well as active native operations.
        with self._lock:
            if self._reads >= 2:
                return None
            self._reads += 1
        profile = recorder()
        with profile.span("catalog_pin", trace_id=trace_id):
            pinned = self.catalog.pin(key)
        if not pinned:
            with self._lock:
                self._reads -= 1
            return None

        def read():
            try:
                with profile.span("native_get", trace_id=trace_id) as event:
                    value = self.store.get(key)
                    event["bytes"] = len(value) if isinstance(value, bytes) else 0
                if not isinstance(value, bytes) or not value:
                    self.catalog.count(self.model, store_misses_total=1)
                return value if isinstance(value, bytes) and value else None
            finally:
                with profile.span("catalog_unpin", trace_id=trace_id):
                    deferred_delete = self.catalog.unpin(key)
                if deferred_delete is not None:
                    self.executor.submit(self._delete, *deferred_delete)
                with self._lock:
                    self._reads -= 1
        queued = time.perf_counter_ns()
        def queued_read():
            profile.event("read_queue", time.perf_counter_ns() - queued, trace_id=trace_id)
            return read()
        future = self.read_executor.submit(queued_read)
        try:
            with profile.span("get_wait", trace_id=trace_id):
                return future.result(timeout=self.timeout_s)
        except Exception:
            self.catalog.count(self.model, get_failures_total=1)
            return None

    def get_many(self, keys, *, trace_id=None, validate=None):
        """One catalog lease per request; a timeout retains every native read pin."""
        with self._lock:
            rejected = self._reads >= 2
            if not rejected:
                self._reads += 1
        if rejected:
            self.catalog.count(self.model, read_concurrency_rejections_total=1)
            return None
        profile = recorder()
        try:
            with profile.span("catalog_pin", trace_id=trace_id, blocks=len(keys)):
                pin_status = self.catalog.pin_many_status(keys, self.staging_bytes)
        except BaseException:
            # No read task owns the gate yet. A failed transaction or invalid
            # lease request must not permanently consume a read slot.
            with self._lock:
                self._reads -= 1
            raise
        if pin_status != "pinned":
            with self._lock:
                self._reads -= 1
            self.catalog.count(self.model, **{
                "read_pin_missing_rejections_total" if pin_status == "missing"
                else "read_pin_staging_rejections_total": 1})
            return None

        def read():
            def read_one(key):
                try:
                    with profile.span("native_get", trace_id=trace_id) as event:
                        value = self.store.get(key)
                        event["bytes"] = len(value) if isinstance(value, bytes) else 0
                except Exception:
                    self.catalog.count(self.model, read_native_errors_total=1)
                    raise
                if not isinstance(value, bytes) or not value:
                    self.catalog.count(self.model, store_misses_total=1, read_native_misses_total=1)
                    return None
                if validate is None:
                    return value
                try:
                    result = validate(key, value)
                except Exception:
                    self.catalog.count(self.model, read_validation_failures_total=1)
                    raise
                if result is None:
                    self.catalog.count(self.model, read_validation_failures_total=1)
                return result

            futures = []
            try:
                for key in keys:
                    try:
                        futures.append(self.copy_executor.submit(read_one, key))
                    except Exception:
                        self.catalog.count(self.model, read_submission_failures_total=1)
                        raise
                # Even a validation failure must wait for every submitted
                # native read before releasing the batch's catalog pins.
                wait(futures)
                values = [future.result() for future in futures]
                return None if any(value is None for value in values) else values
            finally:
                # Submission can fail after earlier native reads have started.
                # They retain the same lease even on that partial-queue path.
                wait(futures)
                with profile.span("catalog_unpin", trace_id=trace_id, blocks=len(keys)):
                    deferred = self.catalog.unpin_many(keys)
                for victim in deferred:
                    self.executor.submit(self._delete, *victim)
                with self._lock:
                    self._reads -= 1
        try:
            future = self.read_executor.submit(read)
        except BaseException:
            # Submission failed before any native operation started, so this
            # caller still owns the lease and can release it synchronously.
            deferred = self.catalog.unpin_many(keys)
            for victim in deferred:
                self.executor.submit(self._delete, *victim)
            with self._lock:
                self._reads -= 1
            raise
        try:
            with profile.span("get_wait", trace_id=trace_id):
                done, _ = wait([future], timeout=self.timeout_s)
                if not done:
                    self.catalog.count(self.model, get_failures_total=1, read_timeouts_total=1)
                    return None
                return future.result()
        except Exception:
            self.catalog.count(self.model, get_failures_total=1, read_batch_failures_total=1)
            return None

    def invalidate(self, key):
        victim = self.catalog.retire(key)
        if victim:
            self.executor.submit(self._delete, *victim)

    def close(self):
        self.read_executor.shutdown(wait=True)
        self.copy_executor.shutdown(wait=True)
        self.executor.shutdown(wait=True)
        self.store.close()


@dataclass(frozen=True)
class Candidate:
    model: str
    page: str
    gpu_bytes: int
    store_bytes: int
    probability: float
    prefill_ms: float
    restore_ms: float
    demote_ms: float
    age_s: float
    pinned: bool = False
    version: str = ""

    def __post_init__(self):
        values = (self.probability, self.prefill_ms, self.restore_ms, self.demote_ms, self.age_s)
        if (self.gpu_bytes <= 0 or self.store_bytes < 0
                or any(not math.isfinite(v) or v < 0 for v in values)
                or self.probability > 1):
            raise ValueError("invalid candidate costs or geometry")


@dataclass(frozen=True)
class Decision:
    candidate: Candidate
    action: str


def choose(candidates: list[Candidate], needed_bytes: int, store_free_bytes: int,
           policy: str, min_residence_s: float = 0,
           model_reclaim_limits: dict[str, int] | None = None,
           store_available_by_model: dict[str, int] | None = None) -> list[Decision]:
    """Select donor model and block fate in one ranking of whole freeable pages.

    Independent uses oldest model/page first and demotes every affordable page.
    Joint minimizes expected latency loss per released GPU byte. A model floor
    caps reclaim; active pages never enter either plan. This is a heuristic,
    not an optimal knapsack solver or a learned return predictor.
    """
    if policy not in {"independent", "joint"}:
        raise ValueError("unknown policy")
    remaining = dict(model_reclaim_limits or {})
    available = None if store_available_by_model is None else dict(store_available_by_model)

    def rank(c):
        worth_saving = c.probability * (c.prefill_ms - c.restore_ms) > c.demote_ms
        space = store_free_bytes if available is None else available.get(c.model, 0)
        action = "demote" if (c.store_bytes <= space and
                              (policy == "independent" or worth_saving)) else "drop"
        loss = c.probability * (c.restore_ms if action == "demote" else c.prefill_ms)
        if action == "demote":
            loss += c.demote_ms
        return (loss / c.gpu_bytes if policy == "joint" else -c.age_s), action

    ranked = []
    for index, c in enumerate(candidates):
        if not c.pinned and c.age_s >= min_residence_s:
            score, action = rank(c)
            ranked.append((score, c.model, c.page, index, c, action))
    heapq.heapify(ranked)
    decisions, released = [], 0
    while ranked and released < needed_bytes:
        score, _, _, index, c, action = heapq.heappop(ranked)
        if c.gpu_bytes > remaining.get(c.model, math.inf):
            continue
        current_score, action = rank(c)
        if current_score != score:
            # Available Store space only falls. Thus a joint score can only
            # increase, once, when a candidate changes from demote to drop.
            # Lazy reranking preserves the original greedy order without
            # rescoring every remaining page after every released page.
            heapq.heappush(ranked, (current_score, c.model, c.page, index, c, action))
            continue
        decisions.append(Decision(c, action))
        released += c.gpu_bytes
        if c.model in remaining:
            remaining[c.model] -= c.gpu_bytes
        if action == "demote":
            store_free_bytes -= c.store_bytes
            if available is not None:
                # Every plan draws on the same Store. Never credit a replaceable
                # byte to multiple donors, including donors from other models.
                available = {model: max(0, n - c.store_bytes) for model, n in available.items()}
    return decisions
