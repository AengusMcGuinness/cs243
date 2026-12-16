from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import copy
import enum
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time
import types

import pytest

from hybrid_cache.core import Candidate, Catalog, Tier, block_key, choose, digest, pack, unpack
from hybrid_cache.control import Control


class Store:
    def __init__(self):
        self.data = {}
        self.put_status = 0
        self.remove_status = 0
        self.before_put = lambda: None
        self.before_get = lambda: None

    def put(self, key, data):
        self.before_put()
        if self.put_status == 0:
            self.data[key] = bytes(data)
        return self.put_status

    def get(self, key):
        self.before_get()
        return self.data.get(key)

    def remove(self, key, force=False):
        if self.remove_status == 0:
            self.data.pop(key, None)
        return self.remove_status

    def close(self):
        pass


@pytest.fixture
def catalog(tmp_path):
    return Catalog(tmp_path / "catalog.sqlite", 1024, "test")


def test_identity_scopes_revision_layout_and_tenant():
    identity = digest({"weights": "rev1", "layout": "LBNHC", "rope": 10000})
    keys = {block_key("a", identity, b"prefix"), block_key("b", identity, b"prefix"),
            block_key("a", digest({"weights": "rev2"}), b"prefix"),
            block_key("a", digest({"weights": "rev1", "layout": "BLNHC"}), b"prefix"),
            block_key("a", identity, b"other")}
    assert len(keys) == 5
    assert block_key("a", identity, b"prefix") == block_key("a", identity, b"prefix")


def test_groups_and_checksum_validate_before_publication():
    payload = pack("key", [("attention", b"abc"), ("mamba", b"state")])
    assert unpack("key", payload, [("attention", 3), ("mamba", 5)]) == [b"abc", b"state"]
    for bad in [payload[:-1], payload[:-1] + b"x", b"", b"\xff" * 4]:
        with pytest.raises((ValueError, UnicodeDecodeError)):
            unpack("key", bad, [("attention", 3), ("mamba", 5)])
    with pytest.raises(ValueError):
        unpack("other-key", payload, [("attention", 3), ("mamba", 5)])
    with pytest.raises(ValueError):
        unpack("key", payload, [("attention", 3)])


def test_dense_snapshot_omits_interleaved_layers():
    np = pytest.importorskip("numpy")
    # [block, layer, bytes] reproduces Llama's interleaved layout.
    raw = np.arange(4 * 16 * 32768, dtype=np.uint8).reshape(4, 16, 32768)
    views = [raw[:, layer, :] for layer in range(16)]
    dense = [(str(layer), view[1].copy().tobytes()) for layer, view in enumerate(views)]
    assert sum(len(data) for _, data in dense) == 524288
    assert sum(view.strides[0] for view in views) == 8388608
    assert unpack("prefix", pack("prefix", dense), [(label, len(data)) for label, data in dense]) == [data for _, data in dense]


def test_budget_is_atomic_across_catalog_connections(tmp_path):
    path = tmp_path / "shared.sqlite"
    Catalog(path, 100, "run")
    def reserve(i):
        return Catalog(path, 100, "run").reserve(str(i), "model", 60)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(reserve, range(8)))
    assert sum(ticket is not None for ticket in results) == 1
    assert Catalog(path, 100, "run").snapshot()["occupied_and_reserved_bytes"] == 60


def test_configuration_mismatch_is_rejected(catalog):
    with pytest.raises(ValueError):
        Catalog(catalog.path, 2048, "test")
    with pytest.raises(ValueError):
        Catalog(catalog.path, 1024, "different-run")


def test_pending_and_stale_completion_are_not_hits(catalog):
    ticket = catalog.reserve("a", "model", 100)
    assert not catalog.contains(["a"])
    assert not catalog.publish("a", "wrong-generation")
    assert catalog.publish("a", ticket)
    assert catalog.contains(["a"]) == {"a"}
    catalog.forget("a", ticket)
    next_ticket = catalog.reserve("a", "model", 100)
    assert next_ticket != ticket
    assert not catalog.publish("a", ticket)
    assert not catalog.contains(["a"])


def test_only_one_invalidator_owns_native_deletion(catalog):
    ticket = catalog.reserve("a", "model", 100)
    assert catalog.publish("a", ticket)
    assert catalog.retire("a") == ("a", ticket)
    assert catalog.retire("a") is None
    assert catalog.deletion_candidate() is None


def test_native_failure_never_advertises_a_hit(catalog):
    store = Store()
    store.put_status = -200
    tier = Tier(store, catalog, "model", 512)
    try:
        assert tier.submit({"a": b"payload"}, {"page": ["a"]}).result() == set()
        assert not catalog.contains(["a"])
        snap = catalog.snapshot()
        assert snap["occupied_and_reserved_bytes"] == 0
        assert snap["counters"]["model.pages_dropped_total"] == 1
    finally:
        tier.close()


def test_delete_failure_holds_reservation(catalog):
    store = Store()
    tier = Tier(store, catalog, "model", 2048)
    try:
        tier.submit({"a": b"x" * 900}, {"p": ["a"]}).result()
        store.remove_status = -1
        assert tier.submit({"b": b"x" * 900}, {"q": ["b"]}).result() == set()
        assert catalog.snapshot()["occupied_and_reserved_bytes"] == 900
        assert not catalog.contains(["b", "a"])
    finally:
        tier.close()


def test_store_replacement_protects_an_idle_models_share(tmp_path):
    catalog = Catalog(tmp_path / "floors.sqlite", 20, "run", model_floor_bytes=10)
    qwen = catalog.reserve("qwen-prefix", "qwen", 9)
    assert catalog.publish("qwen-prefix", qwen)
    llama = catalog.reserve("llama-prefix", "llama", 11)
    assert catalog.publish("llama-prefix", llama)
    # Qwen is the oldest object, but a Llama burst may only replace its own
    # data while Qwen remains below its protected share.
    assert catalog.deletion_candidate("llama") == ("llama-prefix", llama)
    assert catalog.contains(["qwen-prefix"]) == {"qwen-prefix"}
    assert catalog.deletion_candidate("llama") is None
    assert catalog.deletion_candidate("qwen") == ("qwen-prefix", qwen)
    with pytest.raises(ValueError, match="disagree"):
        Catalog(catalog.path, 20, "run", model_floor_bytes=0)


def test_store_can_lend_excess_without_double_spending_a_models_floor(tmp_path):
    catalog = Catalog(tmp_path / "lending.sqlite", 30, "run", model_floor_bytes=10)
    tickets = {}
    for key, owner, size in [("qwen-excess", "qwen", 5), ("qwen-floor", "qwen", 10),
                             ("llama", "llama", 15)]:
        tickets[key] = catalog.reserve(key, owner, size)
        assert catalog.publish(key, tickets[key])
    assert catalog.deletion_candidate("llama") == ("qwen-excess", tickets["qwen-excess"])
    # The first native deletion has not finished. Its bytes remain reserved,
    # but no second deleter may count them toward Qwen's retention floor.
    assert catalog.deletion_candidate("llama") == ("llama", tickets["llama"])
    assert catalog.deletion_candidate("llama") is None
    assert catalog.contains(["qwen-floor"]) == {"qwen-floor"}


def test_dma_fence_is_an_owned_snapshot(catalog):
    started, release = threading.Event(), threading.Event()
    store = Store()
    def blocked():
        started.set()
        assert release.wait(3)
    store.before_put = blocked
    tier = Tier(store, catalog, "model", 512)
    source = bytearray(b"old-generation")
    try:
        future = tier.submit({"a": bytes(source)}, {"p": ["a"]})
        assert started.wait(1)
        source[:] = b"new-generation"
        assert not catalog.contains(["a"])
        release.set()
        assert future.result() == {"a"}
        assert tier.get("a") == b"old-generation"
    finally:
        release.set()
        tier.close()


def test_staging_backpressure_drops_without_freeing_inflight_buffer(catalog):
    release, started = threading.Event(), threading.Event()
    store = Store()
    def blocked():
        started.set()
        assert release.wait(3)
    store.before_put = blocked
    tier = Tier(store, catalog, "model", 10)
    try:
        future = tier.submit({"a": b"12345678"}, {"p": ["a"]})
        assert started.wait(1)
        assert tier.submit({"b": b"12345678"}, {"q": ["b"]}) is None
        assert tier.available_staging_bytes() == 2
        release.set()
        future.result()
        assert tier.available_staging_bytes() == 10
    finally:
        release.set()
        tier.close()


def test_duplicate_pending_put_does_not_evict_an_unrelated_object(catalog):
    store = Store()
    tier = Tier(store, catalog, "model", 2048)
    release, started = threading.Event(), threading.Event()
    try:
        tier.submit({"victim": b"cached"}, {}).result()
        def blocked():
            started.set()
            assert release.wait(3)
        store.before_put = blocked
        first = tier.submit({"pending": b"value"}, {})
        assert started.wait(1)
        assert tier.submit({"pending": b"value"}, {}).result() == set()
        assert catalog.contains(["victim"]) == {"victim"}
        release.set()
        assert first.result() == {"pending"}
    finally:
        release.set()
        tier.close()


def test_get_timeout_keeps_reader_pin_until_native_completion(catalog):
    release, started = threading.Event(), threading.Event()
    store = Store()
    tier = Tier(store, catalog, "model", 512, timeout_s=0.02)
    try:
        tier.submit({"a": b"value"}, {"p": ["a"]}).result()
        def blocked():
            started.set()
            assert release.wait(3)
        store.before_get = blocked
        assert tier.get("a") is None
        assert started.is_set()
        assert catalog.deletion_candidate() is None
        release.set()
    finally:
        release.set()
        tier.close()
    assert catalog.deletion_candidate()[0] == "a"


def test_demand_get_does_not_wait_for_background_put(catalog):
    store = Store()
    # Verify ordering with the PUT held behind an event. A 200-ms wall-clock
    # deadline also measured SQLite fsync latency on disposable cloud disks.
    tier = Tier(store, catalog, "model", 512, timeout_s=5, workers=1)
    release, started = threading.Event(), threading.Event()
    try:
        tier.submit({"ready": b"cached"}, {}).result()
        def blocked():
            started.set()
            assert release.wait(30)
        store.before_put = blocked
        future = tier.submit({"pending": b"new"}, {})
        assert started.wait(5)
        assert tier.get("ready") == b"cached"
        assert not release.is_set()
        assert catalog.contains(["pending"]) == set()
        release.set()
        assert future.result() == {"pending"}
    finally:
        release.set()
        tier.close()


def test_timeout_invalidation_hides_hit_but_retains_native_reader_pin(catalog):
    release, started = threading.Event(), threading.Event()
    store = Store()
    tier = Tier(store, catalog, "model", 512, timeout_s=.02)
    try:
        tier.submit({"a": b"value"}, {}).result()
        def blocked():
            started.set()
            assert release.wait(3)
        store.before_get = blocked
        assert tier.get("a") is None
        assert started.is_set()
        tier.invalidate("a")
        assert catalog.contains(["a"]) == set()
        assert not catalog.pin("a")
        assert catalog.deletion_candidate() is None
        assert store.data["a"] == b"value"
        assert catalog.snapshot()["occupied_and_reserved_bytes"] == 5
    finally:
        release.set()
        tier.close()
    assert "a" not in store.data
    assert catalog.snapshot()["occupied_and_reserved_bytes"] == 0


def candidate(model, page, probability, age=10, pinned=False):
    return Candidate(model, page, 100, 100, probability, 100, 10, 5, age, pinned, "v1")


def test_joint_selects_donor_and_tier_together():
    hot = candidate("qwen", "hot", 1, age=50)
    cold = candidate("llama", "cold", 0.01, age=1)
    independent = choose([hot, cold], 100, 100, "independent")
    joint = choose([hot, cold], 100, 100, "joint")
    assert (independent[0].candidate.model, independent[0].action) == ("qwen", "demote")
    assert (joint[0].candidate.model, joint[0].action) == ("llama", "drop")


def test_policy_respects_pins_floors_residence_and_store_budget():
    pages = [candidate("a", "pinned", 0, pinned=True), candidate("b", "floor", 0),
             candidate("c", "new", 0, age=0), candidate("d", "eligible", 1)]
    result = choose(pages, 200, 0, "joint", min_residence_s=1,
                    model_reclaim_limits={"b": 0})
    assert [(d.candidate.page, d.action) for d in result] == [("eligible", "drop")]


def test_lending_bound_keeps_hot_donor_pages_and_lends_cold_ones():
    # Joint losses per byte: hot page 0.15 (demote 5 + restore 10), cold page 0.01 (drop).
    hot = candidate("qwen", "hot", 1, age=50)
    cold = candidate("qwen", "cold", 0.01, age=50)
    own = candidate("llama", "own", 1, age=50)
    assert choose([hot], 100, 100, "joint", requester="llama", max_loss_ms_per_byte=0.05) == []
    lent = choose([hot, cold], 200, 100, "joint", requester="llama", max_loss_ms_per_byte=0.05)
    assert [d.candidate.page for d in lent] == ["cold"]
    # The requester's own pages are never held back by the bound.
    assert [d.candidate.page for d in choose([own], 100, 100, "joint", requester="llama",
                                              max_loss_ms_per_byte=0.0)] == ["own"]
    # Without a bound, behavior is unchanged.
    assert [d.candidate.page for d in choose([hot], 100, 100, "joint")] == ["hot"]


def test_others_only_plan_never_picks_the_requesters_pages():
    own = candidate("llama", "own", 0.01, age=50)
    other = candidate("qwen", "other", 1, age=50)
    picked = choose([own, other], 100, 100, "joint", requester="llama", others_only=True)
    assert [d.candidate.page for d in picked] == ["other"]


def test_control_declines_to_lend_when_the_donor_loses_more(catalog):
    control = Control(catalog, 200, "joint")
    control.publish("qwen", 100, [candidate("qwen", "hot", 1)])
    control.publish("llama", 100, [])
    assert control.plan(100, requester="llama", gain_ms_per_byte=0.05) == 0
    assert control.commands("qwen") == []
    counters = dict(((m, n), v) for m, n, v in sqlite3.connect(catalog.path).execute(
        "SELECT model,name,value FROM counters"))
    assert counters[("llama", "lend_declined_total")] == 1
    assert control.plan(100, requester="llama", gain_ms_per_byte=1.0) == 1


def test_control_uses_both_models_and_rejects_mismatched_budgets(catalog):
    control = Control(catalog, 200, "joint")
    control.publish("qwen", 100, [candidate("qwen", "hot", 1)])
    control.publish("llama", 100, [candidate("llama", "cold", 0.01)])
    assert control.plan(100) == 1
    assert control.commands("qwen") == []
    command = control.commands("llama")[0]
    assert command[1:4] == ("cold", "v1", "drop")
    control.ack(command[0], "executed")
    assert control.commands("llama") == []
    with pytest.raises(ValueError):
        Control(catalog, 300, "joint")


def test_controller_does_not_replace_pending_donor_when_ranking_changes(catalog):
    control = Control(catalog, 200, "joint")
    control.publish("a", 100, [candidate("a", "cold", 0.01)])
    control.publish("b", 100, [candidate("b", "warm", 0.5)])
    assert control.plan(100) == 1
    control.publish("a", 100, [candidate("a", "cold", 1)])
    assert control.plan(100) == 0
    assert control.commands("b") == []
    # A command can expire before an idle donor wakes up. Retry the same
    # unchanged page version rather than excluding it forever by UNIQUE key.
    command_id = control.commands("a")[0][0]
    control.ack(command_id, "stale")
    control.publish("a", 100, [candidate("a", "cold", 0.01)])
    assert control.plan(100) == 1
    assert control.commands("a")[0][0] == command_id


def test_full_store_planner_can_save_a_later_models_prefix(tmp_path):
    catalog = Catalog(tmp_path / "admission.sqlite", 300, "run", model_floor_bytes=100)
    for i in range(3):
        key = str(i)
        ticket = catalog.reserve(key, "llama", 100)
        assert catalog.publish(key, ticket)
    control = Control(catalog, 300, "joint")
    control.publish("qwen", 300, [candidate("qwen", str(i), 1) for i in range(3)])
    assert control.plan(300) == 3
    # There is room for two pages above Llama's protected floor. All three
    # candidates must not reuse the same apparent replacement headroom.
    assert [row[3] for row in control.commands("qwen")] == ["demote", "demote", "drop"]
    assert control.plan(300) == 0
    assert catalog.snapshot()["occupied_and_reserved_bytes"] == 300


def test_admission_credit_excludes_pins_pending_deletes_and_object_fragments(tmp_path):
    catalog = Catalog(tmp_path / "credit.sqlite", 60, "run", model_floor_bytes=10)
    for key, owner, size in [("pinned", "llama", 10), ("excess", "llama", 10),
                             ("deleting", "llama", 10), ("pending", "llama", 10),
                             ("chunk-a", "other", 7), ("chunk-b", "other", 8)]:
        ticket = catalog.reserve(key, owner, size)
        assert ticket
        if key != "pending":
            assert catalog.publish(key, ticket)
    assert catalog.pin("pinned")
    assert catalog.retire("deleting")
    with catalog.transaction() as db:
        # Free=5, evictable Llama excess=10. Neither 7/8-byte object can
        # leave the other owner's 10-byte floor, despite 5 bytes of excess.
        assert catalog.admission_capacity(db, "qwen") == 15
        assert catalog.admission_capacity(db, "other") == 30


def test_legacy_admission_remains_an_explicit_control(tmp_path):
    catalog = Catalog(tmp_path / "legacy.sqlite", 100, "run")
    ticket = catalog.reserve("old", "llama", 100)
    assert catalog.publish("old", ticket)
    control = Control(catalog, 100, "joint", store_admission_mode="free")
    control.publish("qwen", 100, [candidate("qwen", "new", 1)])
    assert control.plan(100) == 1
    assert control.commands("qwen")[0][3] == "drop"
    with pytest.raises(ValueError, match="admission mode"):
        Control(catalog, 100, "joint", store_admission_mode="reclaimable")


def test_pending_demotions_consume_replacement_headroom(tmp_path):
    catalog = Catalog(tmp_path / "pending-plan.sqlite", 200, "run", model_floor_bytes=100)
    for i in range(2):
        ticket = catalog.reserve(str(i), "llama", 100)
        assert catalog.publish(str(i), ticket)
    control = Control(catalog, 200, "independent")
    pages = [candidate("qwen", str(i), 1) for i in range(2)]
    control.publish("qwen", 200, pages)
    assert control.plan(100) == 1
    assert control.commands("qwen")[0][3] == "demote"
    assert control.plan(200) == 1
    assert [row[3] for row in control.commands("qwen")] == ["demote", "drop"]


def test_native_samples_preserve_memory_gauges_and_counter_meanings(catalog):
    from benchmarks.hybrid_metrics import snapshot
    control = Control(catalog, 200, "joint")
    native = {"pool": {"mapped_bytes": 100, "reserved_mapped_bytes": 50,
                       "total_mapped_bytes": 150},
              "operations": {"manager_page_releases_total": 7},
              "physical_map_unmap_counters_available": False}
    control.publish("a", 150, [], native=native)
    metrics = snapshot(catalog.path)
    sample = metrics["native_samples"]["a"]
    assert {key: sample[key] for key in native} == native
    assert metrics["models"][0][:2] == ("a", 150)


@pytest.fixture
def connector_module(monkeypatch):
    """Exercise adapter behavior with real CPU tensors and stubbed engine APIs.

    The stubs model vLLM 0.30's worker-to-scheduler spec conversion and RPC
    hooks. These tests do not claim to execute vLLM, CUDA, or native Mooncake.
    """
    pytest.importorskip("torch")
    names = ["vllm.distributed.kv_transfer.kv_connector.v1.base",
             "vllm.v1.core.kv_cache_utils", "vllm.v1.kv_cache_interface",
             "vllm.v1.engine.core", "kvcached.integration.vllm.model_runner_v2",
             "kvcached.utils", "mooncake.store"]
    for name in names:
        parts = name.split(".")
        for length in range(1, len(parts) + 1):
            path = ".".join(parts[:length])
            if path not in sys.modules:
                monkeypatch.setitem(sys.modules, path, types.ModuleType(path))
    base = sys.modules[names[0]]
    class Role(enum.Enum):
        SCHEDULER = 0
        WORKER = 1
    class Base:
        def __init__(self, config, role, cache):
            self.role, self._kv_cache_config = role, cache
    for name, value in {"KVConnectorBase_V1": Base, "KVConnectorRole": Role,
                        "KVConnectorMetadata": type("Metadata", (), {}),
                        "KVConnectorHandshakeMetadata": type("Handshake", (), {}),
                        "SupportsHMA": type("SupportsHMA", (), {})}.items():
        monkeypatch.setattr(base, name, value, raising=False)
    def collapse(configs):
        config = copy.deepcopy(configs[0])
        for group in config.kv_cache_groups:
            if hasattr(group.kv_cache_spec, "kv_cache_specs"):
                group.kv_cache_spec = next(iter(group.kv_cache_spec.kv_cache_specs.values()))
        return config
    utils = sys.modules[names[1]]
    monkeypatch.setattr(utils, "generate_scheduler_kv_cache_config", collapse, raising=False)
    monkeypatch.setattr(utils, "resolve_kv_cache_block_sizes", lambda *a: (16, 16), raising=False)
    monkeypatch.setattr(sys.modules[names[2]], "group_kernel_blocks", lambda t, n: t, raising=False)
    class Engine:
        def _kvcached_install_ordered_unmap(self):
            self.native_attached = True
    monkeypatch.setattr(sys.modules[names[3]], "EngineCore", Engine, raising=False)
    monkeypatch.setattr(sys.modules[names[4]], "cache_geometry",
                        lambda c: types.SimpleNamespace(page_bytes=32768), raising=False)
    monkeypatch.setattr(sys.modules[names[5]], "PAGE_SIZE", 2097152, raising=False)
    monkeypatch.setattr(sys.modules[names[5]], "get_page_size_for_block", lambda b, p: p, raising=False)
    class NativeStore(Store):
        def setup(self, *args):
            return 0
    monkeypatch.setattr(sys.modules[names[6]], "MooncakeDistributedStore", NativeStore, raising=False)
    name = "hybrid_cache._connector_test"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "hybrid_cache/connector.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "version", lambda package: {"vllm": "0.30.0", "kvcached": "0.1.6"}[package])
    return module


def test_worker_identity_reaches_scheduler_after_spec_collapse(connector_module, tmp_path, monkeypatch):
    m, ns = connector_module, types.SimpleNamespace
    monkeypatch.setattr(m.socket, "gethostbyname", lambda _: "127.0.0.1")
    config = {"catalog": str(tmp_path / "identity.sqlite"), "namespace": "run",
              "store_admission_bytes": 4096, "gpu_kv_bytes": 4096, "policy": "independent",
              "staging_bytes_per_engine": 4096, "mooncake": {
                  "metadata_server": "P2PHANDSHAKE", "global_segment_size": 4096,
                  "local_buffer_size": 4096, "master_server_address": "127.0.0.1:50063"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    for key, value in {"HYBRID_CONFIG_PATH": str(path), "HYBRID_MODEL_FINGERPRINT": "weights",
                       "ENABLE_KVCACHED": "true"}.items():
        monkeypatch.setenv(key, value)
    vllm = ns(parallel_config=ns(world_size=1), scheduler_config=ns(async_scheduling=False),
              kv_transfer_config=ns(kv_load_failure_policy="recompute"),
              cache_config=ns(prefix_caching_hash_algo="sha256", cache_dtype="auto",
                              get_resolved_kv_cache_layout=lambda: "BLNHC"),
              model_config=ns(hf_config=ns(to_dict=lambda: {"model": "llama"}), dtype="bfloat16"),
              attention_config="default")
    spec = ns(block_size=16, mamba_cache_mode="align")
    cache = ns(prefix_cacheable_group_ids=(0,), kv_cache_groups=[ns(
        layer_names=["layer"], kv_cache_spec=ns(block_size=16, kv_cache_specs={"layer": spec}))])
    scheduler_cache = sys.modules["vllm.v1.core.kv_cache_utils"].generate_scheduler_kv_cache_config([cache])
    worker = m.HybridConnector(vllm, m.KVConnectorRole.WORKER, cache)
    try:
        scheduler = m.HybridConnector(vllm, m.KVConnectorRole.SCHEDULER, scheduler_cache)
        with pytest.raises(RuntimeError, match="handshake"):
            scheduler.key(b"prefix")
        handshake = worker.get_handshake_metadata()
        scheduler.set_xfer_handshake_metadata({0: handshake})
        assert scheduler.key(b"prefix") == worker.key(b"prefix")
        for invalid in [{}, {1: handshake}, {0: replace(handshake, block_size=32)},
                        {0: replace(handshake, namespace="different-run")}]:
            with pytest.raises(ValueError):
                scheduler.set_xfer_handshake_metadata(invalid)
    finally:
        worker.shutdown()


def test_finished_prefix_audit_uses_prompt_and_physical_block_boundaries(connector_module, tmp_path):
    m = connector_module
    connector = m.HybridConnector.__new__(m.HybridConnector)
    connector.config = {"audit_prefixes": True, "namespace": "run"}
    connector.catalog = Catalog(tmp_path / "audit.sqlite", 1000, "run")
    connector.model, connector.identity = "model", "0" * 64
    connector.block_size, connector.hash_size = 32, 16
    connector.matches = {"request": ([], 0)}
    request = types.SimpleNamespace(request_id="request", prompt_token_ids=list(range(65)),
                                    block_hashes=[b"half", b"first", b"half-2", b"second", b"output"])
    assert connector.request_finished_all_groups(request, ()) == (False, None)
    with connector.catalog.transaction() as db:
        owner, prompt, tokens, size, keys = db.execute("SELECT * FROM prefix_manifests").fetchone()
    assert (owner, prompt, tokens, size) == ("model", digest(list(range(65))), 65, 32)
    assert json.loads(keys) == [connector.key(b"first"), connector.key(b"second")]
    assert not connector.matches


def test_engine_hook_attaches_current_connector_once(connector_module, monkeypatch):
    m = connector_module
    engine_class = sys.modules["vllm.v1.engine.core"].EngineCore
    monkeypatch.setattr(m, "EngineState", lambda connector, engine: (connector, engine))
    first, second = (object.__new__(m.HybridConnector) for _ in range(2))
    first.state = second.state = None
    first._install_engine_hook()
    hook = engine_class._kvcached_install_ordered_unmap
    second._install_engine_hook()
    assert engine_class._kvcached_install_ordered_unmap is hook
    for connector in [first, second, None]:
        engine = engine_class()
        engine.scheduler = types.SimpleNamespace(connector=connector)
        engine._kvcached_install_ordered_unmap()
        assert engine.native_attached
        if connector:
            assert connector.state == (connector, engine)


@pytest.mark.parametrize("duplicate", [False, True])
def test_eviction_snapshots_native_hash_index(connector_module, catalog, duplicate):
    m, ns = connector_module, types.SimpleNamespace
    prefix = b"p" * 32
    keys = [prefix + group.to_bytes(4, "big") for group in range(2)]
    blocks = [ns(block_id=1, ref_cnt=0), ns(block_id=2, ref_cnt=0)]
    pinned = ns(block_id=3, ref_cnt=1)
    index = {keys[0]: blocks[0], keys[1]: ({3: pinned, 2: blocks[1]} if duplicate else blocks[1])}
    state = object.__new__(m.EngineState)
    state.pool = ns(_cached_blocks={}, cached_block_hash_to_block=ns(_cache=index),
                    _block_id_to_key={1: keys[0], 2: keys[1]},
                    _evictable_blocks={b.block_id: b for b in blocks},
                    kv_block_pool=[None, *blocks, pinned],
                    _page_eviction=ns(page_id=lambda bid: bid))
    snapshots = []
    def rpc(fn, args):
        snapshots.append(args)
        return [True]
    state.engine = ns(model_executor=ns(collective_rpc=rpc))
    state.connector = ns(group_ids=(0, 1), groups=[None, None], key=lambda h: h.hex(),
                         config={"policy": "independent"})
    state.model, state.catalog, state.forced_action = "model", catalog, None
    state.page = lambda pid: ([pid], "version")
    state.original_evict = lambda ids: len(ids)
    assert state.evict([1, 2]) == 2
    assert snapshots == [({prefix.hex(): [1, 2]}, {"1": [prefix.hex()], "2": [prefix.hex()]})]
    # A group with only a live request's block cannot form a saved bundle.
    index[keys[1]] = pinned
    snapshots.clear()
    state.evict([1])
    assert snapshots == []


def test_allocation_reuses_mapped_reserve_before_planning_donors(connector_module):
    state = object.__new__(connector_module.EngineState)
    state.hard_budget = False
    state.tick = lambda **kw: None
    planned = []
    state.control = types.SimpleNamespace(plan=planned.append)
    state.manager = types.SimpleNamespace(num_avail_blocks=0, reserved_blocks=[],
        block_mem_size=32768, page_size=2097152, num_layers=16, num_kv_buffers=1,
        page_allocator=types.SimpleNamespace(get_num_reserved_pages=lambda: 1))
    state.original_allocate = lambda n: n
    assert state.allocate(64) == 64
    assert planned == [0]
    state.allocate(65)
    assert planned == [0, 33554432]


def test_global_first_asks_donors_before_reusing_own_cache(connector_module, catalog):
    state = object.__new__(connector_module.EngineState)
    state.model, state.catalog = "qwen", catalog
    state.tick = lambda **kw: None
    state.connector = types.SimpleNamespace(config={"global_first": True})
    grants, queued, pending = [], [0], [0]
    state.lend_plan = lambda additional, others_only=False: queued[0]
    state.control = types.SimpleNamespace(
        acquire_growth=lambda model, n: grants.pop(0) if grants else False,
        pending_elsewhere=lambda model: pending[0])
    grants[:] = [True]
    assert state._global_first(100) == "granted"
    queued[0] = 1
    assert state._global_first(100) == "wait"       # a donor was just asked
    queued[0], pending[0] = 0, 1
    assert state._global_first(100) == "wait"       # a donor is still working
    pending[0] = 0
    assert state._global_first(100) == "local"      # nobody will give memory
    state.connector.config["global_first"] = False
    queued[0] = 1
    assert state._global_first(100) == "local"      # off: original behavior


def test_reclaim_unmaps_reserve_before_acknowledging_donor(connector_module, catalog):
    state = object.__new__(connector_module.EngineState)
    calls = []
    state.model, state.catalog = "model", catalog
    state.control = types.SimpleNamespace(
        commands=lambda _: [(1, "7", "v", "demote", time.time())],
        ack=lambda *args: calls.append(("ack", *args)), publish=lambda *a, **kw: None)
    state.page = lambda _: ([1, 2], "v")
    state.evict = lambda bids: calls.append(("evict", bids))
    state.manager = types.SimpleNamespace(trim=lambda: calls.append(("trim",)),
        page_size=2097152, num_layers=16, num_kv_buffers=1,
        observability_snapshot_dict=lambda **kw: {"total_mapped_bytes": 0},
        operation_snapshot_dict=lambda **kw: {}, page_allocator=object())
    state.connector = types.SimpleNamespace(config={})
    state.pool = types.SimpleNamespace(_page_eviction=types.SimpleNamespace(pages={}))
    state.seen = {}
    state.tick(force=True)
    assert calls == [("evict", [1, 2]), ("trim",), ("ack", 1, "executed")]


@pytest.mark.parametrize("restore_mode", ["legacy", "packed"])
def test_dense_connector_restore_preserves_neighboring_blocks(connector_module, tmp_path, monkeypatch, restore_mode):
    m = connector_module
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    connector = object.__new__(m.HybridConnector)
    connector.model, connector.group_ids, connector.groups = "model", (0, 1), [None, None]
    connector.config = {"staging_bytes_per_engine": 1048576, "restore_mode": restore_mode}
    connector.catalog = Catalog(tmp_path / "tensors.sqlite", 1048576, "run")
    connector.tier = Tier(Store(), connector.catalog, "model", 1048576)
    connector.page_bytes, connector.page_size = 32768, 2097152
    connector.received, connector.errors = set(), set()
    # Interleaved attention layers and two recurrent-state tensors form one
    # atomic bundle. Restore into another slot, leaving its neighbors intact.
    attention = torch.arange(4 * 3 * 32, dtype=torch.bfloat16).reshape(4, 3, 32)
    recurrent = torch.arange(4 * 2 * 8, dtype=torch.float32).reshape(4, 2, 8)
    connector.tensors = {0: [(str(i), attention[:, i]) for i in range(3)],
                         1: [(f"state{i}", recurrent[:, i]) for i in range(2)]}
    original_attn, original_state = attention.clone(), recurrent.clone()
    try:
        connector.snapshot({"key": [1, 1], "second": [3, 3]}, {"page": ["key", "second"]})
        # Drain writes before the simulated remote lookup.
        store = connector.tier.store
        connector.tier.close()
        connector.tier = Tier(store, connector.catalog, "model", 1048576)
        assert connector.catalog.contains(["key"]) == {"key"}
        metadata = m.Metadata([m.Load("request", ["key"], ([2], [2]), 0)])
        connector._get_connector_metadata = lambda: metadata
        connector.start_load_kv(None)
        assert not connector.get_block_ids_with_load_errors()
        assert connector.get_finished(set()) == (set(), {"request"})
        assert torch.equal(attention[2], original_attn[1])
        assert torch.equal(recurrent[2], original_state[1])
        assert torch.equal(attention[[0, 1, 3]], original_attn[[0, 1, 3]])
        assert torch.equal(recurrent[[0, 1, 3]], original_state[[0, 1, 3]])
        metadata.loads = [m.Load("batch", ["key", "second"], ([2, 1], [2, 1]), 0)]
        connector.start_load_kv(None)
        assert not connector.get_block_ids_with_load_errors()
        assert torch.equal(attention[[2, 1]], original_attn[[1, 3]])
        assert torch.equal(recurrent[[2, 1]], original_state[[1, 3]])
        before = attention.clone(), recurrent.clone()
        metadata.loads = [m.Load("null-state", ["key"], ([2], [0]), 0)]
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {2}
        assert torch.equal(attention, before[0]) and torch.equal(recurrent, before[1])
        # Corruption must reject the whole multi-group bundle before any copy.
        metadata.loads = [m.Load("corrupt", ["key", "second"], ([2, 1], [2, 1]), 0)]
        store.data["second"] = store.data["second"][:-1] + b"x"
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {1, 2}
        assert torch.equal(attention, before[0]) and torch.equal(recurrent, before[1])
    finally:
        connector.tier.close()


def test_batch_read_timeout_preserves_all_pins(catalog):
    store = Store()
    tier = Tier(store, catalog, "model", 512, timeout_s=.02)
    for key in ("a", "b"):
        ticket = catalog.reserve(key, "model", 16)
        catalog.publish(key, ticket)
        store.data[key] = b"payload"
    gate = threading.Event()
    store.before_get = lambda: gate.wait(2)
    try:
        assert tier.get_many(["a", "b"]) is None
        assert catalog.retire("a") is None
        assert catalog.retire("b") is None
        assert catalog.snapshot()["occupied_and_reserved_bytes"] == 32
        gate.set()
    finally:
        gate.set()
        tier.close()
    assert not store.data
    assert catalog.snapshot()["occupied_and_reserved_bytes"] == 0


def test_batch_read_admission_is_atomic(catalog):
    ticket = catalog.reserve("a", "model", 16)
    catalog.publish("a", ticket)
    assert not catalog.pin_many(["a", "missing"], 512)
    assert not catalog.pin_many(["a"], 15)
    assert catalog.retire("a") is not None


def test_zero_copy_unpack_owns_payload_and_checks_integrity():
    payload = pack("key", [("attention", b"abc"), ("state", b"xyz")])
    views = unpack("key", payload, [("attention", 3), ("state", 3)], zero_copy=True)
    assert all(isinstance(view, memoryview) and view.obj is payload for view in views)
    assert [bytes(view) for view in views] == [b"abc", b"xyz"]
    with pytest.raises(ValueError):
        unpack("key", payload[:-1] + b"!", [("attention", 3), ("state", 3)], zero_copy=True)


def test_shared_growth_leases_are_atomic_and_never_expire(catalog):
    control = Control(catalog, 100, "independent")
    control.publish("a", 20, [])
    control.publish("b", 20, [])
    def acquire(model):
        return control.acquire_growth(model, 40)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(acquire, ["a", "b"]))
    assert sum(results) == 1
    winner = "a" if results[0] else "b"
    loser = "b" if results[0] else "a"
    assert not control.acquire_growth(loser, 40)
    control.publish(winner, 60, [])
    assert not control.acquire_growth(loser, 21)
    assert control.acquire_growth(loser, 20)
    control.publish(loser, 40, [])
    with catalog.transaction() as db:
        assert db.execute("SELECT peak_committed_bytes FROM budget_audit").fetchone()[0] == 100
        assert not db.execute("SELECT * FROM growth_leases").fetchall()
    control.finish(winner)
    assert control.acquire_growth(loser, 60)


def test_failed_batch_validation_waits_for_other_native_reads(catalog):
    store = Store()
    tier = Tier(store, catalog, "model", 512, timeout_s=.02)
    gate = threading.Event()
    reading = threading.Event()
    for key in ("bad", "slow"):
        ticket = catalog.reserve(key, "model", 16)
        catalog.publish(key, ticket)
        store.data[key] = b"payload"
    def validate(key, value):
        if key == "bad":
            raise ValueError("corrupt bundle")
        reading.set()
        gate.wait(2)
        return value
    try:
        assert tier.get_many(["bad", "slow"], validate=validate) is None
        assert reading.wait(1)
        assert catalog.retire("slow") is None
        with catalog.transaction() as db:
            assert db.execute("SELECT readers FROM objects WHERE key='slow'").fetchone()[0] == 1
    finally:
        gate.set()
        tier.close()
    assert "slow" not in store.data


def test_acknowledged_snapshots_skip_redundant_gpu_gather(connector_module, tmp_path, monkeypatch):
    m = connector_module
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    connector = object.__new__(m.HybridConnector)
    connector.model = 'model'
    connector.catalog = Catalog(tmp_path / 'snapshot.sqlite', 1024, 'run')
    connector.tier = Tier(Store(), connector.catalog, 'model', 131072)
    connector._views = lambda ids: [('tensor', torch.tensor([1, 2], dtype=torch.int32))]
    try:
        connector.snapshot({'key': [1]}, {'page': ['key']})
        connector.tier.close()
        connector.tier = Tier(connector.tier.store, connector.catalog, 'model', 131072)
        assert connector.catalog.contains(['key']) == {'key'}
        connector._views = lambda ids: (_ for _ in ()).throw(AssertionError('redundant GPU read'))
        assert connector.snapshot({'key': [1]}, {'page': ['key']}) is True
    finally:
        connector.tier.close()
    assert connector.catalog.snapshot()['counters']['model.blocks_demoted_total'] == 1


def test_zero_growth_lease_caps_native_allocator_before_reusing_cache(connector_module, catalog, monkeypatch):
    class Exhausted(Exception):
        pass
    monkeypatch.setattr(sys.modules['kvcached.utils'], 'KVCachePoolExhausted', Exhausted, raising=False)
    state = object.__new__(connector_module.EngineState)
    state.hard_budget, state.model = True, 'model'
    state.pool = types.SimpleNamespace(_evictable_blocks=dict.fromkeys(range(32)))
    limits = []
    state.manager = types.SimpleNamespace(num_avail_blocks=0, reserved_blocks=[],
        block_mem_size=2, page_size=64, num_layers=1, num_kv_buffers=1,
        page_allocator=types.SimpleNamespace(get_num_reserved_pages=lambda: 0),
        observability_snapshot_dict=lambda **kw: {'total_mapped_bytes': 64},
        memory_limit_state=lambda: {'revision': -1},
        set_memory_limit=lambda size, **kw: limits.append(size))
    state.control = Control(catalog, 64, 'independent')
    state.tick = lambda **kw: state.control.publish('model', 64, [])
    def allocate(n):
        assert limits[-1] == 64  # cannot use unrelated spare driver memory
        return list(range(n))
    state.original_allocate = allocate
    assert state.allocate(16) == list(range(16))
    assert limits == [64]
    with catalog.transaction() as db:
        assert not db.execute('SELECT * FROM growth_leases').fetchall()


def test_scheduler_can_request_growth_beyond_previous_native_cap(connector_module):
    state = object.__new__(connector_module.EngineState)
    state.manager = types.SimpleNamespace(_get_num_alloced_blocks=lambda: 40, reserved_blocks=[])
    state.pool = types.SimpleNamespace(kv_block_pool=[None] * 64,
                                       _evictable_blocks=dict.fromkeys(range(20)))
    # 24 unused logical slots plus 20 reusable cached slots. This is optimistic
    # scheduler preflight; allocate still needs the shared byte lease.
    assert state.num_free() == 44


def test_free_shared_capacity_preserves_warmed_prefix_slots(connector_module, catalog, monkeypatch):
    class Exhausted(Exception):
        pass
    monkeypatch.setattr(sys.modules['kvcached.utils'], 'KVCachePoolExhausted', Exhausted, raising=False)
    state = object.__new__(connector_module.EngineState)
    state.hard_budget, state.model = True, 'model'
    state.pool = types.SimpleNamespace(_evictable_blocks=dict.fromkeys(range(32)))
    resident = [64]
    limits = []
    state.manager = types.SimpleNamespace(num_avail_blocks=0, reserved_blocks=[],
        block_mem_size=2, page_size=64, num_layers=1, num_kv_buffers=1,
        page_allocator=types.SimpleNamespace(get_num_reserved_pages=lambda: 0),
        observability_snapshot_dict=lambda **kw: {'total_mapped_bytes': resident[0]},
        memory_limit_state=lambda: {'revision': -1},
        set_memory_limit=lambda size, **kw: limits.append(size))
    state.control = Control(catalog, 128, 'independent')
    state.tick = lambda **kw: state.control.publish('model', resident[0], [])
    def allocate(n):
        assert limits[-1] == 128  # use free shared bytes instead of evicting warm slots
        resident[0] = 128
        return list(range(n))
    state.original_allocate = allocate
    assert state.allocate(16) == list(range(16))
    assert len(state.pool._evictable_blocks) == 32
    assert limits == [128]
