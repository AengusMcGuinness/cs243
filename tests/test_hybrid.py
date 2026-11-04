from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import copy
import enum
import importlib.util
import json
from pathlib import Path
import sys
import threading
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

    def remove(self, key):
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


def test_dense_connector_restore_preserves_neighboring_blocks(connector_module, tmp_path, monkeypatch):
    m = connector_module
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    connector = object.__new__(m.HybridConnector)
    connector.model, connector.group_ids, connector.groups = "model", (0, 1), [None, None]
    connector.config = {"staging_bytes_per_engine": 1048576}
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
        connector.snapshot({"key": [1, 1]}, {"page": ["key"]})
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
        before = attention.clone(), recurrent.clone()
        metadata.loads = [m.Load("null-state", ["key"], ([2], [0]), 0)]
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {2}
        assert torch.equal(attention, before[0]) and torch.equal(recurrent, before[1])
        # Corruption must reject the whole multi-group bundle before any copy.
        metadata.loads = [m.Load("corrupt", ["key"], ([2], [2]), 0)]
        store.data["key"] = store.data["key"][:-1] + b"x"
        connector.start_load_kv(None)
        assert connector.get_block_ids_with_load_errors() == {2}
        assert torch.equal(attention, before[0]) and torch.equal(recurrent, before[1])
    finally:
        connector.tier.close()
