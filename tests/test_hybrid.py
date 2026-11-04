from concurrent.futures import ThreadPoolExecutor
import threading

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
