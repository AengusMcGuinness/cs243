import threading
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from hybrid_cache.staging import SlabPool, copy_segments
from test_hybrid import connector_module, Store
from hybrid_cache.core import Catalog, Tier


def test_staging_reuses_only_released_owned_memory():
    pool = SlabPool(1024)
    first = pool.acquire(128)
    address = first.tensor.data_ptr()
    first.tensor.fill_(17)
    with pytest.raises(RuntimeError, match="completion fence"):
        pool.acquire(64)
    with pytest.raises(RuntimeError, match="completion fence"):
        pool.close()
    first.release()
    with pytest.raises(RuntimeError, match="not active"):
        first.release()
    second = pool.acquire(64)
    assert second.reused and second.tensor.data_ptr() == address
    assert second.tensor.numel() == 64
    assert second.tensor.eq(17).all()
    second.release()
    assert pool.allocations == 1 and pool.reuses == 1
    pool.close()
    assert pool.capacity_bytes == 0
    with pytest.raises(RuntimeError, match="closed"):
        pool.acquire(64)


def test_staging_growth_is_bounded_and_allocation_failure_can_retry():
    sizes = []
    def allocate(size):
        sizes.append(size)
        if len(sizes) == 2:
            raise RuntimeError("simulated allocation failure")
        return torch.empty(size, dtype=torch.uint8)
    pool = SlabPool(200, allocator=allocate)
    pool.acquire(64).release()
    with pytest.raises(RuntimeError, match="allocation failure"):
        pool.acquire(100)
    assert pool.capacity_bytes == 0
    pool.acquire(100).release()
    assert pool.capacity_bytes == 100
    pool.acquire(180).release()
    assert pool.capacity_bytes == 200
    assert pool.peak_bytes == 200
    for size in [0, -1, 201, True, 1.5]:
        with pytest.raises(ValueError, match="staging budget"):
            pool.acquire(size)
    assert sizes == [64, 128, 100, 200]


def test_staging_prewarm_touches_only_bounded_cpu_memory():
    pool = SlabPool(1024)
    pool.prewarm(768)
    lease = pool.acquire(512)
    assert lease.reused and pool.allocations == 1
    assert lease.tensor.eq(0).all()
    assert pool.capacity_bytes == 768
    lease.release()
    with pytest.raises(ValueError, match="staging budget"):
        pool.prewarm(1025)


def test_staging_lease_admission_is_atomic():
    pool = SlabPool(128)
    entered = threading.Barrier(2)
    release = threading.Event()
    accepted = []
    def borrow():
        entered.wait(timeout=2)
        try:
            lease = pool.acquire(128)
        except RuntimeError:
            accepted.append(False)
            release.set()
        else:
            accepted.append(True)
            release.wait(timeout=2)
            lease.release()
    threads = [threading.Thread(target=borrow) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
        assert not thread.is_alive()
    assert sorted(accepted) == [False, True]
    assert pool.allocations == 1


def test_copy_segments_copies_memoryviews_and_checks_length():
    destination = torch.empty(12, dtype=torch.uint8)
    source = b"hello world!"
    copy_segments(destination.numpy(), [memoryview(source)[:5], source[5:]])
    assert bytes(destination.numpy()) == source
    with pytest.raises(ValueError, match="exceeds"):
        copy_segments(bytearray(3), [b"four"])
    with pytest.raises(ValueError, match="do not fill"):
        copy_segments(bytearray(4), [b"few"])


def _connector(m, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    connector = object.__new__(m.HybridConnector)
    connector.model, connector.group_ids, connector.groups = "model", (0,), [None]
    connector.config = {"staging_bytes_per_engine": 1048576, "restore_mode": "packed"}
    connector.catalog = Catalog(tmp_path / "staging.sqlite", 1048576, "run")
    connector.tier = Tier(Store(), connector.catalog, "model", 1048576)
    connector.page_bytes, connector.page_size = 32768, 2097152
    connector.received, connector.errors = set(), set()
    connector.state = None
    tensor = torch.arange(4 * 32, dtype=torch.float32).reshape(4, 32)
    connector.tensors = {0: [("attention", tensor)]}
    connector.snapshot({"key": [1]}, {"page": ["key"]})
    connector.tier.close()
    connector.tier = Tier(connector.tier.store, connector.catalog, "model", 1048576)
    connector._get_connector_metadata = lambda: m.Metadata([m.Load("request", ["key"], ([2],), 0)])
    return connector, tensor


def test_connector_reuses_slab_after_success_and_fences_scatter_failure(connector_module, tmp_path, monkeypatch):
    connector, tensor = _connector(connector_module, tmp_path, monkeypatch)
    try:
        connector.start_load_kv(None)
        pool = connector._restore_staging
        connector.start_load_kv(None)
        assert not connector.errors
        assert pool.allocations == 1 and pool.reuses == 1
        fences = []
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: fences.append("fenced"))
        original = connector._restore_packed
        def scatter_failure(*args, **kwargs):
            raise RuntimeError("simulated scatter failure")
        connector._restore_packed = scatter_failure
        connector.start_load_kv(None)
        assert fences == ["fenced"]
        assert connector.get_block_ids_with_load_errors() == {2}
        assert pool._active is None
        connector._restore_packed = original
        connector.start_load_kv(None)
        assert not connector.errors
        assert torch.equal(tensor[2], tensor[1])
    finally:
        connector.shutdown()


def test_connector_retains_slab_if_error_fence_fails(connector_module, tmp_path, monkeypatch):
    connector, _ = _connector(connector_module, tmp_path, monkeypatch)
    def failed_fence():
        raise RuntimeError("simulated unfinished device work")
    monkeypatch.setattr(torch.cuda, "synchronize", failed_fence)
    try:
        connector.start_load_kv(None)
        pool = connector._restore_staging
        assert connector.get_block_ids_with_load_errors() == {2}
        with pytest.raises(RuntimeError, match="completion fence"):
            pool.acquire(128)
        with pytest.raises(RuntimeError, match="completion fence"):
            pool.close()
        assert pool.capacity_bytes > 0
    finally:
        # The mock transfer has completed; explicitly simulate its fence so
        # this test does not leave an owned lease or catalog connection open.
        if getattr(connector, "_restore_staging", None) is not None:
            connector._restore_staging._active.release()
        connector.shutdown()


def test_worker_cache_registration_prewarms_before_restore(connector_module, tmp_path, monkeypatch):
    connector, tensor = _connector(connector_module, tmp_path, monkeypatch)
    connector.config["restore_staging_prewarm_bytes"] = 768
    connector.groups = [SimpleNamespace(layer_names=["layer"])]
    connector._kv_cache_config = SimpleNamespace(num_blocks=4)
    try:
        connector.register_kv_caches({"layer": tensor})
        pool = connector._restore_staging
        assert pool.capacity_bytes == 768 and pool.allocations == 1
        lease = pool.acquire(128)
        assert lease.reused and lease.tensor.eq(0).all()
        lease.release()
    finally:
        connector.shutdown()
