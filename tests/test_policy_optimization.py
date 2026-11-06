"""Concurrency and budget invariants for set-based catalog/heap planning."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading

import pytest

from hybrid_cache.core import Candidate, Catalog, Tier, choose
from hybrid_cache.control import Control


def seed(catalog, count=1005):
    keys = [f'prefix-{i:05}' for i in range(count)]
    with catalog.transaction() as db:
        db.executemany("INSERT INTO objects VALUES (?, 'model', 16, 'ready', ?, ?, 0)",
                       [(key, 'generation-' + key, i) for i, key in enumerate(keys)])
    return keys


def test_multichunk_lease_holds_every_generation_until_last_reader(tmp_path):
    catalog = Catalog(tmp_path / 'batch.sqlite', 100_000, 'test')
    keys = seed(catalog)
    assert catalog.contains(keys + keys + ['missing']) == set(keys)
    assert catalog.pin_many(keys, 100_000)
    assert catalog.pin_many(keys, 100_000)
    doomed = [keys[0], keys[500], keys[-1]]
    for key in doomed:
        assert catalog.retire(key) is None
    assert catalog.unpin_many(keys) == []
    # Preserve caller order for deletion tickets across all SQL chunks.
    deferred = catalog.unpin_many(reversed(keys))
    assert deferred == [(key, 'generation-' + key) for key in reversed(doomed)]
    with catalog.transaction(write=False) as db:
        assert db.execute('SELECT MAX(readers) FROM objects').fetchone()[0] == 0
    assert catalog.contains(doomed) == set()
    assert catalog.contains(keys) == set(keys) - set(doomed)


@pytest.mark.parametrize('reason', ['missing', 'budget'])
def test_multichunk_pin_rejection_never_takes_a_partial_lease(tmp_path, reason):
    catalog = Catalog(tmp_path / 'atomic.sqlite', 100_000, 'test')
    keys = seed(catalog)
    requested = keys + ['missing'] if reason == 'missing' else keys
    budget = 100_000 if reason == 'missing' else 16 * len(keys) - 1
    assert not catalog.pin_many(requested, budget)
    assert catalog.retire(keys[0]) == (keys[0], 'generation-' + keys[0])
    with catalog.transaction(write=False) as db:
        assert db.execute('SELECT MAX(readers) FROM objects').fetchone()[0] == 0


def test_duplicate_unpin_cannot_release_another_requests_lease(tmp_path):
    catalog = Catalog(tmp_path / 'duplicate.sqlite', 100_000, 'test')
    keys = seed(catalog, 1)
    assert catalog.pin_many(keys, 16)
    assert catalog.pin_many(keys, 16)
    with pytest.raises(ValueError, match='duplicate'):
        catalog.unpin_many(keys + keys)
    assert catalog.retire(keys[0]) is None
    assert catalog.unpin_many(keys) == []
    assert catalog.unpin_many(keys) == [(keys[0], 'generation-' + keys[0])]


def test_lookup_uses_wal_snapshot_without_waiting_for_writer(tmp_path):
    catalog = Catalog(tmp_path / 'snapshot.sqlite', 100_000, 'test')
    keys = seed(catalog, 1)
    with ThreadPoolExecutor(1) as executor:
        with catalog.transaction() as writer:
            writer.execute("UPDATE objects SET state='deleting'")
            # The uncommitted writer owns SQLite's write lock. A demand
            # lookup must see the previous committed snapshot immediately.
            assert executor.submit(catalog.contains, keys).result(timeout=1) == set(keys)
        assert catalog.contains(keys) == set()


def test_all_owner_admission_hints_share_one_floor_safe_snapshot(tmp_path):
    catalog = Catalog(tmp_path / 'floors.sqlite', 100, 'test', model_floor_bytes=20)
    with catalog.transaction() as db:
        db.executemany("INSERT INTO objects VALUES (?,?,?,?,?, ?,0)", [
            ('a1', 'a', 13, 'ready', 'a1', 1),
            ('a2', 'a', 12, 'ready', 'a2', 2),
            ('a3', 'a', 20, 'ready', 'a3', 3),
            ('b1', 'b', 15, 'ready', 'b1', 4),
            ('b2', 'b', 15, 'ready', 'b2', 5),
            ('pending', 'c', 10, 'pending', 'c1', 6),
            ('deleting', 'a', 5, 'deleting', 'a4', 7),
        ])
        # Free=10; A can lend exactly 25 whole bytes above its floor.
        # Neither B object can lend its 10-byte excess without crossing its
        # floor, but B may replace all 30 bytes for its own admission.
        assert catalog.admission_capacities(db, ['a', 'b', 'c', 'new']) == {
            'a': 55, 'b': 65, 'c': 35, 'new': 35}
        db.execute("UPDATE objects SET readers=1 WHERE key='a1'")
        assert catalog.admission_capacities(db, ['a', 'b', 'new']) == {
            'a': 42, 'b': 52, 'new': 22}


def candidate(page, prefill, restore, demote, *, model='a', pinned=False, version='v'):
    return Candidate(model, page, 100, 100, 1, prefill, restore, demote, 10,
                     pinned=pinned, version=version)


def test_heap_reorders_when_a_previous_demotion_consumes_store_capacity():
    pages = [candidate('a', 10, 1, 1), candidate('b', 9, 1, 2),
             candidate('c', 4, 5, 1)]
    # B ranks second while Store space exists, but after A consumes it, C's
    # cheap recompute must move ahead of B's now more expensive recompute.
    decisions = choose(pages, 300, 100, 'joint')
    assert [(d.candidate.page, d.action) for d in decisions] == [
        ('a', 'demote'), ('c', 'drop'), ('b', 'drop')]


def test_heap_skips_model_at_floor_and_pinned_pages():
    pages = [candidate('pinned', 0, 0, 0, pinned=True),
             candidate('floor', 1, 2, 0),
             candidate('other', 3, 4, 0, model='b')]
    decisions = choose(pages, 100, 100, 'joint', model_reclaim_limits={'a': 0, 'b': 100})
    assert [d.candidate.page for d in decisions] == ['other']


@pytest.mark.parametrize('policy', ['joint', 'independent'])
def test_heap_preserves_input_order_for_equal_page_scores(policy):
    pages = [candidate('same', 5, 2, 1, version='first'),
             candidate('same', 5, 2, 1, version='second')]
    assert choose(pages, 100, 100, policy)[0].candidate.version == 'first'


def test_published_candidates_keep_complete_scalar_metadata(tmp_path):
    catalog = Catalog(tmp_path / 'publish.sqlite', 100, 'test')
    control = Control(catalog, 100, 'joint')
    page = candidate('page', 5, 2, 1)
    control.publish('a', 100, [page])
    with catalog.transaction(write=False) as db:
        recorded = json.loads(db.execute('SELECT pages FROM models').fetchone()[0])
    assert Candidate(**recorded[0]) == page


class Store:
    def __init__(self):
        self.values = {}
        self.failure = None
        self.gates = {}
        self.started = {}

    def get(self, key):
        if key in self.started:
            self.started[key].set()
        if key in self.gates:
            assert self.gates[key].wait(3)
        if self.failure is not None:
            raise self.failure
        return self.values.get(key)

    def close(self):
        pass

    def remove(self, key, force=False):
        self.values.pop(key, None)
        return True


def counts(catalog):
    return catalog.snapshot()['counters']


def test_atomic_pin_status_distinguishes_missing_from_byte_bound(tmp_path):
    catalog = Catalog(tmp_path / 'statuses.sqlite', 1000, 'test')
    keys = seed(catalog, 3)
    with catalog.transaction() as db:
        db.execute("UPDATE objects SET state='pending' WHERE key=?", (keys[2],))
    assert catalog.pin_many_status(keys[:2], 31) == 'staging_bytes'
    assert catalog.pin_many_status(keys, 1000) == 'missing'
    assert catalog.pin_many_status(keys[:2], 32) == 'pinned'
    assert catalog.unpin_many(keys[:2]) == []


def test_tier_records_each_pin_rejection_without_leaking_read_slots(tmp_path):
    catalog = Catalog(tmp_path / 'rejections.sqlite', 1000, 'test')
    keys = seed(catalog, 3)
    with catalog.transaction() as db:
        db.execute("UPDATE objects SET state='pending' WHERE key=?", (keys[2],))
    tier = Tier(Store(), catalog, 'model', 16)
    try:
        assert tier.get_many(['missing']) is None
        assert tier.get_many([keys[2]]) is None
        assert tier.get_many(keys[:2]) is None
        with pytest.raises(ValueError, match='duplicate'):
            tier.get_many([keys[0], keys[0]])
        assert tier._reads == 0
        result = counts(catalog)
        assert result['model.read_pin_missing_rejections_total'] == 2
        assert result['model.read_pin_staging_rejections_total'] == 1
        assert result.get('model.read_native_misses_total', 0) == 0
    finally:
        tier.close()


def test_tier_native_missing_is_separate_from_pin_and_validation_rejections(tmp_path):
    catalog = Catalog(tmp_path / 'native-missing.sqlite', 1000, 'test')
    key = seed(catalog, 1)[0]
    tier = Tier(Store(), catalog, 'model', 100)
    try:
        assert tier.get_many([key]) is None
        result = counts(catalog)
        assert result['model.read_native_misses_total'] == 1
        assert result['model.store_misses_total'] == 1
        assert result.get('model.read_pin_missing_rejections_total', 0) == 0
        assert result.get('model.read_validation_failures_total', 0) == 0
    finally:
        tier.close()


def test_native_timeout_exception_is_not_misreported_as_wait_deadline(tmp_path):
    catalog = Catalog(tmp_path / 'native-error.sqlite', 1000, 'test')
    key = seed(catalog, 1)[0]
    store = Store()
    store.failure = TimeoutError('native transport raised immediately')
    tier = Tier(store, catalog, 'model', 100, timeout_s=1)
    try:
        assert tier.get_many([key]) is None
        result = counts(catalog)
        assert result['model.read_native_errors_total'] == 1
        assert result['model.read_batch_failures_total'] == 1
        assert result.get('model.read_timeouts_total', 0) == 0
        assert tier._reads == 0
    finally:
        tier.close()


@pytest.mark.parametrize('reject', ['exception', 'none'])
def test_validation_rejection_is_distinguished_from_native_read_error(tmp_path, reject):
    catalog = Catalog(tmp_path / 'validation.sqlite', 1000, 'test')
    key = seed(catalog, 1)[0]
    store = Store()
    store.values[key] = b'valid-native-payload'
    def validate(key, value):
        if reject == 'exception':
            raise ValueError('checksum mismatch')
        return None
    tier = Tier(store, catalog, 'model', 100, timeout_s=1)
    try:
        assert tier.get_many([key], validate=validate) is None
        result = counts(catalog)
        assert result['model.read_validation_failures_total'] == 1
        assert result.get('model.read_native_errors_total', 0) == 0
        assert result.get('model.read_native_misses_total', 0) == 0
        assert result.get('model.read_timeouts_total', 0) == 0
    finally:
        tier.close()


def test_timed_out_reads_keep_pins_and_have_distinct_concurrency_counter(tmp_path):
    catalog = Catalog(tmp_path / 'deadline.sqlite', 1000, 'test')
    keys = seed(catalog, 3)
    store = Store()
    release = threading.Event()
    store.gates = {key: release for key in keys[:2]}
    store.started = {key: threading.Event() for key in keys[:2]}
    store.values = {key: b'payload' for key in keys}
    tier = Tier(store, catalog, 'model', 100, timeout_s=.02)
    try:
        for key in keys[:2]:
            assert tier.get_many([key]) is None
            assert store.started[key].wait(1)
        assert tier.get_many([keys[2]]) is None
        for key in keys[:2]:
            assert catalog.retire(key) is None
        with catalog.transaction(write=False) as db:
            assert db.execute('SELECT SUM(readers) FROM objects').fetchone()[0] == 2
        result = counts(catalog)
        assert result['model.read_timeouts_total'] == 2
        assert result['model.read_concurrency_rejections_total'] == 1
        assert result.get('model.read_native_errors_total', 0) == 0
        assert result.get('model.read_pin_missing_rejections_total', 0) == 0
    finally:
        release.set()
        tier.close()
    assert tier._reads == 0
    with catalog.transaction(write=False) as db:
        assert db.execute('SELECT SUM(readers) FROM objects').fetchone()[0] == 0


def test_partial_submission_failure_cannot_unpin_a_running_native_read(tmp_path, monkeypatch):
    catalog = Catalog(tmp_path / 'partial-queue.sqlite', 1000, 'test')
    keys = seed(catalog, 2)
    store = Store()
    release = threading.Event()
    started = threading.Event()
    store.gates[keys[0]] = release
    store.started[keys[0]] = started
    store.values[keys[0]] = b'payload'
    tier = Tier(store, catalog, 'model', 100, timeout_s=.02)
    original = tier.copy_executor.submit
    calls = 0
    def submit(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('executor rejected the second native read')
        return original(*args, **kwargs)
    monkeypatch.setattr(tier.copy_executor, 'submit', submit)
    try:
        assert tier.get_many(keys) is None
        assert started.wait(1)
        assert catalog.retire(keys[0]) is None
        with catalog.transaction(write=False) as db:
            assert db.execute('SELECT SUM(readers) FROM objects').fetchone()[0] == 2
        assert counts(catalog)['model.read_submission_failures_total'] == 1
    finally:
        release.set()
        tier.close()
    assert tier._reads == 0
