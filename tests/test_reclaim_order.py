"""Allocator integration: global planning must precede opportunistic reuse."""
import sys
from types import SimpleNamespace

import pytest

from test_hybrid import connector_module


def state_for(m, monkeypatch, order, *, donor_ready=False, free_growth=False):
    class Exhausted(Exception):
        pass
    monkeypatch.setattr(sys.modules['kvcached.utils'], 'KVCachePoolExhausted', Exhausted, raising=False)
    state = object.__new__(m.EngineState)
    state.hard_budget, state.model = True, 'model'
    state.connector = SimpleNamespace(config={'reclaim_order': order})
    state.pool = SimpleNamespace(_evictable_blocks=dict.fromkeys(range(32)))
    limits, plans, admitted = [], [], []
    state.manager = SimpleNamespace(num_avail_blocks=0, reserved_blocks=[],
        block_mem_size=2, page_size=64, num_layers=1, num_kv_buffers=1,
        page_allocator=SimpleNamespace(get_num_reserved_pages=lambda: 0),
        observability_snapshot_dict=lambda **kw: {'total_mapped_bytes': 64},
        memory_limit_state=lambda: {'revision': 0},
        set_memory_limit=lambda size, **kw: limits.append(size))
    def acquire(model, size):
        if size == 0 or free_growth or (donor_ready and plans and plans[-1] > 0):
            admitted.append(size)
            return True
        return False
    state.control = SimpleNamespace(acquire_growth=acquire, plan=plans.append,
                                    has_pending_commands=lambda: False)
    state.tick = lambda **kw: None
    state.original_allocate = lambda n: list(range(n))
    return state, plans, limits, admitted


def test_global_first_requests_real_growth_before_local_reuse(connector_module, monkeypatch):
    state, plans, limits, admitted = state_for(connector_module, monkeypatch, 'global_first')
    assert state.allocate(16) == list(range(16))
    assert plans == [64]  # Old ordering sends zero and suppresses donor work.
    assert admitted == [0] and limits == [64]  # No unleased native growth.
    assert state.allocation_audit['global_plan_then_local_reuse'] == 1


def test_global_first_spends_reclaimed_capacity_when_available(connector_module, monkeypatch):
    state, plans, limits, admitted = state_for(connector_module, monkeypatch,
                                              'global_first', donor_ready=True)
    state.allocate(16)
    assert plans == [64] and admitted == [64] and limits == [128]
    assert 'global_plan_then_local_reuse' not in state.allocation_audit


def test_pending_remote_reclaim_does_not_also_evict_local_cache(connector_module, monkeypatch):
    state, plans, limits, admitted = state_for(connector_module, monkeypatch, 'global_first')
    state.control.has_pending_commands = lambda: True
    with pytest.raises(Exception, match='waiting for shared'):
        state.allocate(16)
    assert plans == [64] and not limits and not admitted
    assert state.allocation_audit['waiting_for_reclaim'] == 1


def test_legacy_order_remains_available_for_matched_ablation(connector_module, monkeypatch):
    state, plans, limits, admitted = state_for(connector_module, monkeypatch, 'local_first')
    state.allocate(16)
    assert plans == [0] and admitted == [0] and limits == [64]
    assert state.allocation_audit['local_reuse_bytes_before_global'] == 64


@pytest.mark.parametrize('order', ['local_first', 'global_first'])
def test_free_shared_capacity_never_evicts_local_cache(connector_module, monkeypatch, order):
    state, plans, limits, admitted = state_for(connector_module, monkeypatch,
                                              order, free_growth=True)
    state.allocate(16)
    assert not plans and admitted == [64] and limits == [128]
