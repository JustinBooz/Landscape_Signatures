"""Synthetic durable catalogue writer checks; no production vector or index access."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_a_catalogue as c


class FakeData:
    def __init__(self):
        self.ids = np.array([11, 22, 33], np.int64)
        self.n = 3
        self.support = np.array([True, False, True])
        self.local = np.zeros((3, c.tiled.DIM), np.float32)
        self.local[:, 0] = [0, 1, 3]
        self.context = np.zeros((3, c.tiled.DIM), np.float64)
        self.context[:, 0] = [0, 0, 5]

    def vector(self, channel, rows):
        rows = np.asarray(rows, np.int64)
        return np.asarray((self.local if channel == 'local' else self.context)[rows], np.float64)


def fake_search(data, query, channel, family, indexes):
    assert channel == 'local' or data.support[query]
    return {'raw': np.array([2], np.int64), 'diverse': np.array([2], np.int64),
            **{name: 1 for name in ('candidate_count', 'boundary_exact_refs',
               'small_exact_refs', 'fallback_exact_refs', 'ann_candidates',
               'inside_tiles', 'crossing_tiles', 'outside_tiles')}}


def setup(tmp_path, monkeypatch):
    data = FakeData(); scope = tmp_path / 'full'; scope.mkdir()
    monkeypatch.setattr(c, '_SHARED', (data, {}))
    monkeypatch.setattr(c.tiled, 'search_one', fake_search)
    return data, scope


def test_compact_writer_exact_l2_and_explicit_unavailable(tmp_path, monkeypatch):
    data, scope = setup(tmp_path, monkeypatch)
    result = c._search_chunk((0, 0, 2, np.array([0, 1]), data.ids[:2], scope, 'scope', 2))
    assert result['rows'] == 2 and result['context500_queries'] == 1
    assert result['applicable_searches'] == 9
    with np.load(scope / 'shards/chunk_000000.npz', allow_pickle=False) as z:
        assert z['query_id'].tolist() == [11, 22]
        assert z['channel_available'].tolist() == [[True, True], [True, False]]
        assert z['raw_id'].dtype == np.int64 and z['raw_l2'].dtype == np.float64
        assert z['raw_id'][0, 0, 0, 0] == 33 and z['raw_l2'][0, 0, 0, 0] == 3.
        assert z['raw_l2'][0, 1, 0, 0] == 5.
        assert np.all(z['raw_id'][1, 1] == -1)
        assert np.isnan(z['raw_l2'][1, 1]).all()
        assert np.all(z['raw_count'][1, 1] == 0)
        assert np.all(z['candidate_count'][1, 1] == -1)
        assert z['raw_shortfall'][0, 0, 0] == 7


def test_resume_checksum_and_orphan_redo(tmp_path, monkeypatch):
    data, scope = setup(tmp_path, monkeypatch)
    task = (0, 0, 2, np.array([0, 1]), data.ids[:2], scope, 'scope', 2)
    c._search_chunk(task)
    assert c._valid_chunk(scope, 0, data.ids[:2], 'scope', 2)['rows'] == 2
    payload, receipt = c._chunk_paths(scope, 0)
    with payload.open('ab') as f: f.write(b'corrupt')
    with pytest.raises(ValueError, match='changed'):
        c._valid_chunk(scope, 0, data.ids[:2], 'scope', 2)
    receipt.unlink()
    assert c._valid_chunk(scope, 0, data.ids[:2], 'scope', 2) is False
    c._search_chunk(task)
    assert c._valid_chunk(scope, 0, data.ids[:2], 'scope', 2)['rows'] == 2
    payload.unlink()
    with pytest.raises(ValueError, match='missing'):
        c._valid_chunk(scope, 0, data.ids[:2], 'scope', 2)


def test_query_range_and_scope_binding_fail_closed(tmp_path, monkeypatch):
    data, scope = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='range'):
        c._search_chunk((0, 0, 2, np.array([0, 1]), np.array([11, 33]), scope, 'scope', 2))
    c._search_chunk((0, 0, 2, np.array([0, 1]), data.ids[:2], scope, 'scope', 2))
    with pytest.raises(ValueError, match='changed'):
        c._valid_chunk(scope, 0, data.ids[:2], 'changed-scope', 2)
    with pytest.raises(ValueError, match='changed'):
        c._valid_chunk(scope, 0, data.ids[:2], 'scope', 1)


def test_progress_accounting_and_eta_label(tmp_path):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(c, '_mem_available', lambda: 90 << 30)
    done = {0: {'rows': 2, 'applicable_searches': 9, 'context500_queries': 1,
                'raw_shortfalls': 63, 'diverse_shortfalls': 63}}
    result = c._progress(tmp_path, 'binding', 4, 2, done, c.time.monotonic()-1)
    assert result['rows_completed'] == 2 and result['applicable_searches_completed'] == 9
    assert result['complete'] is False and 'extrapolation_only' in result['eta_method']
    monkeypatch.undo()


def test_fixed_smoke_scope_separate_from_full(tmp_path):
    class ScopeData:
        ids = np.arange(100, 116, dtype=np.int64)
        binding_sha = 'descriptive-binding'
        protocol_sha = 'tiled-protocol'
    data = ScopeData()
    out, index_out = tmp_path / 'output', tmp_path / 'tile'
    out.mkdir(); index_out.mkdir()
    c._atomic_json(out / 'binding.json', {'schema': 'synthetic'})
    selected = data.ids[::-1]
    c._atomic_json(index_out / 'parallel_benchmark_selection.json', {
        'selected_ids': selected.tolist(), 'selected_ids_sha256': c.tiled.digest_ids(selected),
        'binding_sha256': data.binding_sha, 'panels_sha256': 'panels',
        'protocol_sha256': data.protocol_sha})
    binding = {'query_chunk_size': 16, 'panels_sha256': 'panels'}
    full, full_ids, _ = c._scope(out, binding, data, 'full', index_out)
    smoke, smoke_ids, _ = c._scope(out, binding, data, 'smoke', index_out)
    assert full != smoke and full.name == 'full' and smoke.parent.name == 'smoke'
    assert np.array_equal(full_ids, data.ids) and np.array_equal(smoke_ids, selected)
    changed = json.loads((index_out / 'parallel_benchmark_selection.json').read_text())
    changed['selected_ids'][0] = 999
    c._atomic_json(index_out / 'parallel_benchmark_selection.json', changed)
    with pytest.raises(ValueError, match='selection differs'):
        c._scope(out, binding, data, 'smoke', index_out)


def test_duplicate_run_lock_rejected_before_source_reads(tmp_path, monkeypatch):
    import fcntl
    out = tmp_path / 'output'; out.mkdir()
    monkeypatch.setattr(c, '_checked_binding', lambda *_: (_ for _ in ()).throw(
        AssertionError('source read reached despite duplicate lock')))
    with (out / 'run.lock').open('a') as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            c.run('full', out=out)


def test_cgroup_headroom_and_event_guards(monkeypatch):
    base = {'mem_available_bytes': 90 << 30, 'cgroup_path': '/cg',
            'cgroup_current_bytes': 40 << 30, 'cgroup_high_bytes': 80 << 30,
            'cgroup_max_bytes': 88 << 30,
            'cgroup_events': {'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0}}
    current = dict(base)
    monkeypatch.setattr(c, '_resource_snapshot', lambda: current)
    assert c._resource_reason(base)[0] is None
    current = {**base, 'cgroup_current_bytes': 81 << 30}
    assert c._resource_reason(base)[0] == 'cgroup_memory_high'
    current = {**base, 'cgroup_current_bytes': 50 << 30,
               'cgroup_events': {**base['cgroup_events'], 'high': 1}}
    assert c._resource_reason(base)[0] == 'cgroup_memory_high_event'
    current = {**base, 'cgroup_events': {**base['cgroup_events'], 'oom': 1}}
    with pytest.raises(RuntimeError, match='OOM'):
        c._resource_reason(base)


def test_resume_eta_uses_only_new_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(c, '_resource_snapshot', lambda: {'mem_available_bytes': 90 << 30})
    old = {0: {'rows': 2, 'applicable_searches': 9, 'context500_queries': 1,
               'raw_shortfalls': 0, 'diverse_shortfalls': 0}}
    start = c.time.monotonic() - 1
    before = c._progress(tmp_path, 'bound', 4, 2, old, start, attempt_start_rows=2)
    assert before['attempt_rows_completed'] == 0 and before['eta_seconds'] is None
    done = {**old, 1: {'rows': 2, 'applicable_searches': 12, 'context500_queries': 2,
                       'raw_shortfalls': 0, 'diverse_shortfalls': 0}}
    after = c._progress(tmp_path, 'bound', 4, 2, done, start, attempt_start_rows=2)
    assert after['attempt_rows_completed'] == 2 and after['complete'] is True


def test_status_read_only_and_failures_immutable(tmp_path, monkeypatch):
    scope = tmp_path / 'full'; scope.mkdir()
    live = scope / 'progress.json'; live.write_text('{"live": true}\n')
    data = type('Data', (), {'ids': np.array([11, 22], np.int64)})()
    monkeypatch.setattr(c, '_checked_binding', lambda *a: (data, {'query_chunk_size': 2}))
    def scope_checked(*a, **kw):
        assert kw['create'] is False
        return scope, data.ids, {'binding_sha256': 'b'}
    monkeypatch.setattr(c, '_scope', scope_checked)
    monkeypatch.setattr(c, '_sha', lambda p: 'scope')
    monkeypatch.setattr(c, '_valid_chunk', lambda *a: False)
    result = c.status(out=tmp_path)
    assert result['rows_completed'] == 0 and result['complete'] is False
    assert live.read_text() == '{"live": true}\n'
    first = c._record_failure(scope, 'b', {}, RuntimeError('one'), 'search')
    second = c._record_failure(scope, 'b', {}, RuntimeError('two'), 'search')
    assert first != second and first.exists() and second.exists()
    assert 'one' in first.read_text() and 'two' in second.read_text()
