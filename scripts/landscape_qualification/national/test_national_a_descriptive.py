"""Small synthetic contract checks; no production bank, graph, or score shard."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_a_descriptive as d
import national_a_materialize as parent


class FakeContexts:
    def __init__(self, donor_rows=(), *, eligible=None):
        self.catalog = {
            'capture_id': np.array([10, 11, 12, 13, 14, 15], np.int64),
            'capture_e': np.arange(6, dtype=float), 'capture_n': np.arange(6, dtype=float),
            'group_id': np.array([1, 1, 1, 2, 2, 3], np.int64),
            'source_code': np.array([0, 1, 2, 3, 2, 0], np.int8),
            'capture_track': np.array([0, 0, 1, 2, 3, 2], np.int8),
            'year': np.full(6, 2026), 'season': np.ones(6, np.int8),
            'score_access': np.array([1, 1, 1, 1, 0, 1], bool),
            'complete_four_supported': np.ones(6, bool),
        }
        self.identity_representative = np.array([10, 11, 12, 13, 14, 15], np.int64)
        self.donor_eligible = np.array([0, 1, 0, 0, 0, 0], bool) if eligible is None else eligible
        self.identity_has_protected_test = np.array([0, 0, 0, 0, 1, 0], bool)
        self.group_has_protected_test = np.array([0, 0, 0, 0, 1, 0], bool)
        self.donor_rows = np.asarray(donor_rows, np.int32)
        self.distances = np.array([0., 300., 800., 900., 90.])[:len(self.donor_rows)]

    def route(self, capture_id, **kwargs):
        assert capture_id == 10 and kwargs['exclude_same_group'] is False
        rows = self.donor_rows
        return {'catalog_row': 0, 'donor_catalog_rows': rows,
                'donor_capture_ids': self.catalog['capture_id'][rows],
                'donor_distance_m': self.distances,
                'source_offset_m': 2.5}


def bank():
    ids = np.array([11, 12, 13, 15], np.int64)
    x = np.zeros((4, d.AXES), np.float32)
    x[:, 0] = [2, 4, 8, 10]
    return ids, x


def test_widened_safe_membership_includes_tracks_1_2_but_not_protected():
    c = FakeContexts()
    assert np.flatnonzero(d.donor_mask(c)).tolist() == [1, 2, 3, 5]
    c.identity_has_protected_test[3] = True
    assert np.flatnonzero(d.donor_mask(c)).tolist() == [1, 2, 5]


def test_no_donor_stays_unavailable_and_nan():
    c = FakeContexts(); c.donor_eligible = d.donor_mask(c)
    ids, x = bank(); r = d._one(c, ids, x, 10)
    assert not r['available'].any() and not r['singleton'].any()
    assert np.isnan(r['mean']).all() and np.isnan(r['trace_variance']).all()
    assert r['donor_count'].tolist() == [0] * 4


def test_singleton_is_available_with_zero_trace_and_own_group_only():
    c = FakeContexts([1]); c.donor_eligible = d.donor_mask(c)
    ids, x = bank(); r = d._one(c, ids, x, 10)
    assert r['available'].all() and r['singleton'].all()
    assert r['own_group_only'].all() and r['own_group_fraction'].tolist() == [1.] * 4
    assert r['zero_distance_count'].tolist() == [1] * 4
    assert r['ess'].tolist() == [1.] * 4
    assert np.allclose(r['mean'][:, 0], 2.) and np.allclose(r['trace_variance'], 0.)


def test_equal_capture_moments_and_source_track_group_mass():
    c = FakeContexts([1, 2, 3]); c.donor_eligible = d.donor_mask(c)
    ids, x = bank(); r = d._one(c, ids, x, 10)
    assert r['donor_count'].tolist() == [1, 1, 2, 3]
    assert r['group_count'].tolist() == [1, 1, 1, 2]
    assert r['own_group_count'].tolist() == [1, 1, 2, 2]
    assert r['own_group_only'].tolist() == [True, True, True, False]
    assert np.isclose(r['mean'][3, 0], (2 + 4 + 8) / 3)
    assert np.isclose(r['trace_variance'][3], np.var([2., 4., 8.]))
    assert np.isclose(r['ess'][3], 3.)
    assert np.isclose(r['source_weight_mass'][3].sum(), 1.)
    assert np.isclose(r['track_weight_mass'][3].sum(), 1.)
    assert np.isclose(r['own_group_fraction'][3], 2/3)
    assert np.isclose(r['max_group_weight_mass'][3], 2/3)
    assert np.isclose(r['group_mass_hhi'][3], 5/9)
    assert r['nearest_distance_m'][3] == 0. and r['farthest_distance_m'][3] == 800.


def test_route_rejects_protected_or_same_identity():
    c = FakeContexts([2]); ids, x = bank()
    with pytest.raises(ValueError, match='safe identity'):
        d._one(c, ids, x, 10)
    c.donor_eligible = d.donor_mask(c)
    c.identity_representative[2] = c.identity_representative[0]
    with pytest.raises(ValueError, match='safe identity'):
        d._one(c, ids, x, 10)


def test_fixture_resume_rejects_changed_payload(tmp_path, monkeypatch):
    c = FakeContexts([1]); c.donor_eligible = d.donor_mask(c)
    ids, x = bank()
    out = tmp_path / 'descriptive'; out.mkdir()
    parent.save_json(out / 'binding.json', {'chunk_size': 2})
    monkeypatch.setattr(d, '_WORK', {'c': c, 'bank_ids': ids, 'bank': x,
                                   'anchors': np.array([10], np.int64), 'out': out,
                                   'binding': {'chunk_size': 2}})
    task = (0, 0, 1, np.array([10], np.int64), 'fixture-file-sha')
    m = d._chunk(task)
    assert m['fixture'] is True and m['rows'] == 1
    assert d._chunk(task) == m
    payload = out / 'fixture/chunk_000000.npz'
    with payload.open('ab') as f: f.write(b'corrupt')
    with pytest.raises(ValueError, match='changed'):
        d._chunk(task)


def test_completed_mean_slice_corruption_rejected(tmp_path, monkeypatch):
    c = FakeContexts([1]); c.donor_eligible = d.donor_mask(c)
    ids, x = bank()
    out = tmp_path / 'descriptive'; out.mkdir()
    binding = {'chunk_size': 1, 'anchor_count': 1}
    parent.save_json(out / 'binding.json', binding)
    for radius in d.RADII:
        arr = parent._open_or_create(out / f'means_{radius}.npy', np.float64, (1, d.AXES))
        del arr
    monkeypatch.setattr(d, '_WORK', {'c': c, 'bank_ids': ids, 'bank': x,
                                   'anchors': np.array([10], np.int64), 'out': out,
                                   'binding': binding})
    task = (0, 0, 1, None, None)
    d._chunk(task)
    assert d._chunk(task)['rows'] == 1
    changed = np.load(out / 'means_100.npy', mmap_mode='r+')
    changed[0, 0] += 1.; changed.flush(); del changed
    with pytest.raises(ValueError, match='changed'):
        d._chunk(task)
