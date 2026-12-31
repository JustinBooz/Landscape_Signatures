"""Synthetic parity and admission tests; no national vectors or indexes are opened."""
from __future__ import annotations

import json
from pathlib import Path
import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

try:
    from . import national_a_retrieval as r
    from . import national_a_search_batched as b
except ImportError:
    import national_a_retrieval as r
    import national_a_search_batched as b


class FakeIndex:
    def __init__(self):
        self.index = SimpleNamespace(hnsw=SimpleNamespace(efSearch=0))
        self.calls = []

    def search(self, qvecs, k):
        self.calls.append((len(qvecs), k, self.index.hnsw.efSearch))
        ids = np.full((len(qvecs), k), -1, np.int64)
        for j, qvec in enumerate(qvecs):
            q = int(qvec[0])
            pool = [1, 2, 3] if q == 13 else list(range(1, 13))
            ids[j, :min(k, len(pool))] = pool[:k]
        return np.zeros_like(ids, dtype=np.float32), ids


class FakeData:
    def __init__(self):
        self.n = 14
        self.ids = np.arange(100, 114, dtype=np.int64)
        e = np.r_[2_000_000., 2_202_000. + np.arange(1, 13) * 2000., 2_000_000.]
        north = np.full(self.n, 1_200_000.)
        # Duplicate the first four reference groups; depth 8 has a diversity shortfall.
        groups = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 9, 10, 11, 12, 13], np.int64)
        self.meta = {'capture_e': e, 'capture_n': north, 'group_id': groups,
                     'source_code': np.arange(self.n, dtype=np.int8) % 4,
                     'capture_track': np.zeros(self.n, np.int8)}
        self.cell = np.column_stack((np.floor(e / 1000).astype(int), np.floor(north / 1000).astype(int)))
        self.support = np.ones(self.n, bool)
        self.support[13] = False
        self.scores = np.zeros((self.n, r.DIM), np.float32)
        self.scores[:, 0] = np.arange(self.n)
        self.binding_sha = 'binding'
        self.binding = {'anchor_ids_sha256': 'anchor-sha'}

    def vector(self, channel, rows):
        array = self.scores[np.asarray(rows, np.int64)]
        return array.astype(np.float64) if channel == 'context500' else array

    def reference_rows(self, channel, family):
        rows = np.arange(self.n)
        mask = (r.SOURCE_FAMILY[self.meta['source_code']] == family)
        if channel == 'context500':
            mask &= self.support
        return rows[mask]


def compare_results(left, right, queries):
    assert set(left) == set(right) == set(queries)
    for query in queries:
        for key in ('candidate_count', 'eligible_candidate_count', 'search_depth',
                    'raw_shortfall', 'diversity_shortfall'):
            assert left[query][key] == right[query][key]
        for key in ('raw', 'diverse'):
            np.testing.assert_array_equal(left[query][key], right[query][key])


def fake_supplement():
    return {'panel': {'panel_ids_sha256': 'unsupported-ids'},
            'panel_sha256': 'unsupported-panel', 'rows': np.array([13]),
            'qualification': {'admitted': True, 'index_hashes': {'six': 'indexes'}},
            'qualification_sha256': 'unsupported-qualification',
            'addendum_sha256': 'addendum'}


def test_batched_depth_escalation_and_censored_shortfall():
    data = FakeData()
    index = FakeIndex()
    depths = (4, 8, 16)
    with patch.object(r, 'require_faiss', return_value=SimpleNamespace(downcast_index=lambda x: x)):
        scalar = {q: r.approximate(data, q, 'local', 1, index, depths=depths) for q in (0, 13)}
        index.calls.clear()
        batch = b.batched_approximate(data, np.array([0, 13]), 'local', 1, index,
                                      depths=depths, batch_queries=2)
    compare_results(scalar, batch, (0, 13))
    assert batch[0]['search_depth'] == 16
    assert batch[0]['raw_shortfall'] == batch[0]['diversity_shortfall'] == 0
    assert batch[13]['search_depth'] == 16
    assert batch[13]['raw_shortfall'] == 5
    assert batch[13]['diversity_shortfall'] > 0
    assert index.calls == [(2, 4, 4), (2, 8, 8), (2, 16, 16)]


def test_supported_context_queries_and_batch_splitting():
    data = FakeData()
    queries = b.query_rows(data, np.array([0, 13]), 'context500')
    assert queries.tolist() == [0]
    index = FakeIndex()
    with patch.object(r, 'require_faiss', return_value=SimpleNamespace(downcast_index=lambda x: x)):
        scalar = {0: r.approximate(data, 0, 'context500', 2, index, depths=(4, 8, 16))}
        batch = b.batched_approximate(data, queries, 'context500', 2, index,
                                      depths=(4, 8, 16), batch_queries=1)
    compare_results(scalar, batch, (0,))
    assert b.query_rows(data, np.array([13]), 'context500').size == 0


def test_parity_receipt_required_and_bound(tmp_path):
    data = FakeData()
    panel = {'panel_ids_sha256': 'panel'}
    qualification = {'depths': [4, 8, 16]}
    supplement = fake_supplement()
    with patch.object(r, 'index_hashes', return_value={'six': 'indexes'}):
        with pytest.raises(ValueError, match='requires bound scalar/batch parity'):
            b.checked_parity(data, tmp_path, panel, qualification, 'qualification', supplement,
                             threads=8, batch_queries=2)
        expected = b.parity_binding(data, tmp_path, panel, qualification, 'qualification', supplement,
                                    threads=8, batch_queries=2)
        r.atomic_json(tmp_path / 'batch_parity.json', expected)
        _, checksum = b.checked_parity(data, tmp_path, panel, qualification, 'qualification', supplement,
                                       threads=8, batch_queries=2)
        assert checksum == r.sha256(tmp_path / 'batch_parity.json')
        with pytest.raises(ValueError, match='requires bound scalar/batch parity'):
            b.checked_parity(data, tmp_path, panel, qualification, 'changed', supplement,
                             threads=8, batch_queries=2)
        changed = fake_supplement(); changed['qualification_sha256'] = 'changed'
        with pytest.raises(ValueError, match='requires bound scalar/batch parity'):
            b.checked_parity(data, tmp_path, panel, qualification, 'qualification', changed,
                             threads=8, batch_queries=2)


def test_fixed_panel_parity_records_each_candidate_depth(tmp_path):
    data = FakeData()
    panel = {'panel_ids_sha256': 'panel'}
    qualification = {'depths': [4, 8, 16]}
    supplement = fake_supplement()
    indexes = {(channel, family): FakeIndex()
               for channel in ('local', 'context500') for family in range(3)}
    with patch.object(r, 'index_hashes', return_value={'six': 'indexes'}), \
         patch.object(r, 'require_faiss', return_value=SimpleNamespace(downcast_index=lambda x: x)):
        receipt = b.parity(data, indexes, np.array([0]), tmp_path, panel,
                           qualification, 'qualification', supplement,
                           threads=8, batch_queries=2)
    assert receipt['status'] == 'pass'
    assert (tmp_path / 'batch_parity.json').is_file()


def test_both_qualification_receipts_required_and_same_depths(tmp_path):
    data = FakeData()
    panel = {'panel_ids_sha256': 'panel'}
    r.atomic_json(tmp_path / 'panel.json', panel)
    original_sha = r.sha256(tmp_path / 'panel.json')
    gates = {key: {'pass': True} for key in ('local_raw', 'local_diversity',
                                           'context500_raw', 'context500_diversity')}
    original = {'schema': 'national_a_recall/1', 'admitted': True,
                'binding_sha256': 'binding', 'panel_ids_sha256': 'panel',
                'index_hashes': {'six': 'indexes'}, 'depths': [4, 8, 16], 'gates': gates}
    r.atomic_json(tmp_path / 'qualification.json', original)
    ids = np.array([data.ids[13]], np.int64)
    unsupported_panel = {'schema': 'national_a_unsupported_panel/1',
        'binding_sha256': 'binding', 'original_panel_sha256': original_sha,
        'addendum_sha256': r.sha256(b.ADDENDUM), 'support_label': -1,
        'panel_ids': ids.tolist(), 'panel_ids_sha256': hashlib.sha256(ids.tobytes()).hexdigest()}
    r.atomic_json(tmp_path / 'unsupported_panel.json', unsupported_panel)
    supplemental = {'schema': 'national_a_unsupported_recall/1', 'status': 'complete',
        'admitted': True, 'binding_sha256': 'binding',
        'panel_sha256': r.sha256(tmp_path / 'unsupported_panel.json'),
        'panel_ids_sha256': unsupported_panel['panel_ids_sha256'],
        'original_panel_sha256': original_sha,
        'addendum_sha256': r.sha256(b.ADDENDUM), 'depths': [4, 8, 16],
        'index_hashes': {'six': 'indexes'},
        'gates': {'local_raw': {'pass': True}, 'local_diversity': {'pass': True}}}
    r.atomic_json(tmp_path / 'unsupported_qualification.json', supplemental)
    with patch.object(r, 'index_hashes', return_value={'six': 'indexes'}):
        _, _, accepted = b.admission(data, tmp_path, panel, np.array([0]))
        assert accepted['rows'].tolist() == [13]
        supplemental['depths'] = [4, 8, 32]
        r.atomic_json(tmp_path / 'unsupported_qualification.json', supplemental)
        with pytest.raises(ValueError, match='Unsupported local recall qualification'):
            b.admission(data, tmp_path, panel, np.array([0]))
