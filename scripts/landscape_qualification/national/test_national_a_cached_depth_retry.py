"""Tiny metadata-only checks for the one global cached-depth retry."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

try:
    from . import national_a_cached_depth_retry as c
    from . import national_a_retrieval as r
except ImportError:
    import national_a_cached_depth_retry as c
    import national_a_retrieval as r


class FakeData:
    def __init__(self):
        self.n = 100
        self.ids = np.arange(1000, 1100, dtype=np.int64)
        self.binding_sha = 'binding'
        self.family = np.arange(self.n) % 3
        self.support = np.ones(self.n, bool)
        self.donors = np.full(self.n, 12, np.int32)
        e = 2_000_000. + np.arange(self.n) * 101_000.
        n = np.full(self.n, 1_200_000.)
        self.meta = {'capture_e': e, 'capture_n': n,
                     'group_id': np.arange(self.n),
                     'source_code': np.arange(self.n) % 4}
        self.cell = np.column_stack((np.floor(e / 1000).astype(int), np.floor(n / 1000).astype(int)))

    def reference_rows(self, channel, family):
        return np.flatnonzero(self.family == family)


def fixture():
    data = FakeData()
    rows = np.arange(96)
    panel = {'panel_ids_sha256': 'panel', 'panel_ids': data.ids[rows].tolist(),
             'support_medians': {name: {'median_donors': 12} for name in r.FAMILIES}}
    records = []
    for channel in c.CHANNELS:
        for query in rows:
            for family, name in enumerate(r.FAMILIES):
                refs = data.reference_rows(channel, family)
                refs = refs[r.eligible(data, int(query), refs)]
                selected = refs[:min(r.K, len(refs))]
                records.append({'channel': channel, 'query_id': int(data.ids[query]),
                                'target_family': name,
                                'query_source': int(data.meta['source_code'][query]),
                                'query_support': 'high',
                                'reference_eligible': len(refs),
                                'exact_raw_ids': data.ids[selected].astype(int).tolist(),
                                'exact_diversity_ids': data.ids[selected].astype(int).tolist(),
                                'exact_raw_count': len(selected),
                                'exact_diversity_count': len(selected)})
    first = {'schema': 'national_a_recall/1', 'binding_sha256': data.binding_sha,
             'panel_ids_sha256': panel['panel_ids_sha256'], 'depths': list(c.FIRST),
             'index_hashes': {'six': 'index'}, 'records': records,
             'gates': {f'{ch}_{kind}': {'pass': False} for ch in c.CHANNELS
                       for kind in ('raw', 'diversity')}}
    return data, panel, rows, first


def test_all_576_exact_records_metadata_bound():
    data, panel, rows, first = fixture()
    truth = c.validated_truth(data, panel, rows, first)
    assert len(truth) == 576
    assert c.depths_checked([1024, 4096, 8192]) == (1024, 4096, 8192)
    with pytest.raises(ValueError, match='escalation'):
        c.depths_checked(list(c.FIRST))
    with pytest.raises(ValueError, match='escalation'):
        c.depths_checked([1024, 2048, 2048])


@pytest.mark.parametrize('change', ('missing', 'duplicate', 'foreign_id', 'count', 'availability'))
def test_reject_changed_exact_truth(change):
    data, panel, rows, first = fixture()
    first = copy.deepcopy(first)
    if change == 'missing':
        first['records'].pop()
    elif change == 'duplicate':
        first['records'][-1] = copy.deepcopy(first['records'][0])
    elif change == 'foreign_id':
        first['records'][0]['exact_raw_ids'][0] = 999999
    elif change == 'count':
        first['records'][0]['exact_raw_count'] += 1
    else:
        first['records'][0]['reference_eligible'] += 1
    with pytest.raises(ValueError):
        c.validated_truth(data, panel, rows, first)


def test_changed_index_or_second_retry_refused(tmp_path):
    first = {'index_hashes': {'six': 'original'}}
    (tmp_path / c.FIRST_NAME).write_text(json.dumps(first))
    (tmp_path / 'qualification.json').write_text(json.dumps(first))
    depths = c.depths_checked([1024, 4096, 8192])
    with patch.object(r, 'index_hashes', return_value={'six': 'changed'}):
        with pytest.raises(ValueError, match='index receipts changed'):
            c.retry_guard(tmp_path, first, depths)
    with patch.object(r, 'index_hashes', return_value={'six': 'original'}):
        active, versioned = c.retry_guard(tmp_path, first, depths)
        assert active.name == 'qualification.json'
        assert versioned.name == 'qualification_depths_1024_4096_8192.json'
        (tmp_path / 'qualification_depths_512_2048_8192.json').write_text('{}')
        with pytest.raises(ValueError, match='different global depth retry'):
            c.retry_guard(tmp_path, first, depths)
        (tmp_path / 'qualification_depths_512_2048_8192.json').unlink()
        (tmp_path / 'cached_retry_parts/depths_512_2048_8192').mkdir(parents=True)
        with pytest.raises(ValueError, match='different partial global depth retry'):
            c.retry_guard(tmp_path, first, depths)


def test_bank_receipt_physical_identity_bound(tmp_path):
    bank = tmp_path / 'bank.npy'
    bank.write_bytes(b'bank')
    identity = r.file_identity(bank)
    data = type('D', (), {'binding_sha': 'binding'})()
    r.atomic_json(tmp_path / 'bank_receipt.json', {'status': 'complete',
                  'binding_sha256': 'binding', 'bank_identity': identity})
    digest, got = c.source_guard(data, tmp_path)
    assert digest == r.sha256(tmp_path / 'bank_receipt.json') and got == identity
    bank.write_bytes(b'changed')
    with pytest.raises(ValueError, match='physical identity changed'):
        c.source_guard(data, tmp_path)


def test_cached_part_cannot_replace_frozen_truth():
    data, panel, rows, first = fixture()
    old, query, family, raw, diverse = next(iter(c.validated_truth(data, panel, rows, first).values()))
    record = {**old, 'approx_raw_ids': old['exact_raw_ids'],
              'approx_diversity_ids': old['exact_diversity_ids'],
              'approx_raw_count': len(raw), 'approx_diversity_count': len(diverse),
              'raw_recall': 1.0, 'diversity_recall': 1.0, 'search_depth': 8192}
    c.checked_part(record, old, data, query, family, old['channel'], raw, diverse,
                   (1024, 4096, 8192))
    record['exact_raw_ids'] = []
    with pytest.raises(ValueError, match='frozen exact truth'):
        c.checked_part(record, old, data, query, family, old['channel'], raw, diverse,
                       (1024, 4096, 8192))


def test_missing_parts_resume_without_exact_reference_scan(tmp_path):
    data, panel, rows, first = fixture()
    truth = c.validated_truth(data, panel, rows, first)
    depths = (1024, 4096, 8192)
    calls = []
    indexes = {(channel, family): object() for channel in c.CHANNELS for family in range(3)}

    def approximate(_data, query, channel, family, _index, *, depths):
        calls.append((channel, query, family))
        name = r.FAMILIES[family]
        _, _, _, raw, diverse = truth[channel, int(data.ids[query]), name]
        return {'raw': raw, 'diverse': diverse, 'search_depth': depths[0]}

    with patch.object(r, 'exact_full_reference', side_effect=AssertionError('truth vector scan')), \
         patch.object(r, 'approximate', side_effect=approximate):
        result = c.summarize(data, panel, first, truth, indexes, depths, tmp_path,
                             'original-sha', 'bank-sha', {'bytes': 4})
    assert len(calls) == 576
    assert len(result['records']) == 576 and result['admitted'] is True
    c.validate_completed_retry(result, truth, data, depths)
    assert set(result['gates']) == {'local_raw', 'local_diversity',
                                   'context500_raw', 'context500_diversity'}
    hollow = {**result, 'records': [], 'gates': {}}
    with pytest.raises(ValueError, match='complete 576-record'):
        c.validate_completed_retry(hollow, truth, data, depths)
    changed_gate = copy.deepcopy(result)
    changed_gate['gates']['local_raw']['pass'] = False
    with pytest.raises(ValueError, match='recall gates/admission'):
        c.validate_completed_retry(changed_gate, truth, data, depths)
    part = next((tmp_path / 'cached_retry_parts/depths_1024_4096_8192').glob('*.json'))
    part.unlink()
    calls.clear()
    with patch.object(r, 'exact_full_reference', side_effect=AssertionError('truth vector scan')), \
         patch.object(r, 'approximate', side_effect=approximate):
        resumed = c.summarize(data, panel, first, truth, indexes, depths, tmp_path,
                              'original-sha', 'bank-sha', {'bytes': 4})
    assert len(calls) == 1 and len(resumed['records']) == 576
