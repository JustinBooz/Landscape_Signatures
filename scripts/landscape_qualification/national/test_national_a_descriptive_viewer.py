"""Synthetic-only checks for the separate descriptive viewer."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SOURCE = Path(__file__).with_name('national_a_descriptive_viewer.py')
spec = importlib.util.spec_from_file_location('national_a_descriptive_viewer', SOURCE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def fixture(tmp_path):
    parent, desc = tmp_path / 'materialized', tmp_path / 'descriptive'
    parent.mkdir(); (desc / 'chunks').mkdir(parents=True)
    network = tmp_path / 'network'
    for part in ('catalog', 'attachments', 'identity'):
        (network / part).mkdir(parents=True)
    ids = np.array([10, 11, 12], np.int64)
    bank_ids = np.array([8, 10, 11, 12, 13], np.int64)
    bank = np.zeros((5, mod.WIDTH), np.float32)
    bank[:, 0] = [7, 1, 2, 3, 9]
    np.save(parent / 'anchors.npy', ids)
    np.save(parent / 'bank_ids.npy', bank_ids)
    np.save(parent / 'bank.npy', bank)
    catalog = dict(capture_id=bank_ids, capture_e=np.array([2599900.,2600000.,2600100.,2600200.,2600300.]),
                   capture_n=np.array([1200000.]*5), group_id=np.array([0,1,1,2,3]),
                   source_code=np.array([2,0,1,3,0]), capture_track=np.array([0,0,1,2,1]),
                   score_access=np.ones(5,bool), complete_four_supported=np.ones(5,bool))
    pq.write_table(pa.table(catalog), network / 'catalog/catalog.parquet')
    write_json(network / 'catalog/manifest.json', dict(output=dict(bytes=(network / 'catalog/catalog.parquet').stat().st_size)))
    write_json(network / 'identity/receipt.json', dict(catalog_sha256=mod.sha(network / 'catalog/catalog.parquet')))
    write_json(network / 'attachments/public.json', dict(status='complete', mode='public',
             binding=dict(catalog_manifest_sha256=mod.sha(network / 'catalog/manifest.json')),
             counts=dict(zip(mod.ATTACHMENT, [0, 3, 1, 1, 0, 0, 0]))))
    public = np.zeros(5, dtype=[('status','u1')]); public['status'] = [3,1,1,1,2]
    np.save(network / 'attachments/public.npy', public)
    parent_binding = dict(schema='national_a_materialize/1', anchor_count=3, bank_rows=5,
                          chunk_size=2,
                          anchor_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                          bank_ids_sha256=hashlib.sha256(bank_ids.tobytes()).hexdigest(),
                          catalog_binding=dict(catalog_manifest_sha256=mod.sha(network / 'catalog/manifest.json')))
    write_json(parent / 'binding.json', parent_binding)
    write_json(parent / 'status.json', dict(complete=True,
               binding_sha256=mod.sha(parent / 'binding.json'), chunks_completed=2))
    write_json(parent / 'bank_receipt.json', dict(binding_sha256=mod.sha(parent / 'binding.json'),
                                                  bank_identity=mod.identity(parent / 'bank.npy')))
    binding = dict(schema='national_a_descriptive_binding/1', materialized_binding_sha256=mod.sha(parent / 'binding.json'),
                   bank_receipt_sha256=mod.sha(parent / 'bank_receipt.json'),
                   bank_identity=mod.identity(parent / 'bank.npy'),
                   anchor_count=3, bank_rows=5,
                   bank_ids_sha256=parent_binding['bank_ids_sha256'],
                   anchor_ids_sha256=parent_binding['anchor_ids_sha256'],
                   radii_m=list(mod.RADII), axes=mod.WIDTH, chunk_size=2,
                   descriptive_only=True, split_safe_for_validation=False,
                   catalog_binding=parent_binding['catalog_binding'], weighting='capture_equal',
                   include_same_group=True, minimum_donors=1,
                   allowed_donor_tracks=[0, 1, 2])
    write_json(desc / 'binding.json', binding)
    write_json(desc / 'status.json', dict(complete=True, binding_sha256=mod.sha(desc / 'binding.json'),
                                         target_rows=3, rows_completed=3, chunks_completed=2, target_chunks=2))
    for radius in mod.RADII:
        mean = np.zeros((3, mod.WIDTH), np.float64)
        mean[:, 0] = [5, 0, 8]
        np.save(desc / f'means_{radius}.npy', mean)
    mean_identities = {str(radius): mod.identity(desc / f'means_{radius}.npy') for radius in mod.RADII}
    all_meta = dict(capture_id=ids, capture_e=np.array([2600000., 2600100., 2600200.]),
                    capture_n=np.array([1200000., 1200000., 1200000.]),
                    group_id=np.array([1, 1, 2]), source_code=np.array([0, 1, 3]),
                    capture_track=np.array([0, 1, 2]),
                    donor_count=np.array([[2]*4, [1]*4, [0]*4], np.int32),
                    group_count=np.array([[2]*4, [1]*4, [0]*4], np.int32),
                    available=np.array([[1]*4, [1]*4, [0]*4], bool),
                    singleton=np.array([[0]*4, [1]*4, [0]*4], bool),
                    trace_variance=np.zeros((3, 4)),
                    nearest_distance_m=np.array([[2]*4, [3]*4, [np.nan]*4]),
                    farthest_distance_m=np.array([[9]*4, [3]*4, [np.nan]*4]),
                    source_counts=np.zeros((3, 4, 4), np.int32),
                    track_counts=np.zeros((3, 4, 4), np.int32),
                    own_group_count=np.array([[1]*4, [1]*4, [0]*4], np.int32),
                    own_group_fraction=np.array([[.5]*4, [1.]*4, [np.nan]*4]),
                    own_group_only=np.array([[0]*4, [1]*4, [0]*4], bool),
                    zero_distance_count=np.zeros((3, 4), np.int32))
    for index, (start, stop) in enumerate(((0, 2), (2, 3))):
        strict_path = parent / 'chunks' / f'chunk_{index:06d}.npz'
        strict_path.parent.mkdir(exist_ok=True)
        np.savez(strict_path, capture_id=ids[start:stop], supported=np.zeros((stop-start, 4), bool))
        write_json(strict_path.with_suffix('.json'), dict(binding_sha256=mod.sha(parent / 'binding.json'),
                   index=index, start=start, stop=stop, rows=stop-start,
                   anchor_ids_sha256=hashlib.sha256(ids[start:stop].tobytes()).hexdigest(),
                   metadata_identity=mod.identity(strict_path), metadata_sha256=mod.sha(strict_path)))
        path = desc / 'chunks' / f'chunk_{index:06d}.npz'
        np.savez(path, **{name: arr[start:stop] for name, arr in all_meta.items()})
        write_json(path.with_suffix('.json'), dict(binding_sha256=mod.sha(desc / 'binding.json'),
                     index=index, start=start, stop=stop, rows=stop-start,
                     anchor_ids_sha256=hashlib.sha256(ids[start:stop].tobytes()).hexdigest(),
                     mean_file_identities=mean_identities,
                     mean_sha256={str(radius): 'synthetic' for radius in mod.RADII},
                     metadata_identity=mod.identity(path), metadata_sha256=mod.sha(path)))
    return parent, desc, network


def test_exact_nearby_and_zero_context(tmp_path):
    parent, desc, network = fixture(tmp_path)
    v = mod.DescriptiveViewer(desc, parent, network=network, point_cap=2).open()
    assert v.status()['eligible_local_observations'] == 5
    one = v.capture(11, 500, 0)
    assert one['local_value'] == 2 and one['context_value'] == 0
    assert one['context_status'] == 'available' and one['singleton']
    assert one['own_group_only'] and one['strict_support_sensitivity'] is False
    empty = v.capture(12, 500, 0)
    assert empty['context_status'] == 'unknown_no_donors' and empty['context_value'] is None
    assert v.nearby(2600190, 1200000, 100, 0)['capture_id'] == 12
    assert v.capture(13, 500, 0)['context_status'] == 'unavailable_public_attachment_ambiguous'
    assert v.capture(8, 500, 0)['context_status'] == 'unavailable_public_attachment_unmatched'
    with pytest.raises(KeyError):
        v.capture(14, 500, 0)
    with pytest.raises(ValueError):
        v.capture(10, 500, 2112)


def test_viewport_all_visible_and_display_aggregation(tmp_path):
    parent, desc, network = fixture(tmp_path)
    v = mod.DescriptiveViewer(desc, parent, network=network, point_cap=2)
    agg = v.viewport(2599900, 1199900, 2600300, 1200100, 500, 0)
    assert agg['mode'] == 'display_aggregation' and agg['total_visible'] == 5
    assert sum(c['observations'] for c in agg['cells']) == 5
    assert sum(c['unknown_zero_donor_context'] for c in agg['cells']) == 1
    assert sum(c['unattached_context'] for c in agg['cells']) == 2
    assert not v._scalar_cache  # Default overview uses bound metadata, no vector sweep.
    context = v.viewport(2599900, 1199900, 2600300, 1200100, 500, 0, channel='context')
    assert sum(c['available_context'] for c in context['cells']) == 2
    assert all(c['local_mean'] is None for c in context['cells'])
    points = v.viewport(2600050, 1199900, 2600150, 1200100, 500, 0)
    assert points['mode'] == 'observations' and [o['capture_id'] for o in points['observations']] == [11]


def test_fail_closed_on_incomplete_or_changed_receipt(tmp_path):
    parent, desc, network = fixture(tmp_path)
    status = desc / 'status.json'
    obj = json.loads(status.read_text()); obj['complete'] = False; write_json(status, obj)
    with pytest.raises(mod.Incomplete):
        mod.DescriptiveViewer(desc, parent, network=network).open()
    obj['complete'] = True; write_json(status, obj)
    path = desc / 'chunks' / 'chunk_000001.json'
    rec = json.loads(path.read_text()); rec['stop'] = 4; write_json(path, rec)
    with pytest.raises(ValueError):
        mod.DescriptiveViewer(desc, parent, network=network).open()


def test_protected_track_refused(tmp_path):
    parent, desc, network = fixture(tmp_path)
    path = desc / 'chunks' / 'chunk_000001.npz'
    with np.load(path) as z:
        meta = {k: z[k] for k in z.files}
    meta['capture_track'][0] = 3
    np.savez(path, **meta)
    recpath = path.with_suffix('.json'); rec = json.loads(recpath.read_text())
    rec['metadata_identity'], rec['metadata_sha256'] = mod.identity(path), mod.sha(path)
    write_json(recpath, rec)
    with pytest.raises(ValueError, match='Protected'):
        mod.DescriptiveViewer(desc, parent, network=network).open()
