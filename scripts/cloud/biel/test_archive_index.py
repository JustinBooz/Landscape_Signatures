import io
import json
import tarfile
from pathlib import Path
import pandas as pd
import pytest
from pyproj import Transformer
from archive_index import index_one, metadata_fields


def example(path):
    meta = {'image_uid_img2': 'u', 'date': '2021-07', 'fov_deg': {'img2': 66.5},
            'lat': 47.1, 'lon': 7.25, 'pano_orientation': {'pitch': 0.1}}
    with tarfile.open(path, 'w') as tf:
        for name, b in [('unified_a_b_0_180.img2.jpg', b'image'),
                        ('unified_a_b_0_180.meta.json', json.dumps(meta).encode())]:
            ti = tarfile.TarInfo(name); ti.size = len(b); tf.addfile(ti, io.BytesIO(b))
    row = dict(observation_id='a', source='google', image_type='img2', image_uid='u',
               member='unified_a_b_0_180.img2.jpg', sample_key='unified_a_b_0_180',
               offset_data=pd.NA, size=pd.NA)
    return row


def test_sidecar_date_fov_uid_and_restart(tmp_path):
    p = tmp_path/'input.tar'; row = example(p); cache = tmp_path/'cache'; cache.mkdir()
    a = index_one(p, [row], cache, 'contract')
    b = index_one(p, [row], cache, 'contract')
    pd.testing.assert_frame_equal(a, b)
    q = a.iloc[0]
    assert q.captured_at == '2021-07' and q.stored_hfov_deg == 66.5
    assert q.uid_status == 'matches_native' and q.archive_status == 'indexed'
    assert q.camera_e > 2_000_000 and q.verified_size == 5
    with pytest.raises(ValueError, match='stale'): index_one(p, [row], cache, 'new contract')


def test_bad_offsets_duplicate_members_and_missing(tmp_path):
    p = tmp_path/'input.tar'; row = example(p); cache = tmp_path/'cache'; cache.mkdir()
    row['offset_data'] = 1
    with pytest.raises(ValueError, match='offset/size'): index_one(p, [row], cache, 'c')
    row['offset_data'] = pd.NA
    with tarfile.open(p, 'a') as tf:
        ti = tarfile.TarInfo(row['member']); ti.size = 1; tf.addfile(ti, io.BytesIO(b'a'))
    with pytest.raises(ValueError, match='duplicate tar member'): index_one(p, [row], cache, 'c')
    assert index_one(tmp_path/'absent.tar', [row], cache, 'c').iloc[0].archive_status == 'missing_archive'


def test_unknown_fov_and_pair_level_metadata_remain_qualified():
    row = dict(observation_id='a', source='mapillary_sequence', image_type='img2', image_uid='old')
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
    q = metadata_fields(row, {'image_uid_img2': 'other', 'capture_date': '1536250208000'}, tr)
    assert q['uid_status'] == 'mismatch' and q['metadata_scope'] == 'pair_shared'
    assert q['stored_hfov_deg'] is None and q['camera_e'] is None
    assert q['captured_at'].startswith('2018-09-06')
    q = metadata_fields(row, {'lens_status_img2': 'imputed', 'fov_h_deg_img2': 82.}, tr)
    assert q['stored_hfov_deg'] == 82 and q['fov_source'] == 'lens_imputed'
