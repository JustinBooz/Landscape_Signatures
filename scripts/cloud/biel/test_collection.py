"""Scientific identity failures that would silently leak captures or change scope."""
from pathlib import Path
import pandas as pd
import pytest
from collection import freeze_join, identity, manifest_identity, safe_relative


def fixture():
    native = pd.DataFrame([dict(global_index=7, image_uid='native7',
        embedding_file='crop.pt', sample_key='unified_a_b_0_180', image_type='img2',
        source='google', capture_date='2021-01', fov=90., lv95_easting=10., lv95_northing=20.)])
    held = pd.DataFrame({'held_uid': ['native7']})
    ledger = pd.DataFrame([dict(global_index=7, image_uid='native7', E=20, U=9, C=35,
        invalid=0, E_bits_hex='00000000000fffff', eligible=False, exclusion_reason='too much U', place=5)])
    acq = pd.DataFrame([dict(source='google', source_id='a_b', view='0_180.img2',
        tar='new.tar', member='unified_a_b_0_180.img2.jpg', offset_data=512, size=20,
        eligible=True, exclusion_reason=None)])
    canon = pd.DataFrame([dict(stem='crop', tar_path='/original/crop.tar', status='equivalent_not_identical')])
    fp = dict(e_min=0, e_max=30, n_min=0, n_max=30)
    return native, held, ledger, acq, canon, Path('/acquired'), fp


def test_capture_identity_parsing():
    assert identity('google', 'unified_a_b_c_0_180', 'img2') == ('google', 'a_b_c', '0_180.img2')
    assert identity('mapillary_sequence', 'unified_123_456_seq', 'img2') == ('mapillary', '456', 'img')
    assert identity('mapillary_sequence', 'unified_123_456_seq', 'img1') == ('mapillary', '123', 'img')
    assert manifest_identity('apple', 'unified_123_face0_face2.img1.jpg') == ('apple', '123', 'face0_face2.img1')
    with pytest.raises(ValueError): identity('google', 'unknown-format', 'img1')
    with pytest.raises(ValueError): safe_relative('../outside.tar')


def test_renditions_are_not_pixel_duplicates_or_teacher_ready():
    out = freeze_join(*fixture())
    assert len(out) == 2 and out.observation_id.nunique() == 2
    assert out.source_view_group.nunique() == 1
    assert out.teacher_status.eq('not_ready').all()
    assert out.pixel_status.eq('not_verified').all()
    old = out[out.generation.eq('native_corpus')].iloc[0]
    new = out[out.generation.ne('native_corpus')].iloc[0]
    assert not old.historical_mask_eligible and pd.isna(new.historical_mask_eligible)
    assert old.acquisition_eligible and new.acquisition_eligible
    assert new.footprint_status == 'pending_archive_metadata'
    assert old.archive_resolution == 'equivalent_not_identical'


def test_broken_joins_refused():
    args = list(fixture()); args[1].loc[0, 'held_uid'] = 'wrong'
    with pytest.raises(ValueError, match='held/native'): freeze_join(*args)
    args = list(fixture()); args[2].loc[0, 'image_uid'] = 'wrong'
    with pytest.raises(ValueError, match='image_uid mismatch'): freeze_join(*args)
    args = list(fixture()); args[3].loc[0, 'source_id'] = 'wrong'
    with pytest.raises(ValueError, match='member/provider'): freeze_join(*args)
    args = list(fixture()); args[4] = pd.concat([args[4], args[4]])
    with pytest.raises(ValueError, match='duplicate stems'): freeze_join(*args)


def test_apple_2021_cut_covers_old_rows_too():
    args = list(fixture()); old = args[0]
    old.loc[0, ['source', 'sample_key', 'capture_date']] = ['apple', 'unified_123_face0_face2', '2020-04']
    out = freeze_join(*args)
    assert not out[out.generation.eq('native_corpus')].iloc[0].acquisition_eligible


def test_row_order_does_not_change_identity():
    args = list(fixture())
    first = freeze_join(*args)
    args[3] = args[3].sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(first, freeze_join(*args))
