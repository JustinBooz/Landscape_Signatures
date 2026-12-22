import numpy as np
import pandas as pd
import pytest

from summarize_local_v3_readouts import grouped_effect, paired_rows, summarize_pairs, compare_probes


def test_block_resampling_does_not_turn_frames_into_independent_units():
    result = grouped_effect([1,1,1,1,1,1,1,1,1,-1], ['a']*9+['b'])
    assert result['images'] == 10 and result['blocks'] == 2
    assert result['image_weighted_mean'] == pytest.approx(.8)
    assert result['equal_block_mean'] == 0
    assert result['block_bootstrap_95'] == [-1,1]
    assert grouped_effect([1,1], ['a','a'])['status'] == 'unsupported'


def evidence():
    part = pd.DataFrame(dict(global_index=[100,200], split=['val','val'], block=['a','b']))
    paired = dict(rows=[0,1], matched=dict(aligned_cosine=[.8,.6], depth_mse=[2,0], valid_depth_cells=[3,0]),
                  reassigned=dict(aligned_cosine=[.3,.4], depth_mse=[5,0], valid_depth_cells=[3,0]))
    return part, dict(scene_correspondence=[paired])


def test_unknown_depth_excluded_and_pair_orientation_preserved():
    part, rec = evidence()
    rows = paired_rows(rec, part, {0,1})
    assert rows[0]['global_index'] == 100
    assert rows[0]['depth_advantage'] == 3
    assert rows[1]['depth_advantage'] is None
    result = summarize_pairs(rows)
    assert result['depth_supported_images'] == result['depth_unknown_images'] == 1
    assert result['depth_reassigned_minus_matched']['status'] == 'unsupported'
    assert result['content_matched_minus_reassigned']['image_weighted_mean'] == pytest.approx(.35)


def test_refuses_test_rows_duplicate_rows_and_changed_support():
    part, rec = evidence()
    part.loc[0,'split'] = 'test'
    with pytest.raises(ValueError, match='validation split'):
        paired_rows(rec, part, {0,1})
    part.loc[0,'split'] = 'val'
    with pytest.raises(ValueError, match='outside registered'):
        paired_rows(rec, part, {1})
    rec['scene_correspondence'][0]['reassigned']['valid_depth_cells'][0] = 2
    with pytest.raises(ValueError, match='changed depth support'):
        paired_rows(rec, part, {0,1})
    part, rec = evidence()
    rec['scene_correspondence'] *= 2
    with pytest.raises(ValueError, match='repeated image'):
        paired_rows(rec, part, {0,1})


def test_unconverged_probe_never_becomes_zero_or_pass():
    a = dict(content=dict(dim=64, balanced_accuracy=.9, converged=False))
    b = dict(content=dict(dim=64, balanced_accuracy=.1, converged=True))
    result = compare_probes(a,b)['content']
    assert result['status'].startswith('unsupported')
    assert result['trained_minus_untrained'] is None
    assert result['trained']['balanced_accuracy'] == .9
