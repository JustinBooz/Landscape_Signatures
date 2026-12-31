"""Small independent fixtures for transfer aggregation and missingness."""
from __future__ import annotations

import math
import json
import numpy as np
import pytest

import ar_transfer_analysis as m


def test_kernel_origin_rotation_and_polarization():
    rng = np.random.default_rng(41)
    xs = [rng.normal(size=(1, 3, 3)) + 1j*rng.normal(size=(1, 3, 3)) for _ in range(4)]
    effect = m.kernel_effect(tuple(xs))
    for x, angle in zip(xs, (.2, 1.2, -2.1, .8)):
        for order in (1, 2):
            x[:, :, order] *= np.exp(1j * order * angle)
    rotated = m.kernel_effect(tuple(xs))
    for key in effect:
        assert math.isclose(effect[key], rotated[key], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(effect['C'], effect['cross_visit_between_place'] -
                        effect['same_place_cross_visit'], rel_tol=1e-12, abs_tol=1e-12)


def test_scalar_missing_is_not_zero_and_layout_expectation_requires_all_four():
    assert m.scalar_effect((0., 1., None, 2.)) is None
    complete = m.scalar_effect((0., 1., 3., 4.))
    assert complete['C'] == 1.
    rows = [{'stratum': 'primary', 'quartet_id': 'q', 'area_id': 'a',
             'arm': 'cross_provider', 'endpoint': 'relation_attention',
             'layout_pair': p, **complete} for p in m.PAIRS[:3]]
    assert all(r['layout_pair'] != 'layout_expectation' for r in m.aggregate_quartets(rows))
    rows.append({**rows[0], 'layout_pair': 'BB'})
    mixed = [r for r in m.aggregate_quartets(rows) if r['layout_pair'] == 'layout_expectation']
    assert len(mixed) == 1 and mixed[0]['C'] == 1.


def test_equal_area_and_block_resampling_keep_area_as_unit():
    rows = []
    for area, n, C in (('many', 20, 2.), ('few', 1, -1.)):
        for i in range(n):
            rows.append({'stratum': 'primary', 'arm': 'cross_provider',
                         'layout_pair': 'AA', 'endpoint': 'relation_attention',
                         'area_id': area, 'quartet_id': f'{area}{i}',
                         'C': C, 'D': 1., 'energy_scale': 4.})
    arows = m.area_rows(rows)
    meta = {'many': {'blocks': {'lv95_20km': 'm'}},
            'few': {'blocks': {'lv95_20km': 'f'}}}
    result, boot = m.block_summary(arows, meta, 'lv95_20km', seed=1)
    assert result['area_equal_score'] == .5
    assert result['blocks'] == 2 and result['pointwise_interval_95'] is None
    assert boot is None


def test_zero_distance_and_relative_rounding():
    assert m.safe_distance(1e-20, 1e-20, 1e-20) == 0.
    assert m.score_mean([{'C': 1., 'D': 0., 'energy_scale': 1.}])['score'] is None


def test_absent_part_slots_do_not_erase_known_relation():
    parts = [{'id': 'p3.0', 'level': 3, 'cells': [0]},
             {'id': 'p3.1', 'level': 3, 'cells': [1]}]
    items = []
    for i in range(8):
        for j in range(i + 1, 8):
            present = (i, j) == (0, 1)
            items.append({'a': f'p3.{i}', 'b': f'p3.{j}', 'both_present': present,
                          'relative_depth': 'a_nearer' if present else None,
                          'occlusion': 'none' if present else None,
                          'touch': False if present else None,
                          'attention_a_to_b': .2 if present else None,
                          'attention_b_to_a': .3 if present else None})
    public = {'graph_status': 'measured_public_graph', 'graph': {
        'grid': {'n': 33}, 'parts': parts, 'part_relations': {'items': items}}}
    adapted = m.with_absent_part_placeholders(public)
    readout = m.relation.face_readout(adapted, 0.)
    assert len(public['graph']['parts']) == 2  # input is untouched
    assert readout['denominators']['angular_separation_rad'] == 2
    assert readout['denominators']['attention'] == 2
    assert readout['categories']['depth']['unknown'] == 54


def test_simultaneous_family_lists_wholly_unavailable_endpoints():
    result = m.simultaneous_bands([], {}, 'lv95_20km', seed=1)
    assert result['status'] == 'too_few_global_blocks'
    assert set(result['endpoints']) == set(m.PRIMARY_ENDPOINTS)
    assert all(x['status'] == 'unsupported_blocks' for x in result['endpoints'].values())


def test_preoutcome_roster_reused_with_later_execution_bindings(tmp_path):
    path = tmp_path / 'roster.json'
    frozen = {'schema': 'ar_transfer_content_roster/1',
              'subset': {'quartet_ids': ['q']},
              'source_bindings': {'old': {'bytes': 4, 'sha256': 'a'*64}}}
    path.write_text(json.dumps(frozen))
    execution = {**frozen['source_bindings'], 'completion': {'bytes': 9, 'sha256': 'b'*64}}
    assert m.verify_frozen_roster(path, frozen['subset'], execution) == m.digest(path.read_bytes())
    with pytest.raises(ValueError, match='roster source differs'):
        m.verify_frozen_roster(path, frozen['subset'], {'old': {'bytes': 4, 'sha256': 'c'*64}})
    with pytest.raises(ValueError, match='content roster differs'):
        m.verify_frozen_roster(path, {'quartet_ids': ['other']}, execution)
