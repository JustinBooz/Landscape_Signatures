"""Territories (amendment §4.4) and the buffer rule of geographic refits (amendment §6: long routes never leak across
buffers; zero eligible targets are reported, not reassigned)."""
import json
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from explanatory_axes.multilevel import config as C, schema as S, territories as T
from explanatory_axes.multilevel.checks import plant_upstream
from explanatory_axes.multilevel.store import Store, StageRefused

FIT, SEL, CAL, TEST = (S.TRACK_CODE[k] for k in ('fit', 'selection', 'calibration', 'test'))


def _gen(tmp_path, smoke=True, flag=True):
    return C.Generation(name=C.GEN_SMOKE if smoke else C.GEN_PRODUCTION, smoke=smoke, out=tmp_path / 'out',
                        fast=tmp_path / 'out' / 'fast', cold=tmp_path / 'out' / 'cold', root_cap_bytes=1 << 30,
                        placeholder_amendments=flag)


def _points(n=5000, seed=0):
    rng = np.random.default_rng(seed)                     # test data only; nothing here defines a registered sample
    return 2.6e6 + 2e5 * rng.random(n), 1.2e6 + 1e5 * rng.random(n)


def test_tree_masses_paths_and_cuts():
    e, n = _points()
    nodes, leaves = T.build_tree(e, n, np.ones(len(e)), 5)
    assert [l['path'] for l in leaves] == ['LL', 'LR', 'RL', 'RRL', 'RRR']
    assert [d['path'] for d in nodes] == ['root', 'L', 'R', 'RR']
    assert nodes[0]['target_left_share'] == 2 / 5 and nodes[1]['target_left_share'] == 1 / 2 and nodes[2]['target_left_share'] == 1 / 3
    assert abs(sum(l['mass_share'] for l in leaves) - 1) < 1e-12
    assert max(abs(l['mass_share'] - 0.2) for l in leaves) < 2e-3                 # 5000 distinct points
    assert all(d['gap_m'] > 0 and d['lower_coordinate'] < d['cut'] < d['upper_coordinate'] for d in nodes)
    assert nodes[0]['axis'] == 'E'                                                # the longer populated extent
    terr = T.assign(e, n, nodes, leaves)
    assert [int((terr == i).sum()) for i in range(5)] == [l['points'] for l in leaves]
    for i, l in enumerate(leaves):                                                # every point inside its rectangle
        b = l['bounds']
        m = terr == i
        assert (e[m] >= b['e_min']).all() and (e[m] <= b['e_max']).all() and (n[m] >= b['n_min']).all() and (n[m] <= b['n_max']).all()
    far = T.assign(np.array([0.0, 9e6]), np.array([1.25e6, 1.25e6]), nodes, leaves)
    assert far[0] in (0, 1) and far[1] in (2, 3, 4)                               # outer territories are open
    assert T.assign(np.array([np.nan]), np.array([1.2e6]), nodes, leaves)[0] == -1


def test_ties_stay_on_one_side_and_infeasible():
    e = np.r_[np.full(40, 1.0), np.full(60, 2.0)]
    n = np.zeros(100)
    nodes, leaves = T.build_tree(e, n, np.ones(100), 2)
    assert nodes[0]['left_share'] == 0.4 and nodes[0]['imbalance'] == pytest.approx(-0.1)   # the only positive-gap cut
    assert [l['points'] for l in leaves] == [40, 60]
    with pytest.raises(StageRefused):
        T.build_tree(np.ones(10), np.ones(10), np.ones(10), 2)                    # no separating coordinate


def test_weights_move_the_cut():
    e = np.arange(10, dtype=float); n = np.zeros(10)
    w = np.r_[np.full(5, 9.0), np.full(5, 1.0)]
    nodes, _ = T.build_tree(e, n, w, 2)
    assert nodes[0]['cut'] == 2.5                                                 # 27 of 50 mass left of 2.5 is nearest to 1/2


def test_roles_follow_the_hash():
    _, leaves = T.build_tree(*_points(), np.ones(5000), 5)
    role, h = T.roles(leaves)
    order = np.argsort(np.array(h, dtype=np.uint64))
    assert role[order[0]] == 'validation' and role[order[1]] == 'challenge' and sorted(role).count('train') == 3
    assert T.roles(leaves)[0] == role                                             # deterministic


def test_long_routes_and_buffers_never_leak():
    e, n = _points()
    nodes, leaves = T.build_tree(e, n, np.ones(len(e)), 5)
    role, _ = T.roles(leaves)
    v = role.index('validation')
    tr = role.index('train')
    bv, bt = leaves[v]['bounds'], leaves[tr]['bounds']
    cv = ((bv['e_min'] + bv['e_max']) / 2, (bv['n_min'] + bv['n_max']) / 2)
    ct = ((bt['e_min'] + bt['e_max']) / 2, (bt['n_min'] + bt['n_max']) / 2)
    # group 0: a long route from a training territory into the validation rectangle; group 1: inside training, far;
    # group 2: one member of unknown location; group 3: wholly inside validation
    ge = np.array([ct[0], cv[0], ct[0], ct[0] + 1.0, ct[0], np.nan, cv[0]])
    gn = np.array([ct[1], cv[1], ct[1], ct[1] + 1.0, ct[1], ct[1], cv[1]])
    gid = np.array([0, 0, 1, 1, 2, 2, 3])
    terr = T.assign(ge, gn, nodes, leaves)
    g = T.group_table(gid, ge, gn, terr, role, leaves)
    ok0 = T.geo_training_groups(g, 0.0)
    assert list(ok0) == [False, True, False, False]
    d1 = float(g['min_dist_reserved_m'][1])
    assert d1 > 0 and not T.geo_training_groups(g, d1)[1] and T.geo_training_groups(g, d1 * 0.999)[1]   # farther than b
    assert bool(g['unknown_member_coordinate'][2]) and float(g['min_dist_reserved_m'][0]) == 0.0


def _world(tmp_path, tracks, smoke=True, flag=True):
    e, n = _points(600, seed=3)
    cap = pd.DataFrame(dict(capture_id=np.arange(600), group_id=np.arange(600) // 3, capture_supported=True, capture_e=e,
                            capture_n=n, capture_track=np.array(tracks, np.int8)[np.arange(600) // 3 % len(tracks)],
                            population=True, source_code=np.int8(0), coord_basis=np.int8(0)))
    st = Store(_gen(tmp_path, smoke, flag))
    cap.to_parquet(st.out / 'captures_partition.parquet', index=False)
    plant_upstream(st, 'territories')
    return st, cap


def test_stage_products_and_zero_targets(tmp_path):
    st, cap = _world(tmp_path, [FIT, FIT, FIT, CAL])                              # no selection, no test capture at all
    T.run(st, Namespace())
    r = st.verify('territories')
    d = json.loads((st.out / 'territories' / 'territories.json').read_text())
    assert d['targets'] == dict(selection_in_validation=0, calibration_in_validation=d['targets']['calibration_in_validation'],
                                test_in_challenge=0)                             # zero eligible targets reported as zero
    assert d['targets']['calibration_in_validation'] > 0 and d['uncertified'] is True
    assert len(d['territories']) == 5 and abs(sum(t['mass_share'] for t in d['territories']) - 1) < 1e-12
    ret = d['geographic_training_retained_by_buffer_m']
    shares = [ret[str(int(b))]['fit_mass_share'] for b in T.BUFFERS_M]
    assert all(a >= b for a, b in zip(shares, shares[1:])) and shares[0] < 1.0    # monotone in the buffer
    tc = pd.read_parquet(st.out / 'territories' / 'capture_territory.parquet')
    assert len(tc) == len(cap) and set(tc['role']) <= {'validation', 'challenge', 'train'}
    assert r['counts']['territories'] == 5


def test_production_refuses_until_certified(tmp_path):
    st, _ = _world(tmp_path, [FIT, SEL, CAL, TEST], smoke=False, flag=False)
    with pytest.raises(C.AmendmentPending):
        T.run(st, Namespace())
    assert not (st.out / 'territories').exists()
