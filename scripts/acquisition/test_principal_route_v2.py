"""Known-answer tests of the purpose-specific principal routing (principal_route_v2; a34, Codex a33 review). Synthetic protocol maps:
  * a pair fitted in `represented` whose captures are evaluation captures of `excluded_settings` is excluded by the OLD union rule only, and is
    routed by v2 for `represented` (the routing_repro shape); in `excluded_settings` it keeps its own eval role;
  * own-protocol roles are never relaxed: a protected target / duplicate capture is excluded as a fit endpoint and as an eval context, kept as
    an eval target;
  * protection exclusions (camera-validation holdout, other-role allocation, camera reservation) are hard and all reported; camera-test exposure is
    a column only;
  * a role map with a pair in both fit and eval refuses."""
import sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import principal_route_v2 as R


def _world():
    O = pd.DataFrame([dict(pair_id=f'{a}>{b}', context=a, target=b) for a, b in [('a', 'b'), ('b', 'a'), ('c', 'd'), ('d', 'c'), ('e', 'f'), ('g', 'h'), ('h', 'g'), ('k', 'm')]])
    prot = dict(represented=dict(fit=['a>b', 'b>a', 'c>d', 'g>h', 'k>m'], eval=['e>f'], held_out_target_captures=['f'], held_out_groups=[]),
                excluded_settings=dict(fit=['c>d', 'd>c'], eval=['a>b', 'b>a', 'h>g'], held_out_target_captures=[], held_out_groups=['9']))
    return O, prot


def test_union_only_exclusion_is_routed_for_its_own_protocol():
    O, prot = _world(); groups = {c: '0' for c in 'abcdefghkm'}
    union = R.old_union_classes(prot, O, groups); own = R.own_protocol_classes(prot, O, 'represented', groups)
    assert {'a', 'b'} <= union and not {'a', 'b'} & own   # a / b are evaluation captures of excluded_settings only
    rt = R.route(O, prot, 'represented', forbidden={}, protect={})
    assert set(rt[rt.routed].pair_id) == {'a>b', 'b>a', 'c>d', 'g>h', 'k>m', 'e>f'}
    uo = R.union_only_exclusions(rt, union, own); assert set(uo.pair_id) == {'a>b', 'b>a', 'g>h'}   # g / h meet excluded_settings eval h>g
    ex = R.route(O, prot, 'excluded_settings', forbidden={}, protect={}); assert dict(zip(ex.pair_id, ex.role)) == {'c>d': 'fit', 'd>c': 'fit', 'a>b': 'eval', 'b>a': 'eval', 'h>g': 'eval'}


def test_protected_targets_and_duplicates_stay_withheld():
    O, prot = _world(); forbidden = {'represented__original_protocol_held_targets': ['f'], 'represented__original_held_target_duplicate_closure': ['k'], 'excluded_settings__selected_eval_targets': ['zz']}
    rt = R.route(O, prot, 'represented', forbidden=forbidden, protect={}).set_index('pair_id')
    assert rt.at['k>m', 'route_exclusion'] == 'forbidden_target_or_duplicate' and not rt.at['k>m', 'routed']   # a duplicate-closure capture as a fit endpoint
    assert rt.at['e>f', 'routed'] and rt.at['e>f', 'role'] == 'eval'   # the held target as the eval TARGET is the protocol's own design
    O2 = pd.concat([O, pd.DataFrame([dict(pair_id='f>e', context='f', target='e')])]); prot2 = dict(prot, represented=dict(prot['represented'], eval=['e>f', 'f>e']))
    r2 = R.route(O2, prot2, 'represented', forbidden=forbidden, protect={}).set_index('pair_id'); assert r2.at['f>e', 'route_exclusion'] == 'forbidden_target_or_duplicate'   # never as an eval context
    assert R.forbidden_captures(forbidden, 'excluded_settings') == {'zz'} and R.forbidden_captures(forbidden, 'represented') == {'f', 'k'}


def test_protection_is_hard_and_exposure_only_reported():
    O, prot = _world(); protect = dict(holdout={'c'}, other_role={'g'}, reservation={'a'})
    rt = R.route(O, prot, 'represented', forbidden={}, protect=protect, exposed={'b', 'e'}).set_index('pair_id')
    assert rt.at['c>d', 'route_exclusion'] == 'camera_validation_holdout' and rt.at['g>h', 'route_exclusion'] == 'other_role_allocation' and rt.at['a>b', 'route_exclusion'] == 'camera_reservation'
    assert rt.at['e>f', 'routed'] and rt.at['e>f', 'camera_test_exposed'] and rt.at['k>m', 'routed']   # exposure is the camera lane's freshness rule: a column, not an exclusion
    rt2 = R.route(O, prot, 'represented', forbidden={'represented__x': ['a']}, protect=dict(reservation={'a'})).set_index('pair_id')
    assert rt2.at['a>b', 'route_exclusion'] == 'forbidden_target_or_duplicate' and rt2.at['a>b', 'camera_reservation']   # first cause in the fixed order, every flag kept


def test_a_pair_in_both_roles_of_one_protocol_refuses():
    O, prot = _world(); bad = dict(prot, represented=dict(prot['represented'], eval=['e>f', 'a>b']))
    with pytest.raises(ValueError, match='both fit and eval'): R.route(O, bad, 'represented', forbidden={}, protect={})
