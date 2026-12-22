"""Tests of the m6 consumer bridge (graph_pipeline/attention_lane/consumer_bridge). CPU; metadata and synthetic arrays only, no network (sockets
blocked). Covered:
  * adapter rules per evidence class:
      - an accepted full-query label is kept, never created;
      - later yaw-supported / yaw-failed / r4 transfer-unverified own headings in one clockwise-azimuth frame;
      - donor poses cleared, the own source-capture heading kept as provenance only;
      - no-own, Google, Mapillary panorama faces cleared; Mapillary compass consumed; Flickr / Commons none;
      - target-derived fields ignored;
  * closure filtering (only removes; roles, settings and withholding unchanged; leakage checks pass);
  * the synthetic positive / negative controls through the accepted selector, items, admission and split;
  * the import-closure guard;
  * completed reuse and refusal;
  * the real m6 outputs: adapter coverage, frame parity with the accepted later labels, principal items through the accepted path with exact
    rejection reasons, zero admitted, campaign / inferential gates, cache provenance, no full-query label anywhere;
  * preservation of the accepted generations."""
import json, math, socket, sys, types
from pathlib import Path
from unittest import mock
import numpy as np, pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from metadata_intake import common as MC
from consumer_bridge import adapter as AD, controls as CT, stage as ST

W = MC.WORK; RECIPE = W / 'consumer_bridge_recipe_m6.json'; OUT = MC.BULK / 'm6' / ST.STAGE
H1 = {0: 180.0, 2: 0.0, 1: 90.0, 3: -90.0}; FULL = ['apple_pano_orientation_plus_face_verified_level_20261026']; HOLD = dict(back=True, front=True, left=False, right=False)


@pytest.fixture(autouse=True)
def no_network():
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    with mock.patch.object(socket, 'create_connection', refuse), mock.patch.object(socket, 'getaddrinfo', refuse), mock.patch.object(socket.socket, 'connect', refuse): yield


def V(**kw):
    d = dict(observation_id='o', provider='apple', source='apple', provider_id='p', source_capture_group='c', heading_rad=0.5, heading_source='apple_pano_orientation_plus_face', face_deg=0.0, hfov_deg=60.0); d.update(kw); return types.SimpleNamespace(**d)


def R(**kw):
    d = dict(resolve='metadata', heading_rad=math.radians(30.0), face=2, d2_query_state='qualified_yaw', capture='later:1', apple_sidecar_sha256='h', source_capture_heading_rad=np.nan); d.update(kw); return types.SimpleNamespace(**d)


# ======================================================================================================================== adapter
def test_apple_own_heading_labels_and_one_frame():
    h, s, *_ = AD.view_decision(V(), R(), None, FULL, -1.0, H1, HOLD); assert s == AD.APPLE_YAW_SUPPORTED and math.degrees(h) == pytest.approx(330.0)
    h, s, *_ = AD.view_decision(V(), R(face=1, d2_query_state='metadata_unverified'), None, FULL, -1.0, H1, HOLD); assert s == AD.APPLE_YAW_FAILED and math.degrees(h) == pytest.approx((-(30 + 90)) % 360)
    r4 = dict(source_capture_group='r4cap'); rr = dict(capture='r4cap', d2_query_state=None)
    h, s, *_ = AD.view_decision(V(**r4, query_state='qualified_yaw'), R(**rr), None, FULL, -1.0, H1, HOLD, HOLD); assert s == AD.APPLE_R4_ANCHOR_YAW_SUPPORTED and math.degrees(h) == pytest.approx(330.0)   # d3 anchor test (inspected)
    h, s, *_ = AD.view_decision(V(**r4, query_state='not_tested'), R(**rr), None, FULL, -1.0, H1, HOLD, HOLD); assert s == AD.APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED
    h, s, *_ = AD.view_decision(V(**r4, query_state='not_tested'), R(**rr, face=3), None, FULL, -1.0, H1, HOLD, HOLD); assert s == AD.APPLE_R4_FACE_FAILED and math.degrees(h) == pytest.approx((-(30 - 90)) % 360)
    h, s, *_ = AD.view_decision(V(heading_source=FULL[0], heading_rad=1.234), R(), None, FULL, -1.0, H1, HOLD); assert s == FULL[0] and h == 1.234   # accepted label kept, never created
    for st in (AD.APPLE_YAW_SUPPORTED, AD.APPLE_YAW_FAILED, AD.APPLE_R4_ANCHOR_YAW_SUPPORTED, AD.APPLE_R4_FACE_FAILED, AD.APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED, AD.MAPILLARY_COMPASS): assert st not in FULL


@pytest.mark.parametrize('v,r,label', [(V(), R(resolve='metadata_nearest', source_capture_heading_rad=0.7), AD.CLEARED_DONOR), (V(heading_source=FULL[0]), R(resolve='metadata_nearest'), AD.CLEARED_DONOR), (V(), R(resolve='fallback_fov'), AD.CLEARED_NO_OWN),
                                       (V(), None, AD.CLEARED_NO_OWN), (V(provider='google', source='google'), None, AD.CLEARED_GOOGLE), (V(provider='mapillary', source='mapillary_pano'), None, AD.CLEARED_MLY_PANO),
                                       (V(provider='mapillary', source='mapillary_sequence'), None, AD.NO_HEADING), (V(provider='flickr', source='flickr'), None, AD.NO_HEADING), (V(), R(heading_rad=np.nan), AD.CLEARED_NO_OWN), (V(), R(face=None), AD.CLEARED_NO_OWN)])
def test_cleared_and_unrecorded_queries(v, r, label):
    h, s, *_ = AD.view_decision(v, r, None, FULL, -1.0, H1, HOLD); assert s == label and not np.isfinite(h)


def test_mapillary_compass_consumed_and_target_fields_ignored():
    h, s, cls, *_ = AD.view_decision(V(provider='mapillary', source='mapillary_expansion'), None, 271.5, FULL, -1.0, H1, HOLD); assert s == AD.MAPILLARY_COMPASS and math.degrees(h) == pytest.approx(271.5) and cls == 'mapillary_recorded_compass'
    base = R(); moge = R(gravity_source_code=1, moge_horizon=[0.1, 0.2], moge_present=True, computed_rotation=[0.1, 0.2, 0.3])
    assert AD.view_decision(V(), base, None, FULL, -1.0, H1, HOLD) == AD.view_decision(V(), moge, None, FULL, -1.0, H1, HOLD)


def test_adapt_views_keeps_identity_and_provenance():
    Vd = pd.DataFrame([dict(observation_id='a', provider='apple', source='apple', provider_id='1', source_capture_group='later:1', heading_rad=0.1, heading_source='x', face_deg=0.0, hfov_deg=60.0),
                       dict(observation_id='b', provider='apple', source='apple', provider_id='2', source_capture_group='later:2', heading_rad=0.2, heading_source='x', face_deg=0.0, hfov_deg=60.0)])
    Rd = pd.DataFrame([dict(observation_id='a', resolve='metadata', heading_rad=0.3, face=0, d2_query_state='qualified_yaw', capture='later:1', apple_sidecar_sha256='s', source_capture_heading_rad=np.nan),
                       dict(observation_id='b', resolve='metadata_nearest', heading_rad=0.9, face=0, d2_query_state='missing_orientation', capture='later:2', apple_sidecar_sha256='s', source_capture_heading_rad=0.4)])
    Wd, D = AD.adapt_views(Vd, Rd, {}, FULL, -1.0, H1, HOLD)
    assert list(Wd.d3_heading_rad) == [0.1, 0.2] and np.isnan(Wd.heading_rad.iloc[1]) and D.own_source_capture_heading_rad.iloc[1] == 0.4 and Wd.heading_source.iloc[1] == AD.CLEARED_DONOR
    pytest.raises(RuntimeError, AD.adapt_views, Vd, pd.concat([Rd, Rd.iloc[:1]]), {}, FULL, -1.0, H1, HOLD)   # several records for one view


def test_filter_protocols_only_removes():
    O = pd.DataFrame(dict(pair_id=['a>b', 'b>a', 'c>d', 'd>c'], context=['a', 'b', 'c', 'd'], target=['b', 'a', 'd', 'c']))
    prot = dict(represented=dict(fit=['a>b', 'c>d'], eval=['d>c'], principal_fit=['a>b'], principal_eval=['d>c'], held_out_target_captures=['c'], fit_settings=[1]), principal_qualification=['established'])
    p2, rem = AD.filter_protocols(prot, O, {'d'})
    assert p2['represented']['fit'] == ['a>b'] and p2['represented']['eval'] == [] and p2['represented']['held_out_target_captures'] == ['c'] and p2['represented']['fit_settings'] == [1] and rem['represented.fit']['removed'] == 1


# ======================================================================================================================== controls / closure / reuse
def test_synthetic_controls_discriminate(tmp_path):
    r = CT.run_controls(str(tmp_path)); e = r['expectations']; assert r['passed'] and all(e.values())
    pos = r['variants']['positive']['protocols']; assert all(x['admitted_fit'] > 0 and x['admitted_eval'] > 0 and x['split']['status'] == 'ok' for x in pos.values())
    assert r['variants']['unvalidated']['protocols']['represented']['query'] == {'unverified_convention': 56} and r['variants']['donor']['protocols']['represented']['query'] == {'unknown': 56}


def test_import_closure_refuses_unbound_local_modules():
    ic = ST.import_closure(); assert set(ic) <= set(ST.CODE) and 'metadata_intake/join.py' not in ic
    fake = types.ModuleType('encounter_field.unbound'); fake.__file__ = str(Path(ST.CODE['encounter_field/common.py']).with_name('unbound.py'))
    with pytest.raises(RuntimeError, match='not in the registered code identity'): ST.import_closure(dict(sys.modules, **{'encounter_field.unbound': fake}))


def test_completed_reuse_and_refusals(tmp_path):
    sd = tmp_path / ST.STAGE; outs = {k: sd / v for k, v in ST.OUTPUTS.items()}
    for k, p in outs.items(): p.parent.mkdir(parents=True, exist_ok=True); p.write_text('{"records": {}}' if k == 'cache_index' else 'x')
    inputs = dict(identities=dict(a=1)); MC.save_json(sd / f'{ST.STAGE}.json', dict(receipt=ST._receipt('R', inputs, outs, sd, {})))
    assert ST.complete(sd, 'R', inputs, lambda m: None) is not None
    pytest.raises(RuntimeError, ST.complete, sd, 'other', inputs, lambda m: None); pytest.raises(RuntimeError, ST.complete, sd, 'R', dict(identities=dict(a=2)), lambda m: None)
    with mock.patch.object(ST, 'code_hashes', return_value={'x': 'y'}): pytest.raises(RuntimeError, ST.complete, sd, 'R', inputs, lambda m: None)
    outs['items'].write_text('y'); pytest.raises(RuntimeError, ST.complete, sd, 'R', inputs, lambda m: None)


def test_authenticate_refuses_changed_pins():
    recipe = MC.load_json(RECIPE)
    for path, val in ((('r4_bundle', 'bundle_manifest', 'sha256'), '0' * 64), (('source_integration', 'stage_record_sha256'), '0' * 64), (('evidence', 'manifest_sha256'), '0' * 64), (('d3', 'source_manifest_sha256'), '0' * 64)):
        r = json.loads(json.dumps(recipe)); d = r
        for k in path[:-1]: d = d[k]
        d[path[-1]] = val; pytest.raises(RuntimeError, ST.authenticate, r, lambda m: None)


# ======================================================================================================================== real outputs
@pytest.fixture(scope='module')
def out():
    rec = MC.load_json(OUT / f'{ST.STAGE}.json'); r = rec['receipt']
    for k, e in r['outputs'].items(): assert MC.sha_file(OUT / e['path']) == e['sha256']
    assert r['code'] == ST.code_hashes() and r['recipe_sha256'] == MC.sha_file(RECIPE) and set(r['import_closure']) <= set(ST.CODE)
    return dict(rec=rec, D=pd.read_parquet(OUT / ST.OUTPUTS['decisions']), V=pd.read_parquet(OUT / ST.OUTPUTS['views']), C=pd.read_parquet(OUT / ST.OUTPUTS['captures']), I=pd.read_parquet(OUT / ST.OUTPUTS['items']),
                pf=MC.load_json(OUT / ST.OUTPUTS['preflight']), rem=MC.load_json(OUT / ST.OUTPUTS['remaining']), ctl=MC.load_json(OUT / ST.OUTPUTS['controls']), prot=MC.load_json(OUT / ST.OUTPUTS['protocols']))


def test_real_adapter_coverage_and_frame_parity(out):
    D, V = out['D'], out['V']
    assert len(D) == len(V) == 224870 and D.observation_id.is_unique and not V.heading_source.isin(FULL).any()
    assert not V[V.heading_source.isin(AD.CLEARED)].heading_rad.notna().any() and V[~V.heading_source.isin(AD.CLEARED)].heading_rad.notna().all()
    lv = V[V.d3_heading_source.astype(str).str.contains('verified_yaw')]
    assert len(lv) == 495 and np.allclose(lv.heading_rad, lv.d3_heading_rad, atol=1e-9) and lv.heading_source.value_counts().to_dict() == {AD.APPLE_YAW_SUPPORTED: 267, AD.APPLE_R4_ANCHOR_YAW_SUPPORTED: 228}   # one frame: the accepted verified clockwise azimuths (later + 2021 anchors)
    r4h2 = V[(V.d3_heading_source == 'apple_pano_orientation_plus_face') & V.heading_rad.notna() & V.d3_heading_rad.notna()]; f = (r4h2.face_deg // 90).astype(int)
    d = np.abs(((np.degrees(r4h2.heading_rad) - (-np.degrees(r4h2.d3_heading_rad)) % 360 + 180) % 360) - 180)   # the accepted H2 value is in the counter-clockwise heading frame: clockwise azimuth = -value
    assert np.allclose(d[f.isin([1, 3])], 0, atol=1e-6) and np.allclose(d[f.isin([0, 2])], 180, atol=1e-6)   # H1 vs the accepted H2: identical on left / right, 180 deg on back / front
    donors = D[D.evidence_class == 'apple_donor_metadata']; assert (donors.m6_heading_source == AD.CLEARED_DONOR).all() and len(donors) == 5205
    assert set(D.m6_heading_source) <= set([AD.APPLE_YAW_SUPPORTED, AD.APPLE_YAW_FAILED, AD.APPLE_LATER_UNVALIDATED, AD.APPLE_R4_ANCHOR_YAW_SUPPORTED, AD.APPLE_R4_FACE_FAILED, AD.APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED, AD.MAPILLARY_COMPASS, *AD.CLEARED])
    C = pd.read_parquet(MC.BULK / 'm6/source_integration/capability_states.parquet', columns=['capability', 'evidence_class', 'independently_validated', 'validation_failed'])
    ry = C[(C.capability == 'relative_yaw') & (C.evidence_class == 'apple_recorded_heading')]; assert int(ry.independently_validated.sum()) == 6752 + 228   # M6-C1: the 2021 anchors verified by the d3 anchor test
    assert not C[C.capability == 'absolute_bearing'].independently_validated.any()


def test_real_closure_before_selection_and_roles(out):
    C, prot = out['C'], out['prot']; q = set(C.capture[C.m6_quarantined])
    O = pd.read_parquet(OUT / ST.OUTPUTS['ordered_pairs']); bad = set(O.pair_id[O.context.isin(q) | O.target.isin(q)])
    for p in ST.PROTOCOLS:
        for k in ('fit', 'eval', 'principal_fit', 'principal_eval'): assert not set(prot[p][k]) & bad
    assert len(C) == 99092 and int(C.m6_quarantined.sum()) == out['pf']['quarantined_captures'] == 24617


def test_real_principal_path_counts(out):
    pf = out['pf']; I = out['I']
    for p, s in pf['protocols'].items():
        a = s['admission']; assert a['fit']['admitted'] == a['eval']['admitted'] == 0 and s['status'] == 'not_evaluable' and not s['campaign_gate']['met'] and not s['inferential_support']['met']
        assert a['fit']['items'] == int(((I.protocol == p) & (I.role == 'fit')).sum()) and sum(a['fit']['rejection_reasons'].values()) == a['fit']['items']
        assert s['features']['view_rows'] > 0 and s['features']['captures'] == s['captures']
    assert pf['protocols']['represented']['setting_role_compatibility']['ok'] is False and pf['protocols']['excluded_settings']['setting_role_compatibility']['ok'] is True
    assert set(I.query_qualification) == {'unknown'} and (I.item_qualification == 'established_corresponding_view').sum() == sum(pf['protocols'][p]['admission'][w]['observation_admissible'] for p in ST.PROTOCOLS for w in ('fit', 'eval'))
    assert pf['experiment_authorized'] is False and pf['qualified_recapture_data_ready'] is False and pf['synthetic_controls']['passed']


def test_real_cache_provenance(out):
    sys_ = sys.modules['encounter_data.later_features'] if 'encounter_data.later_features' in sys.modules else __import__('encounter_data.later_features', fromlist=['x'])
    from encounter_field.features import TokenCache
    idx = MC.load_json(OUT / ST.OUTPUTS['cache_index']); prov = MC.load_json(OUT / ST.OUTPUTS['cache_provenance'])
    assert set(idx['records']) == set(prov['records']) and all(MC.sha_file(OUT / 'cache' / c[:2] / f'{c}.npz') == e['sha256'] == prov['records'][c]['record_sha256'] for c, e in idx['records'].items())
    tc = TokenCache(OUT / 'cache'); V = out['V']
    for c in idx['records']: tc.verify(c, V[V.source_capture_group == c], None)   # record camera fields equal the m6 consumption manifest


def test_real_remaining_items_classified(out):
    cats = {i['category'] for i in out['rem']['items']}; assert {'local_integration', 'empirical_validation', 'source_semantics_uncertainty', 'support_shortfall', 'actual_missing_source_data'} <= cats
    assert all(i['state'] == 'closed' for i in out['rem']['items'] if i['category'] == 'local_integration') and 'exhausted' in out['rem']['statement']


def test_accepted_generations_preserved():
    sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/consumer_bridge'); import submit_m6 as SB
    p = SB.preservation(); assert all(v['intact'] for k, v in p.items() if isinstance(v, dict) and 'intact' in v)


# ======================================================================================================================== pre-freeze repairs
def _items(spec):
    """spec: (pair, context, target, legacy group, setting) -> accepted item dicts with legacy components = captures."""
    return [dict(pair_id=p, context=c, target=t, group=g, setting=s, context_component=c, target_component=t, item_key=f'{p}#0') for p, c, t, g, s in spec]


def test_fit_split_respects_final_dependence_components_m6_p2():
    from encounter_field import fit as FT
    spec = [('a>b', 'a', 'b', 1, 10), ('c>d', 'c', 'd', 2, 20), ('e>f', 'e', 'f', 3, 30)]
    comp = dict(a='K1', b='b', c='c', d='d', e='K1', f='f')   # the final closure joins legacy groups 1 and 3 through capture components a / e
    raw = _items(spec); tr, va, _ = FT.split_fit_items(raw, 0.2, 0)   # the accepted split on legacy groups (seed 0, accepted fraction)
    assert {x['group'] for x in va} == {3} and {x['group'] for x in tr} == {1, 2}
    with pytest.raises(RuntimeError, match='crosses 1 final dependence components'): ST.verify_final_split(tr, va, comp)   # negative: the unbound split crosses a final component
    bound = ST.bind_final_components(raw, comp); g = {x['pair_id']: x['group'] for x in bound}
    assert g['a>b'] == g['e>f'] != g['c>d'] and all(x['legacy_group'] == y['group'] and x['setting'] == y['setting'] for x, y in zip(bound, raw))
    tr2, va2, _ = FT.split_fit_items(bound, 0.2, 0); ST.verify_final_split(tr2, va2, comp)   # positive: a valid split never separates merged items
    assert ({'a>b', 'e>f'} <= {x['pair_id'] for x in tr2}) or ({'a>b', 'e>f'} <= {x['pair_id'] for x in va2})
    many = _items([(f'p{i}', f'x{i}', f'y{i}', i, i) for i in range(30)]); tr3, va3, _ = FT.split_fit_items(ST.bind_final_components(many, {c: c for i in range(30) for c in (f'x{i}', f'y{i}')}), 0.2, 0)
    assert va3 and ST.verify_final_split(tr3, va3, {c: c for i in range(30) for c in (f'x{i}', f'y{i}')})['shared_final_components'] == 0   # a nonempty valid split passes


def test_code_paths_come_from_the_loaded_source_tree_m6_i1():
    from source_integration import stage as SIS
    for mod in (ST, SIS):
        assert mod.SOURCE_ROOT == Path(mod.__file__).resolve().parents[3] and all(str(Path(p).resolve()).startswith(str(mod.SOURCE_ROOT)) for p in mod.CODE.values())
        assert 'MC.REPO /' not in Path(mod.__file__).read_text().split('CODE[')[1].split('\n')[0]


def test_semantic_outputs_hold_no_invocation_counters_m6_i2(out):
    txt = (OUT / ST.OUTPUTS['preflight']).read_text(); assert 'cache_written' not in txt and 'cache_verified' not in txt
    ex = out['rec']['execution']['cache_operations']; assert set(ex) == set(ST.PROTOCOLS) and all({'cache_written', 'cache_verified'} <= set(v) for v in ex.values())
    assert set(ST.SEMANTIC) | set(ST.BOOKKEEPING) == set(ST.OUTPUTS) and not set(ST.SEMANTIC) & set(ST.BOOKKEEPING)


def test_c1_scope_cohort_rule_vs_direct_evidence(out):
    D = out['D']; a = D[D.m6_heading_source == AD.APPLE_R4_ANCHOR_YAW_SUPPORTED]
    assert len(a) == 228 and int((a.direct_azimuth_evidence == 'd3_anchor_test').sum()) == 186 and int((a.direct_azimuth_evidence == 'none').sum()) == 42   # accepted state kept; scope exposed
    C = pd.read_parquet(MC.BULK / 'm6/source_integration/capability_states.parquet', columns=['capability', 'evidence_class', 'independently_validated', 'validation_scope', 'direct_validation_evidence'])
    v = C[(C.capability == 'relative_yaw') & C.independently_validated]; assert set(v.validation_scope) == {'accepted_face_cohort_rule'} and v.direct_validation_evidence.isin(['d3_anchor_test', 'none']).any()
    conv = MC.load_json(MC.BULK / 'm6/source_integration/frame_conventions.json')['checks']['d3_consumed_heading_vs_source']['r4_views_h2']['anchor_test']
    assert (conv['endpoint_observations'], conv['matches'], conv['captures'], conv['capture_face_keys'], conv['qualified_yaw_anchor_views'], conv['qualified_yaw_anchor_views_with_direct_observation'], conv['qualified_yaw_anchor_views_by_cohort_rule_only']) == (572, 286, 215, 298, 228, 186, 42)


def test_r4_convention_statement_reflects_the_anchor_scope(out):
    it = {i['id']: i for i in out['rem']['items']}['r4_convention_transfer']; d = it['detail']
    assert 'untested' not in d and '572 endpoint azimuth observations from 286 same-face matches' in d and '215 captures' in d and '298 capture-face keys' in d
    assert '228 accepted qualified_yaw anchor views' in d and '186 with a direct retained match observation, 42 by the accepted cohort / face rule' in d and 'no full-query or level-camera claim' in d and 'left, right unsupported' in d
    assert out['rem']['anchor_scope']['per_face_supported'] == dict(back=True, left=False, front=True, right=False)
