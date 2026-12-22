"""Tests of the recovered local metadata intake (graph_pipeline/attention_lane/metadata_intake; handoff step 4): a small meaningful synthetic transitive
conflict for the protection closure, input authentication refusals (altered, missing, unrecognized, wrong kind, claimed qualification, pinned digest,
d3 chain, Apple bindings), raw-value preservation (duplicate rows retained, missingness never a disagreement, sequence-source disagreement flagged),
deterministic reuse and refusal on a changed input through the real stage, and assertions on the real m1 outputs. CPU, metadata only."""
import copy, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from metadata_intake import common as MC, authenticate as AU, closure as CL, intake as IN

RECIPE = MC.WORK / 'intake_recipe_m3.json'; M1 = MC.BULK / 'm3'   # the intake as rerun in m3 (current code); the immutable m1 outputs are compared byte for byte below


# ------------------------------------------------------------------------------------------------------------------------ closure (synthetic)
def _caps(rows):
    return pd.DataFrame(rows, columns=['capture', 'split', 'n_splits', 'provider', 'capture_component', 'setting', 'group', 'raw_sequence_group'])   # None = no link


def test_transitive_sequence_and_setting_links_quarantine_the_whole_component():
    """a(train) -seq S1- b(train) -setting X- c(val): one component spanning both roles -> all three quarantined, a only through the sequence link.
    d(train) -duplicate- e(val): quarantined without sequences. f(train) alone and g -seq S2- h (both train): admitted. u (two roles inside one capture)
    and v (role 'test') lack positive protection; v's sequence partner w is quarantined with it."""
    C = _caps([('a', 'train', 1, 'mapillary', None, None, None, 'S1'), ('b', 'train', 1, 'mapillary', None, 'X', 'X', 'S1'), ('c', 'val', 1, 'apple', None, 'X', 'X', None),
               ('d', 'train', 1, 'google', 'D', None, None, None), ('e', 'val', 1, 'google', 'D', None, None, None), ('f', 'train', 1, 'apple', None, None, None, None),
               ('g', 'train', 1, 'mapillary', None, None, None, 'S2'), ('h', 'train', 1, 'mapillary', None, None, None, 'S2'), ('u', 'train', 2, 'flickr', None, None, None, None),
               ('v', 'test', 1, 'mapillary', None, None, None, 'S3'), ('w', 'train', 1, 'mapillary', None, None, None, 'S3')])
    Q, K, rec = CL.protect(C, ['capture_component', 'setting', 'group', 'raw_sequence_group']); q = dict(zip(Q.capture, Q.quarantined)); by = dict(zip(Q.capture, Q.quarantined_by_sequence_links))
    assert q['a'] and q['b'] and q['c'] and q['d'] and q['e'] and not q['f'] and not q['g'] and not q['h'] and q['u'] and q['v'] and q['w']
    assert by['a'] and by['w'] and not by['b'] and not by['c'] and not by['d']   # a and w are quarantined only once their sequence links are added; b / c / d already without sequences
    assert len(set(Q.loc[Q.capture.isin(['a', 'b', 'c']), 'component'])) == 1 and 'spans inherited train and validation' in Q.set_index('capture').quarantine_reason['a'] and 'without positive protection' in Q.set_index('capture').quarantine_reason['w']
    assert rec['captures_without_positive_protection'] == 2 and rec['quarantined_captures'] == 8 and set(Q.capture) == set(C.capture)   # nothing removed or relabelled
    init = CL.initial_conflicts(C, ['setting', 'raw_sequence_group', 'capture_component']); assert init['setting']['values'] == 1 and init['raw_sequence_group']['values'] == 1 and init['raw_sequence_group']['conflicting_values'] == ['S3'] and init['capture_component']['values'] == 1


def test_closure_reports_a_quarantine_that_appears_only_through_sequence_links():
    C = _caps([('a', 'train', 1, 'mapillary', None, None, None, 'S'), ('b', 'val', 1, 'mapillary', None, None, None, 'S'), ('c', 'train', 1, 'apple', None, 'X', 'X', None), ('d', 'train', 1, 'mapillary', None, 'X', 'X', 'S')])
    Q, K, rec = CL.protect(C, ['capture_component', 'setting', 'group', 'raw_sequence_group'])
    assert Q.quarantined.all() and Q.quarantined_by_sequence_links.all() and rec['quarantined_without_sequence_links'] == dict(components=0, captures=0) and rec['quarantined_by_sequence_links']['captures'] == 4   # c is a train-only Apple capture dragged in through d's setting


# ------------------------------------------------------------------------------------------------------------------------ authentication (synthetic)
def _supplied(tmp_path):
    root = tmp_path / 'supplied'; (root / 'reviews').mkdir(parents=True); files = {}
    for name, body in (('reviews/a.parquet', b'aaaa'), ('reviews/b.json', b'{"x": 1}'), ('request.json', b'{}')):
        (root / name).write_bytes(body); files[name] = dict(sha256=MC.sha_bytes(body), bytes=len(body))
    man = dict(kind=AU.KIND, files=files, qualifications={k: False for k in AU.QUALIFICATIONS}); (root / 'supplied_metadata_manifest.json').write_text(json.dumps(man))
    recipe = dict(inputs=dict(supplied=dict(root=str(root), manifest='supplied_metadata_manifest.json', manifest_sha256=MC.sha_file(root / 'supplied_metadata_manifest.json'), consume=dict(a='reviews/a.parquet', b='reviews/b.json')))); return root, recipe, man


def test_supplied_set_refuses_altered_missing_unrecognized_or_claiming_inputs(tmp_path):
    root, recipe, man = _supplied(tmp_path); use, rec = AU.supplied(recipe, root); assert set(use) == {'a', 'b'} and rec['consumed']['a'] == man['files']['reviews/a.parquet']['sha256']
    (root / 'request.json').write_bytes(b'{"changed": 1}')   # a listed but NOT consumed file: the whole set is authenticated
    with pytest.raises(RuntimeError, match='differs from the manifest'): AU.supplied(recipe, root)
    (root / 'request.json').write_bytes(b'{}'); (root / 'reviews/a.parquet').unlink()
    with pytest.raises(RuntimeError, match='missing'): AU.supplied(recipe, root)
    (root / 'reviews/a.parquet').write_bytes(b'aaaa'); r2 = copy.deepcopy(recipe); r2['inputs']['supplied']['consume']['c'] = 'reviews/unlisted.parquet'; (root / 'reviews/unlisted.parquet').write_bytes(b'x')
    with pytest.raises(RuntimeError, match='unrecognized'): AU.supplied(r2, root)
    for edit, msg in ((lambda m: m.update(kind='other'), 'not recognised'), (lambda m: m['qualifications'].update(experiment_ready=True), 'qualification claims')):
        m = copy.deepcopy(man); edit(m); (root / 'supplied_metadata_manifest.json').write_text(json.dumps(m)); r3 = copy.deepcopy(recipe); r3['inputs']['supplied']['manifest_sha256'] = MC.sha_file(root / 'supplied_metadata_manifest.json')
        with pytest.raises(RuntimeError, match=msg): AU.supplied(r3, root)
    with pytest.raises(RuntimeError, match='differs from the pinned'): AU.supplied(recipe, root)   # the manifest itself is pinned by the recipe


def test_d3_chain_and_apple_bindings_refuse_any_unpinned_table(tmp_path):
    G = tmp_path / 'gen'; R = tmp_path / 'cohorts'; (R / 'manifest').mkdir(parents=True); G.mkdir()
    pd.DataFrame(dict(x=[1])).to_parquet(R / 'manifest' / 'views.parquet', index=False); outs = dict(views=dict(path='manifest/views.parquet', sha256=MC.sha_file(R / 'manifest' / 'views.parquet')))
    (R / 'cohorts.json').write_text(json.dumps(dict(receipt=dict(outputs=outs))))
    rec = dict(stages=dict(cohorts=dict(_sha256=MC.sha_file(R / 'cohorts.json'), receipt=dict(outputs=outs)), inventory=dict(outputs=dict(later_records_parquet='i' * 64)), camera=dict(_sha256='c' * 64, outputs=dict(query_states_parquet='q' * 64))))
    (G / 'data_receipt.json').write_text(json.dumps(rec)); (G / 'source_manifest.json').write_text(json.dumps(dict(files={'data_receipt.json': MC.sha_file(G / 'data_receipt.json')})))
    recipe = dict(inputs=dict(d3=dict(generation=str(G), source_manifest_sha256=MC.sha_file(G / 'source_manifest.json'), cohorts_root=str(R), tables=['views'])))
    paths, d3 = AU.d3(recipe); assert paths['views'] == R / 'manifest' / 'views.parquet' and d3['pins']['camera_receipt'] == 'c' * 64
    A = pd.DataFrame(dict(metadata_table_sha256=['i' * 64] * 2, camera_receipt_sha256=['c' * 64] * 2, query_table_sha256=['q' * 64] * 2)); assert AU.apple_bindings(A, d3['pins'])['camera_query_states'] == 'q' * 64
    with pytest.raises(RuntimeError, match='other than the d3-pinned'): AU.apple_bindings(A.assign(camera_receipt_sha256=['c' * 64, 'x' * 64]), d3['pins'])
    pd.DataFrame(dict(x=[2])).to_parquet(R / 'manifest' / 'views.parquet', index=False)
    with pytest.raises(RuntimeError, match='differs from its receipt'): AU.d3(recipe)
    r2 = copy.deepcopy(recipe); r2['inputs']['d3']['source_manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='differs from the pinned'): AU.d3(r2)


# ------------------------------------------------------------------------------------------------------------------------ preservation (synthetic)
def _maps():
    V = pd.DataFrame(dict(observation_id=['o1', 'o2', 'o3'], provider='mapillary', provider_id=['1', '2', '3'], source_capture_group=['c1', 'c2', 'c3'], split=['train', 'train', 'val']))
    Ro = pd.DataFrame(dict(provider_id=['1', '2', '3'], source_capture_group=['c1', 'c2', 'c3'], split=['train', 'train', 'val'], sequence_id=['S', 'S', 'T'], provenance_path='p'))
    J = pd.DataFrame(dict(source_id=['1', '2', '3'], sequence_id=['S', 'S2', 'T'], provenance_path='p')); X = pd.DataFrame(dict(provider_id=['3'], sequence_id=['T'])); return V, Ro, J, X


def test_sequence_sources_are_preserved_with_disagreement_and_identity_mismatches_refuse():
    V, Ro, J, X = _maps(); T = IN.mapillary_sequences(J, Ro, X, V)
    assert list(T.sources_agree_on_sequence) == [True, False, True] and list(T.join_sequence_id) == ['S', 'S2', 'T'] and not T.verified_campaign.any() and T.row_identity.str.len().eq(64).all()
    links = IN.sequence_links(T, pd.DataFrame(columns=['image_id', 'sequence', 'census_tile_sequence_id'])); assert set(links[links.capture == 'c2'].key) == {'seq:S', 'seq:S2'}   # both recorded values link: no silent precedence
    with pytest.raises(RuntimeError, match='another capture'): IN.mapillary_sequences(J, Ro.assign(split=['train', 'val', 'val']), X, V)
    with pytest.raises(RuntimeError, match='duplicate provider IDs'): IN.mapillary_sequences(pd.concat([J, J.head(1)]), Ro, X, V)
    with pytest.raises(RuntimeError, match='differ from the admitted'): IN.mapillary_sequences(J.head(2), Ro.head(2), X, V)


def test_lens_rows_are_kept_verbatim_and_missingness_is_not_disagreement():
    V, Ro, J, X = _maps(); T = IN.mapillary_sequences(J, Ro, X, V)
    I = pd.DataFrame(dict(image_id=['1', '1', '2', '3'], camera_type='perspective', focal=[0.5, 0.5, 0.6, 0.7], k1=[0.0, np.nan, 0.1, 0.2], k2=[0.0, 0.0, 0.1, 0.3], sequence=['S', None, 'S', 'X'], own_lens_classification=['estimated', 'estimated', 'default', 'estimated'], census_tile_sequence_id=['S', 'S', 'S', 'T']))
    L = IN.lens_provenance(I, T); assert len(L) == 4 and list(L.rows_for_image_id) == [2, 2, 1, 1] and list(L.lens_sequence_status) == ['agrees', 'absent_in_source', 'agrees', 'differs']
    assert not L.k1_disagrees_across_sources.any() and L.k1_missing_in_some_source.tolist() == [True, True, False, False] and (L.focal == I.focal).all()
    I2 = I.copy(); I2.loc[1, 'focal'] = 0.9; assert IN.lens_provenance(I2, T).focal_disagrees_across_sources.tolist() == [True, True, False, False]


# ------------------------------------------------------------------------------------------------------------------------ real stage: determinism, reuse, refusal
def test_real_intake_is_deterministic_reuses_exactly_and_refuses_a_changed_input(tmp_path):
    recipe, rsha = MC.load_recipe(RECIPE); logs = []
    r1 = IN.run(recipe, rsha, tmp_path / 'a', logs.append); r2 = IN.run(recipe, rsha, tmp_path / 'b', logs.append)
    assert {k: v['sha256'] for k, v in r1['receipt']['outputs'].items()} == {k: v['sha256'] for k, v in r2['receipt']['outputs'].items()}   # deterministic outputs
    before = {p.name: p.stat().st_mtime_ns for p in (tmp_path / 'a' / 'intake').glob('*')}; r3 = IN.run(recipe, rsha, tmp_path / 'a', logs.append)
    assert r3 == r1 and before == {p.name: p.stat().st_mtime_ns for p in (tmp_path / 'a' / 'intake').glob('*')} and any('authenticated reuse' in m for m in logs)   # exact reuse, nothing rewritten
    src = MC.WORK; cp = tmp_path / 'supplied'; man = MC.load_json(src / 'supplied_metadata_manifest.json')
    for rel in list(man['files']) + ['supplied_metadata_manifest.json']: (cp / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src / rel, cp / rel)
    r4 = copy.deepcopy(recipe); r4['inputs']['supplied']['root'] = str(cp); t = pd.read_parquet(cp / 'reviews/trip_audit/eligible_sequence_roles.parquet'); t.loc[0, 'sequence_id'] = 'altered'; t.to_parquet(cp / 'reviews/trip_audit/eligible_sequence_roles.parquet', index=False)
    with pytest.raises(RuntimeError, match='failed authentication'): IN.run(r4, rsha, tmp_path / 'c', logs.append)
    assert not (tmp_path / 'c' / 'intake' / 'intake.json').exists()


# ------------------------------------------------------------------------------------------------------------------------ real m1 outputs (skip when absent)
@pytest.mark.skipif(not (M1 / 'intake' / 'intake.json').exists(), reason='m1 not built on this machine')
def test_current_intake_outputs_equal_the_immutable_m1_outputs():
    a = MC.load_json(MC.BULK / 'm1/intake/intake.json')['receipt']; b = MC.load_json(M1 / 'intake/intake.json')['receipt']
    J = ('missing_inputs', 'preflight')   # these two carry their recipe digest: equal apart from it
    assert a['inputs'] == b['inputs'] and {k: e['sha256'] for k, e in a['outputs'].items() if k not in J} == {k: e['sha256'] for k, e in b['outputs'].items() if k not in J}
    for k in J:
        x, y = (MC.load_json(root / 'intake' / e['outputs'][k]['path']) for root, e in ((MC.BULK / 'm1', a), (M1, b))); assert x.pop('recipe_sha256') != y.pop('recipe_sha256') and x == y


def test_real_m1_preserves_raw_groups_quarantines_conservatively_and_stays_unready():
    recipe, rsha = MC.load_recipe(RECIPE); rec = MC.load_json(M1 / 'intake' / 'intake.json'); assert MC.stage_complete(M1 / 'intake', 'intake', rsha, rec['receipt']['inputs'], lambda m: None) is not None
    T = pd.read_parquet(M1 / 'intake' / 'mapillary_sequence_intake.parquet'); Ro = pd.read_parquet(MC.WORK / 'reviews/trip_audit/eligible_sequence_roles.parquet')
    assert len(T) == 9776 and T.sequence_id.nunique() == 252 and (T.set_index('provider_id').sequence_id.reindex(Ro.provider_id).values == Ro.sequence_id.values).all() and not T.verified_campaign.any()
    ic = rec['closure']['initial_conflicts']; assert ic['provider_sequences'] == dict(sequences=62, admitted_ids=5973, equals_supplied_table=True) and ic['inherited_settings']['settings'] == 40 and ic['duplicate_components']['components'] == 0
    Q = pd.read_parquet(M1 / 'intake' / 'protection_closure_captures.parquet'); K = pd.read_parquet(M1 / 'intake' / 'protection_closure_components.parquet')
    assert len(Q) == 99092 and Q[Q.quarantined].groupby('component').split.nunique().gt(1).all() and Q[~Q.quarantined].groupby('component').split.nunique().eq(1).all()   # quarantine is exactly the role-crossing closure
    X = pd.read_parquet(MC.WORK / 'reviews/trip_audit/eligible_sequence_cross_role_conflicts.parquet'); assert set(X.source_capture_group) <= set(Q.capture[Q.quarantined])   # every initially conflicting ID is quarantined
    L = pd.read_parquet(M1 / 'intake' / 'mapillary_lens_provenance.parquet'); I = pd.read_parquet(MC.WORK / 'reviews/trip_audit/eligible_direct_intrinsics_provenance.parquet'); assert len(L) == len(I) == 9352 and L.image_id.duplicated().sum() == 21
    pf = MC.load_json(M1 / 'intake' / 'preflight.json'); assert not pf['camera']['qualified'] and pf['campaigns']['verified_campaigns'] == 0 and not pf['campaigns']['raw_sequence_is_verified_campaign'] and not pf['protected_cohort_support']['ready'] and not pf['experiment_ready'] and not pf['experiment_authorized']
    mi = MC.load_json(M1 / 'intake' / 'missing_inputs.json')['missing']; assert any(m['id'] == 'complete_provider_sequence_membership' and m.get('kind') == 'protected_membership' for m in mi) and {'apple_trip_sequence_identity', 'verified_acquisition_campaign_identity', 'apple_full_camera_calibration'} <= {m['id'] for m in mi}
    A = pd.read_parquet(M1 / 'intake' / 'apple_calibration_metadata.parquet'); assert len(A) == 9956 and (A.trip_identity == '').all() and (A.pose_qualification == 'donor_metadata_unqualified').sum() == 92 and A.tilt_verified.sum() == 0 and A.calibration_verified.sum() == 0
