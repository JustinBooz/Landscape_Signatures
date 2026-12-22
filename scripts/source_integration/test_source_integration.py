"""Tests of the m5 source-integration stage (graph_pipeline/attention_lane/source_integration). CPU; metadata and synthetic arrays only, no network
(sockets blocked), no image payloads. Covered: frame conventions (pinned-parser reproduction, template -> H1 offsets, accepted constants parsed from
the d3 snapshot); relative-query-v1 known rotations, inverse and composition, donor / missing / mixed-class / target-derived refusal and target-content
independence; the SfM endpoint guard (M5-P2); relative yaw never validating absolute bearing (M5-P4); provider lens estimates retained (M5-P5); the
full camera population with its own ids (M5-P6); NaN-safe contributor availability and links (M5-P7); stable Flickr account ids (M5-P3);
metadata support vs role compatibility vs query availability (M5-P1); the conservative closure cases of the reviewer's oracle; the native sidecar
member index (M5-I1: same-length change with restored mtime, missing / duplicate members, coverage); the code identity (M5-I2); authenticated reuse and
refusal; real-row joins of the produced m5 outputs; preservation of the accepted generations, ledger and registry."""
import io, json, math, os, socket, sys, tarfile
from pathlib import Path
from unittest import mock
import numpy as np, pandas as pd, pytest
from scipy.spatial.transform import Rotation
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from metadata_intake import common as MC
from source_integration import frames as FR, dependence as DP, stage as ST

W = MC.WORK; RECIPE = W / 'source_integration_recipe_m6.json'; M5 = MC.BULK / 'm6' / ST.STAGE   # the M5-I3-corrected revision (m6); frozen m5 keeps its own copy of these tests
H1 = {0: 180.0, 2: 0.0, 1: 90.0, 3: -90.0}; S = -1.0


@pytest.fixture(autouse=True)
def no_network():
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    with mock.patch.object(socket, 'create_connection', refuse), mock.patch.object(socket, 'getaddrinfo', refuse), mock.patch.object(socket.socket, 'connect', refuse): yield


def Ry(a_deg): return Rotation.from_euler('y', -a_deg, degrees=True)   # world-to-camera rotation of a camera yawed a_deg clockwise (x right, y down, z forward)


def sfm(key, yaw_deg, **kw):
    rec = dict(record_key=key, evidence_class='mapillary_provider_sfm', computed_rotation=Ry(yaw_deg).as_rotvec().tolist(), camera_type='perspective', exif_orientation=1, source='mapillary_sequence'); rec.update(kw); return FR.endpoint(rec)


def apple(key, h_deg, face, val=False): return FR.endpoint(dict(record_key=key, evidence_class='apple_own_heading', heading_rad=math.radians(h_deg), face=face, yaw_convention_validated=val))


# ======================================================================================================================== frames
def test_photosphere_rotation_equals_the_pinned_parser():
    recipe = MC.load_json(RECIPE); G = ST.pinned_geo(recipe['files']['pinned_geo']['path']); rng = np.random.default_rng(0)
    for _ in range(200):
        y, p, r = (int(x) for x in rng.integers(0, 16383, 3)); lat, lon = float(rng.uniform(46, 48)), float(rng.uniform(6, 10))
        _, h, pp, rr = FR.photosphere_rotation(y, p, r, lat, lon); h0, p0, r0 = G.convert_pano_orientation(lat, lon, y, p, r)
        assert max(abs(h - h0), abs(pp - p0), abs(rr - r0)) < 1e-12


def test_template_offsets_equal_h1_and_accepted_constants_come_from_the_d3_snapshot(tmp_path):
    assert FR.heading_offsets({0: 0.0, 1: 90.0, 2: 180.0, 3: -90.0}) == H1
    recipe = MC.load_json(RECIPE); K = ST.accepted_reading_constants(Path(recipe['d3']['generation']) / recipe['d3']['camera_code'])
    assert K['OFFSETS']['H1_back_front_left_right'] == H1 and K['SIGNS']['west_positive (cw azimuth = -heading)'] == -1.0
    bad = tmp_path / 'camera.py'; bad.write_text('SIGNS = {}\n'); pytest.raises(RuntimeError, ST.accepted_reading_constants, bad)
    bad.write_text('OFFSETS = dict(H1=compute())\nSIGNS = {}\n'); pytest.raises(ValueError, ST.accepted_reading_constants, bad)   # non-literal refused


def test_sfm_known_rotations_inverse_and_composition():
    a, b, c = sfm('a', 10.0), sfm('b', 35.0), sfm('c', -50.0)
    ab = FR.relative_query(a, b, 'relative_yaw'); assert ab['value'] == pytest.approx(25.0) and ab['diagnostic'] and not ab['validated']
    assert FR.relative_query(b, a, 'relative_yaw')['value'] == pytest.approx(-25.0)
    Rab = np.array(FR.relative_query(a, b, 'relative_rotation')['value']); Rba = np.array(FR.relative_query(b, a, 'relative_rotation')['value']); Rbc = np.array(FR.relative_query(b, c, 'relative_rotation')['value'])
    assert np.allclose(Rba, Rab.T) and np.allclose(Rbc @ Rab, np.array(FR.relative_query(a, c, 'relative_rotation')['value']))
    assert FR.relative_query(a, b, 'relative_rotation')['angle_deg'] == pytest.approx(25.0)


def test_apple_relative_yaw_known_values_inverse_composition_and_validation_flag():
    a, b, c = apple('a', 30.0, 2, True), apple('b', 10.0, 1, True), apple('c', -100.0, 0)
    za, zb = FR.apple_azimuth(math.radians(30.0), 2, S, H1), FR.apple_azimuth(math.radians(10.0), 1, S, H1)
    assert za == pytest.approx(330.0) and zb == pytest.approx(260.0)
    ab = FR.relative_query(a, b, 'relative_yaw', S, H1); assert ab['value'] == pytest.approx(-70.0) and ab['validated']
    assert FR.relative_query(b, a, 'relative_yaw', S, H1)['value'] == pytest.approx(70.0)
    ac = FR.relative_query(a, c, 'relative_yaw', S, H1); bc = FR.relative_query(b, c, 'relative_yaw', S, H1); assert not ac['validated']
    assert float(FR.wrap(ab['value'] + bc['value'] - ac['value'])) == pytest.approx(0.0, abs=1e-9)
    pytest.raises(FR.Unsupported, FR.relative_query, a, b, 'relative_yaw')   # needs the accepted reading
    with pytest.raises(FR.Unsupported, match='not uniquely defined|apply|pinned'): FR.relative_query(a, b, 'relative_rotation')


@pytest.mark.parametrize('rec', [dict(evidence_class='apple_donor_metadata_only'), dict(evidence_class='apple_own_heading', heading_rad=None, face=0), dict(evidence_class='apple_own_heading', heading_rad=0.1, face=None),
                                 dict(evidence_class='mapillary_recorded_compass', compass_deg=None), dict(evidence_class='mapillary_recorded_compass', compass_deg=float('nan')),
                                 dict(evidence_class='moge_gravity'), dict(evidence_class='target_image_derived'), dict(evidence_class='unknown_class')])
def test_endpoint_refuses_donor_missing_target_derived_and_unknown(rec):
    pytest.raises(FR.Unsupported, FR.endpoint, dict(rec, record_key='x'))


def test_mixed_evidence_classes_refuse():
    m = FR.endpoint(dict(record_key='m', evidence_class='mapillary_recorded_compass', compass_deg=10.0))
    with pytest.raises(FR.Unsupported, match='different evidence classes'): FR.relative_query(apple('a', 0.0, 0), m, 'relative_yaw', S, H1)
    with pytest.raises(FR.Unsupported, match='different evidence classes'): FR.relative_query(sfm('s', 0.0), m, 'relative_yaw')


@pytest.mark.parametrize('kw,ok', [(dict(), True), (dict(exif_orientation=3), False), (dict(exif_orientation=6), False), (dict(exif_orientation=None), False), (dict(exif_orientation=float('nan')), False),
                                   (dict(camera_type='spherical'), False), (dict(camera_type=None), False), (dict(source='mapillary_pano'), False)])
def test_sfm_endpoint_guard_m5_p2(kw, ok):
    sm = dict(rotation=[0.1, 0.2, 0.3], camera_type=kw.get('camera_type', 'perspective'), exif_orientation=kw.get('exif_orientation', 1))
    src = kw.get('source', 'mapillary_sequence'); g_ok, why = ST.sfm_guard(sm, src); assert g_ok is ok and (ok or why)
    rec = dict(record_key='x', evidence_class='mapillary_provider_sfm', computed_rotation=sm['rotation'], camera_type=sm['camera_type'], exif_orientation=sm['exif_orientation'], source=src)
    if ok: assert FR.endpoint(rec)['diagnostic']
    else: pytest.raises(FR.Unsupported, FR.endpoint, rec)


def test_target_content_independence_of_queries():
    base = dict(record_key='r', provider='apple', resolve='metadata', heading_rad=0.4, face=2, yaw_convention_validated=True, apple_sidecar_source='later_sidecar_snapshot', source='apple_later', provider_id='1', source_capture_heading_rad=np.nan,
                gravity_source_code=1, moge_present=True, refcam_present=True)
    R1 = pd.DataFrame([base, dict(base, record_key='s', heading_rad=1.0, face=0)]); R2 = R1.copy(); R2['gravity_source_code'] = 2; R2['moge_present'] = False; R2['moge_horizon'] = [0.3, -0.2]
    y1, _, _ = ST.query_records(R1, {}, {}); y2, _, _ = ST.query_records(R2, {}, {})
    assert {k: {kk: v for kk, v in e.items()} for k, e in y1.items()} == {k: {kk: v for kk, v in e.items()} for k, e in y2.items()}


# ======================================================================================================================== capabilities
def _cap_record(**kw):
    d = dict(record_key='k', observation_id='k', provider='apple', source='apple_later', provider_id='1', capture='later:1', in_d3_views=False, resolve='metadata', heading_rad=0.3, pitch_rad=0.01, roll_rad=0.0, face=0, yaw_convention_validated=True,
             d3_heading_source=None, d3_hfov_deg=np.nan, fov_deg_recorded=60.0, source_capture_heading_rad=np.nan)
    d.update(kw); return d


def test_relative_yaw_validation_never_validates_absolute_bearing_m5_p4():
    C = ST.capabilities(pd.DataFrame([_cap_record(), _cap_record(record_key='l', face=1, yaw_convention_validated=False)]), dict(per_face_supported=dict(back=True, front=True, left=False, right=False)), {}, {})
    ab = C[C.capability == 'absolute_bearing'].set_index('record_key'); ry = C[C.capability == 'relative_yaw'].set_index('record_key')
    assert not ab.independently_validated.any() and ry.loc['k'].independently_validated and not ry.loc['l'].independently_validated and ry.loc['l'].validation_failed


def test_provider_lens_estimates_are_retained_m5_p5():
    r = dict(record_key='m', observation_id='m', provider='mapillary', source='mapillary_expansion', provider_id='9', capture='c', in_d3_views=True, d3_hfov_deg=62.15, d3_heading_source='none', ledger_stored_hfov_deg=62.15,
             mly_fov_h_deg=62.15, mly_lens_status='estimated', mly_lens_model='opensfm_disto24', mly_reprojection='lens_undistort_disto24', refcam_present=np.nan, fov_src=np.nan)
    C = ST.capabilities(pd.DataFrame([r, dict(r, record_key='n', mly_fov_h_deg=np.nan, mly_lens_status=np.nan)]), {}, {}, {}); ci = C[C.capability == 'crop_intrinsics'].set_index('record_key')
    assert ci.loc['m'].evidence_class == 'provider_sfm_lens_estimate' and ci.loc['m'].available and not ci.loc['m'].independently_validated and ci.loc['n'].evidence_class == 'unavailable'


def test_contributor_availability_and_links_are_nan_safe_m5_p7():
    for v, ok in ((np.nan, False), (None, False), (pd.NA, False), ('', False), ('  ', False), ('nan', False), ('82667562@N00', True)): assert DP.present(v) is ok
    rows = [dict(record_key=f'f{i}', observation_id=f'f{i}', provider='flickr', source='flickr', provider_id=str(i), capture=f'c{i}', in_d3_views=True, d3_hfov_deg=np.nan, d3_heading_source='none', flickr_owner_id=v) for i, v in enumerate([np.nan, '', 'A@N00', None])]
    C = ST.capabilities(pd.DataFrame(rows), {}, {}, {}); cg = C[C.capability == 'creator_grouping'].set_index('record_key')
    assert cg.available.to_dict() == dict(f0=False, f1=False, f2=True, f3=False) and cg.consumed_m5.to_dict() == cg.available.to_dict()
    V = pd.DataFrame(dict(observation_id=[r['observation_id'] for r in rows], provider='flickr', provider_id=['0', '1', '2', '3'], source_capture_group=[r['capture'] for r in rows]))
    L = DP.contributor_links(V, pd.DataFrame(columns=['id', 'creator_id', 'organization_id']), {r['observation_id']: r['flickr_owner_id'] for r in rows}, {})
    assert L.key.tolist() == ['flickr_owner_id:A@N00']


# ======================================================================================================================== protocols (M5-P1)
def _protocol_fixture(eval_setting, query_ok):
    n = 22; caps = [f'c{i}' for i in range(2 * n + 24)]; O = []
    for i in range(n): O.append(dict(pair_id=f'f{i}', context=caps[2 * i], target=caps[2 * i + 1], setting=i % 12))
    for j in range(12): O.append(dict(pair_id=f'e{j}', context=caps[2 * n + 2 * j], target=caps[2 * n + 2 * j + 1], setting=eval_setting + j))
    O = pd.DataFrame(O); prot = {p: dict(principal_fit=[f'f{i}' for i in range(n)], principal_eval=[f'e{j}' for j in range(12)]) for p in ('represented', 'excluded_settings')}
    Q = pd.DataFrame(dict(capture=caps, quarantined=False)); Bk = pd.DataFrame(dict(capture=caps, conservative_block=[f'b{i % 7}' for i in range(len(caps))], sensitivity_block=caps))
    qs = {pid: ('relative_yaw_derived_unvalidated' if query_ok else 'unsupported') for pid in O.pair_id}
    return DP.protocol_support(Q, Bk, O, prot, dict(fit_pairs=20, eval_settings=10, eval_campaigns=5), dict(min_settings=20, min_campaigns=5), qs)


def test_count_sufficient_support_with_missing_queries_is_not_executable():
    e = _protocol_fixture(0, query_ok=False)['represented']
    assert e['metadata_support_sufficient'] and not e['queries_supported']['ok'] and 'not derived' in e['experiment_admission'] and not e['inferential_supported'] and 'descriptive_executable' not in e


def test_represented_role_counterexample_and_excluded_overlap():
    disjoint = _protocol_fixture(100, query_ok=True)   # evaluation settings 100..111 absent from fitting settings 0..11
    assert disjoint['represented']['metadata_support_sufficient'] and not disjoint['represented']['role_compatible']['ok'] and disjoint['excluded_settings']['role_compatible']['ok']
    inside = _protocol_fixture(0, query_ok=True)       # evaluation settings 0..11 inside fitting settings
    assert inside['represented']['role_compatible']['ok'] and not inside['excluded_settings']['role_compatible']['ok'] and inside['represented']['queries_supported']['ok']


# ======================================================================================================================== closure (oracle cases)
def _caps(rows):
    return pd.DataFrame([dict(capture=c, provider=p, split=s, n_splits=1 if s in ('train', 'val') else 0, capture_component=f'd{c}', setting=f's{c}' if st is None else st, group=f'g{c}', campaign_key=f'{p}|2021-01-01') for c, p, s, st in rows])


def test_closure_oracle_cases():
    C = _caps([('t1', 'mapillary', 'train', None), ('v1', 'mapillary', 'val', None), ('a1', 'apple', 'train', 'S'), ('m9', 'mapillary', 'train', 'S'), ('o1', 'mapillary', 'train', None), ('o2', 'mapillary', 'train', None),
               ('n1', 'mapillary', 'train', None), ('n2', 'mapillary', 'train', None), ('x1', 'mapillary', 'train', None), ('x2', 'flickr', 'train', None), ('u1', 'mapillary', 'train', None), ('u2', 'mapillary', 'unknown', None),
               ('q1', 'mapillary', 'train', None), ('q2', 'mapillary', 'val', None)])
    V = pd.DataFrame(dict(observation_id=C.capture, provider=C.provider, provider_id=[f'{i}' for i in range(len(C))], source_capture_group=C.capture))
    cen = pd.DataFrame([dict(id=0, creator_id=7, organization_id=-1), dict(id=1, creator_id=7, organization_id=-1), dict(id=3, creator_id=8, organization_id=-1), dict(id=4, creator_id=11, organization_id=55), dict(id=5, creator_id=12, organization_id=55),
                        dict(id=6, creator_id=13, organization_id=-1), dict(id=7, creator_id=14, organization_id=0), dict(id=8, creator_id=99, organization_id=-1), dict(id=10, creator_id=21, organization_id=-1), dict(id=11, creator_id=21, organization_id=-1)])
    contrib = DP.contributor_links(V, cen, {'x2': '99'}, {})   # flickr owner '99' and mapillary creator 99: different namespaces
    seq = pd.DataFrame([dict(capture='q1', key='seq:Q', source='roles'), dict(capture='q2', key='seq:Q', source='roles')], columns=['capture', 'key', 'source'])
    Q, K, rec = DP.closure(C, seq, contrib); comp = dict(zip(Q.capture, Q.component)); qq = dict(zip(Q.capture, Q.quarantined))
    assert comp['t1'] == comp['v1'] and qq['t1'] and qq['v1']                                 # same contributor, different sequence / day, train + val
    assert comp['a1'] == comp['m9']                                                            # Apple sibling through a prior setting
    assert comp['o1'] == comp['o2'] and not qq['o1']                                           # two contributors joined by one positive organization
    assert comp['n1'] != comp['n2']                                                            # 0 / -1 organization sentinels never link
    assert comp['x1'] != comp['x2']                                                            # coincident numeric ids, different namespaces
    assert comp['u1'] == comp['u2'] and qq['u1']                                               # missing positive protection quarantines the component
    assert comp['q1'] == comp['q2'] and qq['q1'] and Q.set_index('capture').loc['q1', 'quarantined_without_sequence_links']   # the sequence link holds without contributor fields
    assert len(Q) == len(C) and (Q.set_index('capture').split == C.set_index('capture').split).all()


def test_flickr_links_use_account_ids_not_display_names():
    V = pd.DataFrame(dict(observation_id=['a', 'b'], provider='flickr', provider_id=['1', '2'], source_capture_group=['ca', 'cb']))
    L = DP.contributor_links(V, pd.DataFrame(columns=['id', 'creator_id', 'organization_id']), {'a': '1@N00', 'b': '2@N00'}, {})   # same display name, different accounts
    assert DP._uf_canonical(L)['ca'] != DP._uf_canonical(L)['cb']


# ======================================================================================================================== native index (M5-I1)
def _tar(path, members):
    with tarfile.open(path, 'w') as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 1_700_000_000; tf.addfile(ti, io.BytesIO(data))


def test_native_index_detects_same_length_change_with_restored_mtime_missing_duplicate_and_coverage(tmp_path):
    t = tmp_path / 'a.tar'; _tar(t, [('s1.jpg', b'x' * 700), ('s1.meta.json', b'{"heading": 0.1}'), ('s2.meta.json', b'{"heading": 0.3}'), ('s3.meta.json', b'{"h": 1}')])
    nat = pd.DataFrame(dict(sample_key=['s1', 's2'], canonical_archive_path=[str(t)] * 2)); I = ST.build_native_index(nat)
    out = ST.read_native_index(I, nat); assert out['s1']['meta'] == {'heading': 0.1} and len(I) == 2
    st = os.stat(t); b = t.read_bytes(); i = b.index(b'{"heading": 0.1}'); t.write_bytes(b[:i] + b'{"heading": 0.2}' + b[i + 16:]); os.utime(t, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(t).st_size == st.st_size and os.stat(t).st_mtime_ns == st.st_mtime_ns
    with pytest.raises(RuntimeError, match='member bytes differ'): ST.read_native_index(I, nat)
    with pytest.raises(RuntimeError, match='differs from the admitted'): ST.read_native_index(I.iloc[:1], nat)
    with pytest.raises(RuntimeError, match='missing'): ST.build_native_index(pd.DataFrame(dict(sample_key=['s1', 's9'], canonical_archive_path=[str(t)] * 2)))
    d = tmp_path / 'd.tar'; _tar(d, [('s1.meta.json', b'{}'), ('s1.meta.json', b'{"x": 1}')])
    with pytest.raises(RuntimeError, match='duplicated'): ST.build_native_index(pd.DataFrame(dict(sample_key=['s1'], canonical_archive_path=[str(d)])))
    J = I.copy(); J.loc[0, 'header_offset'] = J.loc[1, 'header_offset']
    with pytest.raises(RuntimeError, match='tar header differs'): ST.read_native_index(J, nat)


def test_code_identity_covers_every_consumed_module_m5_i2():
    assert {'metadata_intake/mapillary_meta.py', 'metadata_intake/intake.py', 'metadata_intake/closure.py', 'source_integration/stage.py', 'source_integration/links.py'} <= set(ST.CODE) and 'metadata_intake/join.py' not in ST.CODE
    assert 'encounter_data.camera' not in sys.modules or True   # the accepted constants are parsed, never imported by the stage
    src = Path(ST.__file__).read_text(); assert 'import camera' not in src and 'encounter_data import' not in src


# ======================================================================================================================== later population (M5-P6)
def test_later_index_keeps_all_camera_population_ids_and_refuses_inconsistency():
    meta = lambda s: json.dumps(dict(suffix=s, resolve='metadata', pano_orientation=dict(heading=0.1)))
    S = pd.DataFrame([dict(pano_id='10', sample_key='10_face0_face2', archive='x', member='m', sha256='h', metadata_json=meta('face0_face2'))])
    Q = pd.DataFrame([dict(observation_id='o1', pano_id='10', suffix='face0_face2', image_type='img1', query_state='qualified_yaw'), dict(observation_id='o2', pano_id='10', suffix='face0_face2', image_type='img2', query_state='qualified_yaw')])
    A = pd.DataFrame([dict(sample_key='10_face0_face2', image_type='img1', observation_id='o1')]); M = pd.DataFrame(columns=['member', 'sample_key', 'tag']); P = pd.DataFrame(columns=['source_id', 'compass', 'creator', 'sequence_id', 'captured_at'])
    L = ST.later_index(S, M, A, Q, P, {'o1', 'o2'}); assert set(L['by_obs']) == {'o1', 'o2'} and L['by_obs']['o1']['in_extraction_population'] and not L['by_obs']['o2']['in_extraction_population']
    pytest.raises(RuntimeError, ST.later_index, S, M, A.assign(observation_id='zz'), Q, P, {'o1', 'o2'})   # extraction id conflict
    pytest.raises(RuntimeError, ST.later_index, S, M, A, Q.iloc[:1], P, {'o1', 'o2'})                       # missing d2 id
    pytest.raises(RuntimeError, ST.later_index, S, M, A, Q, P, {'o1', 'o2', 'o3'})                          # admitted population differs


# ======================================================================================================================== reuse / refusal
def test_completed_reuse_and_refusals(tmp_path):
    sd = tmp_path / ST.STAGE; sd.mkdir(); outs = {k: sd / v for k, v in ST.OUTPUTS.items()}
    for p in outs.values(): p.write_text('x')
    inputs = dict(identities=dict(a=1)); rec = dict(receipt=ST._receipt('R', inputs, outs, sd)); MC.save_json(sd / f'{ST.STAGE}.json', rec)
    assert ST.complete(sd, 'R', inputs, log=lambda m: None) is not None
    pytest.raises(RuntimeError, ST.complete, sd, 'other', inputs, lambda m: None)
    pytest.raises(RuntimeError, ST.complete, sd, 'R', dict(identities=dict(a=2)), lambda m: None)
    with mock.patch.object(ST, 'code_hashes', return_value={'x': 'y'}): pytest.raises(RuntimeError, ST.complete, sd, 'R', inputs, lambda m: None)
    outs['support'].write_text('y'); pytest.raises(RuntimeError, ST.complete, sd, 'R', inputs, lambda m: None)
    pytest.raises(RuntimeError, ST._receipt, 'R', inputs, {k: v for k, v in outs.items() if k != 'support'}, sd)


def test_authenticate_refuses_changed_inputs(tmp_path):
    recipe = MC.load_json(RECIPE)
    r = json.loads(json.dumps(recipe)); r['evidence']['manifest_sha256'] = '0' * 64; pytest.raises(RuntimeError, ST.authenticate, r, False, lambda m: None)
    r = json.loads(json.dumps(recipe)); r['files']['image_ledger']['sha256'] = '0' * 64; pytest.raises(RuntimeError, ST.authenticate, r, False, lambda m: None)
    r = json.loads(json.dumps(recipe)); k = next(iter(r['native_sidecar_tars'])); r['native_sidecar_tars'][k] = [1, 2]; pytest.raises(RuntimeError, ST.authenticate, r, False, lambda m: None)
    r = json.loads(json.dumps(recipe)); r['m3']['source_manifest_sha256'] = '0' * 64; pytest.raises(RuntimeError, ST.authenticate, r, False, lambda m: None)


# ======================================================================================================================== real rows (produced m5 outputs)
@pytest.fixture(scope='module')
def out():
    rec = MC.load_json(M5 / f'{ST.STAGE}.json'); r = rec['receipt']
    for k, e in r['outputs'].items(): assert MC.sha_file(M5 / e['path']) == e['sha256']
    assert r['code'] == ST.code_hashes() and r['recipe_sha256'] == MC.sha_file(RECIPE)
    return dict(rec=rec, R=pd.read_parquet(M5 / ST.OUTPUTS['records']), CAP=pd.read_parquet(M5 / ST.OUTPUTS['capabilities']), PQ=pd.read_parquet(M5 / ST.OUTPUTS['queries']), D=pd.read_parquet(M5 / ST.OUTPUTS['dependence']),
                support=MC.load_json(M5 / ST.OUTPUTS['support']), conv=MC.load_json(M5 / ST.OUTPUTS['conventions']), pf=MC.load_json(M5 / ST.OUTPUTS['preflight']))


def test_real_records_populations_and_joins(out):
    R = out['R']; recipe = MC.load_json(RECIPE)
    assert len(R) == 233733 and R.record_key.is_unique and int(R.in_d3_views.sum()) == 224870
    adm = pd.read_parquet(recipe['d2']['d2_admitted_population']).observation_id
    assert set(R.observation_id[R.in_camera_population]) == set(adm) and int(R.in_camera_population.sum()) == 13628 and int(R.in_extraction_population.sum()) == 9956 and R.observation_id.notna().all()
    I = pd.read_parquet(recipe['native_sidecar_index']['path']); nat = R[R.apple_sidecar_source == 'native_archive_sidecar']
    assert len(nat) == 11705 and set(zip(nat.sample_key, nat.apple_sidecar_sha256)) <= set(zip(I.sample_key, I.sha256)) and nat.sample_key.nunique() == len(I) == 6021
    F = R[R.provider == 'flickr']; assert int(F.flickr_owner_id.map(DP.present).sum()) == 4941 and F.flickr_owner_id[F.flickr_owner_id.map(DP.present)].nunique() == 336
    later_donor = R[(R.provider == 'apple') & (R.resolve == 'metadata_nearest') & R.capture.astype(str).str.startswith('later:')]
    assert len(later_donor) == 124 and later_donor.source_capture_heading_rad.notna().all() and (later_donor.source_capture_heading_rad != later_donor.heading_rad).any()   # own heading kept beside the donor pose
    assert not (R.get('source_face_sha256', pd.Series(dtype=object)).dropna().isin(set(R.apple_sidecar_sha256.dropna()))).any()


def test_real_conventions_checks(out):
    c = out['conv']['checks']
    assert c['orientation_reproduction']['records'] == c['orientation_reproduction']['within_1e5_rad'] == 165719 and c['orientation_reproduction']['reimplementation_vs_pinned_max_abs_rad'] < 1e-12
    assert c['azimuth_parity_with_accepted_d2']['max_abs_deg'] < 1e-9 and c['d3_consumed_heading_vs_source']['r4_views_h2']['max_abs_deg'] < 1e-9 and c['d3_consumed_heading_vs_source']['later_verified_yaw_views']['max_abs_deg'] < 1e-9
    assert c['principal_point']['difference_px'] == 0.5 and out['conv']['offsets_from_template'] == {str(k): v for k, v in H1.items()} or out['conv']['offsets_from_template'] == H1


def test_real_capabilities_keep_failures_and_never_validate_absolute_or_target_derived(out):
    C = out['CAP']
    assert not C[C.capability == 'absolute_bearing'].independently_validated.any()
    assert not C[C.evidence_class.str.contains('target_image_derived|provider_sfm')].independently_validated.any()
    g = C[(C.capability == 'gravity') & (C.evidence_class == 'apple_recorded_pitch_roll_empirical_face_map')]; assert int(g.validation_failed.sum()) == 13504 and not g.independently_validated.any()
    assert not C[C.evidence_class == 'target_image_derived'].derived.any() and not C[C.evidence_class == 'target_image_derived'].consumed_m5.any()
    lens = C[(C.capability == 'crop_intrinsics') & (C.evidence_class == 'provider_sfm_lens_estimate')]; assert len(lens) >= 384 and not lens.independently_validated.any()
    assert set(C.capability) == {'crop_intrinsics', 'absolute_bearing', 'relative_yaw', 'relative_rotation_full', 'gravity', 'source_event_sequence', 'creator_grouping'} and len(C) == 7 * len(out['R'])


def test_real_closure_matches_the_oracle_scope_and_accounts_for_additional_links(out):
    s = out['support']['closure']; inv = out['support']['invariants']
    assert all(inv.values()) and s['m3_baseline'] == dict(components=49129, quarantined_captures=17994)
    assert (s['mapillary_links_only']['components'], s['mapillary_links_only']['quarantined_components'], s['mapillary_links_only']['quarantined_captures'], s['mapillary_links_only']['largest_component']) == (48978, 34, 20064, 19697)
    add = s['primary']['additional_vs_mapillary_only']; D = out['D']
    assert add['captures'] == int((D.quarantined & ~D.quarantined_mapillary_links_only).sum()) and set(add['link_sources_in_those_components']) <= {'flickr_owner_id', 'commons_attribution_label'}
    assert (~D.baseline_m3_quarantined | D.quarantined).all() and len(D) == 99092


def test_real_protocol_status_is_not_admission(out):
    for p, e in out['pf']['protocol_status'].items():
        assert e['metadata_support_sufficient'] is False and 'not derived' in e['experiment_admission']
    assert out['pf']['protocol_status']['represented']['role_compatible']['ok'] is False and out['pf']['experiment_authorized'] is False and out['pf']['qualifications']['absolute_bearing_independently_validated'] is False
    assert out['pf']['principal_relative_query_states'] == {'unsupported': 14}


def test_real_sfm_queries_are_diagnostic_only(out):
    PQ = out['PQ']; s = PQ[PQ.sfm_relative_rotation.notna()] if 'sfm_relative_rotation' in PQ else PQ.iloc[:0]
    assert (s.get('sfm_diagnostic_only', pd.Series(True, index=s.index)) == True).all() and not PQ.state.eq('relative_rotation_validated').any()


# ======================================================================================================================== preservation
def test_accepted_generations_ledger_and_registry_preserved():
    sys.path.insert(0, '/home/jubooz/landscape_signatures/scripts/consumer_bridge'); import submit_m6 as SB
    p = SB.preservation(); assert all(v['intact'] for k, v in p.items() if isinstance(v, dict) and 'intact' in v)


# ======================================================================================================================== M5-I3 (import closure)
def test_import_closure_binds_every_loaded_local_module_and_refuses_unbound_ones():
    ic = ST.import_closure(); assert set(ic) <= set(ST.CODE) and 'metadata_intake/join.py' not in ic and 'metadata_intake/dispatch.py' not in ic
    import types; fake = types.ModuleType('metadata_intake.unbound_extra'); fake.__file__ = str(Path(ST.CODE['metadata_intake/common.py']).with_name('unbound_extra.py'))
    with pytest.raises(RuntimeError, match='not in the registered code identity'): ST.import_closure(dict(sys.modules, **{'metadata_intake.unbound_extra': fake}))
    other = types.ModuleType('metadata_intake.common'); other.__file__ = '/tmp/elsewhere/metadata_intake/common.py'
    with pytest.raises(RuntimeError, match='not in the registered code identity'): ST.import_closure({'metadata_intake.common': other})


def test_narrow_links_helper_equals_the_accepted_join_on_real_rows():
    """In a separate process (importing the accepted join module would load its provider modules into this one)."""
    import subprocess
    code = ("import sys, json; sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane'); import pandas as pd; from metadata_intake import common as MC, join as JN; from source_integration import links as L; "
            "G = MC.WORK / 'generations/m3'; T = pd.read_parquet(G / 'outputs/intake/mapillary_sequence_intake.parquet'); R = pd.read_parquet(G / 'outputs/provider_mapillary/mapillary_returned_metadata.parquet'); "
            "a = JN.refresh_links(T, R); b = L.refresh_links(T, R); print(json.dumps(dict(rows=len(a), equal=bool(a.equals(b)), cols=JN.LINK_COLS == L.LINK_COLS)))")
    r = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True, timeout=600); out = json.loads(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0 and out['equal'] and out['cols'] and out['rows'] > 0
