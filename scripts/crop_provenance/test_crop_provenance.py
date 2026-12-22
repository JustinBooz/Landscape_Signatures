"""Tests of the m4 Apple crop-camera provenance stage (graph_pipeline/attention_lane/crop_provenance). CPU; metadata and synthetic arrays only, no
network (sockets blocked), no real image pixels. Covered: the real recovered rows (all 9,956 kept; 4,320 recovered incl. 56 donor rows; face ->
camera_order -> camera_metadata_idx; FOV equality; donor identity verbatim); synthetic association edge cases (permuted camera table and list,
misleading camera_number, build / millisecond / face mismatch, invalid suffix, missing index, inconsistent camera table, duplicate source row,
donor and fallback rows, producer-status conflicts, unrecovered panorama); the reference ray / FOV model against the reference producer function on
synthetic faces; producer face-map derivation refusing a changed source; authenticated reuse and changed-input refusal of the stage; preservation of
the accepted generations, ledger and registry."""
import copy, hashlib, json, math, shutil, socket, sys
from pathlib import Path
from unittest import mock
import numpy as np, pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from metadata_intake import common as MC
from crop_provenance import rays as R, stage as ST

W = MC.WORK; RECIPE = W / 'crop_provenance_recipe_m4.json'; M4 = MC.BULK / 'm4'
FACES = {'face0_face2': [0, 2], 'face1_face3': [1, 3]}


@pytest.fixture(autouse=True)
def no_network():
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    with mock.patch.object(socket, 'create_connection', refuse), mock.patch.object(socket, 'getaddrinfo', refuse), mock.patch.object(socket.socket, 'connect', refuse): yield


@pytest.fixture(scope='module')
def real():
    recipe = MC.load_json(RECIPE); paths, _ = ST.authenticate_m3(recipe); ref = ST.authenticate_reference(recipe)
    A = pd.read_parquet(paths['intake_apple']); O = pd.read_parquet(paths['apple_outcomes']); P = pd.read_parquet(paths['selected_panos']); C = pd.read_parquet(paths['selected_cameras']); B = pd.read_parquet(paths['selected_builds'])
    status = ST.load_status([v['path'] for k, v in sorted(ref['contemporaneous'].items()) if k.startswith('status_')])
    return dict(recipe=recipe, ref=ref, A=A, O=O, P=P, C=C, B=B, status=status, D=ST.associate(A, O, P, C, B, status, FACES))


# ======================================================================================================================== real rows
def test_real_rows_reproduce_the_recovered_population_and_link_by_camera_order(real):
    D, P, C = real['D'], real['P'], real['C']
    assert len(D) == 9956 and D.row_identity.is_unique and set(D.row_identity) == set(real['A'].row_identity)   # every supplied row kept
    n = D.association_state.value_counts().to_dict()
    assert int((D.provider_state == 'selected').sum()) == 4320 and n == {'linked_own_capture_camera': 4264, 'donor_metadata_used_own_camera_recorded_beside': 56, 'camera_record_not_recovered': 5636}
    L = D[D.association_state == 'linked_own_capture_camera']; idx = {p: json.loads(s) for p, s in zip(P.pano_id.astype(str), P.camera_metadata_idx)}
    assert (L.camera_order == L.face).all() and all(t == idx[p][f] for p, f, t in zip(L.pano_id, L.face, L.camera_table_index))
    assert int((L.camera_table_index != L.face).sum()) == 4248   # the tile table index is NOT the face index for most crops
    assert (L.fov_state == 'equal_to_stored').all() and np.allclose(L.recovered_fov_rounded, L.stored_fov_deg.round(2))
    assert set(L.recovered_fov_unrounded.round(6)) == {66.5, 64.125}   # unrounded kept separately from the stored rounded 64.12
    d = D[D.resolve == 'metadata_nearest']; st = real['status']
    assert len(d) == 92 and all(isinstance(x, str) and len(x) >= 18 and x == st[(p, s)]['donor_id'] for p, s, x in zip(d.pano_id, d.suffix, d.metadata_donor_id))   # donor ids verbatim
    assert (d[d.provider_state == 'selected'].fov_state == 'not_applicable_crop_used_other_metadata').all()
    assert not D.camera_qualified.any() and D.yaw_verified.sum() == real['A'].yaw_verified.sum() and D.tilt_verified.sum() == 0 and D.calibration_verified.sum() == 0


# ======================================================================================================================== synthetic association cases
def _synthetic(perm=(2, 0, 1, 3, 4, 5), base=6):
    """One recovered panorama with a permuted camera list and misleading camera_number values, plus its four crops."""
    idx = [base + i for i in perm]; pid, bid, iso = '111', '222', '2025-09-29T13:06:24.662000+00:00'; ms = int(MC.iso_ms([iso])[0])
    P = pd.DataFrame([dict(pano_id=pid, build_id=bid, timestamp_ms=ms, camera_metadata_idx=json.dumps(idx), raw_pano_sha256='p' * 64, revision=0)])
    lens = lambda o: dict(lens_fov_s=[2.1598, 1.1781][o % 2] + 0.001 * o, lens_fov_h=1.8326, lens_cy=0.3054, lens_cx=0.0, lens_k2=0.0, lens_k3=0.0, lens_k4=0.0, lens_lx=0.0, lens_ly=0.0, lens_type=2)
    C = pd.DataFrame([dict(pano_id=pid, build_id=bid, camera_order=o, camera_table_index=idx[o], camera_number=5 - o, texture_id=40 + o, raw_camera_b64='AA==', position_x=0.0, position_y=0.0, position_z=0.0, position_yaw=0.0, position_pitch=0.0, position_roll=0.0, **lens(o)) for o in range(6)]).sample(frac=1, random_state=3)
    B = pd.DataFrame([dict(pano_id=pid, build_id=bid, raw_build_b64='AQ==')]); O = pd.DataFrame([dict(pano_id=pid, build_id=bid, state='selected')])
    A = pd.DataFrame([dict(row_identity=f'r{i}', observation_id=f'o{i}', source_id=pid, pano_id=pid, build_id=bid, suffix=s, image_type=t, face=FACES[s][j], face_name='x', archive_path='a.tar', member=f'm{i}', source_sidecar_member='s', sample_key='k',
                           resolve='metadata', fov_deg=round(R.achieved_fov(**{k[5:]: v for k, v in lens(FACES[s][j]).items() if k in ('lens_fov_s', 'lens_fov_h', 'lens_cy')}), 2), query_state='q', pose_qualification='p', yaw_verified=False, tilt_verified=False, calibration_verified=False, captured_at=iso)
                      for i, (s, t, j) in enumerate([('face0_face2', 'img1', 0), ('face0_face2', 'img2', 1), ('face1_face3', 'img1', 0), ('face1_face3', 'img2', 1)])])
    status = {(pid, 'face0_face2'): dict(consistent=True, resolve='metadata', donor_id=None, donor_dist_m=None), (pid, 'face1_face3'): dict(consistent=True, resolve='metadata', donor_id=None, donor_dist_m=None)}
    return A, O, P, C, B, status, idx


def test_permuted_camera_list_and_table_follow_camera_order_not_table_index_or_camera_number():
    A, O, P, C, B, status, idx = _synthetic()
    D = ST.associate(A, O, P, C, B, status, FACES).set_index('row_identity')
    assert (D.association_state == 'linked_own_capture_camera').all() and (D.fov_state == 'equal_to_stored').all()
    for r, f in zip(A.row_identity, A.face): assert D.loc[r, 'camera_order'] == f and D.loc[r, 'camera_table_index'] == idx[f] and D.loc[r, 'camera_number'] == 5 - f


@pytest.mark.parametrize('mutation,state', [
    ('build', 'build_mismatch'), ('time', 'time_mismatch'), ('face', 'face_mismatch'), ('suffix', 'invalid_face_reference'), ('short_index', 'camera_index_missing'),
    ('table_index', 'camera_table_inconsistent'), ('duplicate_camera', 'camera_table_inconsistent'), ('duplicate_row', 'duplicate_source_row'), ('status_conflict', 'resolve_conflict_with_producer_status'),
    ('status_missing', 'producer_status_missing_or_inconsistent'), ('not_selected', 'camera_record_not_recovered'), ('no_outcome', 'no_provider_outcome'), ('donor', 'donor_metadata_used_own_camera_recorded_beside'),
    ('fallback', 'fallback_constants_used_own_camera_recorded_beside')])
def test_identity_failures_fail_closed_into_explicit_states(mutation, state):
    A, O, P, C, B, status, idx = _synthetic(); r0 = A.row_identity[0]
    if mutation == 'build': P.loc[0, 'build_id'] = '999'; C['build_id'] = '999'
    if mutation == 'time': P.loc[0, 'timestamp_ms'] = int(P.timestamp_ms[0]) + 1   # same day, 1 ms apart
    if mutation == 'face': A.loc[0, 'face'] = 1
    if mutation == 'suffix': A.loc[0, 'suffix'] = 'face0_face1'
    if mutation == 'short_index': P.loc[0, 'camera_metadata_idx'] = json.dumps(idx[:0])
    if mutation == 'table_index': C.loc[C.camera_order == 0, 'camera_table_index'] = 99
    if mutation == 'duplicate_camera': C = pd.concat([C, C[C.camera_order == 0]])
    if mutation == 'duplicate_row': A = pd.concat([A, A.iloc[[0]].assign(row_identity='dup')], ignore_index=True)
    if mutation == 'status_conflict': status[('111', 'face0_face2')] = dict(consistent=True, resolve='metadata_nearest', donor_id='7', donor_dist_m=1.0)
    if mutation == 'status_missing': status.pop(('111', 'face0_face2'))
    if mutation == 'not_selected': O.loc[0, 'state'] = 'missing_from_tile'
    if mutation == 'no_outcome': O.loc[0, 'build_id'] = '000'
    if mutation in ('donor', 'fallback'):
        res = 'metadata_nearest' if mutation == 'donor' else 'fallback_fov'; A.loc[A.suffix == 'face0_face2', 'resolve'] = res; status[('111', 'face0_face2')] = dict(consistent=True, resolve=res, donor_id='7510464422379425396' if mutation == 'donor' else None, donor_dist_m=0.44)
    D = ST.associate(A, O, P, C, B, status, FACES); got = D[D.row_identity == r0].association_state.iloc[0]
    assert got == state and len(D) == len(A)
    if mutation == 'donor': assert D[D.row_identity == r0].metadata_donor_id.iloc[0] == '7510464422379425396' and D[D.row_identity == r0].fov_state.iloc[0] == 'not_applicable_crop_used_other_metadata'
    if state not in ('donor_metadata_used_own_camera_recorded_beside', 'fallback_constants_used_own_camera_recorded_beside'): assert pd.isna(D[D.row_identity == r0].get('camera_order', pd.Series([None])).iloc[0])


# ======================================================================================================================== reference ray / FOV model
def test_achieved_fov_branches_and_rounding():
    assert R.achieved_fov(2.1598449, 1.8325957, 0.30543262) == pytest.approx(66.5, abs=1e-6) and round(R.achieved_fov(1.1780972, 1.8325957, 0.30543262), 2) == 64.12
    assert R.achieved_fov(2.4, 2.2, 0.05) == 72.0 and R.achieved_fov(1.0, 2.2, 0.0) == pytest.approx(math.degrees(1.0) * 0.95) and R.achieved_fov(2.0, 1.2, 0.3) == pytest.approx(2 * math.degrees(0.3) * 0.95)


def test_crop_face_mapping_round_trips_and_principal_point():
    for fs, fh, cy in [(2.1598449, 1.8325957, 0.30543262), (1.1780972, 1.8325957, 0.30543262), (1.6, 1.4, 0.1)]:
        x = np.array([30.0, 259.0, 400.0, 500.0]); y = np.array([40.0, 259.0, 120.0, 480.0]); u, v = R.crop_to_face(x, y, fs, fh, cy); x2, y2 = R.face_to_crop(u, v, fs, fh, cy)
        assert np.allclose(x, x2, atol=1e-9) and np.allclose(y, y2, atol=1e-9)
        pu, pv = R.principal_ray_face_point(fs, fh, cy); W, H, ox, oy = R.placement(fs, fh, cy)
        assert abs(pu - 0.5) < 1.0 / W and abs(pv - (0.5 + cy / fh)) < 1.0 / H   # the principal ray sees the face centre column, cy below the face centre


def test_reference_producer_renders_where_the_model_predicts(real):
    RF = ST.load_producer(real['ref']['producer']['reproject_fix']['path'])
    res = ST.synthetic_checks(RF, dict(front_back=(2.1598449, 1.8325957, 0.30543262), side=(1.1780972, 1.8325957, 0.30543262)))
    assert res['all_pass'] and all(c['max_abs_px'] <= 0.1 for c in res['rays']) and all(c['equal'] for c in res['fov'])
    assert [c['column_shift'] for c in res['streetlevel_offset']] == [0, 1024, 2048, -1024]   # the producer omits position.yaw that streetlevel's stitcher adds


def test_producer_face_map_is_derived_from_source_and_refuses_a_changed_source(tmp_path, real):
    faces, _ = ST.producer_face_map(real['ref']['producer']['reproject_fix']['path']); assert faces == FACES
    src = Path(real['ref']['producer']['reproject_fix']['path']).read_text(); p = tmp_path / 'p.py'
    p.write_text(src.replace('cma = pano.camera_metadata[fa]; cmb = pano.camera_metadata[fb]', 'cma = pano.camera_metadata[fb]; cmb = pano.camera_metadata[fa]'))
    with pytest.raises(RuntimeError, match='lacks the statements'): ST.producer_face_map(p)


# ======================================================================================================================== stage reuse / refusal / preservation
def test_stage_reuses_exactly_and_refuses_changed_inputs_and_outputs(tmp_path):
    recipe, rsha = MC.load_recipe(RECIPE); out = tmp_path / 'out'; rec = ST.run(recipe, rsha, out, log=lambda m: None)
    digests = {k: e['sha256'] for k, e in rec['receipt']['outputs'].items()}
    assert digests == {k: e['sha256'] for k, e in MC.load_json(M4 / 'crop_provenance/crop_provenance.json')['receipt']['outputs'].items()}   # deterministic: equals the submitted run
    assert ST.run(recipe, rsha, out, log=lambda m: None)['receipt']['outputs'] == rec['receipt']['outputs']
    bad = copy.deepcopy(recipe); bad['reference']['producer']['reproject_fix']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='reference inputs changed'): ST.run(bad, rsha, out, log=lambda m: None)
    bad = copy.deepcopy(recipe); bad['m3']['source_manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='m3 source manifest'): ST.run(bad, rsha, out, log=lambda m: None)
    with pytest.raises(RuntimeError, match='another recipe'): ST.run(recipe, '1' * 64, out, log=lambda m: None)
    (out / 'crop_provenance' / ST.OUTPUTS['preflight']).write_text('{}')
    with pytest.raises(RuntimeError, match='differs from its receipt'): ST.run(recipe, rsha, out, log=lambda m: None)


def test_accepted_generations_ledger_and_registry_are_unchanged():
    for g, s in (('m1', 'df5b7d1e27fe0654d0d48bff6630836055c962a470580ce4e66ea20119d0686b'), ('m2', 'edbff834fa4fb572b4a8fbc6df1f3a28d904657c0244db94b46800977cea2e9e'), ('m3', '96bfd1a2db8ad814b46e33179b0552704c4130a5419d4436762768fcf67d07ab')):
        G = W / 'generations' / g; assert MC.sha_file(G / 'source_manifest.json') == s and all(MC.sha_file(G / r) == h for r, h in MC.load_json(G / 'source_manifest.json')['files'].items())
    assert MC.sha_file(MC.BULK / 'm2/request_ledger.jsonl') == 'ccbc997e92bb73226b4e8c9309f6b03da592950e97a766470a180841295b8350'
    reg = W / 'provider_authorizations/70dca6f627deda2062f052ac4fca394bcd44a9fe3527799471e5e2002ca6a56f'
    assert MC.load_json(str(reg) + '.anchor.json') == dict(events=498, head='a55782ebbb1d7a5be2c31783578a4a984e355b71ef927a2dc2e4f5e1006013bb')
