"""Engineering tests of the data-preparation package (graph_pipeline/attention_lane/encounter_data), generation d1a: the stage resume contract
(recipe amendment correction 4), the camera pipeline's synthetic known answers (correction 3), component-frozen camera cohorts (correction 2), the
inventory's closure / role rules, the reused-identity checks (rig map, image_uid rule) and, when the d1a outputs exist on this machine, bounded
real-data assertions. CPU only; no images are decoded except through the real-data checks' already verified inventory. Recipe d2 (Codex d1 final
review): readers require the full feature binding, receipts record stage-root-relative paths, the payload gate also reports inherited-role links,
the later store opens only against an expected manifest identity, and the real-data checks read the d2 output root (test_d2_contracts.py and
test_effective_support.py hold the new negative / known-answer cases)."""
import copy, json, math, os, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from encounter_data import common as CO, inventory as IV, camera as CM
import math

D1A = CO.BULK / 'd1a'   # the first output root: the d1a inventory tables (consumed by the admitted teacher extraction) and d1a/teacher live here
D1G = CO.BULK / 'd1g'   # the repaired output root (recipe d1g): metadata-first inventory, bound camera features, qualification, cohorts; teacher is a link to d1a/teacher
D2 = CO.BULK / 'd2'     # recipe d2 (Codex d1 final review): inventory with inherited-role closure + adopted d1g decode identities, camera with the effective-support matcher, d1a teacher through its compatibility receipt, requalification, cohorts


# ------------------------------------------------------------------------------------------------------------------------ resume contract
def _fake_stage(folder, name, rsha, inputs, outputs):
    folder.mkdir(parents=True, exist_ok=True); paths = {}
    for k, content in outputs.items(): p = folder / f'{k}.parquet'; pd.DataFrame(dict(x=[content])).to_parquet(p, index=False); paths[k] = p
    rec = dict(stage=name, recipe_sha256=rsha, receipt=CO.stage_receipt(name, rsha, inputs, paths, CO.CODE['inventory'], root=folder)); CO.save_json(folder / f'{name}.json', rec); return rec


def test_stage_resume_authenticates_recipe_inputs_code_and_outputs(tmp_path, monkeypatch):
    inputs = dict(a='1' * 64); rec = _fake_stage(tmp_path, 'inventory', 'r1', inputs, dict(later_records=1, anchors=2))
    assert CO.stage_complete(tmp_path, 'inventory', 'r1', inputs, lambda m: None)['stage'] == 'inventory'
    assert CO.stage_complete(tmp_path, 'nothing', 'r1', inputs, lambda m: None) is None                                           # never completed
    with pytest.raises(RuntimeError, match='another recipe'): CO.stage_complete(tmp_path, 'inventory', 'r2', inputs, lambda m: None)
    with pytest.raises(RuntimeError, match='other input identities'): CO.stage_complete(tmp_path, 'inventory', 'r1', dict(a='2' * 64), lambda m: None)
    (tmp_path / 'anchors.parquet').unlink()
    with pytest.raises(RuntimeError, match='missing'): CO.stage_complete(tmp_path, 'inventory', 'r1', inputs, lambda m: None)   # the review's probe: a receipt without its outputs
    pd.DataFrame(dict(x=[3])).to_parquet(tmp_path / 'anchors.parquet', index=False)
    with pytest.raises(RuntimeError, match='differs from its recorded identity'): CO.stage_complete(tmp_path, 'inventory', 'r1', inputs, lambda m: None)   # corrupt / changed output
    _fake_stage(tmp_path / 'b', 'inventory', 'r1', inputs, dict(later_records=1, anchors=2)); real = CO.code_hashes
    monkeypatch.setattr(CO, 'code_hashes', lambda names=None: dict(real(names), **{'encounter_data/common.py': 'f' * 64}))
    with pytest.raises(RuntimeError, match='another code identity'): CO.stage_complete(tmp_path / 'b', 'inventory', 'r1', inputs, lambda m: None)   # changed code
    monkeypatch.setattr(CO, 'code_hashes', real)
    j = json.loads((tmp_path / 'b' / 'inventory.json').read_text()); j['receipt']['outputs'] = {}; (tmp_path / 'b' / 'inventory.json').write_text(json.dumps(j))
    with pytest.raises(RuntimeError, match='lists no outputs'): CO.stage_complete(tmp_path / 'b', 'inventory', 'r1', inputs, lambda m: None)
    with pytest.raises(RuntimeError, match='was not written'): CO.stage_receipt('x', 'r1', inputs, dict(gone=tmp_path / 'gone.parquet'), CO.CODE['inventory'], root=tmp_path)
    with pytest.raises(RuntimeError, match='missing'): CO.code_hashes(['encounter_data/nope.py'])


def test_inventory_run_refuses_a_receipt_without_outputs(tmp_path, monkeypatch):
    """The review's probe through inventory.run itself: a matching-recipe receipt with no parquet files must not return 'complete'."""
    recipe = dict(inputs={k: dict(sha256='0' * 64) for k in IV.INPUT_KEYS}, inventory=dict(), camera=dict()); rsha = 'fixture-recipe'; inv = tmp_path / 'inventory'; inv.mkdir()
    CO.save_json(inv / 'inventory.json', dict(stage='inventory', recipe_sha256=rsha, outputs=dict(later_records_parquet='not-a-real-hash'), receipt=dict(recipe_sha256=rsha, inputs={k: '0' * 64 for k in IV.INPUT_KEYS}, code=CO.code_hashes(CO.CODE['inventory']), outputs=dict(later_records=dict(path='later_records.parquet', sha256='x', bytes=1)))))
    with pytest.raises(RuntimeError, match='missing'): IV.run(recipe, rsha, tmp_path, lambda m: None)


# ------------------------------------------------------------------------------------------------------------------------ camera known answers
def test_camera_selftest_signs_displacement_and_order_free_azimuth():
    st = CM.selftest(); assert st['pass_'], json.dumps({k: v.get('checks') for k, v in st.items() if k != 'pass_'})
    f = st['forward_R_identity']; assert f['returned_t'][2] < -0.98 and f['recovered_displacement'][2] > 0.98   # recoverPose returns t = -R C2: negative z for forward motion; the displacement is -R^T t
    b = st['backward_R_identity']; assert b['returned_t'][2] > 0.98 and b['recovered_displacement'][2] < -0.98
    r = st['forward_yaw_plus_25']; assert abs(r['recovered_yaw'] - 25.0) < 0.2 and abs(r['az_a']) < 0.2 and abs(r['az_b'] - 25.0) < 0.2
    assert CM.yaw_of(CM.rot_cw(30.0)) == pytest.approx(30.0) and CM.yaw_of(CM.rot_y(30.0)) == pytest.approx(-30.0) and CM.az_of((1.0, 0.0, 1.0)) == pytest.approx(45.0) and CM.az_of((-1.0, 0.0, 0.0)) == pytest.approx(-90.0)
    assert np.allclose(CM.rot_cw(30.0) @ np.array([math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30.0))]), [0.0, 0.0, 1.0])   # a point right-forward of camera a at 30 deg lies straight ahead of a camera turned clockwise by 30 deg
    assert CM.intrinsics(90.0)[0, 0] == pytest.approx(259.0) and CM.intrinsics(64.0)[0, 2] == 259.0


def test_rig_map_and_image_uid_rules_match_the_reused_sources():
    sys.path.insert(0, str(CO.LANE)); import corpus_pass as CP
    assert all(np.array_equal(CP.APPLE_RIG_MAP[k], CM.RIG_MAP[k]) for k in CM.RIG_MAP) and CP.APPLE_FACE == {('face0_face2', 'img1'): 'back', ('face0_face2', 'img2'): 'front', ('face1_face3', 'img1'): 'left', ('face1_face3', 'img2'): 'right'}
    sys.path.insert(0, str(CO.REPO / 'scripts/archive_ingestion'))
    import importlib.util; spec = importlib.util.spec_from_file_location('rf', CO.REPO / 'scripts/archive_ingestion/reproject_fix.py'); src = (CO.REPO / 'scripts/archive_ingestion/reproject_fix.py').read_text()
    assert 'crop_version={crop_version}|fov={fov_variant}' in src and IV.image_uid('apple', '123', 'face0_face2', 'img1') == __import__('hashlib').sha1(b'apple|123|face0_face2|img1|crop_version=2|fov=fov_capped').hexdigest()
    p, r = CM.recorded_tilt('back', math.radians(1.0), math.radians(2.0)); assert (p, r) == pytest.approx((-1.0, 2.0)); p, r = CM.recorded_tilt('left', math.radians(1.0), math.radians(2.0)); assert (p, r) == pytest.approx((-2.0, -1.0))


# ------------------------------------------------------------------------------------------------------------------------ cohorts and closure
def _panos(n, e0=2580000.0, step=5.0, day='2025-09-29', anchor_comp='A', nearest=3.0):
    return pd.DataFrame(dict(pano_id=[f'p{e0:.0f}_{i}' for i in range(n)], lv95_e=[e0 + i * step for i in range(n)], lv95_n=[1220000.0] * n, day=[day] * n, extraction_population=[True] * n, nearest_anchor_m=[nearest] * n, nearest_anchor_component=[anchor_comp] * n, component=[f'later:p{e0:.0f}_{i}' for i in range(n)]))


def test_camera_cohorts_are_frozen_by_whole_components_with_both_endpoints_on_one_side():
    cfg = dict(r_set_m=5.0, calibration_panoramas=6, seed=1)
    P = pd.concat([_panos(4, 2580000.0, 4.0, anchor_comp='A'), _panos(3, 2580100.0, 4.0, anchor_comp='B'), _panos(2, 2580200.0, 4.0, '2026-06-22', anchor_comp='B'), _panos(5, 2580300.0, 4.0, anchor_comp='C'), _panos(3, 2580400.0, 20.0, anchor_comp='D', nearest=9.0)], ignore_index=True)
    P2, rec = IV.camera_cohorts(P, cfg); cal, val = P2[P2.camera_cohort == 'calibration'], P2[P2.camera_cohort == 'validation']
    assert rec['shared'] == dict(components=0, panoramas=0, anchor_components=0, duplicate_components=0) and 0 < len(cal) <= 6 and rec['min_cross_cohort_distance_m'] > 5.0
    g = P2.groupby('camera_component'); assert (g.camera_cohort.nunique() == 1).all()                                                     # whole components
    assert P2[P2.nearest_anchor_component == 'B'].camera_component.nunique() == 1 and P2[P2.nearest_anchor_component == 'B'].day.nunique() == 2   # repeat captures of one setting on two days share a component
    assert P2[P2.nearest_anchor_component == 'D'].camera_component.nunique() == 3                                                            # 20 m apart and 9 m from the anchor: separate
    E = P2[P2.extraction_population]; cal_xy = E[E.camera_cohort == 'calibration'][['lv95_e', 'lv95_n']].to_numpy(); val_xy = E[E.camera_cohort == 'validation'][['lv95_e', 'lv95_n']].to_numpy()
    from scipy.spatial import cKDTree; assert cKDTree(cal_xy).query(val_xy, k=1)[0].min() > cfg['r_set_m']


def test_inventory_closure_and_role_rules():
    R = pd.DataFrame(dict(jpeg_sha256=['a', 'b', 'c', 'd', 'e'], pixel_sha256=['p', 'q', 'q', 'r', ''], pano_id=['1', '1', '2', '3', '4']))
    comp = IV.closure(R); assert comp[0] == comp[1] == comp[2] and comp[3] != comp[0] and comp[4] != comp[0]   # same panorama and a pixel duplicate chain join; empty digests never join
    assert IV.FACE_OF[('face0_face2', 'img1')] == 0 and IV.FACE_OF[('face1_face3', 'img2')] == 3 and CO.block_of([2585000.0, 2584999.9], [1220000.0, 1220000.0]).tolist() == ['5170:2440', '5169:2440']
    assert CO.observation_id('u') == __import__('hashlib').sha256(b'apple_later_20261026|u').hexdigest()


# ------------------------------------------------------------------------------------------------------------------------ real d1a outputs (skip when absent)
@pytest.mark.skipif(not (D2 / 'inventory' / 'inventory.json').exists(), reason='d2 inventory not built on this machine')
def test_real_inventory_reproduces_planning_counts_and_protects():
    inv = json.load(open(D2 / 'inventory' / 'inventory.json')); r = inv['by_radius']; pc = inv['planning_counts']
    assert (r['2']['admissible'], r['5']['admissible'], r['10']['admissible'], r['20']['admissible']) == (pc['within_2m'], pc['within_5m'], pc['within_10m'], pc['within_20m']) and (r['2']['distinct_anchors'], r['5']['distinct_anchors'], r['10']['distinct_anchors'], r['20']['distinct_anchors']) == (pc['anchors_2'], pc['anchors_5'], pc['anchors_10'], pc['anchors_20'])
    assert inv['later']['crops'] == 21988 and inv['payload']['admitted'] == inv['verification']['crops_verified'] == 21988 - 1460 and inv['payload']['not_read_protected'] == 1460 and inv['payload']['not_read_linked_or_inconsistent'] == 0 and inv['predecessor']['admitted_identities_equal'] and inv['duplicates']['components_crossing_roles'] == 0 and inv['duplicates']['panorama_ids_in_eligible_rows'] == 0 and inv['protection']['sealed']['not_asserted']
    assert inv['payload']['decoded_in_run'] == 0 and inv['payload']['adopted_from_predecessor'] == 21988 - 1460 and inv['payload']['not_read_cross_role'] == 0 and inv['duplicates']['components_crossing_inherited_splits'] == 0 and 'opaque byte I/O' in inv['payload']['integrity_io']   # no payload re-read; integrity hashing named separately
    P = pd.read_parquet(D2 / 'inventory' / 'later_panoramas.parquet'); E = P[P.extraction_population]; assert E.own_block_allowlisted.all() and (E.role == 'admissible').all() and (E.nearest_anchor_m <= 20.0).all() and E.inherited_split.isin(['train', 'val']).all()
    R = pd.read_parquet(D2 / 'inventory' / 'later_records.parquet'); assert (R.loc[R.payload_read, 'pixel_identity_source'] == 'adopted_from_predecessor_inventory').all() and not R.payload_decoded_in_run.any() and not R.loc[~R.own_block_allowlisted, 'payload_read'].any() and (R.loc[~R.own_block_allowlisted, 'pixel_sha256'] == '').all() and R.loc[R.own_block_allowlisted & R.role.isin(['admissible', 'no_candidate']), 'payload_read'].all()   # protected records never decoded; admitted ones all decoded
    coh = inv['selection']['camera_cohorts']; assert coh['shared'] == dict(components=0, panoramas=0, anchor_components=0, duplicate_components=0) and coh['min_cross_cohort_distance_m'] > 5.0 and 0 < coh['calibration_panoramas'] <= 60
    g = E.groupby('camera_component').camera_cohort.nunique(); assert (g == 1).all()
    if (CO.BULK / 'd3' / 'inventory').exists():   # recipe d3: the unchanged d2 inventory is consumed through its declared compatibility receipt (common.py changed)
        r3, s3 = CO.load_recipe(CO.WORK / 'data_recipe_d3.json'); rec, auth = CO.authenticate_upstream(CO.BULK / 'd3', 'inventory', r3, s3, lambda m: None); assert auth['compatibility']['declared'] and rec == inv


@pytest.mark.skipif(not (D2 / 'camera' / 'camera.json').exists(), reason='d2 camera stage not built on this machine')
def test_real_camera_stage_is_order_free_and_cohort_separated():
    c = json.load(open(D2 / 'camera' / 'camera.json')); assert c['selftest']['pass_'] and c['cross_cohort_pairs_dropped'] >= 0 and 'INSPECTED' in c['convention']['statement'] and 'UNINSPECTED' not in c['convention']['statement'] and c['matcher_audit']['effective_support']['version'] == 'effective-support-v1'
    M = pd.read_parquet(D2 / 'camera' / 'pairs.parquet'); P = pd.read_parquet(D2 / 'inventory' / 'later_panoramas.parquet').set_index('pano_id'); assert (M.ok <= (M.cells_a >= 6) & (M.cells_b >= 6) & (M.extent_a_px >= 64.75) & (M.extent_b_px >= 64.75)).all()   # every usable camera pair has effective two-dimensional support
    assert (P.camera_cohort.reindex(M.pano_a).values == P.camera_cohort.reindex(M.pano_b).values).all()   # every scored pair lies within one cohort
    Q = pd.read_parquet(D2 / 'camera' / 'query_states.parquet'); assert set(Q.query_state) <= set(['qualified_level', 'qualified_tilted', 'qualified_yaw', 'metadata_unverified', 'fallback_fov', 'missing_orientation', 'mismatched_member', 'protected_not_read']) and (Q.query_state == 'protected_not_read').sum() == 1460 and not Q[Q.query_state == 'protected_not_read'].verified.any()
    faces = set(c['convention']['qualified_faces']); assert set(Q[Q.query_state.str.startswith('qualified')].face.map(CM.FACE_NAME)) <= faces and not (Q[~Q.face.map(CM.FACE_NAME).isin(faces)].query_state.str.startswith('qualified')).any()   # only qualified faces carry a qualified state
    if not c['TE_tilt']['supported']: assert not Q.query_state.isin(['qualified_level', 'qualified_tilted']).any()
    assert Q[Q.resolve == 'metadata_nearest'].query_state.isin(['missing_orientation', 'protected_not_read']).all() and (Q[(Q.resolve == 'metadata_nearest') & Q.verified].query_state == 'missing_orientation').all()   # donor metadata is never a measured pose; undecoded protected crops carry no state
    if not c['convention']['qualified_faces']: assert not Q.query_state.str.startswith('qualified').any()
    f = c['features']; assert f['denied_crops_never_read'] == 21988 - 1460 - f['admitted_crops'] and f['pixel_identity_refused'] == 0 and f['production']['runtime']['python'] == CM.PINNED_PYTHON and f['admitted_crops'] == len(pd.read_parquet(D2 / 'camera' / 'admitted_population.parquet'))   # bound runtime, positive admission
    keys = set(); folder = D2 / 'camera' / 'features'; adm = set(pd.read_parquet(D2 / 'camera' / 'admitted_population.parquet').observation_id); fm = json.load(open(D2 / 'camera' / 'features_manifest.json')); assert fm['binding'] == CM.feature_binding()   # the certified store's binding is the current producer + decoder + tilt code + runtime
    for sh in sorted(folder.glob('features_*.npz')): sc = CM.read_sidecar(sh); assert sc is not None and sc['sha256'] == CO.sha_file(sh) == fm['shards'][sh.name]['npz'] and sc['binding'] == fm['binding']; keys |= set(sc['keys'])
    assert keys <= adm and len(keys) == len(adm) and set(fm['shards']) == {sh.name for sh in folder.glob('features_*.npz')}   # every shard is bound and certified; every shard key is admitted; every admitted crop has a shard entry


# ------------------------------------------------------------------------------------------------------------------------ later-dataset adapter
def _synthetic_store(root, n=3):
    from encounter_data import later_features as LF
    root = Path(root); (root / 'checkpoints').mkdir(parents=True); rng = np.random.default_rng(0); arrays = {}; index = []
    for i in range(n):
        if i == 1: arrays[f'{i}/E'] = np.zeros(64, bool); index.append(dict(file='checkpoints/k.npz', array_row=i, observation_id=f'o{i}', status='mask_excluded')); continue
        arrays[f"{i}/al_q"] = rng.integers(-127, 128, (CO.N, 1024)).astype(np.int8); arrays[f"{i}/support33"] = (rng.random(CO.N) > 0.3).astype(np.float32); arrays[f'{i}/E'] = rng.random(64) > 0.5; index.append(dict(file='checkpoints/k.npz', array_row=i, observation_id=f'o{i}', status='measured'))
    np.savez(root / 'checkpoints' / 'k.npz', **arrays); CO.save_json(root / 'teacher_index.json', index)
    man = dict(dataset=CO.DATASET, status='complete', files={'checkpoints/k.npz': dict(sha256=CO.sha_file(root / 'checkpoints' / 'k.npz'), bytes=1)}, teacher_index_sha256=CO.sha_file(root / 'teacher_index.json')); CO.save_json(root / 'manifest.json', man)
    return LF.LaterBundle(root, dict(manifest_sha256=CO.sha_file(root / 'manifest.json'), dataset=CO.DATASET)), arrays


def test_later_bundle_rows_contract_authenticates_and_refuses(tmp_path):
    from encounter_data import later_features as LF
    b, arrays = _synthetic_store(tmp_path / 's'); rows = b.rows([0, 2], ['o0', 'o2']); assert set(rows) == {0, 2} and rows[0]['Q'].dtype == np.int8 and rows[0]['S'].dtype == bool and rows[0]['S'].sum() == int((arrays['0/support33'] >= 0.5).sum()) and rows[0]['shard'] == 'checkpoints/k.npz' and rows[0]['shard_sha256'] == b.trusted['checkpoints/k.npz']
    with pytest.raises(ValueError, match='no teacher cells'): b.rows([1])
    with pytest.raises(ValueError, match='identity differs'): b.rows([0], ['o9'])
    class R4: trusted = {'teacher/x.npz': 'a' * 64}
    def rows(self, br, obs=None): return {int(r): dict(Q=np.zeros((CO.N, 1024), np.int8), S=np.ones(CO.N, bool), al_sha256='z', shard='teacher/x.npz', shard_sha256='a' * 64) for r in br}
    R4.rows = rows; m = LF.MergedFeatures(R4(), b, offset=1000); out = m.rows([5, 1000, 1002], ['x', 'o0', 'o2']); assert set(out) == {5, 1000, 1002} and out[1000]['shard'] == 'checkpoints/k.npz' and out[5]['shard'] == 'teacher/x.npz' and set(m.trusted) == {'teacher/x.npz', 'checkpoints/k.npz'}
    exp = dict(manifest_sha256=CO.sha_file(tmp_path / 's' / 'manifest.json'), dataset=CO.DATASET)
    p = tmp_path / 's' / 'checkpoints' / 'k.npz'; raw = bytearray(p.read_bytes()); raw[len(raw) // 2] ^= 0xFF; p.write_bytes(bytes(raw)); b2 = LF.LaterBundle(tmp_path / 's', exp)
    with pytest.raises(ValueError, match='differs from its trusted digest'): b2.rows([0])
    j = CO.load_json(tmp_path / 's' / 'manifest.json'); j['status'] = 'partial'; CO.save_json(tmp_path / 's' / 'manifest.json', j)
    with pytest.raises(ValueError, match='differs from the expected authenticated manifest'): LF.LaterBundle(tmp_path / 's', exp)
    with pytest.raises(ValueError, match='not a complete store'): LF.LaterBundle(tmp_path / 's', dict(exp, manifest_sha256=CO.sha_file(tmp_path / 's' / 'manifest.json')))
    with pytest.raises(ValueError, match='requires the expected'): LF.LaterBundle(tmp_path / 's')


# ------------------------------------------------------------------------------------------------------------------------ tilt worker liveness (operational note d1-tilt-20261026T0701Z)
def _synthetic_tar(tmp_path, n=1):
    """A tar with n synthetic 518 x 518 JPEG crops (vertical lines: a level camera) and their expected pixel digests computed in the BOUND runtime."""
    import tarfile, io, subprocess
    from PIL import Image, ImageDraw
    tp = tmp_path / 'crops.tar'; members = []
    with tarfile.open(tp, 'w') as tf:
        for i in range(n):
            im = Image.new('RGB', (CO.CROP, CO.CROP), (200, 200, 200)); d = ImageDraw.Draw(im)
            for x in range(20 + 7 * i, CO.CROP, 40): d.line((x, 10, x, CO.CROP - 10), fill=(20, 20, 20), width=3)
            rng = np.random.default_rng(100 + i)
            for _ in range(160): x0, y0 = rng.integers(0, CO.CROP - 30, 2); w, h = rng.integers(6, 28, 2); g = int(rng.integers(30, 230)); (d.rectangle if rng.random() < 0.5 else d.ellipse)((int(x0), int(y0), int(x0 + w), int(y0 + h)), fill=(g, g, g))
            for x in range(20 + 7 * i, CO.CROP, 40): d.line((x, 10, x, CO.CROP - 10), fill=(20, 20, 20), width=3)   # redrawn on top: the vertical lines decide the tilt estimate
            b = io.BytesIO(); im.save(b, 'JPEG', quality=95); data = b.getvalue(); ti = tarfile.TarInfo(f'x{i}.jpg'); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    with tarfile.open(tp) as tf:
        for i in range(n): m = tf.getmember(f'x{i}.jpg'); members.append((m.offset_data, m.size))
    script = "import sys,hashlib,json; sys.path.insert(0,'scripts/cloud/biel'); from pixels import decode\nfor p,o,n in json.load(sys.stdin):\n f=open(p,'rb'); f.seek(o); a,w,h=decode(f.read(n)); print(hashlib.sha256(a.tobytes()).hexdigest())"
    cp = subprocess.run([CM.PINNED_PYTHON, '-c', script], input=json.dumps([(str(tp), o, n) for o, n in members]), text=True, capture_output=True, cwd=str(CO.REPO), check=True); digests = cp.stdout.split()
    return [dict(key=f'k{i}', archive_path=str(tp), offset_data=o, size=n, expected_pixel_sha256=digests[i], fov_deg=64.0, face_name='front', pitch=0.0, roll=0.0) for i, (o, n) in enumerate(members)]


def test_bound_producer_verifies_pixels_refuses_mismatches_and_answers_within_the_liveness_budget(tmp_path):
    """The feature producer runs in the pinned attention_pass runtime (the frozen teacher's decoder): a member whose decode reproduces its expected digest gets SIFT + a tilt estimate; a member with a wrong expectation gets NO features (refused, never the alternate decode); the parent waits with a bound and fails closed."""
    items = _synthetic_tar(tmp_path, 2); bad = dict(items[1], key='bad', expected_pixel_sha256='0' * 64); t0 = __import__('time').time()
    have, prod = CM.produce_features(items + [bad], tmp_path / 'feat', workers=2, log=lambda s: None); assert set(have) == {'k0', 'k1', 'bad'} and prod['produced'] == 3 and prod['runtime']['python'] == CM.PINNED_PYTHON and prod['runtime']['pillow'].startswith('12.')
    F = CM.Features(tmp_path / 'feat', {'k0', 'k1', 'bad'}, identities={it['key']: CM.item_identity(it) for it in items + [bad]}, binding=prod['binding']); assert F['k0'][3] and F['k1'][3] and not F['bad'][3] and len(F['bad'][0]) == 0 and len(F['k0'][0]) > 50 and F.tilt['k0']['n_inl'] >= 6 and abs(F.tilt['k0']['est_pitch']) < 3.0 and not F.tilt['bad']['est_ok']
    with np.load(sorted((tmp_path / 'feat').glob('features_*.npz'))[0]) as z: assert 'refused' in str(z['errors'][list(z['keys']).index('bad')])
    have2, prod2 = CM.produce_features(items, tmp_path / 'feat', workers=2, log=lambda s: None); assert prod2['audit']['foreign'] == 1 and prod2['produced'] == 2 and set(have2) == {'k0', 'k1'}   # the shard holding 'bad' is outside {k0,k1}: retired unread, k0/k1 produced again
    import subprocess; monkey = subprocess.run
    def slow(*a, **k):
        if str(CM.PRODUCER) in a[0]: raise subprocess.TimeoutExpired(a[0], k.get('timeout', 0))   # only the producer stalls; the runtime identity query answers
        return monkey(*a, **k)
    subprocess.run = slow
    try:
        with pytest.raises(RuntimeError, match='liveness failure'): CM.produce_features([dict(items[0], key='k9')], tmp_path / 'feat2', workers=1, log=lambda s: None)
    finally: subprocess.run = monkey
    assert __import__('time').time() - t0 < 300


BINDING = dict(schema='encounter-feature-binding-v2', code={'p': 'p'}, runtime={'r': 1}, sha256='b')


def _write_shard(folder, name, keys, items, producer_sha='p', runtime=None, sidecar=True, sha_override=None, binding=None):
    """A synthetic bound shard: npz with empty descriptors for the given keys plus its binding sidecar (keys, per-key input identity, full feature binding, npz digest)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); n = len(keys); kp = np.zeros((2 * n, 2), np.float32); desc = np.zeros((2 * n, 128), np.uint8)
    np.savez(folder / name, keys=np.array(keys, dtype=str), ok=np.ones(n, bool), errors=np.array([''] * n, dtype=str), offsets=np.arange(0, 2 * n + 1, 2), kp=kp, desc=desc, size=np.zeros(2 * n, np.float32), item_sha=np.array([items[k] for k in keys], dtype=str))
    if sidecar: (folder / name).with_suffix('.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard=name, sha256=sha_override or CO.sha_file(folder / name), binding=binding or BINDING, producer_sha256=producer_sha, runtime=runtime or {'r': 1}, keys=list(keys), items={k: items[k] for k in keys})))


def test_feature_reader_refuses_shards_outside_the_admitted_population_and_the_audit_retires_them_unread(tmp_path, monkeypatch):
    """Codex d1-boundary F1 / d1-repair R2: a cached shard holding ANY record outside the positively admitted set is refused by the reader and retired whole by the audit without reading a descriptor value; a shard without a binding sidecar is quarantined; only admitted, bound records are reusable."""
    folder = tmp_path / 'feat'; items = {'adm1': 'i1', 'quar1': 'iq', 'adm2': 'i2'}; rt = {'r': 1}
    _write_shard(folder, 'features_000.npz', ['adm1', 'quar1'], items, 'p', rt); _write_shard(folder, 'features_001.npz', ['adm2'], items, 'p', rt); _write_shard(folder, 'features_002.npz', ['adm1'], items, 'p', rt, sidecar=False)
    with pytest.raises(RuntimeError, match='outside the admitted population'): CM.Features(folder, {'adm1'}, identities=items, binding=BINDING)
    with pytest.raises(ValueError, match='outside the admitted population'): CM.Features(folder, {'adm1', 'quar1'}, admitted={'adm1'}, identities=items, binding=BINDING)   # a request outside the admitted set is refused before any shard is opened
    orig = np.load
    def guard(path, *a, **k): raise AssertionError(f'descriptor file {Path(path).name} opened during the audit')
    monkeypatch.setattr(np, 'load', guard)
    have, rec = CM.audit_shards(folder, {'adm1', 'adm2'}, {'adm1': 'i1', 'adm2': 'i2'}, BINDING, log=lambda s: None)
    monkeypatch.setattr(np, 'load', orig)
    assert have == {'adm2': 'features_001.npz'} and len(rec['foreign']) == 1 and rec['foreign'][0]['foreign'] == 1 and len(rec['incomplete']) == 1 and rec['reusable'] == ['features_001.npz']
    assert sorted(f.name for f in folder.glob('features_*.npz')) == ['features_001.npz'] and list((folder / 'features_retired').glob('*/features_000.npz')) and list((folder / 'features_quarantined').glob('*/features_002.npz'))
    F = CM.Features(folder, {'adm2'}, admitted={'adm1', 'adm2'}, identities={'adm2': 'i2'}, binding=BINDING); assert set(F.F) == {'adm2'}


def test_feature_resume_binds_input_producer_runtime_and_output_identities(tmp_path):
    """Codex d1-repair R2: exact resume reuses a bound shard (same inputs, producer, runtime, intact output); a changed expected pixel digest or rig metadata for a cached key REFUSES; a corrupt output or a missing sidecar is quarantined and produced again; a stale feature binding is retired and produced again."""
    items = _synthetic_tar(tmp_path, 2); folder = tmp_path / 'feat'; ids = {it['key']: CM.item_identity(it) for it in items}
    have, p1 = CM.produce_features(items, folder, workers=2, log=lambda s: None); assert p1['produced'] == 2 and p1['audit']['reusable'] == 0; sc = json.loads((folder / 'features_000.json').read_text()); assert sc['sha256'] == CO.sha_file(folder / 'features_000.npz') and set(sc['items']) == {'k0', 'k1'} and sc['producer_sha256'] == CO.sha_file(CM.PRODUCER) and sc['binding'] == p1['binding'] == CM.feature_binding(); B = p1['binding']
    with np.load(folder / 'features_000.npz') as z: assert [str(x) for x in z['item_sha']] == [sc['items'][k] for k in sc['keys']]   # the producer carries the caller's identity into the shard
    have2, p2 = CM.produce_features(items, folder, workers=2, log=lambda s: None); assert p2['produced'] == 0 and p2['reused'] == 2 and p2['audit']['reusable'] == 1 and CO.sha_file(folder / 'features_000.npz') == sc['sha256']   # exact resume
    with pytest.raises(RuntimeError, match='input identity differs'): CM.produce_features([dict(items[0], expected_pixel_sha256='0' * 64)], folder, workers=1, log=lambda s: None)
    with pytest.raises(RuntimeError, match='input identity differs'): CM.produce_features([dict(items[0], pitch=1.0)], folder, workers=1, log=lambda s: None)
    with pytest.raises(RuntimeError, match='input identity differs'): CM.Features(folder, {'k0'}, admitted={'k0', 'k1'}, identities={'k0': 'other'}, binding=B)
    raw = bytearray((folder / 'features_000.npz').read_bytes()); raw[-1] ^= 0xFF; (folder / 'features_000.npz').write_bytes(bytes(raw))   # corrupt output
    with pytest.raises(RuntimeError, match='corrupt output'): CM.Features(folder, {'k0', 'k1'}, identities=ids, binding=B)
    have3, p3 = CM.produce_features(items, folder, workers=2, log=lambda s: None); assert p3['audit']['corrupt'] == 1 and p3['produced'] == 2 and list((folder / 'features_quarantined').glob('*/features_000.npz'))
    sc_path = sorted(folder.glob('features_*.json'))[0]; sc2 = json.loads(sc_path.read_text()); sc2['binding'] = dict(sc2['binding'], sha256='stale'); sc_path.write_text(json.dumps(sc2))
    have4, p4 = CM.produce_features(items, folder, workers=2, log=lambda s: None); assert p4['audit']['stale'] == 1 and p4['produced'] == 2 and list((folder / 'features_retired').glob('*/*.npz'))
    sorted(folder.glob('features_*.json'))[0].unlink()   # missing sidecar = incomplete production
    with pytest.raises(RuntimeError, match='no binding sidecar'): CM.Features(folder, {'k0', 'k1'}, identities=ids, binding=B)
    have5, p5 = CM.produce_features(items, folder, workers=2, log=lambda s: None); assert p5['audit']['incomplete'] == 1 and p5['produced'] == 2 and CM.Features(folder, {'k0', 'k1'}, identities=ids, binding=B)['k0'][3]


def test_inventory_payload_gate_never_reads_a_protected_record_or_its_metadata_component(tmp_path):
    """Codex d1-repair R1: the payload gate is positive and metadata-only; a protected record (own block not allowlisted), every record sharing its panorama, image_uid or recorded position + time, and a record with an inconsistent header or sidecar never reach the payload reader or either decoder (their archive path does not exist: any read would raise)."""
    items = _synthetic_tar(tmp_path, 2); tp = items[0]['archive_path']; base = dict(tar='x.tar', archive_path='/nonexistent/protected.tar', in_lookaround=True, tar_header_ok=True, sidecar_ok=True, own_block_allowlisted=True, lv95_e=0.0, lv95_n=0.0, captured_at='2025-10-01T10:00:00Z', archive_image_uid='')
    rows = [dict(base, member='a0', pano_id='A', archive_path=tp, offset_data=items[0]['offset_data'], size=items[0]['size'], archive_image_uid='u0', lv95_e=1.0), dict(base, member='a1', pano_id='A', archive_path=tp, offset_data=items[1]['offset_data'], size=items[1]['size'], archive_image_uid='u1', lv95_e=1.0),
            dict(base, member='q0', pano_id='Q', own_block_allowlisted=False, offset_data=0, size=10, lv95_e=50.0), dict(base, member='l0', pano_id='L', offset_data=0, size=10, lv95_e=50.0),            # L: same recorded position + time as the protected Q
            dict(base, member='d0', pano_id='D', archive_path=tp, offset_data=items[0]['offset_data'], size=items[0]['size'], archive_image_uid='u0', lv95_e=90.0), dict(base, member='h0', pano_id='H', offset_data=0, size=10, tar_header_ok=False, lv95_e=120.0), dict(base, member='s0', pano_id='S', offset_data=0, size=10, sidecar_ok=False, lv95_e=150.0)]   # D: image_uid of an ADMITTED crop (linked to admitted: stays in); H / S: inconsistent metadata (out)
    R = pd.DataFrame(rows); roles = dict(A='admissible', Q='quarantined', L='no_candidate', D='no_candidate', H='no_candidate', S='no_candidate')
    gate, linked, cross = IV.payload_gate(R, roles); assert not cross.any() and set(R.member[gate]) == {'a0', 'a1', 'd0'} and not gate[R.pano_id == 'Q'].any() and not gate[R.pano_id == 'L'].any() and not gate[R.pano_id.isin(['H', 'S'])].any()
    assert bool(linked[R.pano_id == 'L'].all()) and not linked[R.pano_id == 'D'].any()   # L is dragged out by its metadata link to the protected Q; D is linked only to admitted records
    import builtins; orig = builtins.open
    def guarded(path, *a, **k):
        if 'protected' in str(path): raise AssertionError(f'protected payload opened: {path}')
        return orig(path, *a, **k)
    builtins.open = guarded
    try: out = IV.decode_admitted(R, gate, workers=1, log=lambda s: None)
    finally: builtins.open = orig
    assert out.payload_read.sum() == int(gate.sum()) and (out.loc[~gate, 'decode_error'] == 'payload not read').all() and (out.loc[~gate, 'pixel_sha256'] == '').all() and not out.loc[~gate, 'verified'].any()
    bad = gate.copy(); bad[R.member == 'q0'] = True
    with pytest.raises(RuntimeError, match='not allowlisted'): IV.decode_admitted(R, bad, workers=1, log=lambda s: None)   # the decoder re-asserts the gate before any byte is read


def test_admitted_population_is_positive_and_transitive_before_any_pixel_access():
    """The camera population is derived from metadata alone: extraction-population development panoramas + the gated holdout; a quarantined panorama, its linked eligible duplicate and a non-allowlisted record never appear, and a mis-labelled admitted row refuses."""
    base = dict(lv95_n=1220000.0, day='2025-10-01', in_lookaround=True, crops=4, crops_verified=4, role='no_candidate', nearest_anchor_m=np.inf, nearest_anchor_component='', own_block_allowlisted=True, extraction_population=False, camera_cohort='', camera_component='')
    P = pd.DataFrame([dict(base, pano_id='dev1', lv95_e=0.0, extraction_population=True, role='admissible', camera_cohort='validation', camera_component='c1'), dict(base, pano_id='q1', lv95_e=300.0, role='quarantined', own_block_allowlisted=False), dict(base, pano_id='e1', lv95_e=304.0),
                      dict(base, pano_id='h1', lv95_e=900.0), dict(base, pano_id='x1', lv95_e=1200.0, own_block_allowlisted=False)]); P['component'] = ['later:' + p for p in P.pano_id]
    R = pd.DataFrame([dict(observation_id=f'{p}_{f}', pano_id=p, face=f, verified=True, fov_deg=65.0, resolve='metadata', camera_cohort=P.set_index('pano_id').camera_cohort[p], role=P.set_index('pano_id').role[p], own_block_allowlisted=bool(P.set_index('pano_id').own_block_allowlisted[p]), heading=0.0, pitch=0.0, roll=0.0, day='2025-10-01') for p in P.pano_id for f in range(4)])
    V, H, rec, denied = CM.admitted_population(R, P, dict(cohorts=dict(r_set_m=5.0), holdout={}))
    assert set(V.pano_id) == {'dev1', 'h1'} and set(H.pano_id) == {'h1'} and set(denied.pano_id) == {'q1', 'e1', 'x1'} and set(V[V.pano_id == 'h1'].camera_cohort) == {'holdout'} and set(V[V.pano_id == 'dev1'].camera_cohort) == {'validation'}
    R2 = R.copy(); R2.loc[R2.pano_id == 'dev1', 'own_block_allowlisted'] = False
    with pytest.raises(RuntimeError, match='not own-block allowlisted'): CM.admitted_population(R2, P, dict(cohorts=dict(r_set_m=5.0), holdout={}))


@pytest.mark.skipif(not (D2 / 'inventory' / 'inventory.json').exists(), reason='d2 inventory not built on this machine')
def test_real_admitted_camera_population_holds_no_denied_block_record():
    R = pd.read_parquet(D2 / 'inventory' / 'later_records.parquet'); P = pd.read_parquet(D2 / 'inventory' / 'later_panoramas.parquet'); V, H, rec, denied = CM.admitted_population(R, P, dict(cohorts=dict(r_set_m=5.0), holdout={}))
    assert V.own_block_allowlisted.all() and set(V.role) <= {'admissible', 'no_candidate'} and not set(V.observation_id) & set(denied.observation_id)
    protected = R[~R.own_block_allowlisted | ~R.role.isin(['admissible', 'no_candidate'])]   # protected exclusions: never decoded (recipe d1g), never verified, never admitted
    assert len(protected) == 1460 and (protected.role == 'quarantined').all() and not protected.payload_read.any() and not protected.verified.any() and not set(protected.observation_id) & set(V.observation_id)
    assert denied.own_block_allowlisted.all() and (denied.role == 'no_candidate').all() and len(denied) == 21988 - 1460 - len(V)   # merely unselected: eligible, decoded, verified records outside the selected camera population
    assert set(V.camera_cohort) == {'calibration', 'validation', 'holdout'} and V.observation_id.is_unique


def test_match_pose_refuses_an_unverified_tuple():
    kp = np.random.default_rng(0).random((50, 2)).astype(np.float32) * 500; d = np.random.default_rng(1).integers(0, 255, (50, 128)).astype(np.uint8); sz = np.ones(50, np.float32)
    assert CM.match_pose((kp, d, sz, False), (kp, d, sz, True), 65.0, 65.0)['reason'] == 'pixel_identity_unverified' and CM.match_pose((kp, d, sz, True), (kp, d, sz, False), 65.0, 65.0)['reason'] == 'pixel_identity_unverified'


def test_correspondence_boundary_adapter_feeds_the_frozen_three_tuple_consumer_and_refuses_unverified(tmp_path):
    """Codex d1-boundary F3: the new four-tuple readers cross into place_model/eval2/correspondence through corr_features as (keypoints, descriptors, pixel_ok) three-tuples; _pair_task runs on them (no unpack error), and an unverified record never crosses."""
    from encounter_data import qualify as QF
    items = _synthetic_tar(tmp_path, 2); bad = dict(items[1], key='bad', expected_pixel_sha256='0' * 64); _, prod = CM.produce_features(items + [bad], tmp_path / 'feat', workers=2, log=lambda s: None)
    F = CM.Features(tmp_path / 'feat', {'k0', 'k1', 'bad'}, identities={it['key']: CM.item_identity(it) for it in items + [bad]}, binding=prod['binding']); F3, refused = QF.corr_features(F); assert set(F3) == {'k0', 'k1'} and refused == 1 and all(len(v) == 3 and v[2] is True for v in F3.values())
    CR = QF.corr(); CR._G['F'] = F3; CR._G['cam'] = {k: ((CO.CROP / 2.0) / math.tan(math.radians(64.0) / 2.0), CO.CROP / 2.0, CO.CROP / 2.0) for k in F3}; CR._G['depth'] = {k: None for k in F3}
    summ, res = CR._pair_task((0, [('k0', 'k1')], 20261012)); assert len(res) == 1 and res[0]['kp_a'] > 50 and res[0]['kp_b'] > 50 and res[0]['pixel_ok'] is True and res[0]['ratio_matches'] > 0
    assert summ['status'] in ('geometric_only', 'geometric_failed', 'depth_failed') and summ['corresponding_gi_a'] in ('k0', -1)   # the two fixtures share texture: matching ran; without depth no pair can be established
    assert 'bad' not in CR._G['F']
    with pytest.raises(KeyError): CR._pair_task((0, [('k0', 'bad')], 20261012))   # an unverified record is absent from the consumer's state, not silently matched


@pytest.mark.skipif(not (D1A / 'inventory' / 'later_panoramas.parquet').exists(), reason='d1a inventory not built on this machine')
def test_real_eligible_anchors_verify_in_the_bound_runtime_and_reach_the_consumer(tmp_path):
    """Codex d1-boundary F2 reproduction through the ACTUAL path: the two positively eligible train anchors the reviewer tested decode to their archived ledger digests in the pinned runtime (the orchestration runtime does not), a corrupted expectation refuses, and the verified views cross the correspondence boundary; one real admitted later crop joins them for a tiny end-to-end qualification + later_qualification path."""
    from encounter_data import qualify as QF, cohorts as CH
    P = pd.read_parquet(D1A / 'inventory' / 'later_panoramas.parquet'); A = QF.anchor_views(P, lambda m: None); ids = ['00208c3ab6e60dc6644526f4f0236bd0e65adcb0b5b7c8e1fbbe5d07380f7b6a', '004c66ffca61b014abbbca7f6ec36615c4ebeece90bbbd953f292dd336be883d']
    two = A[A.observation_id.isin(ids)]; assert len(two) == 2 and set(two.split) == {'train'}; items = QF.anchor_items(two); corrupt = dict(items[0], key='corrupt', expected_pixel_sha256='f' * 64)
    have, prod = CM.produce_features(items + [corrupt], tmp_path / 'anchor_features', workers=2, log=lambda s: None); FA = CM.Features(tmp_path / 'anchor_features', set(ids) | {'corrupt'}, identities={it['key']: CM.item_identity(it) for it in items + [corrupt]}, binding=prod['binding'])
    assert all(FA[i][3] for i in ids) and not FA['corrupt'][3] and prod['runtime']['python'] == CM.PINNED_PYTHON
    R = pd.read_parquet(D1A / 'inventory' / 'later_records.parquet'); cap = two.iloc[0]; near = P[P.extraction_population].assign(d=np.hypot(P.lv95_e - cap.camera_e, P.lv95_n - cap.camera_n)).sort_values('d').iloc[0]; L = R[(R.pano_id == near.pano_id) & R.record_admitted].head(1)
    li = CM.feature_items(L); hl, pl = CM.produce_features(li, tmp_path / 'later_features', workers=1, log=lambda s: None); FL = CM.Features(tmp_path / 'later_features', set(L.observation_id), identities={it['key']: CM.item_identity(it) for it in li}, binding=pl['binding']); assert FL[L.observation_id.iloc[0]][3]
    F3, refused = QF.corr_features(FL, FA); assert refused == 1 and len(F3) == 3
    CR = QF.corr(); CR._G['F'] = F3; CR._G['cam'] = {k: ((CO.CROP / 2.0) / math.tan(math.radians(65.0) / 2.0), CO.CROP / 2.0, CO.CROP / 2.0) for k in F3}; CR._G['depth'] = {k: None for k in F3}
    lo = L.observation_id.iloc[0]; summ, res = CR._pair_task((0, [(lo, ids[0]), (lo, ids[1])], 20261012)); assert len(res) == 2 and all(r['kp_a'] > 100 and r['kp_b'] > 100 for r in res)
    S = pd.DataFrame([dict(summ, later_pano=near.pano_id, later_capture=QF.later_capture_id(near.pano_id), anchor_capture=cap.source_capture_group, anchor_pano=cap.provider_id, dist_m=float(near.d), later_day=near.day, anchor_day=cap.day, later_cohort=near.camera_cohort, corresponding_later_obs=(lambda v: v if isinstance(v, str) else '')(summ.pop('corresponding_gi_a', -1)), corresponding_anchor_obs=(lambda v: v if isinstance(v, str) else '')(summ.pop('corresponding_gi_b', -1)), qualification=summ['status'])])
    VV = pd.DataFrame(dict(source_capture_group=[cap.source_capture_group, QF.later_capture_id(near.pano_id)], capture_point=[1, 2])); LQ = CH.later_qualification(S, VV); assert len(LQ) == 1 and LQ.status.iloc[0] == summ['status'] and LQ.cp_b.iloc[0] == 1


# ------------------------------------------------------------------------------------------------------------------------ amendment d1b: offset frame, handedness window, lineage
def test_r4_offset_lies_above_every_r4_bundle_row():
    """The merged bundle-row space: later rows start above EVERY r4 bundle row (the r4 bundle index is larger than the eligible views); an offset of len(views) is refused, and the real r4 views prove the gap."""
    from encounter_data import cohorts as CH
    R4V = pd.DataFrame(dict(bundle_row=[0, 5, 278749], observation_id=['a', 'b', 'c'])); off = CH.r4_offset(R4V); assert off == 300000 and off > R4V.bundle_row.max()
    with pytest.raises(RuntimeError, match='refused'): CH.r4_offset(pd.DataFrame(dict(bundle_row=[0, 150000] + [1] * 200000)))   # a frame whose length exceeds the rounded offset
    real = pd.read_parquet(CO.R4 / 'views.parquet', columns=['bundle_row', 'split']); real = real[real.split.isin(['train', 'val'])]; assert int(real.bundle_row.max()) >= len(real) and CH.r4_offset(real) > int(real.bundle_row.max())   # len(views) would have collided


def test_offset_frame_and_lineage():
    """Offsets live in the heading (counter-clockwise) frame: a west-positive heading h and the left face (+90) give the clockwise azimuth -(h + 90); the yaw-scoring residual is zero for an observation built that way."""
    h = math.radians(30.0); df = pd.DataFrame(dict(heading_rad=[h] * 4, face=[0, 2, 1, 3], az_obs_deg=[-(30.0 + 180.0), -30.0, -(30.0 + 90.0), -(30.0 - 90.0)]))
    sc = CM.azimuth_scores(df, dict(min_pairs=1, min_pairs_per_face=1, support_median_abs_deg=1.0, support_share_within_10deg=1.0)); assert sc['best'] == 'west_positive (cw azimuth = -heading) | H1_back_front_left_right' and sc['readings'][sc['best']]['median_abs_deg'] == pytest.approx(0.0)
    alt = sc['readings']['west_positive (cw azimuth = -heading) | H2_r4_face_times_90']; assert alt['per_face']['back']['median_abs_deg'] == pytest.approx(180.0) and alt['per_face']['left']['median_abs_deg'] == pytest.approx(0.0)   # H2 differs only by the 180-degree swap of faces 0 / 2
    rec = dict(recipe_sha256='b'); recipe = dict(amends=dict(predecessor_sha256='b', lineage=['b', 'a'])); assert CO.recipe_lineage(recipe, 'c') == ['c', 'b', 'a'] and CO.upstream(rec, 'x', recipe, 'c') == 1
    with pytest.raises(RuntimeError, match='outside this lineage'): CO.upstream(dict(recipe_sha256='z'), 'x', recipe, 'c')


def test_per_face_support_is_separate_from_overall_support():
    cfg = dict(min_pairs=1, min_pairs_per_face=2, support_median_abs_deg=4.0, support_share_within_10deg=0.8); h = math.radians(10.0)
    rows = [dict(heading_rad=h, face=2, az_obs_deg=-10.0 + e) for e in (0.5, -0.5, 1.0)] + [dict(heading_rad=h, face=0, az_obs_deg=-190.0 + e) for e in (0.2, -0.3)] + [dict(heading_rad=h, face=1, az_obs_deg=-100.0 + e) for e in (0.1, 30.0, 40.0)]
    sc = CM.azimuth_scores(pd.DataFrame(rows), cfg); b = sc['readings'][sc['best']]; assert sc['best'].startswith('west_positive') and b['per_face_supported'] == {'front': True, 'back': True, 'left': False} and not sc['supported']   # the left face fails its share rule; the others stand on their own


# ------------------------------------------------------------------------------------------------------------------------ d1d: capability-specific query provenance (Codex d1-query-20261026T0719Z F1)
def _cache_of(recs):
    class C_:
        def __init__(self, d): self.d = d
        def read(self, k): return self.d[k]
    return C_(recs)


def _pair_cache(label_ctx, label_tgt):
    def rec(k, label):
        return dict(S=np.ones((1, CO.N), bool), heading=np.array([0.0]), hfov=np.array([65.0]), heading_source=np.array([label]), observation_id=np.array([k + 'v0']), X=np.ones((1, CO.N, 4), np.float32), provider=np.array(['apple']))
    return _cache_of({'c': rec('c', label_ctx), 't': rec('t', label_tgt)})


def test_yaw_only_and_unsupported_tilt_never_reach_full_query_admission_or_the_physical_copy():
    """The review's reproduction through the accepted r4 item / admission / copy functions: a yaw-only (tilt-unsupported) provenance is refused by the full-query whitelist and the physical copy; the level provenance passes."""
    from encounter_field import arms as A
    recipe = json.load(open(CO.WORK / 'data_recipe_d1d.json')); caps = recipe['camera']['capabilities']; src = recipe['camera']['query_sources']; full = caps['full_query']
    assert src['qualified_yaw'] != src['qualified_level'] != src['qualified_tilted'] and set(full) == {src['qualified_level']} and src['qualified_yaw'] in caps['yaw_only'] and src['qualified_tilted'] not in full
    pairs = pd.DataFrame([dict(pair_id='c>t', context='c', target='t', setting=0, group=0, qualification='established', corr_view_target='tv0', corr_view_context='cv0', context_campaign='a', target_campaign='b', direction='metadata', providers='apple-apple', dist_m=1.0, date_gap_days=365.0)])
    for lc, lt in ((src['qualified_yaw'], src['qualified_yaw']), (src['qualified_level'], src['qualified_yaw']), (src['qualified_tilted'], src['qualified_tilted']), (src['other'], src['other'])):
        it = A.admit(A.items_from_pairs(pairs, _pair_cache(lc, lt), ['c>t'], full), 'principal')[0]; eligible, why = A.copy_eligibility(it)
        assert it['observation_admissible'] and not it['query_admissible'] and not it['admitted'] and it['query_qualification'] in ('unverified_convention', 'unknown') and not eligible and any('query qualification' in w for w in why), (lc, lt, it['admission_reason'])
    it = A.admit(A.items_from_pairs(pairs, _pair_cache(src['qualified_level'], src['qualified_level']), ['c>t'], full), 'principal')[0]; eligible, why = A.copy_eligibility(it); assert it['admitted'] and it['query_admissible'] and eligible and not why
    assert CM.query_source(recipe['camera'], 'qualified_yaw') == src['qualified_yaw'] and CM.query_source(recipe['camera'], 'metadata_unverified') == src['other']


def test_holdout_cohort_excludes_every_component_touching_an_inspected_panorama():
    base = dict(lv95_n=1220000.0, day='2025-09-29', in_lookaround=True, crops=4, crops_verified=4, role='no_candidate', component='x', nearest_anchor_m=np.inf, nearest_anchor_component='', own_block_allowlisted=True)
    P = pd.DataFrame([dict(base, pano_id='i1', lv95_e=0.0, extraction_population=True, role='admissible', nearest_anchor_m=3.0, nearest_anchor_component='A'), dict(base, pano_id='n1', lv95_e=4.0, extraction_population=False),   # within 5 m of an inspected one: excluded
                      dict(base, pano_id='n2', lv95_e=100.0, extraction_population=False, nearest_anchor_m=4.0, nearest_anchor_component='A'),   # shares the inspected anchor component: excluded
                      dict(base, pano_id='h1', lv95_e=200.0, extraction_population=False), dict(base, pano_id='h2', lv95_e=204.0, extraction_population=False), dict(base, pano_id='h3', lv95_e=300.0, extraction_population=False, nearest_anchor_m=4.0, nearest_anchor_component='B')])
    for c in ('component',): P[c] = ['later:' + p for p in P.pano_id]
    H, rec = CM.holdout_cohort(P, 5.0); assert set(H.pano_id) == {'h1', 'h2', 'h3'} and H.camera_cohort.eq('holdout').all() and rec['holdout_components'] == 2 and rec['min_distance_to_inspected_m'] == 200.0


def test_holdout_protection_gate_drags_linked_eligible_duplicates_out(tmp_path):
    """Codex d1-holdout-20261026T0729Z: a quarantined panorama (own block not allowlisted) and every panorama in its component (a linked eligible duplicate within 5 m) are excluded before any image read; the gate is positive (allowlisted + role) and transitive."""
    base = dict(lv95_n=1220000.0, day='2025-10-01', in_lookaround=True, crops=4, crops_verified=4, role='no_candidate', nearest_anchor_m=np.inf, nearest_anchor_component='', own_block_allowlisted=True, extraction_population=False)
    P = pd.DataFrame([dict(base, pano_id='q1', lv95_e=0.0, role='quarantined', own_block_allowlisted=False, crops_verified=0), dict(base, pano_id='e1', lv95_e=4.0), dict(base, pano_id='e2', lv95_e=8.0),   # q1 is protected and NEVER decoded (zero verified crops, recipe d1g) yet stays in the closure; e1 within 5 m of q1, e2 within 5 m of e1: the whole chain is out
                      dict(base, pano_id='d1', lv95_e=300.0, component='dup'), dict(base, pano_id='d2', lv95_e=600.0, component='dup', role='excluded'),                                   # duplicate component with an excluded member: out
                      dict(base, pano_id='h1', lv95_e=900.0), dict(base, pano_id='h2', lv95_e=903.0), dict(base, pano_id='x1', lv95_e=1200.0, own_block_allowlisted=False, role='no_candidate')])   # x1: not allowlisted without the quarantine label: out
    P['component'] = [c if c == 'dup' else 'later:' + p for p, c in zip(P.pano_id, P.get('component', ['x'] * len(P)))] if 'component' in P else ['later:' + p for p in P.pano_id]
    H, rec = CM.holdout_cohort(P, 5.0); assert set(H.pano_id) == {'h1', 'h2'} and rec['excluded_components_with_protected_member'] == 3 and rec['quarantined_in_protected_components'] == 1 and rec['panoramas_in_protected_components'] == 6 and rec['protected_in_closure'] == 3
    P2 = P.copy(); P2.loc[P2.pano_id.isin(['q1', 'd2', 'x1']), 'crops_verified'] = 0; H2, rec2 = CM.holdout_cohort(P2, 5.0); assert set(H2.pano_id) == {'h1', 'h2'} and rec2['panoramas_in_protected_components'] == 6   # undecoded protected panoramas keep dragging their components out


@pytest.mark.skipif(not (D2 / 'inventory' / 'inventory.json').exists(), reason='d2 inventory not built on this machine')
def test_real_holdout_contains_no_protected_panorama():
    P = pd.read_parquet(D2 / 'inventory' / 'later_panoramas.parquet'); H, rec = CM.holdout_cohort(P, 5.0)
    assert H.own_block_allowlisted.all() and set(H.role) <= {'no_candidate', 'admissible'} and not H.extraction_population.any() and rec['quarantined_in_protected_components'] == 365 and rec['protected_in_closure'] == 365 and rec['min_distance_to_inspected_m'] > 5.0
    assert len(H) == 918 and rec['holdout_components'] == 188 and rec['panoramas_in_protected_components'] == 1091   # the inspected d1e / d1f holdout membership, unchanged by the undecoded protected panoramas (recipe d1g)
