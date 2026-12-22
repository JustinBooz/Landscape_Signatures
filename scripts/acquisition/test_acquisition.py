"""Tests of the a1 acquisition package (graph_pipeline/attention_lane/acquisition). CPU; synthetic records, temporary registries; no network (sockets
blocked), no pixels. Covered:
  * exposure history (A1-C2 and its follow-up):
      - explicit one-time initialization;
      - identical recovery; changed-test refusal;
      - dependence-unit overlap through another capture of the same final component and through a NEW linked capture absent from the closure;
      - authenticated reanalysis lineage;
      - missing entry / chain / anchor / whole history, truncation and pinned-state refusal;
      - completed-reuse registration requirement; the run() ordering;
  * relative-rotation-v2: source composition vs the pinned parser and the empirical signed map, mixed pitch / roll known answers, refusal of unknown
    tilt, relative-rotation and Euler extraction known answers;
  * per-face qualification: a pooled tilt pass never overrides a face."""
import ast, json, math, shutil, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, rotation as RO, native_camera as NC
from scipy.spatial.transform import Rotation


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'create_connection', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)


# ------------------------------------------------------------------------------------------------------------------------ exposure history
def closure():
    # four closure captures: A, B in component k1 (B 8 m from A), C in k2 far away, D in k3 20 m from A (outside the 15 m link radius)
    return EX.Closure(['A', 'B', 'C', 'D'], ['k1', 'k1', 'k2', 'k3'], [0.0, 8.0, 1000.0, 20.0], [0.0, 0.0, 0.0, 0.0], 15.0, 'm6test')


def M(caps, pos=None, cohort='holdout', group=None):
    pos = pos or {}; return pd.DataFrame([dict(source_capture_group=c, camera_e=pos.get(c, (np.nan, np.nan))[0], camera_n=pos.get(c, (np.nan, np.nan))[1], cohort=cohort, group=group, observation_id=f'{c}_front') for c in caps])


def entry(name, caps, mode='fresh', ra=None, pos=None, cl=None):
    cl = cl or closure(); m = M(caps, pos); return NC.history_entry(name, f'tid-{name}', mode, ra, m, cl, cl.evidence(), mode == 'fresh')


def cfg(tmp, expected=None): return dict(root=str(tmp / 'hist'), anchors=[str(tmp / 'other_disk' / 'anchor.json')], expected=expected or dict(events=0, head=EX.GENESIS))


def init(tmp, imports=()):
    H = EX.open_history(cfg(tmp), dict(authorization='a1-test', statement='synthetic', imports=list(imports))); st = H.state(); H.__exit__(); return st


def reg(tmp, e, expected=None):
    H = EX.open_history(cfg(tmp, expected))
    try: return EX.register(H, e)
    finally: H.__exit__()


def test_missing_history_refuses_without_explicit_initialization(tmp_path):
    with pytest.raises(EX.HistoryRefused, match='missing'): EX.open_history(cfg(tmp_path))
    assert not (tmp_path / 'hist').exists()   # refusal never creates history
    with pytest.raises(EX.HistoryRefused, match='missing'): EX.open_history(cfg(tmp_path, dict(events=3, head='f' * 64)), dict(authorization='x', statement='', imports=[]))   # initialization only from the genesis pin


def test_initialization_is_once_and_explicit(tmp_path):
    st = init(tmp_path); assert st['events'] == 1
    H = EX.History(tmp_path / 'hist', [tmp_path / 'other_disk' / 'anchor.json']); H.__enter__()
    try:
        with pytest.raises(EX.HistoryRefused, match='already exists'): H.initialize(dict(authorization='again', imports=[]))
    finally: H.__exit__()
    with pytest.raises(EX.HistoryRefused, match='initialized differently'): EX.open_history(cfg(tmp_path), dict(authorization='other-auth', statement='', imports=[]))


def test_fresh_identical_recovery_and_changed_test_refusal(tmp_path):
    init(tmp_path)
    e, how, _ = reg(tmp_path, entry('t_A', ['A'])); assert how == 'registered' and e['new_pixel_reads'] and e['mode'] == 'fresh'
    assert reg(tmp_path, entry('t_A', ['A']))[1] == 'recovered'
    with pytest.raises(EX.HistoryRefused, match='dependence units'): reg(tmp_path, entry('t_B', ['A']))


def test_overlap_through_another_capture_of_the_same_component_refuses(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A']))
    with pytest.raises(EX.HistoryRefused, match='component'): reg(tmp_path, entry('t_C', ['B']))   # same final component k1, different capture
    assert reg(tmp_path, entry('t_far', ['C']))[1] == 'registered'   # an independent component is not blocked


def test_new_linked_capture_outside_the_closure_inherits_linked_components(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A'], pos={'A': (0.0, 0.0)}))
    with pytest.raises(EX.HistoryRefused, match='component'): reg(tmp_path, entry('t_new', ['NEW1'], pos={'NEW1': (3.0, 4.0)}))   # 5 m from A: links to k1
    assert reg(tmp_path, entry('t_new2', ['NEW2'], pos={'NEW2': (5000.0, 0.0)}))[1] == 'registered'   # no link: only its own capture unit
    with pytest.raises(EX.HistoryRefused, match='no finite position'): entry('t_nopos', ['NEW3'])   # outside the closure without position: units unknown


def test_reanalysis_lineage_allowed_and_labelled(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A', 'B']))
    e, how, hits = reg(tmp_path, entry('t_A_re', ['A', 'B'], mode='reanalysis', ra='t_A')); assert how == 'registered' and hits == ['t_A'] and not e['new_pixel_reads']
    _, _, hits = reg(tmp_path, entry('t_A_re2', ['A', 'B'], mode='reanalysis', ra='t_A')); assert sorted(hits) == ['t_A', 't_A_re']   # the whole lineage
    with pytest.raises(EX.HistoryRefused, match='labelled reanalysis'): reg(tmp_path, entry('t_bad', ['A'], mode='fresh', ra='t_A'))
    bad = entry('t_px', ['A'], mode='reanalysis', ra='t_A'); bad['new_pixel_reads'] = True
    with pytest.raises(EX.HistoryRefused, match='cannot read new pixels'): reg(tmp_path, bad)
    reg(tmp_path, entry('t_C', ['C']))
    with pytest.raises(EX.HistoryRefused, match='dependence units'): reg(tmp_path, entry('t_mix', ['A', 'C'], mode='reanalysis', ra='t_A'))   # meets an unrelated lineage


def test_removed_prior_entry_refuses_even_with_other_entries_left(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A'])); reg(tmp_path, entry('t_C', ['C']))
    (tmp_path / 'hist' / 'entries' / 't_A.json').chmod(0o644); (tmp_path / 'hist' / 'entries' / 't_A.json').unlink()   # the follow-up probe's deletion
    with pytest.raises(EX.HistoryRefused, match='missing'): reg(tmp_path, entry('t_D', ['A']))


def test_changed_entry_file_refuses(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A'])); f = tmp_path / 'hist' / 'entries' / 't_A.json'; f.chmod(0o644)
    d = json.loads(f.read_text()); d['captures'] = []; f.write_text(json.dumps(d))
    with pytest.raises(EX.HistoryRefused, match='differs'): reg(tmp_path, entry('t_D', ['A']))


def test_removed_chain_or_truncation_or_anchor_refuses(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A'])); st = reg(tmp_path, entry('t_C', ['C'])) and None
    chain = tmp_path / 'hist' / 'chain.jsonl'; full = chain.read_bytes()
    chain.write_bytes(b'\n'.join(full.split(b'\n')[:2]) + b'\n')   # truncated to an earlier line boundary
    with pytest.raises(EX.HistoryRefused, match='anchor'): reg(tmp_path, entry('t_D', ['A']))
    chain.unlink()
    with pytest.raises(EX.HistoryRefused, match='missing'): reg(tmp_path, entry('t_D', ['A']))   # anchors remain: history required
    chain.write_bytes(full); (tmp_path / 'other_disk' / 'anchor.json').unlink()
    with pytest.raises(EX.HistoryRefused, match='anchor .* is missing'): reg(tmp_path, entry('t_D', ['A']))


def test_whole_history_removed_refuses_for_a_pinned_consumer(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A']))
    H = EX.History(tmp_path / 'hist', [tmp_path / 'other_disk' / 'anchor.json']); H.load(); pinned = H.state()
    shutil.rmtree(tmp_path / 'hist'); shutil.rmtree(tmp_path / 'other_disk')
    with pytest.raises(EX.HistoryRefused, match='missing although required'): EX.open_history(cfg(tmp_path, pinned))


def test_history_must_extend_the_recipe_pinned_state(tmp_path):
    init(tmp_path); reg(tmp_path, entry('t_A', ['A']))
    with pytest.raises(EX.HistoryRefused, match='recipe-pinned'): EX.open_history(cfg(tmp_path, dict(events=2, head='e' * 64)))


def test_completed_reuse_requires_registration(tmp_path):
    init(tmp_path); e, _, _ = reg(tmp_path, entry('t_A', ['A']))
    H = EX.open_history(cfg(tmp_path))
    try:
        assert EX.require_registered(H, 'tid-t_A', e['units'])['name'] == 't_A'
        with pytest.raises(EX.HistoryRefused, match='not in the validated'): EX.require_registered(H, 'tid-other', e['units'])
        with pytest.raises(EX.HistoryRefused, match='other dependence units'): EX.require_registered(H, 'tid-t_A', e['units'][:1])
    finally: H.__exit__()


def test_run_validates_history_before_completed_reuse():
    src = Path(NC.__file__).read_text(); run = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'run'); body = ast.get_source_segment(src, run)
    assert body.index('EX.open_history') < body.index('_run(')
    inner = ast.get_source_segment(src, next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == '_run'))
    assert inner.index('S.complete') < inner.index('EX.require_registered') < inner.index('return rec') and 'EX.register(H' in inner


def test_imports_authenticate_against_the_writing_stage_record(tmp_path):
    # a preserved registry record is imported only when its stage record's receipt digest and fields agree
    cl = closure(); recd = tmp_path / 'stage'; recd.mkdir(); old = dict(schema='a1-native-exposure-v1', membership_sha256='m' * 64, written='t', cohorts={'holdout': ['A']}, captures=['A'], views=1, statement='s')
    CO.save_json(recd / 'exposure.json', dict(old, registry='x')); CO.save_json(recd / 'native_camera.json', dict(receipt=dict(outputs=dict(exposure=dict(path='exposure.json', sha256=CO.sha(recd / 'exposure.json'))))))
    CO.save_json(tmp_path / 'legacy.json', old); m = M(['A'], {'A': (0.0, 0.0)})
    recipe = dict(exposure_history=dict(initialize=dict(imports=[dict(name='legacy', entry=dict(path=str(tmp_path / 'legacy.json'), sha256=CO.sha(tmp_path / 'legacy.json')), stage_record=dict(path=str(recd / 'native_camera.json'), sha256=CO.sha(recd / 'native_camera.json')))])))
    (name, e, ev), = NC.legacy_imports(recipe, m, cl, cl.evidence()); assert e['test_identity'] == 'legacy-membership:' + 'm' * 64 and e['mode'] == 'fresh' and 'component:m6test:k1' in e['units']
    CO.save_json(tmp_path / 'legacy.json', dict(old, captures=['A', 'B'])); recipe['exposure_history']['initialize']['imports'][0]['entry']['sha256'] = CO.sha(tmp_path / 'legacy.json')
    with pytest.raises(EX.HistoryRefused, match='differs from the exposure output'): NC.legacy_imports(recipe, m, cl, cl.evidence())


# ------------------------------------------------------------------------------------------------------------------------ rotation
def test_source_composition_matches_the_pinned_parser_decomposition():
    rng = np.random.default_rng(0)
    for _ in range(50):
        h, p, r = rng.uniform(-math.pi, math.pi), rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)
        R = RO.rig_rotation(h, p, r); e = Rotation.from_matrix(R).as_euler('zxy'); assert np.allclose([e[2], -e[1], -e[0]], [h, p, r], atol=1e-9)


def test_composition_reproduces_the_empirical_signed_map():
    assert max(RO.composition_check().values()) < 0.05


@pytest.mark.parametrize('pitch,roll', [(10, 20), (-5, 7), (3, -9), (0, 0), (-8, -8)])
def test_mixed_pitch_roll_keep_the_reference_forward_azimuth(pitch, roll):
    # heading 37 deg (west positive): the front face looks at clockwise azimuth -37 = 323 deg whatever the rig pitch / roll (heading applied last)
    R = RO.apple_face_camera(math.radians(37), math.radians(pitch), math.radians(roll), 'front'); assert abs(((RO.forward_azimuth(R) - 323.0) + 180) % 360 - 180) < 1e-9


@pytest.mark.parametrize('face,offset', [('back', 180.0), ('front', 0.0), ('left', 90.0), ('right', -90.0)])
def test_level_faces_follow_the_h1_west_positive_reading(face, offset):
    for h in (-120.0, 0.0, 37.0, 175.0):
        R = RO.apple_face_camera(math.radians(h), 0.0, 0.0, face); assert abs(((RO.forward_azimuth(R) - (-(h + offset)) % 360) + 180) % 360 - 180) < 1e-9


def test_tilted_face_tilt_follows_the_signed_map_to_second_order():
    for face in ('front', 'back', 'left', 'right'):
        R = RO.apple_face_camera(0.3, math.radians(2.0), math.radians(-1.5), face); pe, re_ = RO.tilt_of(R); pm, rm = RO.face_tilt(face, math.radians(2.0), math.radians(-1.5)); assert abs(pe - pm) < 0.01 and abs(re_ - rm) < 0.01


def test_unknown_tilt_refuses():
    for bad in (float('nan'), None):
        with pytest.raises(ValueError, match='never treated as zero'): RO.apple_face_camera(0.1, bad, 0.0, 'front')


def test_relative_rotation_and_extraction_known_answers():
    Ra = RO.apple_face_camera(math.radians(10), 0.0, 0.0, 'front'); Rb = RO.apple_face_camera(math.radians(-20), 0.0, 0.0, 'front')
    Rab = RO.relative(Ra, Rb); assert abs(RO.yaw_of(Rab) - 30.0) < 1e-9 and abs(RO.pitch_of(Rab)) < 1e-9 and abs(RO.roll_of(Rab)) < 1e-9   # heading -30 (west positive) = 30 deg clockwise
    Rp = RO.relative(RO.apple_face_camera(0.0, 0.0, 0.0, 'front'), RO.apple_face_camera(0.0, math.radians(3.0), 0.0, 'front')); assert abs(RO.angle_deg(Rp) - 3.0) < 1e-9
    assert RO.residual_deg(Rab, Rab) < 1e-9


# ------------------------------------------------------------------------------------------------------------------------ per-face qualification
def test_pooled_tilt_never_overrides_a_face():
    ho = dict(faces_ta_supported=['back', 'front'], per_face_observations=dict(back=18, front=26, left=4, right=4), handedness_supported=False)
    face = lambda n, ok: dict(faces=n, supported=ok, share_within_3deg=0.9, median_abs_pitch_residual_deg=0.6, median_abs_roll_residual_deg=0.4)
    teh = dict(faces=285, supported=True, by_face=dict(back=face(68, False), front=face(65, False), left=face(77, False), right=face(75, False)))
    q = NC.per_face_qualification(ho, teh)
    assert not any(v['general_rotation_qualified_d3_anchor_rule'] or v['general_rotation_qualified_d2_holdout_rule'] for v in q.values())
    assert q['back']['yaw_supported_d3_anchor_rule'] and not q['back']['yaw_supported_d2_holdout_rule']
    teh['by_face']['back'] = face(120, True); q = NC.per_face_qualification(ho, teh)
    assert q['back']['general_rotation_qualified_d3_anchor_rule'] and not q['back']['general_rotation_qualified_d2_holdout_rule'] and not q['front']['general_rotation_qualified_d3_anchor_rule']
