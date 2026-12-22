"""Tests of a18 (Codex a17 review). No pixel, no network, no exposure, no promotion, no review written.

Covered:
  * qual_scope_v3, on the REAL frozen evidence:
    - the native base keeps its a14 identity;
    - the candidate extension is exactly the accepted empirical front-archive scope, and it can never act as authority;
    - a scratch accepted artifact (outside the Codex reviews root) admits exactly its represented-setting views;
    - wrong face / day / FOV / route / width, invalid own rotation, protected / exposed / non train-val roles, altered evidence or review pins
      all refuse.
  * google_ta: producer yaw and tilt controls (with mutated renderers that must fail), reading-free corresponding pairs, the observation rule,
    scoring known answers, the TE ceiling.
  * the prep_a18 stage, against frozen copies of the post-a17 exposure history and authorization ledger (generations/a17/records): the counts the
    report relies on, whole groups, preserved exclusions and failures, completed reuse, tamper refusals. The live history, ledger, reviews tree
    and a17 generation stay byte-identical."""
import copy, json, math, os, shutil, signal, socket, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, qual_scope as QS, qual_scope_v3 as Q3, google_ta as GT, prep_a18 as PA, screen_budget as SB
import pyarrow.dataset as ds

RECIPE = CO.WORK / 'acquisition_recipe_a18_prep.json'
A14_IDENTITY = 'f086969a4c7b9549b0578c6d0dd01b5b592c1d64ac450b5d5eb31ecb2d2e7ebd'
ACCEPTED_FRONT = dict(route='archive_metadata_json', generation='acquisition_20260930', crop_version=2, fov_variant=None, stored_width=518, fov_set=[38.95, 66.5],
                      days=['2021-08-28', '2021-08-30', '2021-09-02', '2021-09-03', '2021-09-04'])   # Codex a17 review: the accepted empirical scope
FROZEN = CO.WORK / 'generations/a17/records'
PRE = {}


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


@pytest.fixture(scope='session', autouse=True)
def frozen_post_a17_states(tmp_path_factory):
    """The stage pins the post-a17 history (9 events) and authorization ledger. Tests read writable copies of the copies frozen in generations/a17,
    so later live events never change them; the live files stay guarded."""
    d = tmp_path_factory.mktemp('post_a17'); shutil.copytree(FROZEN / 'exposure_history', d / 'exposure_history'); shutil.copy2(FROZEN / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in [d / 'exposure_history', *(d / 'exposure_history').rglob('*'), d / 'external_anchor.json']: f.chmod(0o755 if f.is_dir() else 0o644)
    led = d / 'a1_screen_ledger.jsonl'; shutil.copy2(FROZEN / 'provider_ledger/a1_screen_ledger.jsonl', led); led.chmod(0o644)
    r = CO.load_json(CO.WORK / 'acquisition_recipe_a17_p4_refresh_execution.json'); ps = r['provider_screen']; live = ps['ledger']['path']
    with SB.ScreenLedger(led, caps=ps['caps'], anchor=d / 'tmp_anchor.json') as L0: st = L0.state()
    (d / 'tmp_anchor.json').unlink(missing_ok=True); ps['ledger'] = dict(path=str(led), registered_state=st); SB.register(r, lambda *a: None, d / 'reg')
    PRE.update(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')], led=str(led), state=st, reg=d / 'reg', live=live); real = SB.ledger_for
    def ledger_for(recipe, registry=None):   # this authorization only, for the whole session; restored afterwards
        if recipe['provider_screen']['ledger']['path'] == PRE['live']:
            recipe = copy.deepcopy(recipe); recipe['provider_screen']['ledger'] = dict(path=PRE['led'], registered_state=PRE['state']); registry = PRE['reg']
        return real(recipe, registry)
    SB.ledger_for = ledger_for
    try: yield
    finally: SB.ledger_for = real


def _recipe():
    r = copy.deepcopy(CO.load_json(RECIPE)); r['exposure_history'] = dict(r['exposure_history'], root=PRE['root'], anchors=PRE['anchors']); return r


def _guarded():
    r = CO.load_json(RECIPE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json'] + [Path(a) for a in r['exposure_history']['anchors']]
    fs += [Path(PRE['live']), CO.WORK / 'generations/a17/source_manifest.json']
    out = {str(f): CO.sha(f) for f in fs}; out['reviews_tree'] = sorted(str(p.relative_to(CO.WORK)) for p in (CO.WORK / 'reviews').rglob('*')); return out


# ------------------------------------------------------------------------------------------------ qual_scope_v3 on the real frozen evidence
@pytest.fixture(scope='module')
def real():
    r = CO.load_json(RECIPE)['prep18']; led = dict(path=r['files']['images_ledger']['path'], sha256=r['files']['images_ledger']['sha256'])
    return dict(native=r['qualification']['native'], ev=r['qualification']['t1b_front'], led=led)


@pytest.fixture(scope='module')
def views():
    """Real Apple records (V_COLUMNS + capture) of the planned settings and of the T1b membership, merged exactly as the stage does."""
    r = CO.load_json(RECIPE); S_ = pd.read_parquet(CO.BULK / 'a1/settings_plan/settings.parquet'); sset = set(S_.setting.astype(int)); srole = dict(zip(S_.setting.astype(int), S_.role))
    cap = pd.read_parquet(CO.M6 / 'outputs/consumer_bridge/manifest/captures.parquet', columns=['capture', 'setting', 'split', 'm6_quarantined'])
    RE = pd.read_parquet(CO.M6 / 'outputs/source_integration/record_evidence.parquet', columns=['observation_id', 'capture', 'provider', 'apple_sidecar_source', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at'])
    L = ds.dataset(r['prep18']['files']['images_ledger']['path']).to_table(columns=['observation_id', 'generation', 'fov_variant', 'stored_width'], filter=ds.field('provider') == 'apple').to_pandas()
    M = pd.read_parquet(CO.WORK / 'generations/a14/outputs/prep_a14/t1b_membership.parquet', columns=['observation_id'])
    RA = RE[RE.provider == 'apple'].merge(L, on='observation_id', how='left'); RA['generation'] = RA.generation.fillna('none'); RA['stored_width'] = RA.stored_width.fillna(0)
    sv = RA[RA.capture.isin(set(cap.capture[cap.setting.isin(sset)]))].copy(); sv['plan_role'] = sv.capture.map(dict(zip(cap.capture, cap.setting))).map(srole)
    roles = dict(quarantined=set(cap.capture[cap.m6_quarantined.astype(bool)]), split=dict(zip(cap.capture, cap.split)), exposed=set().union(*[set(e.get('captures') or []) for e in _entries()]))
    return dict(setting=sv, t1b=RA[RA.observation_id.isin(set(M.observation_id))].copy(), roles=roles)


def _entries():
    r = CO.load_json(RECIPE)['exposure_history']; H = EX.History(r['root'], r['anchors']); H.__enter__()
    try: H.load(); return [dict(e) for e in H.entries()]
    finally: H.__exit__()


def _in_scope(V):
    return V[(V.face == 2) & (V.apple_sidecar_source == 'archive_metadata_json') & (V.generation == 'acquisition_20260930') & V.captured_at.astype(str).str[:10].isin(ACCEPTED_FRONT['days'])]


@pytest.fixture
def accepted(tmp_path, real):
    """A SCRATCH accepted artifact (a test fixture standing in for a reviewer's decision; never under the Codex reviews root)."""
    q = Q3.qualification(real['native'], real['led']); cand = Q3.candidate_extension(q, real['ev'], real['led']); reviews = tmp_path / 'scratch_reviews'; (reviews / 'x').mkdir(parents=True)
    def write(a, name='ext.json', where=None):
        p = (where or reviews / 'x') / name; CO.save_json(p, a); return dict(path=str(p), sha256=CO.sha(p), reviews_root=str(reviews))
    return dict(q=q, cand=cand, art=dict(cand, decision='accepted'), write=write, reviews=reviews, tmp=tmp_path)


def test_native_base_keeps_the_a14_identity_and_contracts(real):
    q3 = Q3.qualification(real['native'], real['led']); q2 = QS.qualification(real['native'], real['led'])
    assert q3 == q2 and q3['identity'] == A14_IDENTITY and set(q3['faces']) == {'back', 'front'}
    assert q3['faces']['front']['route'] == 'native_archive_sidecar' and q3['faces']['front']['generation'] == 'native_corpus'


def test_candidate_is_exactly_the_accepted_empirical_front_scope_and_proposed(real, accepted):
    c = accepted['cand']; ev = Q3.contract(real['ev'], real['led'])
    assert c['decision'] == 'proposed' and c['qualification_identity'] == A14_IDENTITY and c['scope'] == dict(front=ACCEPTED_FRONT)
    assert set(ev['faces']) == {'front'} and ev['faces']['front']['evidence']['estimator_ok_views'] == 270 and ev['faces']['front']['evidence']['ta_basis']['observations'] == 1076
    for f in ('back', 'left'):   # failed / untested criteria stay failed: no candidate beyond the evidence
        with pytest.raises(Q3.ScopeRefused, match='does not qualify face'): Q3.candidate_extension(accepted['q'], real['ev'], real['led'], faces=(f,))


def test_candidate_can_never_be_authority_and_is_never_written_under_reviews(real, accepted, tmp_path):
    with pytest.raises(Q3.ScopeRefused, match='Codex-owned'): Q3.write_candidate(CO.WORK / 'reviews/a17/x.json', accepted['cand'], CO.WORK / 'reviews')
    with pytest.raises(Q3.ScopeRefused, match='decision proposed'): Q3.write_candidate(tmp_path / 'c.json', accepted['art'], CO.WORK / 'reviews')
    assert not (CO.WORK / 'reviews/a17/x.json').exists()
    sha = Q3.write_candidate(tmp_path / 'c.json', accepted['cand'], CO.WORK / 'reviews')
    with pytest.raises(Q3.ScopeRefused, match='not under the reviews root'): Q3.resolve_extension(dict(path=str(tmp_path / 'c.json'), sha256=sha, reviews_root=str(accepted['reviews'])), accepted['q'], real['led'])
    pin = accepted['write'](accepted['cand'])   # even placed under a reviews root, a proposed decision refuses
    with pytest.raises(Q3.ScopeRefused, match="decision is 'proposed'"): Q3.resolve_extension(pin, accepted['q'], real['led'])


def test_positive_represented_settings_admit_exactly_the_scope(real, accepted, views):
    V = views['setting']; pin = accepted['write'](accepted['art'])
    inn = _in_scope(V[V.plan_role == 'represented']); assert len(inn) >= 20
    L, q, e = Q3.label(inn, real['native'], real['led'], 3.0, extension=pin)
    lv = L[L.label == 'level_qualified']; assert len(lv) >= 20 and set(lv.basis) == {'extension'} and e['scope'] == dict(front=ACCEPTED_FRONT)
    assert all('beyond the level limit' in x for x in L[L.label == 'refused'].reason)   # the only in-scope refusal is the recorded tilt
    L0, _, _ = Q3.label(inn, real['native'], real['led'], 3.0); assert (L0.label == 'refused').all()   # without the accepted artifact: no capability
    Lh, _, _ = Q3.label(inn, real['native'], real['led'], 3.0, hypothetical_scope=accepted['cand']['scope']); assert set(Lh.label) <= {'hypothetical_pending_review', 'refused'} and (Lh.label == 'hypothetical_pending_review').sum() == len(lv)


def test_wrong_face_day_fov_route_width_and_invalid_rotation_refuse(real, accepted, views):
    pin = accepted['write'](accepted['art']); base = _in_scope(views['setting']).iloc[0].to_dict()
    def one(oid, **kw): return dict(base, observation_id=oid, **kw)
    rows = [one('ok', pitch_rad=0.0, roll_rad=0.0), one('back', face=0.0, pitch_rad=0.0, roll_rad=0.0), one('left', face=1.0, pitch_rad=0.0, roll_rad=0.0), one('day', captured_at='2021-08-31T10:00:00Z', pitch_rad=0.0, roll_rad=0.0),
            one('day2', captured_at='2021-09-23T10:00:00Z', pitch_rad=0.0, roll_rad=0.0), one('fov', fov_deg_recorded=50.0, pitch_rad=0.0, roll_rad=0.0), one('fovneg', fov_deg_recorded=-66.5, pitch_rad=0.0, roll_rad=0.0),
            one('route', apple_sidecar_source='native_archive_sidecar', pitch_rad=0.0, roll_rad=0.0), one('width', stored_width=1024, pitch_rad=0.0, roll_rad=0.0), one('gen', generation='native_corpus', pitch_rad=0.0, roll_rad=0.0),
            one('crop', crop_version=1, pitch_rad=0.0, roll_rad=0.0), one('nan', pitch_rad=float('nan'), roll_rad=0.0), one('donor', resolve='metadata_nearest', pitch_rad=0.0, roll_rad=0.0), one('tilt', pitch_rad=math.radians(5.0), roll_rad=0.0)]
    L, _, _ = Q3.label(pd.DataFrame(rows), real['native'], real['led'], 3.0, extension=pin); L = L.set_index('observation_id')
    assert L.label['ok'] == 'level_qualified' and L.basis['ok'] == 'extension'
    for k in ('back', 'day', 'day2', 'fov', 'route', 'width', 'gen', 'crop'): assert L.label[k] == 'refused' and 'outside every admissible' in L.reason[k], k
    for k, w in dict(left='not qualified', fovneg='invalid recorded FOV', nan='invalid own rotation', donor='own record', tilt='beyond the level limit').items(): assert L.label[k] == 'refused' and w in L.reason[k], k


def test_protected_exposed_and_role_gates(real, accepted, views):
    pin = accepted['write'](accepted['art']); inn = _in_scope(views['setting'][views['setting'].plan_role == 'represented']); L0, _, _ = Q3.label(inn, real['native'], real['led'], 3.0, extension=pin)
    c = inn[inn.observation_id.isin(set(L0.observation_id[L0.label == 'level_qualified']))].iloc[0]
    for roles, w in ((dict(views['roles'], quarantined={c.capture}), 'protected role'), (dict(views['roles'], exposed={c.capture}), 'exposed role'), (dict(views['roles'], split={c.capture: 'test'}), 'not train / val')):
        L, _, _ = Q3.label(inn[inn.observation_id == c.observation_id], real['native'], real['led'], 3.0, extension=pin, roles=roles); assert L.label.iloc[0] == 'refused' and w in L.reason.iloc[0]
    T = _in_scope(views['t1b']); assert len(T) > 100   # the validation views themselves never enter a consumer: exposed (or protected) under the real roles
    L, _, _ = Q3.label(T, real['native'], real['led'], 3.0, extension=pin, roles=views['roles']); assert (L.label == 'refused').all() and L.reason.str.contains('exposed role|protected role|not train').all()
    with pytest.raises(Q3.ScopeRefused, match='capture column'): Q3.label(inn.drop(columns=['capture']), real['native'], real['led'], 3.0, roles=views['roles'])


@pytest.mark.parametrize('mutate, w', [
    (lambda a: a.update(qualification_identity='0' * 64), 'another qualification identity'),
    (lambda a: a['scope']['front'].update(days=a['scope']['front']['days'] + ['2021-08-31']), 'untested day'),
    (lambda a: a['scope']['front'].update(fov_set=[50.0]), 'untested FOV'),
    (lambda a: a['scope']['front'].update(fov_set=[-38.95]), 'invalid FOV set'),
    (lambda a: a['scope']['front'].update(route='native_archive_sidecar'), 'outside its evidence contract'),
    (lambda a: a['scope']['front'].update(stored_width=1024), 'outside its evidence contract'),
    (lambda a: a['scope'].update(back=dict(ACCEPTED_FRONT)), 'evidence does not qualify face back'),
    (lambda a: a.update(decision='rejected'), 'not accepted'),
    (lambda a: a.update(schema='other'), 'another schema'),
    (lambda a: a['evidence']['results'].update(manifest_sha256='0' * 64), 'manifest'),
    (lambda a: a['evidence']['tilt'].update(rel='outputs/t1b_front/matches.parquet'), 'wrong or substituted record'),
    (lambda a: a['evidence']['membership'].update(rel='outputs/prep_a14/p3_pairs.parquet'), 'wrong or substituted record'),
    (lambda a: a['evidence'].pop('membership'), 'evidence pin membership missing')])
def test_review_and_evidence_pins_are_authenticated(real, accepted, views, mutate, w):
    a = copy.deepcopy(accepted['art']); mutate(a); pin = accepted['write'](a); one = _in_scope(views['setting']).head(1)
    with pytest.raises(Q3.ScopeRefused, match=w): Q3.label(one, real['native'], real['led'], 3.0, extension=pin)


def test_forged_or_changed_review_bytes_refuse(real, accepted, views):
    pin = accepted['write'](accepted['art']); one = _in_scope(views['setting']).head(1)
    with pytest.raises(Q3.ScopeRefused, match='pinned digest'): Q3.label(one, real['native'], real['led'], 3.0, extension=dict(pin, sha256='0' * 64))
    Path(pin['path']).write_text(Path(pin['path']).read_text().replace('"accepted"', '"accepted" '))
    with pytest.raises(Q3.ScopeRefused, match='pinned digest'): Q3.label(one, real['native'], real['led'], 3.0, extension=pin)
    for claim in (dict(accepted=True), 'accepted', True):
        with pytest.raises(Q3.ScopeRefused, match='a claim is not authority'): Q3.label(one, real['native'], real['led'], 3.0, extension=claim)


def test_evidence_results_must_be_the_unchanged_threshold_record(real, accepted, tmp_path):
    g = tmp_path / 'gen'; (g / 'outputs/t1b_front').mkdir(parents=True); src = Path(real['ev']['results']['generation'])
    r = CO.load_json(src / 'outputs/t1b_front/results.json'); r['thresholds_unchanged'] = False; CO.save_json(g / 'outputs/t1b_front/results.json', r)
    for rel in ('outputs/t1b_front/tilt.parquet',): shutil.copy2(src / rel, g / rel)
    CO.save_json(g / 'source_manifest.json', dict(files={rel: CO.sha(g / rel) for rel in ('outputs/t1b_front/results.json', 'outputs/t1b_front/tilt.parquet')})); gp = dict(generation=str(g), manifest_sha256=CO.sha(g / 'source_manifest.json'))
    ev = dict(real['ev'], results=dict(gp, rel='outputs/t1b_front/results.json'), tilt=dict(gp, rel='outputs/t1b_front/tilt.parquet'))
    with pytest.raises(Q3.ScopeRefused, match='unchanged-threshold'): Q3.candidate_extension(accepted['q'], ev, real['led'])


# ------------------------------------------------------------------------------------------------ google_ta synthetic controls and known answers
@pytest.fixture(scope='module')
def renderer():
    return PA.producer_renderer(CO.load_json(RECIPE)['prep18']['files_producer'])


def test_producer_yaw_control_and_mutated_renderers(renderer):
    from PIL import Image, ImageOps
    yc = GT.yaw_control(renderer); assert yc['producer_convention_holds'] and yc['reading'] == GT.PREDECLARED
    assert not GT.yaw_control(lambda e, y, f: ImageOps.mirror(renderer(e, y, f)))['producer_convention_holds']   # mirrored crops
    assert not GT.yaw_control(lambda e, y, f: renderer(e, -y, f))['producer_convention_holds']   # opposite yaw sense
    assert not GT.yaw_control(lambda e, y, f: renderer(e, y + math.pi, f))['producer_convention_holds']   # centre = heading + 180


def test_producer_tilt_control_and_mutated_renderers(renderer):
    from PIL import ImageOps
    tc = GT.tilt_control(renderer); assert tc['composition_matches_renderer'] and tc['worst_after_offset_deg'] <= 0.02
    assert len(set(tc['level_pitch_offset_deg'].values())) == 1 and abs(next(iter(tc['level_pitch_offset_deg'].values()))) < 0.25   # a pixel-centre offset, the same on every face
    assert not GT.tilt_control(lambda e, y, f: ImageOps.mirror(renderer(e, y, f)))['composition_matches_renderer']
    assert not GT.tilt_control(lambda e, y, f: renderer(e, -y, f))['composition_matches_renderer']
    with pytest.raises(ValueError, match='never treated as zero'): GT.google_face_camera(10.0, float('nan'), 0.0, 90.0)
    assert GT.face_tilt(33.0, 0.05, -0.04, 90.0, 'level: provider tiles already upright') == pytest.approx((0.0, 0.0), abs=1e-9)


def test_corresponding_pairs_known_answers_and_reading_free_selection():
    C = pd.DataFrame([dict(capture='a', group='g', e=0.0, n=0.0, heading_deg=0.0), dict(capture='b', group='g', e=0.0, n=8.0, heading_deg=0.0), dict(capture='c', group='h', e=0.0, n=4.0, heading_deg=0.0),
                      dict(capture='d', group='g', e=100.0, n=0.0, heading_deg=0.0), dict(capture='e', group='g', e=100.0, n=1.0, heading_deg=0.0), dict(capture='f', group='g', e=0.0, n=30.0, heading_deg=0.0)])
    F = {k: {0.0: f'{k}0', 90.0: f'{k}90', 180.0: f'{k}180', 270.0: f'{k}270'} for k in 'abcdef'}
    P = GT.corresponding_pairs(C, F, 2.0, 15.0)
    assert set(map(tuple, P[['capture_a', 'capture_b']].values)) == {('a', 'b')}   # other group, < 2 m and > 15 m excluded
    assert set(zip(P.face_a, P.face_b)) == {(0.0, 0.0), (90.0, 90.0), (180.0, 180.0), (270.0, 270.0)} and P.phi_ab_deg.iloc[0] == pytest.approx(0.0)
    C2 = C.assign(heading_deg=C.heading_deg + 180.0); P2 = GT.corresponding_pairs(C2, F, 2.0, 15.0)
    assert P2[['view_a', 'view_b']].values.tolist() == P[['view_a', 'view_b']].values.tolist()   # a common offset c cancels
    C3 = C.copy(); C3.loc[C3.capture == 'b', 'heading_deg'] = 90.0; P3 = GT.corresponding_pairs(C3, F, 2.0, 15.0)
    assert set(zip(P3.face_a, P3.face_b, P3.signs)) == {(0.0, 90.0, '-'), (0.0, 270.0, '+'), (90.0, 180.0, '-'), (90.0, 0.0, '+'), (180.0, 270.0, '-'), (180.0, 90.0, '+'), (270.0, 0.0, '-'), (270.0, 180.0, '+')}   # both signs, union


def test_observation_rule_and_scoring_known_answers():
    M = pd.DataFrame([dict(capture_a='a', capture_b='b', face_a=0.0, face_b=180.0, heading_a=10.0, heading_b=10.0, phi_ab_deg=0.0, cx=0.0, cz=1.0, cbx=0.0, cbz=1.0, n_inl=50)])
    O = GT.observations(M); assert O.az_obs_deg.tolist() == pytest.approx([0.0, 180.0])
    thr = dict(min_pairs=30, min_pairs_per_face=10, support_median_abs_deg=4.0, support_share_within_10deg=0.8); rng = np.random.default_rng(0)
    def synth(reading, n):
        rows = []
        for f in GT.FACES:
            for _ in range(n):
                h = float(rng.uniform(0, 360)); rows.append(dict(capture='x', face=f, heading_deg=h, az_obs_deg=float(GT.predicted(h, f, reading) + rng.normal(0, 1.5)) % 360.0, n_inl=50))
        return pd.DataFrame(rows)
    s = GT.scores(synth(GT.PREDECLARED, 12), thr); assert s['best'] == GT.PREDECLARED and all(s['faces_supported'].values())
    other = [k for k in GT.READINGS if k != GT.PREDECLARED][0]; s2 = GT.scores(synth(other, 12), thr); assert s2['best'] == other and not any(s2['faces_supported'].values())
    s3 = GT.scores(synth(GT.PREDECLARED, 6), thr); assert not any(s3['faces_supported'].values())   # 6 per face and 24 in total: below the minima
    assert GT.te_ceiling(pd.Series({0.0: 14, 90.0: 120}), 100) == {'0': dict(views=14, min_faces=100, reachable=False), '90': dict(views=120, min_faces=100, reachable=True)}


# ------------------------------------------------------------------------------------------------ the prep_a18 stage
def _run(tmp, r):
    rp = tmp / 'recipe.json'; rp.parent.mkdir(parents=True, exist_ok=True); CO.save_json(rp, r); return PA.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


@pytest.fixture(scope='module')
def prod(tmp_path_factory):
    before = _guarded(); tmp = tmp_path_factory.mktemp('prep18'); mp = pytest.MonkeyPatch()
    def nopix(*a, **k): raise AssertionError('a corpus pixel / archive read was attempted')
    mp.setattr(tarfile, 'open', nopix); import PIL.Image as PI; mp.setattr(PI, 'open', nopix)
    try: rec = _run(tmp, _recipe())
    finally: mp.undo()
    sd = tmp / 'out' / PA.STAGE; o = {k: (pd.read_parquet(sd / v) if v.endswith('.parquet') else CO.load_json(sd / v)) for k, v in PA.OUTPUTS.items()}
    return dict(tmp=tmp, sd=sd, rec=rec, o=o, before=before)


def test_stage_candidate_capability_and_preserved_failures(prod):
    o = prod['o']; c = o['candidate_extension']; cap = o['capability']
    assert c['decision'] == 'proposed' and c['scope'] == dict(front=ACCEPTED_FRONT) and c['qualification_identity'] == A14_IDENTITY and 'reviews' not in str(prod['sd'])
    assert cap['actual']['views'] == 1 and cap['actual']['by_face'] == dict(back=1) and cap['pending_review']['views'] == 116 and cap['pending_review']['by_face'] == dict(front=116)
    assert cap['refusals']['face left is not qualified'] == 254 and cap['refusals']['face right is not qualified'] == 253   # failed criteria preserved
    SL = o['setting_labels']; assert set(SL.label) == {'level_qualified', 'hypothetical_pending_review', 'refused'} and SL[SL.label == 'hypothetical_pending_review'].face_name.eq('front').all()


def test_stage_strict_preflight_and_inventories(prod):
    o = prod['o']; pp = o['protocol_preflight']; inv = o['inventory']
    assert pp['label_ready_pairs'] == dict(actual=0, pending_review=0) and pp['ready'] is False and set(pp['m6_preflight_status'].values()) == {'not_evaluable'}
    for t in ('actual', 'pending_review'): assert all(v['ceiling']['fit_pairs'] == 0 for v in pp['protocols'][t].values())
    assert pp['mixed_provider_pairs']['apple_google_pairs'] == 516 and pp['mixed_provider_pairs']['apple_end_level']['pending_review'] == 236
    assert inv['verified_campaigns'] == 0 and inv['evaluation']['with_verified_campaign'] == 0 and inv['protected_support']['status'] == 'unresolved' and 'never split' in inv['event_hierarchy']


def test_stage_p3_against_the_current_history(prod):
    p3 = prod['o']['p3_inventory']; P = prod['o']['p3_pairs']
    assert p3['eligible'] == dict(actual=0, pending_review=0) and p3['label_ready']['pending_review'] == 518 and not P.eligible_pending.any()
    assert p3['closure']['against_a14'] == dict(classes_equal_to_a14=['quarantined', 'eval_held', 'plan'], newly_exposed_captures=1098, all_in_t1b_reservation=True)
    t14 = pd.read_parquet(CO.WORK / 'generations/a14/outputs/prep_a14/p3_pairs.parquet'); t14 = t14[t14.tranche_archive_conditional.astype(bool)]
    m = P[P.pair_id.isin(set(t14.pair_id))]; assert len(m) == 4 and (m.common_faces_pending == '').all() and m.group_allocatable_fit.all()   # the a14 tranche needs a face the evidence does not qualify


def test_stage_google_proposal(prod):
    g = prod['o']['google_proposal']; P = prod['o']['google_pairs']
    assert g['sources']['n'] == 106 and g['cohort']['captures'] == 45 and g['cohort']['groups'] == 8 and g['protection']['excluded_cohort_captures_kept'] == 55 and g['protection']['units_met_by_exposure_entries'] == []
    assert g['producer_conventions']['yaw_control']['producer_convention_holds'] and g['producer_conventions']['tilt_control']['composition_matches_renderer']
    L = ds.dataset(CO.load_json(RECIPE)['prep18']['files']['images_ledger']['path']).to_table(columns=['observation_id', 'generation'], filter=ds.field('provider') == 'google').to_pandas().set_index('observation_id').generation
    assert len(P) == 38 and set(L.reindex(pd.concat([P.view_a, P.view_b]))) == {'acquisition_20260930'} and g['cohort']['excluded_views']['native_corpus'] == 9
    G14 = pd.read_parquet(CO.WORK / 'generations/a14/outputs/prep_a14/closure_groups.parquet'); assert set(P.group) <= set(G14.group[G14.reserved_role == 'p4_google_cohort'])
    assert not any(v['reachable'] for v in g['te_structural_ceiling']['per_face'].values()) and g['g1_resources_if_ever_released']['network'] == 0
    assert g['fresh_pool']['captures'] == 6926 and g['fresh_pool']['structurally_sufficient_for_te'] and g['sizing']['google_attempts_left'] == 1
    assert prod['o']['next_tranche']['image_or_teacher_tranche'] == 'none supported'


def test_stage_reuse_tamper_and_no_side_effects(prod, tmp_path):
    r = _recipe(); assert _run(prod['tmp'], r)['receipt'] == prod['rec']['receipt']
    f = prod['sd'] / PA.OUTPUTS['next_tranche']; keep = f.read_bytes(); d = CO.load_json(f); d['image_or_teacher_tranche'] = 'G1 RELEASED'; CO.save_json(f, d)
    try:
        with pytest.raises(RuntimeError, match='differs from its receipt'): _run(prod['tmp'], r)
    finally: f.write_bytes(keep)
    r2 = _recipe(); r2['exposure_history']['expected'] = dict(events=8, head='0' * 64)
    with pytest.raises(EX.HistoryRefused, match='not at its pinned state'): _run(tmp_path / 'b', r2)
    r3 = _recipe(); r3['prep18']['authorization_expected'] = dict(r3['prep18']['authorization_expected'], events=1)
    with pytest.raises(RuntimeError, match='authorization ledger is not at its pinned state'): _run(tmp_path / 'c', r3)
    r4 = _recipe(); r4['prep18']['files_producer']['working_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='producer source differs'): _run(tmp_path / 'd', r4)
    r5 = _recipe(); r5['prep18']['inputs']['p4_refresh']['manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='generation manifest differs'): _run(tmp_path / 'e', r5)
    r6 = _recipe(); r6['prep18']['qualification']['t1b_front']['tilt']['manifest_sha256'] = '0' * 64
    with pytest.raises(Q3.ScopeRefused): _run(tmp_path / 'f', r6)
    assert _guarded() == prod['before']
