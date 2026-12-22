"""Tests of the a14 repairs: the authenticated P2 scope (qual_scope) and the whole-group allocation stage (prep_a14). No pixel, no network, no
exposure, no promotion.

Synthetic known answers and adversarial cases for qual_scope:
  * forged, missing, stale, mismatched or out-of-root extension reviews;
  * negative, zero, non-finite and out-of-domain FOV;
  * per-face days;
  * tampered frozen evidence.
The production stage runs into scratch roots against the live (read-only) exposure history. Its allocation is re-derived independently: a sparse
connected-components closure, component and 15 m integrity, unit freshness and whole groups per role. The live history, both authorization ledgers
and the a13 generation must be byte-identical afterwards."""
import copy, json, math, os, shutil, signal, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, qual_scope as QS, prep_a14 as PA

RECIPE = CO.WORK / 'acquisition_recipe_a14_prep.json'
D1, D2 = '2021-09-02', '2021-09-03'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 600 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(600)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


# ------------------------------------------------------------------------------------------------ synthetic frozen evidence
def _freeze(root, files):
    """A synthetic frozen generation: files {rel: dict (json) | DataFrame (parquet)} + a source manifest; returns its generation pin."""
    root.mkdir(parents=True, exist_ok=True); man = {}
    for rel, obj in files.items():
        p = root / rel; p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, pd.DataFrame): obj.to_parquet(p, index=False)
        else: CO.save_json(p, obj)
        man[rel] = CO.sha(p)
    CO.save_json(root / 'source_manifest.json', dict(files=man)); return dict(generation=str(root), manifest_sha256=CO.sha(root / 'source_manifest.json'))


def _evidence(root, route, generation, fov_variant, rows, qualified=('back', 'front'), schema='a11-native-te-results-v1', unchanged=True, per_face_flag=True):
    """rows: (observation_id, face, day, fov, est_ok)."""
    T = pd.DataFrame([dict(observation_id=o, day=d, face=float(f), est_ok=ok) for o, f, d, fv, ok in rows])
    M = pd.DataFrame([dict(observation_id=o, apple_sidecar_source=route, crop_version=2, fov_deg_recorded=fv, resolve='metadata', captured_at=f'{d}T10:00:00Z') for o, f, d, fv, ok in rows])
    R = dict(schema=schema, thresholds_unchanged=unchanged, test_identity=f'ti-{root.name}', faces_general_rotation_qualified_d3_anchor_rule=list(qualified),
             per_face={n: dict(general_rotation_qualified_d3_anchor_rule=per_face_flag, capture_days=sorted({d for o, f, d, fv, ok in rows})) for n in qualified})
    g = _freeze(root, {'outputs/results.json': R, 'outputs/tilt.parquet': T, 'outputs/membership.parquet': M})
    L = pd.DataFrame([dict(observation_id=o, generation=generation, fov_variant=fov_variant, stored_width=518) for o, f, d, fv, ok in rows])
    return dict(results=dict(g, rel='outputs/results.json'), tilt=dict(g, rel='outputs/tilt.parquet'), membership=dict(g, rel='outputs/membership.parquet')), L


NATIVE_ROWS = [('nb1', 0, D1, 66.5, True), ('nb2', 0, D2, 38.95, True), ('nb3', 0, D2, 66.5, False), ('nf1', 2, D1, 66.5, True), ('nf2', 2, D2, 66.5, False)]
ARCHIVE_ROWS = [('af1', 2, D1, 66.5, True), ('af2', 2, D1, 66.5, True), ('ab1', 0, D1, 66.5, False)]


@pytest.fixture
def world(tmp_path):
    pins, Ln = _evidence(tmp_path / 'gen_native', 'native_archive_sidecar', 'native_corpus', 'fov_capped', NATIVE_ROWS)
    epins, La = _evidence(tmp_path / 'gen_archive', 'archive_metadata_json', 'acquisition_20260930', None, ARCHIVE_ROWS, qualified=('front',))
    lp = tmp_path / 'ledger.parquet'; pd.concat([Ln, La]).to_parquet(lp, index=False); ledger = dict(path=str(lp), sha256=CO.sha(lp))
    q = QS.qualification(pins, ledger); reviews = tmp_path / 'reviews'; (reviews / 'a14').mkdir(parents=True)
    scope = dict(front=dict(route='archive_metadata_json', generation='acquisition_20260930', crop_version=2, fov_variant=None, stored_width=518, fov_set=[66.5], days=[D1]))
    art = dict(schema=QS.EXT_SCHEMA, decision='accepted', qualification_identity=q['identity'], evidence=epins, scope=scope)
    def write(a, name='extension.json', where=None):
        p = (where or reviews / 'a14') / name; CO.save_json(p, a); return dict(path=str(p), sha256=CO.sha(p), reviews_root=str(reviews))
    return dict(pins=pins, epins=epins, ledger=ledger, q=q, art=art, write=write, reviews=reviews, tmp=tmp_path)


def _v(**kw):
    b = dict(observation_id='x', provider='apple', apple_sidecar_source='native_archive_sidecar', generation='native_corpus', fov_variant='fov_capped', stored_width=518, resolve='metadata', crop_version=2, face=0.0,
             captured_at=f'{D1}T08:00:00Z', heading_rad=0.1, pitch_rad=0.0, roll_rad=0.0, fov_deg_recorded=66.5)
    b.update(kw); return b


def _labels(world, rows, ext=None):
    L, q, e = QS.label(pd.DataFrame(rows), world['pins'], world['ledger'], 3.0, ext); return L.set_index('observation_id'), q, e


# ------------------------------------------------------------------------------------------------ P2: contract and label known answers
def test_qualification_contract_is_per_face_and_from_estimator_ok_evidence(world):
    q = world['q']; b, f = q['faces']['back'], q['faces']['front']
    assert b['days'] == [D1, D2] and f['days'] == [D1]   # per face, never shared (front has no estimator-ok view on D2)
    assert b['fov_set'] == [38.95, 66.5] and f['fov_set'] == [66.5]
    assert {k: b[k] for k in QS.CONTRACT_KEYS} == dict(route='native_archive_sidecar', generation='native_corpus', crop_version=2, fov_variant='fov_capped', stored_width=518)
    assert q['identity'] == CO.digest({k: v for k, v in q.items() if k != 'identity'}) and b['evidence']['estimator_ok_views'] == 2


def test_label_known_answers_including_invalid_and_out_of_domain_fov(world):
    rows = [_v(observation_id='ok_back_d2_3895', captured_at=f'{D2}T08:00:00Z', fov_deg_recorded=38.95), _v(observation_id='ok_front', face=2.0),
            _v(observation_id='front_d2', face=2.0, captured_at=f'{D2}T08:00:00Z'), _v(observation_id='front_3895', face=2.0, fov_deg_recorded=38.95),
            _v(observation_id='neg_fov', fov_deg_recorded=-1.0), _v(observation_id='zero_fov', fov_deg_recorded=0.0), _v(observation_id='nan_fov', fov_deg_recorded=float('nan')), _v(observation_id='inf_fov', fov_deg_recorded=float('inf')),
            _v(observation_id='out_fov', fov_deg_recorded=50.0), _v(observation_id='near_fov', fov_deg_recorded=66.51), _v(observation_id='gen', generation='acquisition_20260930'), _v(observation_id='variant', fov_variant=None),
            _v(observation_id='width', stored_width=512), _v(observation_id='v1', crop_version=1), _v(observation_id='archive', apple_sidecar_source='archive_metadata_json'), _v(observation_id='side', face=1.0),
            _v(observation_id='donor', resolve='metadata_nearest'), _v(observation_id='nonfinite', roll_rad=float('nan')), _v(observation_id='tilted', pitch_rad=math.radians(4.0)), _v(observation_id='google', provider='google'),
            _v(observation_id='day', captured_at='2021-09-05T08:00:00Z')]
    L, q, e = _labels(world, rows)
    assert e is None and L.label[L.label == 'level_qualified'].index.tolist() == ['ok_back_d2_3895', 'ok_front']
    for k in ('neg_fov', 'zero_fov', 'nan_fov', 'inf_fov'): assert 'invalid recorded FOV' in L.reason[k], k
    for k in ('front_d2', 'front_3895', 'out_fov', 'near_fov', 'gen', 'variant', 'width', 'v1', 'archive', 'day'): assert 'outside every admissible per-face contract' in L.reason[k], k
    for k, w in dict(side='not qualified', donor='own record', nonfinite='non-finite', tilted='beyond the level limit', google='not an Apple').items(): assert w in L.reason[k], k


def test_hypothetical_counts_are_counts_and_never_capability(world):
    rows = [_v(observation_id='a1', apple_sidecar_source='archive_metadata_json', generation='acquisition_20260930', fov_variant=None, face=2.0), _v(observation_id='a2', apple_sidecar_source='archive_metadata_json', generation='acquisition_20260930', fov_variant=None, face=2.0, fov_deg_recorded=-3.0)]
    n = QS.hypothetical_count(pd.DataFrame(rows), dict(front=dict(route='archive_metadata_json', generation='acquisition_20260930', crop_version=2, fov_variant=None, stored_width=518, fov_set=[66.5], days=[D1])))
    assert n == dict(front=1) and isinstance(n, dict)
    L, _, _ = _labels(world, rows); assert (L.label == 'refused').all()   # the same views stay refused without an authenticated extension


# ------------------------------------------------------------------------------------------------ P2: extension authentication (adversarial)
def test_authenticated_extension_admits_exactly_its_scope(world):
    pin = world['write'](world['art'])
    arc = dict(apple_sidecar_source='archive_metadata_json', generation='acquisition_20260930', fov_variant=None)
    rows = [_v(observation_id='arc_front', face=2.0, **arc), _v(observation_id='arc_back', face=0.0, **arc), _v(observation_id='arc_front_d2', face=2.0, captured_at=f'{D2}T08:00:00Z', **arc),
            _v(observation_id='arc_front_neg', face=2.0, fov_deg_recorded=-66.5, **arc), _v(observation_id='native_front', face=2.0)]
    L, q, e = _labels(world, rows, pin)
    assert L.label.to_dict() == dict(arc_front='level_qualified', arc_back='refused', arc_front_d2='refused', arc_front_neg='refused', native_front='level_qualified')
    assert e['review_sha256'] == pin['sha256'] and set(e['scope']) == {'front'}


@pytest.mark.parametrize('claim', [dict(route='archive_metadata_json', accepted=True, review_sha256='x' * 64), dict(route='archive_metadata_json', accepted=True, review_sha256='not-a-digest'), dict(accepted=True), 'accepted', True])
def test_caller_claims_are_never_authority(world, claim):
    with pytest.raises(QS.ScopeRefused, match='a claim is not authority'): _labels(world, [_v()], claim)


def test_forged_missing_outside_and_linked_reviews_refuse(world):
    pin = world['write'](world['art'])
    for bad, w in ((dict(pin, sha256='0' * 64), 'differs from its pinned digest'), (dict(pin, sha256='not-a-digest'), 'differs from its pinned digest'), (dict(pin, path=str(world['reviews'] / 'a14/none.json')), 'missing'),
                   (world['write'](world['art'], where=world['tmp']), 'not under the reviews root')):
        with pytest.raises(QS.ScopeRefused, match=w): _labels(world, [_v()], bad)
    link = world['reviews'] / 'a14/link.json'; os.symlink(pin['path'], link)
    with pytest.raises(QS.ScopeRefused, match='a link'): _labels(world, [_v()], dict(pin, path=str(link)))
    Path(pin['path']).write_text(Path(pin['path']).read_text().replace('accepted', 'accepted '))
    with pytest.raises(QS.ScopeRefused, match='differs from its pinned digest'): _labels(world, [_v()], pin)


@pytest.mark.parametrize('mutate, w', [
    (lambda a: a.update(schema='other'), 'another schema'), (lambda a: a.update(decision='rejected'), 'not accepted'), (lambda a: a.pop('decision'), 'not accepted'),
    (lambda a: a.update(qualification_identity='0' * 64), 'stale or mismatched'), (lambda a: a.update(scope={}), 'no scope'),
    (lambda a: a['scope'].update(left=dict(a['scope']['front'])), 'not qualified'), (lambda a: a['scope'].update(back=dict(a['scope']['front'])), 'does not qualify face back'),
    (lambda a: a['scope']['front'].update(route='native_archive_sidecar'), 'outside its evidence contract'), (lambda a: a['scope']['front'].update(fov_variant='fov_capped'), 'outside its evidence contract'),
    (lambda a: a['scope']['front'].update(fov_set=[64.12]), 'untested FOV'), (lambda a: a['scope']['front'].update(fov_set=[-66.5]), 'invalid FOV set'), (lambda a: a['scope']['front'].update(fov_set=[0.0]), 'invalid FOV set'),
    (lambda a: a['scope']['front'].update(fov_set=[]), 'invalid FOV set'), (lambda a: a['scope']['front'].update(days=[D2]), 'untested day'), (lambda a: a['scope']['front'].update(extra=1), 'exactly'),
    (lambda a: a['scope']['front'].pop('days'), 'exactly'), (lambda a: a.pop('evidence'), 'evidence pin'),
])
def test_extension_review_content_is_checked(world, mutate, w):
    a = copy.deepcopy(world['art']); mutate(a)
    with pytest.raises(QS.ScopeRefused, match=w): _labels(world, [_v()], world['write'](a))


def test_extension_evidence_must_be_frozen_and_unchanged_threshold(world):
    a = copy.deepcopy(world['art']); a['evidence'] = dict(a['evidence'], results=dict(a['evidence']['results'], manifest_sha256='0' * 64))
    with pytest.raises(QS.ScopeRefused, match='generation manifest'): _labels(world, [_v()], world['write'](a))
    bad, _ = _evidence(world['tmp'] / 'gen_bad', 'archive_metadata_json', 'acquisition_20260930', None, ARCHIVE_ROWS, qualified=('front',), unchanged=False)
    a = copy.deepcopy(world['art']); a['evidence'] = bad
    with pytest.raises(QS.ScopeRefused, match='unchanged-threshold'): _labels(world, [_v()], world['write'](a, 'b.json'))
    r = Path(world['epins']['results']['generation']) / 'outputs/results.json'; d = CO.load_json(r); d['faces_general_rotation_qualified_d3_anchor_rule'] = ['front', 'back']; CO.save_json(r, d)
    with pytest.raises(QS.ScopeRefused, match='not the frozen file'): _labels(world, [_v()], world['write'](world['art'], 'c.json'))


def test_qualification_pins_refuse_tampering_and_ambiguous_contracts(world):
    with pytest.raises(QS.ScopeRefused, match='generation manifest'): QS.qualification(dict(world['pins'], tilt=dict(world['pins']['tilt'], manifest_sha256='1' * 64)), world['ledger'])
    with pytest.raises(QS.ScopeRefused, match='images ledger'): QS.qualification(world['pins'], dict(world['ledger'], sha256='2' * 64))
    rows = NATIVE_ROWS + [('nb4', 0, D1, 66.5, True)]; pins, L = _evidence(world['tmp'] / 'gen_mixed', 'native_archive_sidecar', 'native_corpus', 'fov_capped', rows)
    L.loc[L.observation_id == 'nb4', 'generation'] = 'acquisition_20260930'; lp = world['tmp'] / 'ledger_mixed.parquet'; L.to_parquet(lp, index=False)
    with pytest.raises(QS.ScopeRefused, match='not single-valued'): QS.qualification(pins, dict(path=str(lp), sha256=CO.sha(lp)))
    pins2, L2 = _evidence(world['tmp'] / 'gen_flag', 'native_archive_sidecar', 'native_corpus', 'fov_capped', NATIVE_ROWS, per_face_flag=False); lp2 = world['tmp'] / 'l2.parquet'; L2.to_parquet(lp2, index=False)
    with pytest.raises(QS.ScopeRefused, match='not qualified in its own record'): QS.qualification(pins2, dict(path=str(lp2), sha256=CO.sha(lp2)))
    with pytest.raises(QS.ScopeRefused, match='views lack'): QS.label(pd.DataFrame([{k: v for k, v in _v().items() if k != 'generation'}]), world['pins'], world['ledger'])


# ------------------------------------------------------------------------------------------------ production stage
PRE = {}   # scratch copy of the frozen 8-event exposure history (generations/a16/records): the state this stage was pinned at, before the a17 T1b registration


@pytest.fixture(scope='session', autouse=True)
def pre_t1b_history(tmp_path_factory):
    """After the released T1b registration (a17) the live history extends this stage's 8-event pin, so the stage correctly refuses there (stale
    pool). Its tests replay against a writable copy of the history frozen in generations/a16."""
    d = tmp_path_factory.mktemp('pre_t1b'); src = CO.WORK / 'generations/a16/records'; shutil.copytree(src / 'exposure_history', d / 'exposure_history'); shutil.copy2(src / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in (d / 'exposure_history').rglob('*'): f.chmod(0o755 if f.is_dir() else 0o644)
    (d / 'exposure_history').chmod(0o755); (d / 'external_anchor.json').chmod(0o644)
    PRE.update(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')]); yield


def _pin(r):
    if PRE: r['exposure_history'] = dict(r['exposure_history'], root=PRE['root'], anchors=PRE['anchors'])
    return r


def _recipe(): return _pin(copy.deepcopy(CO.load_json(RECIPE)))


def _guarded():
    r = CO.load_json(RECIPE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json'] + [Path(a) for a in r['exposure_history']['anchors']]   # the LIVE history and ledgers stay byte-identical
    for rp, sec in ((CO.WORK / 'acquisition_recipe_a5_refresh_execution.json', 'provider_screen'), (CO.WORK / 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')): fs.append(Path(CO.load_json(rp)[sec]['ledger']['path']))
    fs.append(CO.WORK / 'generations/a13/source_manifest.json')
    return {str(f): CO.sha(f) for f in fs}


def _run(tmp, r):
    rp = tmp / 'recipe.json'; rp.parent.mkdir(parents=True, exist_ok=True); CO.save_json(rp, r); return PA.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


@pytest.fixture(scope='module')
def prod(tmp_path_factory):
    before = _guarded(); tmp = tmp_path_factory.mktemp('prep'); rec = _run(tmp, _recipe()); sd = tmp / 'out' / PA.STAGE
    o = {k: (pd.read_parquet(sd / v) if v.endswith('.parquet') else CO.load_json(sd / v)) for k, v in PA.OUTPUTS.items()}
    cap = pd.read_parquet(CO.M6 / 'outputs/consumer_bridge/manifest/captures.parquet', columns=['capture', 'provider', 'e', 'n', 'm6_component', 'setting', 'split', 'm6_quarantined'])
    G = o['closure_groups'].merge(cap.drop(columns=['provider', 'split']), on='capture', how='left')
    return dict(tmp=tmp, sd=sd, rec=rec, o=o, before=before, G=G, cap=cap)


def test_closure_is_the_transitive_component_and_15m_partition(prod):
    G = prod['G']; n = len(G); xy = G[['e', 'n']].to_numpy(float); pr = np.array(list(cKDTree(xy).query_pairs(15.0)))
    cc = pd.factorize(G.m6_component.astype(str))[0]; order = np.argsort(cc, kind='stable'); same = order[1:][cc[order[1:]] == cc[order[:-1]]]; prev = order[:-1][cc[order[1:]] == cc[order[:-1]]]
    rows = np.r_[pr[:, 0], same]; cols = np.r_[pr[:, 1], prev]; _, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    G = G.assign(indep=lab); assert (G.groupby('group').indep.nunique() == 1).all() and (G.groupby('indep').group.nunique() == 1).all()   # the same partition
    assert len(G) == prod['o']['allocation']['closure']['captures'] and G.group.nunique() == prod['o']['allocation']['closure']['groups']


def test_reservations_are_whole_groups_and_never_split(prod):
    G = prod['G']; r = G.reserved_role.to_numpy(); xy = G[['e', 'n']].to_numpy(float)
    assert (G.groupby('group').reserved_role.nunique() == 1).all() and (G.groupby('m6_component').reserved_role.nunique() == 1).all()
    assert all(r[a] == r[b] for a, b in cKDTree(xy).query_pairs(15.0))
    a = prod['o']['allocation']; assert a['integrity']['components_split'] == 0 and a['integrity']['links_split'] == 0 and a['roles']['disjoint']
    for role in ('p3_fit_tranche', 't1b', 'p4_google_cohort'):
        g = G[G.reserved_role == role]; assert not g[['quarantined', 'exposed', 'eval_held', 'bad_role']].any().any(), role
        if role != 'p3_fit_tranche': assert not g.plan.any()
        assert set(G[G.group.isin(set(g.group))].capture) == set(g.capture), role   # complete groups


def test_unit_flags_against_the_live_history_and_protocols(prod):
    r = _recipe(); G = prod['G']; cap = prod['cap']; cl = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, 15.0, CO.M6_MANIFEST[:12])
    H = EX.History(r['exposure_history']['root'], r['exposure_history']['anchors']); H.__enter__()
    try: H.load(); ex = set().union(*[set(e['units']) for e in H.entries()])
    finally: H.__exit__()
    chosen = G[G.reserved_role != '']
    for c, e, n_ in chosen[['capture', 'e', 'n']].itertuples(index=False): assert not (cl.units(c, e, n_) & ex), c
    q = set(cap.capture[cap.m6_quarantined.astype(bool)]); qu = set().union(*[cl.units(c, e, n_) for c, e, n_ in cap[cap.capture.isin(q)][['capture', 'e', 'n']].itertuples(index=False)])
    for c, e, n_ in chosen[['capture', 'e', 'n']].itertuples(index=False): assert not (cl.units(c, e, n_) & qu), c
    prot = CO.load_json(CO.M6 / 'outputs/consumer_bridge/manifest/protocols.json'); held = set(map(str, prot['represented']['held_out_target_captures'])) | set(map(str, prot['excluded_settings']['held_out_target_captures']))
    assert not set(chosen.capture) & held


def test_t1b_registered_membership_feasibility_and_shortfall(prod):
    o = prod['o']; TB = o['t1b_membership']; p = o['t1b_proposal']; f = o['t1b_feasibility']; G = prod['G']
    assert p['status'].startswith('PROPOSED') and p['registered_rule']['faces'] == ['front'] and p['registered_rule']['infeasible_faces'] == ['back']
    assert p['registered_rule']['allocation']['requirements_met'] and set(TB.face.astype(int)) == {2} and set(TB.apple_sidecar_source) == {'archive_metadata_json'} and TB.payload_archive.notna().all()
    res = set(G.capture[G.reserved_role == 't1b']); assert set(TB.capture) <= res and set(TB.group) == set(G.group[G.reserved_role == 't1b'])
    assert p['registered_rule']['membership']['reserved_captures'] == len(res) <= _recipe()['prep']['t1b']['max_reserved_captures'] and p['registered_rule']['membership']['reserved_captures_digest'] == CO.digest(sorted(res))
    assert p['registered_rule']['membership']['digest'] == CO.digest(dict(views=TB.observation_id.tolist(), pixels=TB.pixel_sha256.tolist(), groups=sorted(set(TB.group))))
    back = f['registered']['faces']['back']; assert not back['feasible'] and back['views'] < back['te_views_needed']
    assert not f['a10_pool_closure']['faces']['back']['feasible'] and all(not s['faces']['back']['feasible'] for s in f['link_sweep']) and 'DESCRIPTIVE ONLY' in f['sweep_statement']
    assert [s['link_m'] for s in f['link_sweep']][0] == 15.0 and f['link_sweep'][0]['faces'] == f['registered']['faces']   # the sweep reproduces the registered row
    # the prespecified read subset is every pool view of the needed face in each reserved group (no partial read of a group)
    RE = pd.read_parquet(CO.M6 / 'outputs/source_integration/record_evidence.parquet', columns=['observation_id', 'capture', 'apple_sidecar_source', 'resolve', 'face', 'crop_version', 'captured_at', 'fov_deg_recorded', 'heading_rad', 'pitch_rad', 'roll_rad'])
    known = CO.load_json(Path(_recipe()['prep']['inputs']['prep_a13']['record']).parent / 'p1_provenance.json')['achieved_fov']['known_lens_set_fovs']
    fr = RE[(RE.apple_sidecar_source == 'archive_metadata_json') & (RE.resolve == 'metadata') & (RE.crop_version == 2) & (RE.face == 2) & RE.captured_at.astype(str).str.startswith('2021') & RE.capture.isin(res)]
    fr = fr[np.isfinite(fr[['heading_rad', 'pitch_rad', 'roll_rad']].astype(float)).all(axis=1) & fr.fov_deg_recorded.astype(float).apply(lambda v: any(abs(v - k) < 0.006 for k in known))]
    assert set(fr.observation_id) == set(TB.observation_id)


def test_p3_tranche_whole_groups_and_binding_exclusions(prod):
    P3 = prod['o']['p3_pairs']; p = prod['o']['p3_proposal']; G = prod['G']
    for sc in ('native_only', 'archive_conditional'):
        e = P3[P3[f'eligible_{sc}']]; t = P3[P3[f'tranche_{sc}']]
        assert e.group_allocatable_fit.all() and e.same_group.all() and (P3[f'tranche_{sc}'] <= P3[f'eligible_{sc}']).all()
        for g in set(t.group): assert e[e.group == g].pair_id.isin(set(t.pair_id)).all()   # whole groups
        assert t.unordered.nunique() <= _recipe()['prep']['p3']['max_unordered_pairs']
    assert set(G.group[G.reserved_role == 'p3_fit_tranche']) == set(P3[P3.tranche_archive_conditional | P3.tranche_native_only].group)
    b = p['candidate_groups']['archive_candidates_by_binding_exclusion']; assert sum(b.values()) == p['scopes']['archive_conditional']['candidates'] and b.get('none', 0) == p['scopes']['archive_conditional']['eligible']


def test_p4_cohort_whole_groups_disjoint_and_budget(prod):
    o = prod['o']; A2 = o['p4_cohort']; p = o['p4_proposal']; G = prod['G']
    g4 = set(G.group[G.reserved_role == 'p4_google_cohort']); assert set(A2.group) == g4
    assert set(A2.capture) == set(G.capture[G.group.isin(g4) & (G.provider == 'google')]) and A2.provider_id.notna().all()
    assert not g4 & set(G.group[G.reserved_role.isin(['p3_fit_tranche', 't1b'])]) and p['requests']['within_budget'] and 'NO request' in p['status']
    assert p['requests']['worst_case_attempts'] == 2 * (len(A2) + len(o['p4_scope'])) <= p['requests']['authorization_remaining_attempts']


def test_p2_capability_is_authenticated_and_hypothetical_is_apart(prod):
    p2 = prod['o']['p2_capability']; r = _recipe()
    q = QS.qualification(r['prep']['qualification'], PA.ledger_pin(r['prep'])); assert p2['qualification']['identity'] == q['identity'] and p2['extension'].startswith('none')
    assert p2['capability']['level_qualified'] == sum(p2['capability']['level_qualified_by_face'].values()) and p2['promotion'] == 'none'
    h = p2['hypothetical_planning_only']; assert h['statement'].startswith('NOT a capability') and 'level_qualified' not in json.dumps(h)
    assert q['faces']['front']['days'] != q['faces']['back']['days']   # the executed record's evidence days differ by face


def test_reuse_determinism_tamper_history_pin_and_no_side_effects(prod, tmp_path):
    r = _recipe(); assert _run(prod['tmp'], r)['receipt'] == prod['rec']['receipt']
    rec2 = _run(tmp_path / 'b', r); assert {k: e['sha256'] for k, e in rec2['receipt']['outputs'].items()} == {k: e['sha256'] for k, e in prod['rec']['receipt']['outputs'].items()}
    f = tmp_path / 'b/out' / PA.STAGE / PA.OUTPUTS['t1b_proposal']; d = CO.load_json(f); d['status'] = 'RELEASED'; CO.save_json(f, d)
    with pytest.raises(RuntimeError, match='differs from its receipt'): _run(tmp_path / 'b', r)
    r2 = _recipe(); r2['exposure_history']['expected'] = dict(events=7, head='36a1e29a75153262c2d9e6a81a64a6283a981b1dae4c8ab8bbde79d3f11faf92')
    with pytest.raises(EX.HistoryRefused, match='not at its pinned state'): _run(tmp_path / 'c', r2)
    r3 = _recipe(); r3['prep']['qualification']['results']['manifest_sha256'] = '0' * 64
    with pytest.raises(QS.ScopeRefused, match='generation manifest'): _run(tmp_path / 'd', r3)
    r4 = _recipe(); r4['prep']['inputs']['prep_a13']['manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='generation manifest differs'): _run(tmp_path / 'e', r4)
    assert _guarded() == prod['before']
    CO.import_closure(PA.CODE, PA.PACKAGES)
