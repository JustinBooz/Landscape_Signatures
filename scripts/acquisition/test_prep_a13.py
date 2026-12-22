"""Tests of the a13 CPU preparation (prep_a13) and the P2 level-label design (level_label). No pixel, no network, no exposure, no promotion.
Synthetic known answers for the label rules and the producer FOV formula; the production stage runs into scratch roots against the live (read-only)
exposure history; the live history and both authorization ledgers must be byte-identical afterwards."""
import copy, json, math, shutil, signal, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, level_label as LV, prep_a13 as PA

RECIPE = CO.WORK / 'acquisition_recipe_a13_prep.json'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 600 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(600)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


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
    return {str(f): CO.sha(f) for f in fs}


def _run(tmp, r):
    rp = tmp / 'recipe.json'; CO.save_json(rp, r); return PA.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


@pytest.fixture(scope='module')
def prod(tmp_path_factory):
    before = _guarded(); tmp = tmp_path_factory.mktemp('prep'); rec = _run(tmp, _recipe()); sd = tmp / 'out' / PA.STAGE
    o = {k: (pd.read_parquet(sd / v) if v.endswith('.parquet') else CO.load_json(sd / v)) for k, v in PA.OUTPUTS.items()}
    return dict(tmp=tmp, sd=sd, rec=rec, o=o, before=before)


# ------------------------------------------------------------------------------------------------ P2 design: synthetic known answers
QUAL = dict(faces=['back', 'front'], route='native_archive_sidecar', crop_version=2, fov_variant='fov_capped', days=['2021-09-02'], test_identity='t', statement='s')


def _v(**kw):
    base = dict(observation_id='o', provider='apple', apple_sidecar_source='native_archive_sidecar', resolve='metadata', crop_version=2, face=0.0, captured_at='2021-09-02T10:00:00Z', heading_rad=0.1, pitch_rad=0.0, roll_rad=0.0, fov_deg_recorded=64.12)
    base.update(kw); return base


def test_level_label_known_answers():
    rows = [_v(observation_id='ok'), _v(observation_id='donor', resolve='metadata_nearest'), _v(observation_id='nan', pitch_rad=float('nan')), _v(observation_id='side', face=1.0),
            _v(observation_id='archive', apple_sidecar_source='archive_metadata_json'), _v(observation_id='v1', crop_version=1), _v(observation_id='day', captured_at='2021-09-05T10:00:00Z'),
            _v(observation_id='tilted', pitch_rad=math.radians(4.0)), _v(observation_id='google', provider='google')]
    L = LV.label(pd.DataFrame(rows), QUAL, 3.0).set_index('observation_id')
    assert L.label.to_dict() == {'ok': 'level_qualified', **{k: 'refused' for k in ('donor', 'nan', 'side', 'archive', 'v1', 'day', 'tilted', 'google')}}
    for k, w in dict(donor='own record', nan='non-finite', side='not qualified', archive='outside the qualified route', v1='crop_version', day='outside the tested days', tilted='beyond the level limit', google='not an Apple').items(): assert w in L.reason[k], k
    ext = LV.label(pd.DataFrame([_v(observation_id='archive', apple_sidecar_source='archive_metadata_json')]), QUAL, 3.0, dict(route='archive_metadata_json', accepted=True, review_sha256='x' * 64))
    assert ext.label.iloc[0] == 'level_qualified'   # only through an accepted, review-pinned extension
    for bad in (dict(route='archive_metadata_json', accepted=False, review_sha256='x'), dict(route='archive_metadata_json', accepted=True), dict(accepted=True, review_sha256='x')):
        with pytest.raises(ValueError, match='accepted, name its route and pin its review'): LV.label(pd.DataFrame([_v()]), QUAL, 3.0, bad)


def test_qualification_from_the_executed_t1_record():
    r = CO.load_json(CO.BULK / 'a11_native_te/native_te/results.json'); q = LV.qualification_from(r)
    assert q['faces'] == ['back', 'front'] and q['route'] == 'native_archive_sidecar' and len(q['days']) == 8 and q['test_identity'] == r['test_identity']


def test_producer_fov_formula_known_answers():
    assert PA.achieved_fov(2.159844949, 1.832595715, 0.0) == round(min(2 * math.degrees(1.832595715 / 2) * 0.95, math.degrees(2.159844949) * 0.95, 72.0), 2)
    assert PA.achieved_fov(4.0, 4.0, 0.0) == 72.0 and PA.achieved_fov(0.5, 4.0, 0.0) == round(math.degrees(0.5) * 0.95, 2)


# ------------------------------------------------------------------------------------------------ production invariants
def test_p1_provenance_is_unresolved_and_evidenced(prod):
    p = prod['o']['p1_provenance']; f = p['achieved_fov']['by_route']
    assert p['resolved'] is False and len(p['residual_uncertainty']) >= 3 and p['panoramas_in_both_generations'] == 0
    assert f['archive_metadata_json|metadata']['match_live_build'] == f['archive_metadata_json|metadata']['views'] and f['native_archive_sidecar|metadata']['match_known_lens_set'] == f['native_archive_sidecar|metadata']['views']
    assert p['sidecar_schemas']['only_acquisition'] and not p['sidecar_schemas']['only_native'] and len(p['producer']['run_records']['native']['schemas']) > 1
    assert 'no domain transfer' in p['conclusion']


def test_t1b_membership_is_fresh_protected_and_meets_its_counts(prod):
    r = _recipe(); TB = prod['o']['t1b_membership']; P3 = prod['o']['p3_pairs']; pp = prod['o']['p1_proposal']
    assert set(TB.apple_sidecar_source) == {'archive_metadata_json'} and set(TB.resolve) == {'metadata'} and set(TB.crop_version) == {2} and set(TB.face.astype(int)) <= {0, 2} and TB.payload_archive.notna().all()
    assert pp['requirements']['requirements_met'] and not pp['requirements']['shortfall'] and pp['status'].startswith('PROPOSED')
    cap = pd.read_parquet(CO.M6 / 'outputs/consumer_bridge/manifest/captures.parquet', columns=['capture', 'm6_component', 'e', 'n', 'setting', 'split', 'm6_quarantined']); pos = cap.set_index('capture')
    cl = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, 15.0, CO.M6_MANIFEST[:12])
    H = EX.History(r['exposure_history']['root'], r['exposure_history']['anchors']); H.__enter__()
    try: H.load(); ex = set().union(*[set(e['units']) for e in H.entries()])
    finally: H.__exit__()
    S_ = pd.read_parquet(Path(r['prep']['inputs']['settings_plan']['record']).parent / 'settings.parquet'); plan = cap[cap.setting.isin(set(S_.setting))]
    plan_units = set().union(*[cl.units(c, e, n) for c, e, n in plan[['capture', 'e', 'n']].itertuples(index=False)])
    p3c = set(P3[P3.eligible_archive_conditional].context) | set(P3[P3.eligible_archive_conditional].target); p3u = set().union(*[cl.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in p3c])
    for c in set(TB.capture):
        u = cl.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])); assert not (u & ex) and not (u & plan_units) and not (u & p3u), c
        assert pos.at[c, 'split'] in ('train', 'val') and not bool(pos.at[c, 'm6_quarantined'])
    assert pp['membership']['digest'] == CO.digest(dict(views=TB.observation_id.tolist(), pixels=TB.pixel_sha256.tolist(), blocks=sorted(set(TB.block))))


def test_p3_pairs_follow_scope_roles_components_and_exposure(prod):
    P3 = prod['o']['p3_pairs']; p = prod['o']['p3_proposal']
    assert p['scopes']['native_only']['eligible'] == int(P3.eligible_native_only.sum()) and p['status'].startswith('frozen candidate membership; NOT released')
    for sc in ('native_only', 'archive_conditional'):
        e = P3[P3[f'eligible_{sc}']]; assert (P3[f'tranche_{sc}'] <= P3[f'eligible_{sc}']).all() and not e.meets_exposure.any() and e.roles_fit_only.all()
        t = P3[P3[f'tranche_{sc}']]
        for k in set(t.component_key): assert e[e.component_key == k].unordered.isin(set(t.unordered)).all()   # whole components only
        assert t.unordered.nunique() <= _recipe()['prep']['p3']['max_unordered_pairs']
    assert (P3.qualification == 'not_checked').all() and (P3.in_represented_fit | P3.in_excluded_fit).all()


def test_p4_scope_cohort_and_budget(prod):
    p = prod['o']['p4_proposal']; A = prod['o']['p4_scope']; G = prod['o']['p4_cohort']; TB = prod['o']['t1b_membership']; P3 = prod['o']['p3_pairs']
    assert p['requests']['within_budget'] and p['requests']['worst_case_attempts'] <= p['requests']['authorization_remaining_attempts'] and 'NO request' in p['status']
    cap = pd.read_parquet(CO.M6 / 'outputs/consumer_bridge/manifest/captures.parquet', columns=['capture', 'provider', 'setting']); S_ = pd.read_parquet(Path(_recipe()['prep']['inputs']['settings_plan']['record']).parent / 'settings.parquet')
    assert set(A.capture) == set(cap[(cap.provider == 'google') & cap.setting.isin(set(S_.setting))].capture)
    assert not set(G.capture) & (set(TB.capture) | set(P3.context) | set(P3.target) | set(A.capture)) and G.provider_id.notna().all()


def test_p2_dry_run_and_p5_are_not_applied(prod):
    p2, p5, s = prod['o']['p2_dry_run'], prod['o']['p5_event_hierarchy'], prod['o']['summary']
    assert p2['status'] == 'design_dry_run_not_promoted' and 'HYPOTHETICAL' in p2['under_hypothetical_archive_extension']['note']
    assert 'not applied' in p5['status'] and any('NEVER split' in l for l in p5['levels']) and any('never certify' in r for r in p5['rules'])
    assert 'hypot of the median absolute pitch residual and the median absolute roll residual' in s['wording']


def test_reuse_determinism_tamper_history_pin_and_no_side_effects(prod, tmp_path):
    r = _recipe(); assert _run(prod['tmp'], r)['receipt'] == prod['rec']['receipt']
    rec2 = _run(tmp_path / 'b', r); assert {k: e['sha256'] for k, e in rec2['receipt']['outputs'].items()} == {k: e['sha256'] for k, e in prod['rec']['receipt']['outputs'].items()}
    f = tmp_path / 'b/out' / PA.STAGE / PA.OUTPUTS['p1_proposal']; d = CO.load_json(f); d['status'] = 'RELEASED'; CO.save_json(f, d)
    with pytest.raises(RuntimeError, match='differs from its receipt'): _run(tmp_path / 'b', r)
    r2 = _recipe(); r2['exposure_history']['expected'] = dict(events=7, head='36a1e29a75153262c2d9e6a81a64a6283a981b1dae4c8ab8bbde79d3f11faf92')
    with pytest.raises(EX.HistoryRefused, match='not at its pinned state'): _run(tmp_path / 'c', r2)
    r3 = _recipe(); r3['prep']['producer_source']['working_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='working producer source differs'): _run(tmp_path / 'd', r3)
    assert _guarded() == prod['before']
    CO.import_closure(PA.CODE, PA.PACKAGES)
