"""Tests of a19 (Codex a18 review). No pixel, no network, no exposure or authorization registration, no review written.

Covered:
  * the reviewer-accepted extension consumed by its exact digest; actual capability, roles, readiness, preflight, P3 and inventory;
  * G2 planning (g2_plan): known answers for the bounds, the binomial sizing, provenance, prefix and the predeclared G2-V rule (monotone, capped,
    unreachable faces, TA binding);
  * G2-D development keys: every dependence unit inside the T1b entry (re-derived), the proposed development entry passing the proposed rule;
  * G2-V: frozen order, cohort first, protection classes, the frozen cap, the max key list;
  * caps, cumulative accounting, parity candidates;
  * the proposed development-on-exposed-v1 exposure rule on scratch histories (incl. later validation refused over development units);
  * the plan-only G2-D base recipe;
  * the stage against frozen copies of the post-a17 history and ledger: completed reuse, tamper / pin refusals, byte-identical live state."""
import copy, json, math, shutil, signal, socket, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, exposure_dev as XD, g2_plan as G2, qual_scope_v3 as Q3, prep_a19 as PA, screen_budget as SB

RECIPE = CO.WORK / 'acquisition_recipe_a19_prep.json'; G2D = CO.WORK / 'acquisition_recipe_a19_g2_d.json'
ACCEPTED_SHA = '1bfabc44af8d94db6d2389044d85eacebaa7e64bcf85ab4f2ea4d640ec9617de'; A14_IDENTITY = 'f086969a4c7b9549b0578c6d0dd01b5b592c1d64ac450b5d5eb31ecb2d2e7ebd'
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
    """Writable copies of the history and closed a1 ledger frozen in generations/a17 (equal to the states the recipe pins)."""
    d = tmp_path_factory.mktemp('post_a17'); shutil.copytree(FROZEN / 'exposure_history', d / 'exposure_history'); shutil.copy2(FROZEN / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in [d / 'exposure_history', *(d / 'exposure_history').rglob('*'), d / 'external_anchor.json']: f.chmod(0o755 if f.is_dir() else 0o644)
    led = d / 'a1_screen_ledger.jsonl'; shutil.copy2(FROZEN / 'provider_ledger/a1_screen_ledger.jsonl', led); led.chmod(0o644)
    r = CO.load_json(CO.WORK / 'acquisition_recipe_a17_p4_refresh_execution.json'); ps = r['provider_screen']; live = ps['ledger']['path']
    with SB.ScreenLedger(led, caps=ps['caps'], anchor=d / 'tmp_anchor.json') as L0: st = L0.state()
    (d / 'tmp_anchor.json').unlink(missing_ok=True); ps['ledger'] = dict(path=str(led), registered_state=st); SB.register(r, lambda *a: None, d / 'reg')
    PRE.update(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')], led=str(led), state=st, reg=d / 'reg', live=live); real = SB.ledger_for
    def ledger_for(recipe, registry=None):
        if recipe['provider_screen']['ledger']['path'] == PRE['live']:
            recipe = copy.deepcopy(recipe); recipe['provider_screen']['ledger'] = dict(path=PRE['led'], registered_state=PRE['state']); registry = PRE['reg']
        return real(recipe, registry)
    SB.ledger_for = ledger_for
    try: yield
    finally: SB.ledger_for = real


def _recipe():
    r = copy.deepcopy(CO.load_json(RECIPE)); r['exposure_history'] = dict(r['exposure_history'], root=PRE['root'], anchors=PRE['anchors']); return r


def _guarded():
    r = CO.load_json(RECIPE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json', *map(Path, r['exposure_history']['anchors']), Path(PRE['live']), CO.WORK / 'generations/a18/source_manifest.json', CO.WORK / 'reviews/a18/accepted_front_archive_extension.json']
    out = {str(f): CO.sha(f) for f in fs}
    for d in ('reviews', 'provider_authorizations', 'provider_ledger'): out[d] = sorted(str(p.relative_to(CO.WORK)) for p in (CO.WORK / d).rglob('*') if not p.name.endswith('.lock'))
    return out


def _run(tmp, r):
    rp = tmp / 'recipe.json'; rp.parent.mkdir(parents=True, exist_ok=True); CO.save_json(rp, r); return PA.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


@pytest.fixture(scope='module')
def prod(tmp_path_factory):
    before = _guarded(); tmp = tmp_path_factory.mktemp('prep19'); mp = pytest.MonkeyPatch()
    def nopix(*a, **k): raise AssertionError('a corpus pixel / archive read was attempted')
    mp.setattr(tarfile, 'open', nopix); import PIL.Image as PI; mp.setattr(PI, 'open', nopix)
    try: rec = _run(tmp, _recipe())
    finally: mp.undo()
    sd = tmp / 'out' / PA.STAGE; o = {k: (pd.read_parquet(sd / v) if v.endswith('.parquet') else CO.load_json(sd / v)) for k, v in PA.OUTPUTS.items()}
    return dict(tmp=tmp, sd=sd, rec=rec, o=o, before=before)


# ------------------------------------------------------------------------------------------------ consumer integration
def test_accepted_artifact_consumed_by_exact_hash_actual_capability(prod):
    c = prod['o']['capability']
    assert c['qualification_identity'] == A14_IDENTITY and c['accepted_extension']['sha256'] == ACCEPTED_SHA and set(c['accepted_extension']['scope']) == {'front'}
    assert c['actual']['views'] == 117 and c['actual']['by_basis'] == dict(extension=116, base=1) and c['actual']['by_face'] == dict(front=116, back=1)
    assert c['refusals']['face left is not qualified'] == 254 and c['refusals']['face right is not qualified'] == 253
    SL = prod['o']['setting_labels']; lv = SL[SL.label == 'level_qualified']; assert (lv[lv.basis == 'extension'].face_name == 'front').all() and set(lv[lv.basis == 'extension'].generation) == {'acquisition_20260930'}


def test_exact_hash_refusals(tmp_path):
    r = _recipe(); r['prep19']['accepted_extension']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='exact pinned digest'): _run(tmp_path / 'a', r)
    rv = tmp_path / 'reviews/a18'; rv.mkdir(parents=True); f = rv / 'x.json'; a = CO.load_json(CO.WORK / 'reviews/a18/accepted_front_archive_extension.json'); a['scope']['front']['days'].append('2021-08-31'); CO.save_json(f, a)
    r = _recipe(); r['prep19']['accepted_extension'] = dict(path=str(f), sha256=CO.sha(f), reviews_root=str(tmp_path / 'reviews'))   # a different (widened) artifact, even when pinned by its own digest
    with pytest.raises(Q3.ScopeRefused, match='untested day'): _run(tmp_path / 'b', r)


def test_actual_preflight_p3_and_inventory(prod):
    pp, p3, inv = prod['o']['protocol_preflight'], prod['o']['p3_inventory'], prod['o']['inventory']
    assert pp['label_ready_pairs'] == 0 and pp['apple_google']['pairs'] == 516 and pp['apple_google']['apple_end_level'] == 236 and pp['apple_google']['google_end_qualified'] == 0 and pp['evaluable'] is False
    assert all(v['ceiling']['fit_pairs'] == 0 for v in pp['protocols']['actual'].values()) and set(pp['m6_preflight_status'].values()) == {'not_evaluable'}
    assert p3['eligible'] == 0 and p3['label_ready'] == 518 and p3['closure']['against_a14']['newly_exposed_captures'] == 1098
    assert inv['verified_campaigns'] == 0 and inv['evaluation']['with_verified_campaign'] == 0 and inv['diagnostic_roles']['teacher_rows'] == 13 and 'never verified campaigns' in inv['event_hierarchy']


# ------------------------------------------------------------------------------------------------ g2_plan known answers
def test_bounds_sizing_and_prefix_known_answers():
    assert G2.wilson_low(270, 668) == pytest.approx(0.36756, abs=1e-4) and G2.wilson_low(0, 10) == 0.0 and G2.wilson_low(5, 0) == 0.0
    from scipy.stats import binom
    n = G2.views_needed(0.4, 100); assert binom.sf(99, n, 0.4) >= 0.95 and G2.views_needed(0.0, 100) is None and G2.views_needed(0.2, 100) > G2.views_needed(0.4, 100)
    assert G2.poisson_low(0) == 0.0 and G2.poisson_low(10) == pytest.approx(4.795, abs=1e-3)
    O = pd.DataFrame(dict(views_0=[50, 50, 50, 0], views_90=[10, 10, 10, 200], views_180=[0, 0, 0, 0], views_270=[60, 60, 60, 60], capture_pairs=[5, 5, 5, 5]))
    for f in G2.FACES: O[f'cum_views_{int(f)}'] = O[f'views_{int(f)}'].cumsum()
    O['cum_capture_pairs'] = O.capture_pairs.cumsum()
    k, reach, unreach = G2.prefix_for(O, {0.0: 100, 90.0: 30, 180.0: 1, 270.0: 120}); assert (k, reach, unreach) == (3, [0.0, 90.0, 270.0], [180.0])   # face 90 binds at the third group; face 180 unreachable: reported, not waited for
    assert G2.prefix_for(O, {0.0: 100, 90.0: 30, 180.0: None, 270.0: 120}, ta_needed_pairs=16)[0] == 4 and G2.prefix_for(O, {0.0: 100}, ta_needed_pairs=math.inf)[0] == 0


def test_view_provenance_reasons():
    m = lambda **kw: json.dumps(dict(dict(resolve='id_match', pano_id='P', fov_variant='fov90', fov_deg=90.0, crop_version=2), **kw))
    L = pd.DataFrame([dict(observation_id=o, provider_id='P', generation=g, metadata_json=j, archive_path=a, stored_width=w, stored_height=518, payload_size=1) for o, g, j, a, w in (
        ('ok', 'acquisition_20260930', m(), '/x/fov90/t.tar', 518), ('native', 'native_corpus', m(), '/x/fov90/t.tar', 518), ('sub', 'acquisition_20260930', m(resolve='coord_default'), '/x/fov90/t.tar', 518),
        ('pid', 'acquisition_20260930', m(pano_id='Q'), '/x/fov90/t.tar', 518), ('fov', 'acquisition_20260930', m(fov_variant='fov72', fov_deg=72.0), '/x/fov72/t.tar', 518), ('crop', 'acquisition_20260930', m(crop_version=1), '/x/fov90/t.tar', 518),
        ('w', 'acquisition_20260930', m(), '/x/fov90/t.tar', 512), ('bad', 'acquisition_20260930', 'not json', '/x/fov90/t.tar', 518))])
    P = G2.view_provenance(L).set_index('observation_id')
    assert P.provenance_ok.to_dict() == dict(ok=True, native=False, sub=False, pid=False, fov=False, crop=False, w=False, bad=False)
    for k, w in dict(native='producer generation', sub='exact id match', pid='pano id differs', fov='fov90', crop='crop version', w='518', bad='exact id match').items(): assert w in P.provenance_why[k], k


def test_v_prefix_rule_is_predeclared_monotone_capped(prod):
    O = prod['o']['g2v_order']; cap = prod['o']['g2_plan']['phases']['G2_V']['frozen_cap']['groups']; ta = dict(min_pairs_per_face=10, min_pairs=30)
    dev = lambda p, meta=(299, 299), tao=40, cp=295: {**{f: dict(ok=int(round(p * 200)), n=200) for f in G2.FACES}, 'meta': dict(admitted=meta[0], keys=meta[1]), 'ta': {**{f: tao for f in G2.FACES}, 'capture_pairs': cp}}
    hi, mid, lo = G2.v_prefix(O, dev(0.5), cap, ta), G2.v_prefix(O, dev(0.4), cap, ta), G2.v_prefix(O, dev(0.25), cap, ta)
    assert 0 < hi['groups'] <= mid['groups'] <= lo['groups'] <= cap and hi['proceed'] and not lo['unreachable_faces']   # lower development yield -> longer prefix, never beyond the cap
    worse_meta = G2.v_prefix(O, dev(0.4, meta=(250, 299)), cap, ta); assert worse_meta['groups'] >= mid['groups']   # metadata losses lengthen it
    d0 = dev(0.4); d0[0.0] = dict(ok=0, n=200); z = G2.v_prefix(O, d0, cap, ta); assert 0.0 not in z['reachable_faces'] or z['needed_views']['0'] is None
    nota = G2.v_prefix(O, dev(0.4, tao=0), cap, ta); assert nota['groups'] == 0 and not nota['proceed']   # no TA evidence: no validation tranche
    assert G2.v_prefix(O, dev(0.4), 5, ta)['groups'] <= 5


# ------------------------------------------------------------------------------------------------ G2 development keys and entry
def test_g2_development_keys_units_inside_t1b_and_proposed_entry(prod):
    D = prod['o']['g2d_keys']; ref = prod['o']['g2d_refusals']; plan = prod['o']['g2_plan']; e = prod['o']['g2dx_entry']
    assert len(D) == 299 and D.group.nunique() == 32 and len(ref) == 24 and set(ref.why) == {'no provenance-verified producer view'} and D.block_positive.all() and (D.phase == 'G2-D').all()
    assert plan['phases']['G2_D']['keys']['producer_views'] == 686 and plan['phases']['G2_D']['keys']['views_by_face'] == {'0': 95, '90': 183, '180': 138, '270': 270}
    H = EX.History(PRE['root'], PRE['anchors']); H.__enter__()
    try: H.load(); E = {x['name']: x for x in H.entries()}
    finally: H.__exit__()
    t1b = next(x for n, x in E.items() if n.startswith('t1b_front_')); cap = pd.read_parquet(CO.M6 / 'outputs/consumer_bridge/manifest/captures.parquet', columns=['capture', 'm6_component', 'e', 'n'])
    closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, 15.0, CO.M6_MANIFEST[:12]); pos = cap.set_index('capture')
    assert all(closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) <= set(t1b['units']) for c in D.capture) and set(D.capture) <= set(t1b['captures'])
    assert e['mode'] == XD.MODE and e['rule'] == XD.RULE and e['reuses'] == [t1b['name']] and set(e['units']) <= set(t1b['units']) and e['new_pixel_reads'] == 686 and 'not registered' in e['statement']
    H.__enter__()
    try: H.load(); assert XD.check(H, e) == [t1b['name']] and not any(x['name'] == e['name'] for x in H.entries())
    finally: H.__exit__()


def test_g2_validation_order_protection_cap_and_max_keys(prod):
    O, V, plan = prod['o']['g2v_order'], prod['o']['g2v_keys_max'], prod['o']['g2_plan']; p = plan['phases']['G2_V']; cap = p['frozen_cap']
    assert (O.source.iloc[:8] == 'cohort_refreshed').all() and O.requests.iloc[:8].sum() == 0 and (O.source.iloc[8:] == 'fresh_pool').all() and O.order.is_monotonic_increasing and CO.digest(O.group.tolist()) == p['order']['digest']
    G14 = pd.read_parquet(CO.WORK / 'generations/a14/outputs/prep_a14/closure_groups.parquet'); bad = G14.groupby('group')[['quarantined', 'exposed', 'eval_held', 'plan', 'bad_role']].any().any(axis=1)
    t1b = set(G14.group[G14.reserved_role == 't1b']); pool = O[O.source == 'fresh_pool'].group
    assert not pool.isin(set(bad[bad].index)).any() and not pool.isin(t1b).any() and not pool.isin(set(G14.group[G14.reserved_role != ''])).any()   # unexposed, unreserved, allocatable
    co = O[O.source == 'cohort_refreshed'].group; assert set(co) <= set(G14.group[G14.reserved_role == 'p4_google_cohort']) and p['excluded']['cohort_captures_not_refreshed'] == 55
    assert cap['p_floor'] == pytest.approx(G2.wilson_low(227, 1190), abs=1e-4) and cap['reachable_faces'] == [0, 90, 180, 270] and cap['groups'] < len(O)
    assert all(O[f'cum_views_{f}'].iloc[cap['groups'] - 1] >= cap['needed_views_by_face'][str(f)] for f in (0, 90, 180, 270)) and any(O[f'cum_views_{f}'].iloc[cap['groups'] - 2] < cap['needed_views_by_face'][str(f)] for f in (0, 90, 180, 270))   # minimal
    assert len(V) == cap['requests'] == p['keys_max']['n'] and set(V.group) <= set(O.group.iloc[:cap['groups']]) and V.block_positive.all() and not V.refreshed.any() and V.order.is_monotonic_increasing
    rows = {r['scenario']: r for r in p['sizing']}; assert rows['Apple T1b archive front (270 / 668)']['groups'] < cap['groups'] <= rows['pessimistic 0.12']['groups']


def test_caps_cumulative_and_parity(prod):
    plan = prod['o']['g2_plan']; d = plan['phases']['G2_D']['caps']; cum = plan['cumulative']
    assert d['total']['attempts'] == 329 and d['providers']['google']['attempts'] == 329 and d['per_key_attempts'] == 2 and d['total']['decoded_bytes'] == 329 * 32768 + 262144 and d['per_attempt']['decoded_bytes'] == 262144
    p1 = plan['old_ledger']['final']; assert p1['attempts'] == 272 and p1['google_attempts'] == 199 and p1['ledger']['events'] == 807 and p1['state'] == 'final'
    assert cum['spent']['attempts'] == 272 and cum['maximum']['attempts'] == 272 + 329 + plan['phases']['G2_P']['caps']['max_requests'] + plan['phases']['G2_V']['caps_at_max']['total']['attempts']
    P = prod['o']['parity_candidates']; D = prod['o']['g2d_keys']
    assert len(P) == 8 and set(P.capture) <= set(D[D.faces == '0|90|180|270'].capture) and P.stratum.value_counts().to_dict() == dict(early=4, late=4) and plan['phases']['G2_P']['caps']['max_requests'] == 256


def test_status_counts_and_inaccessible_fields(prod):
    s = prod['o']['status_counts']; plan = prod['o']['g2_plan']
    assert s['provider_requests'] == dict(a1_authorization_total=272, google=199, google_cap=200, state='closed (final)') and s['google_faces_qualified'] == 0 and s['setting_level_views'] == 117 and s['verified_campaigns'] == 0
    assert [x['faces'] for x in s['camera_scope']] == [['back', 'front'], ['front']] and s['camera_scope'][1]['artifact_sha256'] == ACCEPTED_SHA
    assert any('campaign' in x for x in plan['inaccessible_source_fields']) and any('executor' in x for x in plan['internal_planning_work']) and 'not a user-permission prerequisite' in plan['tranche']['basis']


# ------------------------------------------------------------------------------------------------ proposed development rule
def test_development_on_exposed_rule_on_scratch_histories(tmp_path):
    H = EX.History(tmp_path / 'h', [tmp_path / 'anchor.json']); H.__enter__()
    try:
        H.initialize(dict(authorization='scratch', statement='test', imports=[]))
        base = dict(schema=EX.SCHEMA, mode='test', reanalysis_of=None, new_pixel_reads=4, closure={})
        A = dict(base, name='A', test_identity='tA', captures=['c1', 'c2'], units=['capture:c1', 'capture:c2', 'component:x:1']); EX.register(H, A)
        dev = dict(base, name='D', test_identity='tD', mode=XD.MODE, role=XD.ROLE, rule=XD.RULE, reuses=['A'], captures=['c1'], units=['capture:c1', 'component:x:1'])
        for bad, w in ((dict(dev, units=dev['units'] + ['component:x:9']), 'not yet exposed'), (dict(dev, captures=['c9']), 'never reserved or read'), (dict(dev, reuses=['Z']), 'must name registered entries'),
                       (dict(dev, mode='test'), 'needs mode'), (dict(dev, role='validation'), 'needs mode'), (dict(dev, reanalysis_of='A'), 'not a reanalysis')):
            with pytest.raises(EX.HistoryRefused, match=w): XD.register(H, bad)
        assert XD.register(H, dev)[1] == 'registered' and XD.register(H, dev)[1] == 'recovered'
        with pytest.raises(EX.HistoryRefused, match='other captures / units'): XD.register(H, dict(dev, units=['capture:c1']))
        V = dict(base, name='V', test_identity='tV', captures=['c1'], units=['capture:c1'])
        with pytest.raises(EX.HistoryRefused, match='exposed by another test'): EX.register(H, V)   # development units stay exposed: no later validation over them
        EX.register(H, dict(base, name='F', test_identity='tF', captures=['c5'], units=['capture:c5']))   # a fresh test elsewhere is unaffected
    finally: H.__exit__()


# ------------------------------------------------------------------------------------------------ the plan-only G2-D base recipe
def test_g2d_base_recipe_is_plan_only_exact_and_unregistered():
    r = CO.load_json(G2D); ps = r['provider_screen']; g = r['g2']; prep = Path(g['keys']['record'])
    assert ps['network'] is False and g['stage'] == 'plan' and ps['authorization']['tranche'] == 'G2' and ps['authorization']['phase'] == 'G2-D' and g['phase'] == 'G2-D'
    pre = CO.WORK / 'generations/a20/records'; assert ps['ledger']['registered_state'] == dict(events=0, head='0' * 64) and (pre / 'provider_ledger/a1_screen_ledger.jsonl').exists()
    assert not (pre / 'provider_ledger' / Path(ps['ledger']['path']).name).exists() and not (pre / 'provider_authorizations' / SB.files(r)[0].name).exists()   # not registered, no ledger: as frozen in a20, before the a21 release
    x = CO.load_json(CO.WORK / 'a21_g2d_execution_record.json')['authorization']   # a21: registered and executed exactly as released (its own binding and ledger)
    assert SB.files(r)[0] == Path(x['binding']['path']) and CO.sha(SB.files(r)[0]) == x['binding']['sha256'] == 'ef1db884996e11d7c0d809ac16d20bf77723c72ada28b1c2041f5360adb0c184' and x['ledger'] == ps['ledger']['path'] and x['ledger_after']['events'] == 895
    rec = CO.load_json(prep)['receipt']; plan = CO.load_json(prep.parent / rec['outputs']['g2_plan']['path']); K = pd.read_parquet(prep.parent / rec['outputs']['g2d_keys']['path']).sort_values('order')
    assert CO.sha(prep) == g['keys']['record_sha256'] and ps['caps'] == plan['phases']['G2_D']['caps'] and g['expected'] == dict(keys=299, digest=CO.digest(('g2d_pano_' + K.provider_id.astype(str)).tolist()))
    assert g['prior_phases'][0]['final_state'] == dict(events=807, head=plan['old_ledger']['final']['ledger']['head']) and CO.sha(g['prior_phases'][0]['recipe']['path']) == g['prior_phases'][0]['recipe']['sha256']
    assert ps['ledger']['path'] != CO.load_json(CO.WORK / 'acquisition_recipe_a17_p4_refresh_execution.json')['provider_screen']['ledger']['path']


# ------------------------------------------------------------------------------------------------ the stage
def test_stage_reuse_tamper_and_no_side_effects(prod, tmp_path):
    r = _recipe(); assert _run(prod['tmp'], r)['receipt'] == prod['rec']['receipt']
    f = prod['sd'] / PA.OUTPUTS['g2_plan']; keep = f.read_bytes(); d = CO.load_json(f); d['status'] = 'RELEASED'; CO.save_json(f, d)
    try:
        with pytest.raises(RuntimeError, match='differs from its receipt'): _run(prod['tmp'], r)
    finally: f.write_bytes(keep)
    r2 = _recipe(); r2['exposure_history']['expected'] = dict(events=8, head='0' * 64)
    with pytest.raises(EX.HistoryRefused, match='not at its pinned state'): _run(tmp_path / 'b', r2)
    r3 = _recipe(); r3['prep19']['authorization_expected'] = dict(r3['prep19']['authorization_expected'], events=1)
    with pytest.raises(RuntimeError, match='authorization ledger is not at its pinned state'): _run(tmp_path / 'c', r3)
    r4 = _recipe(); r4['prep19']['inputs']['prep_a14']['manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='generation manifest differs'): _run(tmp_path / 'd', r4)
    assert _guarded() == prod['before']
