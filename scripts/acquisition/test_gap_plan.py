"""Tests of the a10 gap_plan stage (CPU planning: no pixel, no network, no exposure, no ledger append). A separate process (the stage's import-closure
identity). Synthetic known answers for the rules; the accepted inputs read-only for the refusals and the production invariants (the live exposure
history and both authorization ledgers are opened read-only through their bindings and must be byte-identical after every test); scratch output roots."""
import copy, json, math, shutil, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, gap_plan as GP

RECIPE = CO.WORK / 'acquisition_recipe_a11_gap_plan.json'   # a11: the A10-P1 corrected planning outputs (same pins as a10)
A10 = CO.WORK / 'generations/a10'
FACES = ('back', 'front', 'left', 'right')
PILOTS = ['18325222181718960715_2147486411', '18325222181718961717_2147486411', '4004103172783778623_2147487438', '4004103172783779067_2147487438', 'nEzPKPFj3q61J9AsxHGB3Q']


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)


PRE_T1 = {}   # scratch copy of the frozen pre-T1 (7-event) exposure history (generations/a11/records): the plan's pinned state
PRE_P4 = {}   # scratch copy of the authorization ledger frozen before the released a17 P4 run (generations/a16/records, 490 events): the plan's pinned balance


@pytest.fixture(scope='session', autouse=True)
def pre_p4_ledger(tmp_path_factory):
    """After the released a17 P4 run the live authorization ledger extends the plan's pinned state, so the planning stage correctly refuses there
    (stale balances). The plan's tests read a copy of the ledger frozen in generations/a16 through a scratch binding; the live ledger stays guarded."""
    from acquisition import screen_budget as SB
    d = tmp_path_factory.mktemp('pre_p4'); led = d / 'a1_screen_ledger.jsonl'; shutil.copy2(CO.WORK / 'generations/a16/records/provider_ledger/a1_screen_ledger.jsonl', led); led.chmod(0o644)
    r = CO.load_json(CO.WORK / 'acquisition_recipe_a5_refresh_execution.json'); ps = r['provider_screen']; live = ps['ledger']['path']
    with SB.ScreenLedger(led, caps=ps['caps'], anchor=d / 'tmp_anchor.json') as L0: st = L0.state()
    (d / 'tmp_anchor.json').unlink(missing_ok=True); ps['ledger'] = dict(path=str(led), registered_state=st); SB.register(r, lambda *a: None, d / 'reg')
    PRE_P4.update(path=str(led), state=st, reg=d / 'reg', live=live); real = GP.SB.ledger_for
    def ledger_for(recipe, registry=None):   # this authorization only, for the whole session (module fixtures included); restored afterwards
        if recipe['provider_screen']['ledger']['path'] == PRE_P4['live']:
            recipe = copy.deepcopy(recipe); recipe['provider_screen']['ledger'] = dict(path=PRE_P4['path'], registered_state=PRE_P4['state']); registry = PRE_P4['reg']
        return real(recipe, registry)
    GP.SB.ledger_for = ledger_for
    try: yield
    finally: GP.SB.ledger_for = real


@pytest.fixture(scope='session', autouse=True)
def pre_t1_history(tmp_path_factory):
    """After the released T1 registration (a12) the live history extends the plan's 7-event pin, so the planning stage correctly refuses there (stale
    pool; test_live_history_now_makes_the_plan_stale). The plan's own tests replay against a writable copy of the history frozen in generations/a11."""
    d = tmp_path_factory.mktemp('pre_t1'); src = CO.WORK / 'generations/a11/records'; shutil.copytree(src / 'exposure_history', d / 'exposure_history'); shutil.copy2(src / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in (d / 'exposure_history').rglob('*'): f.chmod(0o755 if f.is_dir() else 0o644)
    (d / 'exposure_history').chmod(0o755); (d / 'external_anchor.json').chmod(0o644)
    PRE_T1.update(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')]); yield


def _recipe():
    r = copy.deepcopy(CO.load_json(RECIPE))
    if PRE_T1: r['exposure_history'] = dict(r['exposure_history'], root=PRE_T1['root'], anchors=PRE_T1['anchors'])
    return r


def _run(tmp, r):
    rp = tmp / 'recipe.json'; CO.save_json(rp, r); return GP.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


def _guarded_files():
    r = _recipe(); out = {}
    for k, v in r['gap_plan']['ledgers'].items():
        rr = CO.load_json(v['recipe']['path']); sec = rr.get('provider_screen') or rr['image_pilot']; out[k] = Path(sec['ledger']['path'])
    for tag, cfg in (('scratch', r['exposure_history']), ('live', CO.load_json(RECIPE)['exposure_history'])):
        h = Path(cfg['root']); out[f'{tag}:chain'] = h / 'chain.jsonl'; out[f'{tag}:anchor'] = h / 'anchor.json'
        for a in cfg['anchors']: out[f'{tag}:ext:{a}'] = Path(a)
    return {k: CO.sha(p) for k, p in out.items()}


@pytest.fixture(scope='module')
def prod(tmp_path_factory):
    before = _guarded_files(); tmp = tmp_path_factory.mktemp('prod'); rec = _run(tmp, _recipe()); sd = tmp / 'out' / GP.STAGE
    o = {k: (pd.read_parquet(sd / v) if v.endswith('.parquet') else CO.load_json(sd / v)) for k, v in GP.OUTPUTS.items()}
    return dict(tmp=tmp, sd=sd, rec=rec, o=o, before=before)


# ------------------------------------------------------------------------------------------------ synthetic known answers
def test_continuity_chains_known_answer():
    t = [5000, 0, 1000, 2000, 9000, 9500]; e = [30, 0, 10, 20, 40, 400]; n = [0] * 6; k = ['d', 'a', 'b', 'c', 'e', 'f']
    ch = GP.continuity_chains(t, e, n, k, max_gap_s=2.0, max_step_m=40.0)
    assert ch == dict(a='a', b='a', c='a', d='d', e='e', f='f')   # 3 s gap splits d; 4 s gap splits e; a 360 m jump splits f


def _row(**kw):
    base = dict(provider='apple', provider_id='1', capture_key='1_2', plan_id='represented:00:1', dist_m=3.0, block='1:1', block_role='train', new_component='nc1', linked_components='', route='apple_2021_rig_campaign_window_rendering_path_unverified',
                observation_conflicts='', follow_up_reasons='', admission_state='admitted_for_image_proposal', in_corpus=False)
    base.update(kw); return base


def test_event_fields_states():
    a = GP.event_fields(_row(timestamp_ms=1.63e12, revision=0.0), chain='1_2')
    assert (a['ev_capture_time_state'], a['ev_capture_time_precision'], a['ev_session_run_state'], a['ev_rig_device_state'], a['ev_revision_state'], a['acquisition_event_verified']) == ('recorded', 'ms', 'inferred', 'inferred', 'recorded', False)
    assert GP.event_fields(_row(timestamp_ms=1.63e12, route='apple_later_camera_unqualified'), chain=None)['ev_rig_device_state'] == 'missing'
    m = GP.event_fields(_row(provider='mapillary', captured_at_ms=1.6e12, sequence='S', creator_id='C', make='GoPro', model='Max', camera_type='spherical'), chain=None)
    assert (m['ev_source_sequence_state'], m['ev_contributor_state'], m['ev_rig_device_state'], m['ev_session_run_state']) == ('recorded', 'recorded', 'recorded', 'missing') and 'not acquisition-run' in m['ev_source_sequence_meaning']
    assert GP.event_fields(_row(provider='google', date=float('nan')), chain=None)['ev_capture_time_state'] == 'missing'
    assert GP.event_fields(_row(provider='google', date='2023-06'), chain=None)['ev_capture_time_precision'] == 'month'
    assert GP.event_fields(_row(provider='flickr', captured_at='2016-08-05 19:54:21', date_granularity=0.0, date_unknown=1), chain=None)['ev_capture_time_state'] == 'missing'
    assert GP.event_fields(_row(timestamp_ms=1.63e12, observation_conflicts='captured_at: 2 values'), chain=None)['ev_capture_time_state'] == 'conflicting'
    for f in GP.event_fields(_row(timestamp_ms=1.63e12), chain=None):
        if f.endswith('_state'): assert GP.event_fields(_row(timestamp_ms=1.63e12), chain=None)[f] in GP.STATES


def test_classify_rules():
    sel = _recipe()['gap_plan']['selection']; c = lambda **kw: GP.classify(_row(**kw), sel, PILOTS)
    assert c(capture_key=PILOTS[0]) == 'exposed_diagnostic_pilot_capture'   # admitted, still never selectable
    assert c(in_corpus=True) == 'existing_corpus_capture'
    assert c() == 'admitted'
    assert c(admission_state='metadata_follow_up', follow_up_reasons='protocol_conflict (x); missing_provider_orientation') == 'protection_blocked'
    assert c(admission_state='metadata_follow_up', follow_up_reasons='already_in_corpus (exact duplicate)') == 'duplicate_of_existing'
    assert c(provider='bing', admission_state='metadata_follow_up', follow_up_reasons='bing_outside_first_pilot') == 'no_permitted_route'
    assert c(provider='flickr', admission_state='metadata_follow_up', follow_up_reasons='missing_recorded_heading') == 'no_camera_route_in_provider_contract'
    assert c(provider='gbif', admission_state='metadata_follow_up', follow_up_reasons='missing_recorded_heading') == 'no_camera_route_in_provider_contract'
    assert c(provider='google', admission_state='metadata_follow_up', follow_up_reasons='missing_provider_orientation') == 'metadata_resolvable'
    assert c(provider='panoramax', admission_state='metadata_follow_up', follow_up_reasons='missing_recorded_heading') == 'metadata_resolvable'
    assert c(admission_state='metadata_follow_up', follow_up_reasons='something_new') == 'unclassified_follow_up'


def test_select_cap_order_and_guard():
    sel = _recipe()['gap_plan']['selection']
    rows = [dict(plan_id='p', capture_key=f'k{i}', selection_class='admitted', route='apple_later_camera_unqualified', camera_recorded_fields=3, capture_time_precision='ms', dist_m=float(i)) for i in range(8)]
    rows += [dict(plan_id='p', capture_key='best', selection_class='admitted', route='apple_2021_rig_campaign_window_rendering_path_unverified', camera_recorded_fields=3, capture_time_precision='ms', dist_m=19.0),
             dict(plan_id='p', capture_key='res', selection_class='metadata_resolvable', route='apple_2021_rig_campaign_window_rendering_path_unverified', camera_recorded_fields=3, capture_time_precision='ms', dist_m=0.0),
             dict(plan_id='p', capture_key='blk', selection_class='protection_blocked', route='apple_2021_rig_campaign_window_rendering_path_unverified', camera_recorded_fields=3, capture_time_precision='ms', dist_m=0.0)]
    P, G = GP.select(pd.DataFrame(rows), sel, PILOTS)
    assert list(G.capture_key) == ['best', 'k0', 'k1', 'k2', 'k3', 'k4'] and list(G['rank']) == [1, 2, 3, 4, 5, 6]   # class first, then route, then distance; at most six
    assert 'blk' not in set(G.capture_key) and 'res' not in set(G.capture_key)
    bad = pd.DataFrame([dict(rows[0], capture_key=PILOTS[0])])
    with pytest.raises(RuntimeError, match='exposed pilot'): GP.select(bad, sel, PILOTS)


# ------------------------------------------------------------------------------------------------ authentication / pin refusals
def test_accepted_stage_refuses_changed_record_or_output(tmp_path):
    pin = _recipe()['gap_plan']['inputs']['settings_plan']; src = Path(pin['record']).parent; d = tmp_path / 'settings_plan'; shutil.copytree(src, d)
    p2 = dict(pin, record=str(d / 'settings_plan.json')); GP.accepted_stage(p2, 'settings_plan')   # an exact copy authenticates
    pq = d / 'settings.parquet'; pq.chmod(0o644); df = pd.read_parquet(pq); df.loc[0, 'role'] = 'reserve'; df.to_parquet(pq)
    with pytest.raises(RuntimeError, match='differs from its receipt'): GP.accepted_stage(p2, 'settings_plan')
    rec = d / 'settings_plan.json'; rec.chmod(0o644); rec.write_text(rec.read_text() + ' ')
    with pytest.raises(RuntimeError, match='not the record frozen'): GP.accepted_stage(p2, 'settings_plan')
    with pytest.raises(RuntimeError, match='generation manifest'): GP.accepted_stage(dict(pin, manifest_sha256='0' * 64), 'settings_plan')
    with pytest.raises(RuntimeError, match='expected'): GP.accepted_stage(dict(pin, stage='native_panel'), 'settings_plan')


def test_history_must_be_exactly_at_pin(tmp_path):
    r = _recipe(); h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); prev = dict(events=len(H.events) - 1, head=H.heads[-2])
    finally: H.__exit__()
    with pytest.raises(EX.HistoryRefused, match='advanced beyond'): GP.history_entries(dict(h, expected=prev))
    with pytest.raises(EX.HistoryRefused): GP.history_entries(dict(h, expected=dict(events=h['expected']['events'], head='f' * 64)))
    r['exposure_history']['expected'] = prev
    with pytest.raises(EX.HistoryRefused): _run(tmp_path, r)
    assert not (tmp_path / 'out' / GP.STAGE / GP.OUTPUTS['summary']).exists()


def test_ledger_pins_refuse(tmp_path):
    r = _recipe(); r['gap_plan']['ledgers']['image']['expected_state'] = dict(events=1, head='0' * 64)
    with pytest.raises(RuntimeError, match='not at the pinned state'): _run(tmp_path / 'a', r)
    r = _recipe(); r['gap_plan']['ledgers']['authorization']['recipe']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='differs from its pin'): _run(tmp_path / 'b', r)
    for s in ('a', 'b'): assert not (tmp_path / s / 'out' / GP.STAGE / GP.OUTPUTS['summary']).exists()


def test_m6_and_images_ledger_pins_refuse(tmp_path):
    r = _recipe(); r['gap_plan']['files']['images_ledger']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='differs from its pinned digest'): _run(tmp_path / 'a', r)
    r = _recipe(); r['d3']['source_manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='d3 recipe not attested'): _run(tmp_path / 'b', r)


# ------------------------------------------------------------------------------------------------ production invariants
def test_selection_invariants(prod):
    G, P, SG = prod['o']['candidate_gaps'], prod['o']['candidate_pool'], prod['o']['setting_gaps']
    assert len(P) == P.capture_key.nunique() + P.duplicated(['capture_key']).sum() and len(P) == 3370
    assert G.groupby('plan_id').size().max() <= 6 and len(G) <= 330
    assert set(G.selection_class) <= {'admitted', 'metadata_resolvable'} and not G.in_corpus.any() and not G.capture_key.isin(PILOTS).any()
    assert not G.provider.isin(['flickr', 'gbif', 'commons', 'bing']).any()
    assert all(list(g['rank']) == list(range(1, len(g) + 1)) for _, g in G.groupby('plan_id'))
    assert set(P.selection_class[P.capture_key.isin(PILOTS)]) == {'exposed_diagnostic_pilot_capture'}
    assert len(SG) == 55 and SG.role.value_counts().to_dict() == dict(represented=25, excluded_settings=25, reserve=5)
    assert (SG.selected_ids == SG.plan_id.map(G.plan_id.value_counts()).fillna(0)).all() and (SG.screen_exhausted == (SG.selected_ids == 0)).all()
    for f in [c for c in G.columns if c.startswith('ev_') and c.endswith('_state')]: assert set(G[f].dropna()) <= set(GP.STATES), f
    assert not G.acquisition_event_verified.any() and (G.ev_session_run_state != 'recorded').all()


def test_t1_membership_is_fresh_whole_group_and_separate(prod):
    r = _recipe(); T, pool = prod['o']['t1_membership'], prod['o']['t1_pool']; m6 = GP.CO.M6 / 'outputs'
    cap = pd.read_parquet(m6 / 'consumer_bridge/manifest/captures.parquet', columns=['capture', 'm6_component', 'e', 'n', 'setting'])
    cl = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, r['gap_plan']['exposure_link_radius_m'], CO.M6_MANIFEST[:12])
    entries, _ = GP.history_entries(r['exposure_history']); ex = set().union(*[set(e['units']) for e in entries])
    S_ = pd.read_parquet(Path(r['gap_plan']['inputs']['settings_plan']['record']).parent / 'settings.parquet'); plan = cap[cap.setting.isin(set(S_.setting))]
    plan_units = set().union(*[cl.units(c, e, n) for c, e, n in plan[['capture', 'e', 'n']].itertuples(index=False)])
    pos = cap.set_index('capture')
    for c in set(T.source_capture_group):
        u = cl.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])); assert not (u & ex) and not (u & plan_units), c
    assert set(T.face.astype(int)) == {0, 2} and set(T.split) <= {'train', 'val'} and T.payload_archive.notna().all()
    panel = pd.read_parquet(Path(r['gap_plan']['inputs']['native_panel']['record']).parent / 'membership.parquet'); assert not T.observation_id.isin(set(panel.observation_id)).any()
    fresh = pool[pool.fresh]; taken = set(T.group)
    for g, gg in fresh[fresh.group.isin(taken)].groupby('group'): assert set(gg.capture) <= set(T.source_capture_group), g   # whole groups
    elig = pd.read_parquet(Path(r['gap_plan']['inputs']['native_panel']['record']).parent / 'candidates_reconciled.parquet'); bf = set(elig.source_capture_group[elig.eligible.astype(bool) & elig.face.isin([0, 2])])
    order = fresh[fresh.capture.isin(bf)].drop_duplicates('group').sort_values('order').group.tolist(); assert set(order[:len(taken)]) == taken   # the seeded-order prefix of groups with a tested-face view
    tr = prod['o']['tranche']['smallest_useful_next_tranche']
    assert tr['requirement_met'] and all(tr['views_by_face'][f] >= tr['required_views_by_face'][f] for f in ('back', 'front'))
    assert tr['membership_digest'] == CO.digest(dict(views=T.observation_id.tolist(), pixels=T.pixel_sha256.tolist(), groups=sorted(set(T.group))))
    assert prod['o']['budgets']['t1_consumption']['provider_requests'] == 0 and prod['o']['budgets']['t1_consumption']['image_downloads'] == 0


def test_camera_and_identity_outputs_consistent(prod):
    cg = prod['o']['camera_gaps']; per = cg['native_2021_domain']['per_face']
    assert per['back']['ta_supported'] and per['front']['ta_supported'] and not any(v['tilt_supported'] for v in per.values())
    assert not any(v['general_rotation_qualified_d3_anchor_rule'] for v in per.values()) and per['back']['tilt_median_criterion_met'] is False
    assert cg['handedness_relative_yaw']['locally_exhausted'] and all(cg['side_face_absolute_azimuth'][f]['locally_exhausted'] for f in ('left', 'right'))
    OI = prod['o']['orientation_identity']; own = OI[OI.resolve == 'metadata']
    assert (own.state.isin(['recorded_identical', 'conflicting_one_raw_unit'])).all() and (OI.state[OI.raw_identical] == 'recorded_identical').all()
    assert (OI[OI.resolve != 'metadata'].state == 'donor_record_not_own (expected difference)').all()
    pr = prod['o']['protocol_gaps']['protocols']
    assert all(v['readiness']['ready'] is False and v['campaign_gate']['verified_independent_eval_campaigns'] == 0 and v['structural_ceiling']['frozen_55_settings']['eval_campaigns']['ceiling_under_current_evidence'] == 0 for v in pr.values())


def test_completed_reuse_tamper_and_determinism(prod, tmp_path):
    r = _recipe(); rec2 = _run(prod['tmp'], r); assert rec2['receipt'] == prod['rec']['receipt']   # authenticated reuse, nothing rewritten
    rec3 = _run(tmp_path, r); assert {k: e['sha256'] for k, e in rec3['receipt']['outputs'].items()} == {k: e['sha256'] for k, e in prod['rec']['receipt']['outputs'].items()}   # deterministic outputs
    f = tmp_path / 'out' / GP.STAGE / GP.OUTPUTS['tranche']; d = CO.load_json(f); d['status'] = 'RELEASED'; CO.save_json(f, d)
    with pytest.raises(RuntimeError, match='differs from its receipt'): _run(tmp_path, r)


def test_no_side_effects_and_closure(prod):
    assert _guarded_files() == prod['before']   # no exposure registered, no ledger event appended
    CO.import_closure(GP.CODE, GP.PACKAGES)
    s = prod['o']['summary']; assert s['exposure_entries'] == [e['name'] for e in GP.history_entries(_recipe()['exposure_history'])[0]]


def test_new_exposure_removes_its_group_from_t1(prod, tmp_path, monkeypatch):
    """Known answer: an exposure entry holding the units of the first T1 group makes that whole group non-fresh in the next plan."""
    T, pool = prod['o']['t1_membership'], prod['o']['t1_pool']; g0 = T.sort_values('order').group.iloc[0]; caps = sorted(set(pool.capture[pool.group == g0]))
    real = GP.history_entries
    def with_extra(cfg):
        es, st = real(cfg); return es + [dict(name='synthetic_entry', units=[f'capture:{c}' for c in caps], captures=caps)], st
    monkeypatch.setattr(GP, 'history_entries', with_extra)
    _run(tmp_path, _recipe()); sd = tmp_path / 'out' / GP.STAGE
    T2 = pd.read_parquet(sd / GP.OUTPUTS['t1_membership']); P2 = pd.read_parquet(sd / GP.OUTPUTS['t1_pool'])
    assert g0 not in set(T2.group) and not P2[P2.group == g0].fresh.any() and P2[P2.capture.isin(caps)].excluded_reasons.str.contains('synthetic_entry').all()


# ------------------------------------------------------------------------------------------------ A10-P1 (a11)
def test_structural_ceiling_known_answer():
    """Untested admissible pairs are granted success, established pairs count, tested non-established pairs keep their outcome; represented evaluation
    counts only at fitted settings; the scope restricts both lists; one item per ordered pair."""
    OP = pd.DataFrame([dict(pair_id='f1', setting=1, qualification='established', context='a', target='b'), dict(pair_id='f2', setting=1, qualification='not_checked', context='b', target='a'),
                       dict(pair_id='f3', setting=2, qualification='geometric_failed', context='c', target='d'), dict(pair_id='f4', setting=5, qualification='not_checked', context='e', target='f'),
                       dict(pair_id='e1', setting=1, qualification='not_checked', context='a', target='t1'), dict(pair_id='e2', setting=2, qualification='not_checked', context='c', target='t2'),
                       dict(pair_id='e3', setting=3, qualification='geometric_only', context='g', target='t3'), dict(pair_id='x1', setting=4, qualification='not_checked', context='h', target='u')])
    prot = dict(represented=dict(fit=['f1', 'f2', 'f3', 'f4'], eval=['e1', 'e2', 'e3']), excluded_settings=dict(fit=['f1', 'f4'], eval=['x1', 'e3']))
    mins = dict(fit_pairs=3, eval_settings=1, eval_campaigns=5, admitted_fit_items=3, admitted_eval_items=1)
    out, rows = GP.structural_ceiling(OP, prot, mins, {1, 2, 3, 4})
    r, x = out['represented'], out['excluded_settings']
    assert r['ceiling'] == dict(fit_pairs=2, fit_settings=1, eval_pairs=1, eval_settings=1, admitted_fit_items=2, admitted_eval_items=1)   # f4 out of scope, f3 failed; e2 at setting 2 has no ceiling fit pair; e3 tested, not established
    assert r['incidence']['fit'] == dict(established=1, geometric_failed=1, not_checked=1) and r['against_descriptive_minimums']['fit_pairs'] == dict(required=3, ceiling=2, ceiling_reaches_minimum=False)
    assert x['ceiling'] == dict(fit_pairs=1, fit_settings=1, eval_pairs=1, eval_settings=1, admitted_fit_items=1, admitted_eval_items=1) and 'eval_campaigns' not in x['against_descriptive_minimums'] and x['eval_campaigns']['ceiling_under_current_evidence'] == 0
    assert GP.structural_ceiling(OP, prot, mins, None)[0]['represented']['ceiling']['fit_pairs'] == 3
    R = pd.DataFrame(rows); e2 = R[(R.protocol == 'represented') & (R.role == 'eval') & (R.setting == 2)].iloc[0]; assert e2.ceiling_pairs == 1 and e2.counted_in_ceiling == 0


def test_a10_p1_claims_withdrawn_and_forecasts_labelled(prod):
    pg_ = {k: v for k, v in prod['o']['protocol_gaps'].items() if k != 'correction'}; assert 'withdrawn' in prod['o']['protocol_gaps']['correction']   # the withdrawal note quotes the withdrawn claim
    txt = json.dumps(dict(protocol_gaps=pg_, **{k: prod['o'][k] for k in ('tranche', 'event_evidence', 'summary')}))
    for bad in ('upper planning bound', 'cannot meet the descriptive minimums', 'descriptive_minimums_reachable_from_plan', 'setting_plan_amendment', 'more images of the same providers cannot add it', 'upper bound: every fresh'): assert bad not in txt, bad
    cg = prod['o']['camera_gaps']; assert cg['handedness_relative_yaw']['locally_exhausted'] == (cg['handedness_relative_yaw']['structural_ceiling'] < cg['handedness_relative_yaw']['required'])
    assert all(v['locally_exhausted'] == (v['structural_ceiling'] < v['required']) for k, v in cg['side_face_absolute_azimuth'].items() if k in FACES)
    for v in prod['o']['protocol_gaps']['protocols'].values():
        assert v['heuristic_forecast']['status'].startswith('UNCERTAIN HEURISTIC ONLY') and 'no setting-plan change is proposed' in v['outside_plan_apple2021_cross_day']['statement']
        c = v['structural_ceiling']['frozen_55_settings']; assert set(c) >= {'incidence', 'ceiling', 'against_descriptive_minimums', 'eval_campaigns', 'prerequisites'}
    PC = prod['o']['pair_classes']; assert 'heuristic_expected_established' in PC and 'expected_established_if_all_checked' not in PC and PC.yield_basis.str.contains('neither an upper nor a lower bound').any()
    CI = prod['o']['ceiling_incidence']; pg = prod['o']['protocol_gaps']['protocols']
    for p in ('represented', 'excluded_settings'):
        c = pg[p]['structural_ceiling']['frozen_55_settings']['ceiling']; assert CI[(CI.protocol == p) & (CI.role == 'fit')].counted_in_ceiling.sum() == c['fit_pairs'] and CI[(CI.protocol == p) & (CI.role == 'eval')].counted_in_ceiling.sum() == c['eval_pairs']
    G = prod['o']['candidate_gaps']; assert (G.existing_partners_within_r_set_m >= 0).all() and ((G.existing_partners_within_r_set_m > 0) == (G.nearest_existing_capture_m <= 5.0)).all()


def test_t1_and_selection_identical_to_frozen_a10(prod):
    """The correction changes no membership: T1, its pool, the candidate pool and the setting table equal the frozen a10 copies byte for byte."""
    man = CO.load_json(A10 / 'source_manifest.json')['files']
    for k in ('t1_membership', 't1_pool', 'candidate_pool', 'setting_gaps', 'orientation_identity'):
        assert CO.sha(prod['sd'] / GP.OUTPUTS[k]) == man[f'outputs/gap_plan/{GP.OUTPUTS[k]}'], k
    assert prod['o']['tranche']['smallest_useful_next_tranche'] == CO.load_json(A10 / 'outputs/gap_plan/tranche_proposal.json')['smallest_useful_next_tranche']


# ------------------------------------------------------------------------------------------------ a12: after the released T1 registration
def test_live_history_now_makes_the_plan_stale():
    """The live history holds the T1 registration beyond the plan's 7-event pin: the planning stage refuses (its fresh pool is stale), by design."""
    live = CO.load_json(RECIPE)['exposure_history']; H = EX.History(live['root'], live['anchors']); H.__enter__()
    try: H.load(); names = [e['name'] for e in H.entries()]; n = len(H.events)
    finally: H.__exit__()
    assert n > live['expected']['events'] and names[live['expected']['events'] - 1].startswith('t1_native_te_')   # T1 first beyond the pin (later: the a17 T1b entry)
    with pytest.raises(EX.HistoryRefused, match='advanced beyond'): GP.history_entries(live)
