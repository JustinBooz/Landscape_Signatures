"""Certification of the G2-DX2 executor and the `development-fresh-v1` exposure rule (a31; Codex a30 review; NOT executed on real pixels).
Synthetic world:
  - a fake producer that reuses through the real shard audit (camera.audit_shards), so resume, quarantine and reproduction are the real rules;
  - a scripted matcher;
  - a scratch exposure history whose T1b-like entry holds the prior panel;
  - a scratch role allocation register holding the development allocation (every provider: one non-Google capture per group).
No corpus pixel, no network.

  * the rule:
      - incomplete / foreign entries refuse;
      - the entry must name the registered allocation by full digest and cover exactly its captures and units;
      - previously exposed units refuse;
      - exact recovery only;
  * preflight: registers nothing, freezes views (provenance), pairs, strata, entry and plan; the validation guard refuses the groups;
  * run:
      - the entry is registered BEFORE the first pixel;
      - the fresh panel selects its generating readings; pooled and strata analyses are secondary and kept apart;
      - attempts are logged;
  * gate refusals, each before registration (release fields, CUDA, base drift, preflight record / outputs, changed views / pairs / strata);
  * completed reuse is read-only and refuses a tampered output or a missing registration;
  * resume:
      - crash in matching resumes without re-production;
      - a corrupt or incomplete feature shard is quarantined and reproduced;
      - a corrupt match chunk refuses;
  * finite resources: attempt cap, wall deadline, phase caps. Changing a cap changes the entry, which then refuses (units already exposed);
  * the checked execution-recipe maker changes only the release fields."""
import copy, json, math, os, shutil, socket, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, exposure_dev_fresh as XF, dev_allocation_v2 as DA, g2_dev as GD, g2_dev2 as M, google_ta as GT

_R20 = CO.load_json(CO.WORK / 'acquisition_recipe_a20_prep.json'); D3 = CO.load_json(Path(_R20['d3']['generation']) / _R20['d3']['recipe'])['camera']
QUIET = lambda *a: None
OTHER_TE = next(r for r in GT.TE_READINGS if r != GT.TE_PREDECLARED)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setattr(CM, 'produce_features', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the real producer was called')))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


@pytest.fixture(scope='module')
def binding(): return CM.feature_binding()


def _meta(**kw): return json.dumps(dict(dict(resolve='id_match', pano_id='P', fov_variant='fov90', fov_deg=90.0, crop_version=2), **kw))


def _captures(prefix, groups, n, e0, n0, rng, tilt_deg, caps, views, ledger, rec, grp):
    for g in range(groups):
        for i in range(n):
            c = f'{prefix}{g}_{i:02d}'; pid = f'PANO{prefix}{g}{i:02d}xxxxxxxxxxxxxx'[:22]; caps.append(dict(capture=c, e=e0 + 4.0 * i, n=n0 + 500.0 * g, m6_component=f'k{prefix}{g}_{i}')); grp[c] = f'{prefix.upper()}{g}'
            rec[c] = dict(provider_id=pid, heading_deg=float(rng.uniform(0, 360)), pitch_rad=math.radians(float(rng.uniform(-tilt_deg, tilt_deg))), roll_rad=math.radians(float(rng.uniform(-tilt_deg, tilt_deg))), source_record_sha256=CO.digest(c), image_sizes=[[1024, 512]], tile_size=[512, 512])
            for v in GD.FACE_OF_VIEW:
                o = f'{c}_{v}'; views.append(dict(observation_id=o, source_capture_group=c, provider='google', provider_view=v))
                ledger.append(dict(observation_id=o, provider_id=pid, generation='acquisition_20260930', metadata_json=_meta(pano_id=pid), archive_path='/x/fov90/t.tar', stored_width=518, stored_height=518, payload_archive='a.tar', payload_offset=0, payload_size=100, pixel_sha256=CO.digest(o), jpeg_sha256=CO.digest('j' + o)))
        o = f'{prefix}{g}_00_native'; views.append(dict(observation_id=o, source_capture_group=f'{prefix}{g}_00', provider='google', provider_view='0_180.img1'))   # provenance-refused
        ledger.append(dict(observation_id=o, provider_id='x', generation='native_corpus', metadata_json=_meta(), archive_path='/x/fov90/t.tar', stored_width=518, stored_height=518, payload_archive='a.tar', payload_offset=0, payload_size=100, pixel_sha256='0', jpeg_sha256='0'))


def _tilt_truth(V, rec, reading, noise=0.2, seed=1):
    rng = np.random.default_rng(seed); out = {}
    for r in V.itertuples(index=False):
        m = rec[r.capture]; p, q = GT.face_tilt(m['heading_deg'], m['pitch_rad'], m['roll_rad'], r.face_deg, reading); out[r.observation_id] = (p + rng.normal(0, noise), q + rng.normal(0, noise))
    return out


def _pool(P, V, rec, reading, calls=None, crash_after=None):
    """Scripted matches: each endpoint's camera looks at GT.predicted(heading, face, reading)."""
    Pi = P.set_index(['view_a', 'view_b']); az = {r.observation_id: float(GT.predicted(rec[r.capture]['heading_deg'], r.face_deg, reading)) for r in V.itertuples(index=False)}
    def pool(items, feats):
        if calls is not None:
            calls.append(len(items))
            if crash_after is not None and len(calls) > crash_after: raise RuntimeError('simulated crash in matching')
        out = []
        for a, b, _, _ in items:
            phi = float(Pi.loc[(a, b)].phi_ab_deg); ta = math.radians(phi - az[a]); tb = math.radians(phi + 180.0 - az[b])
            out.append(dict(n_ratio=100, n_inl=60, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, t_ret_x=np.nan, t_ret_y=np.nan, t_ret_z=np.nan, cx=math.sin(ta), cy=0.0, cz=math.cos(ta), cbx=math.sin(tb), cby=0.0, cbz=math.cos(tb), scale_ratio=1.0, ok=True, reason='',
                            raw_n_inl=60, raw_ok=True, raw_unique_target=60, raw_max_target_reuse=1, eff_version='effective-support-v1', eff_tentative=60, cells_a=9, cells_b=9, extent_a_px=200.0, extent_b_px=200.0))
        return out
    return pool


def _world(tmp, binding, n=10, groups=2, prior_groups=3, tilt_deg=4.0, seed=0, prior_te=GT.TE_PREDECLARED, caps=None, strata=(1.0, 2.0)):
    rng = np.random.default_rng(seed); tmp.mkdir(parents=True, exist_ok=True); arch = tmp / 'images'; arch.mkdir(exist_ok=True); (arch / 'a.tar').write_bytes(b'\0' * 4096)
    caps_rows, views, ledger, rec, grp = [], [], [], {}, {}; _captures('c', groups, n, 2600000.0, 1200000.0, rng, tilt_deg, caps_rows, views, ledger, rec, grp)
    pcaps, pviews, pledger, prec, pgrp = [], [], [], {}, {}; _captures('p', prior_groups, n, 2700000.0, 1300000.0, rng, tilt_deg, pcaps, pviews, pledger, prec, pgrp)
    others = [dict(capture=f'a{g}_apple', e=2600002.0, n=1200001.0 + 500.0 * g, m6_component=f'ka{g}') for g in range(groups)]   # every provider: one non-Google capture per group
    C = pd.DataFrame(caps_rows + others + pcaps); pos = C.set_index('capture'); closure = EX.Closure(C.capture, C.m6_component, C.e, C.n, 15.0, 'synthetic')
    ggrp = dict(grp, **{o['capture']: f'C{g}' for g, o in enumerate(others)}); units = lambda cs: sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in cs]))
    V, Pp = GD.membership(rec, None, pd.DataFrame(views), pd.DataFrame(ledger), grp, pos); PV, PP = GD.membership(prec, None, pd.DataFrame(pviews), pd.DataFrame(pledger), pgrp, pos)
    est = _tilt_truth(PV, prec, prior_te, seed=7); PT = pd.DataFrame([dict(observation_id=r.observation_id, capture=r.capture, face_deg=r.face_deg, est_ok=True, est_pitch=est[r.observation_id][0], est_roll=est[r.observation_id][1]) for r in PV.itertuples(index=False)])
    pres = _pool(PP, PV, prec, GT.PREDECLARED)([(a, b, 90.0, 90.0) for a, b in zip(PP.view_a, PP.view_b)], {}); PM = pd.concat([PP.reset_index(drop=True), pd.DataFrame(pres)], axis=1)
    H = EX.History(tmp / 'h', [tmp / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='g2dx2 test', imports=[]))
    EX.register(H, dict(schema=EX.SCHEMA, name='t1b_front_synthetic', test_identity='t1b', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=sorted(prec), units=units(prec), closure={})); st = H.state(); H.__exit__()
    acfg = dict(root=str(tmp / 'alloc'), anchors=[str(tmp / 'alloc_anchor.json')], expected=dict(events=0, head=EX.GENESIS)); R = DA.open_register(acfg, dict(authorization='scratch', statement='synthetic register'))
    acap = sorted(set(rec) | {o['capture'] for o in others}); ent = DA.make_entry('development', 'G2-D2', sorted(set(grp.values())), acap, units(acap), [1, 2], {}, dict(keys_digest='0' * 64), dict(link_radius_m=15.0))
    al, _ = DA.register(R, ent); astate = R.state(); R.__exit__(); _, _, aents = DA.peek(dict(acfg, expected=astate))
    g = dict(stage='preflight', pixels_released=False, workers=2, match_workers=2, match_chunk=7, lock_timeout_s=5.0, exposure_link_radius_m=15.0, pair_min_m=2.0, pair_max_m=15.0, tilt_strata_deg=list(strata),
             te_selection=dict(rule='reading-selection-v2', margin_deg=1.0, max_median_deg=1.0), ta_selection=dict(rule='reading-selection-v2', margin_deg=10.0),
             resources=dict(bulk_root=str(tmp), min_free_gib=0, forecast_bytes=0, ram_gate=dict(need_gib=8), cost=dict(producer_seconds_per_view=0.0245, match_seconds_per_pair_max=0.1604, producer_peak_rss_gib=0.19, match_peak_rss_gib_per_worker=0.22, driver_rss_gib=0.2, basis='a15 cost evidence'),
                            caps=dict(dict(cpu_seconds=600.0, wall_seconds=300.0, storage_bytes=2 ** 30, max_attempts=3), **(caps or {}))))
    recipe = dict(schema='synthetic', g2dx2=g, exposure_history=dict(root=str(tmp / 'h'), anchors=[str(tmp / 'anchor.json')], expected=st))
    items = GD.items_of(V, arch); T = V.assign(archive_path=str(arch / 'a.tar'), source_capture_group=V.capture); L = pd.DataFrame(ledger)
    VP = M.provenance(V, L, rec, {o: 'b0' for o in V.observation_id}, {o: 'train' for o in V.observation_id})
    return dict(recipe=recipe, g=g, rec=rec, K=None, V=V, VP=VP, T=T, P=Pp, S=M.strata_table(rec, grp, g['tilt_strata_deg']), groups=grp, closure=closure, pos=pos, thr=D3, meta_items=[dict(group=grp[c], admitted=True) for c in rec],
                allocation=al, allocation_state=astate, allocations=aents, alloc_cfg=dict(acfg, expected=astate), ident=dict(g2d2=dict(run='0' * 64), prep_a14={}, m6={}, prior_g2dx={}), prior=dict(rec=prec, T=PT, M=PM, ident={}),
                items=items, binding=binding, summary=M.membership_summary(V, Pp, items), workers=2, match_workers=2, match_chunk=7, history=recipe['exposure_history'], lock_timeout_s=5.0, other_captures=[o['capture'] for o in others])


def _producer(ctx, est, calls, sleep_first=0.0):
    """Reuses through the real shard audit; asserts the fresh development entry is already registered when the first pixel would be read."""
    b = ctx['binding']; root = Path(ctx['history']['root'])
    def prod(items, folder, workers, log):
        names = [json.loads(l).get('name', '') for l in (root / 'chain.jsonl').read_text().splitlines()]; assert any(n.startswith('g2dx2_devf_') for n in names), 'producer ran before registration'
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); want = {it['key']: CM.item_identity(it) for it in items}; have, audit = CM.audit_shards(folder, set(want), want, b, QUIET)
        todo = [k for k in want if k not in have]; calls.append(len(todo))
        if sleep_first and len(calls) == 1: time.sleep(sleep_first)
        if todo:
            ex = sorted(int(f.stem.split('_')[1]) for f in folder.glob('features_*.npz')); name = f'features_{(ex[-1] + 1) if ex else 0:03d}.npz'; n = len(todo)
            arr = dict(keys=np.array(todo, dtype=str), ok=np.ones(n, bool), errors=np.array([''] * n, dtype=str), offsets=np.zeros(n + 1, np.int64), kp=np.zeros((0, 2), np.float32), desc=np.zeros((0, 128), np.uint8), size=np.zeros(0, np.float32),
                       tilt_ok=np.ones(n, bool), est_pitch=np.array([est[k][0] for k in todo]), est_roll=np.array([est[k][1] for k in todo]), n_inl=np.full(n, 30), sd_pitch=np.full(n, 0.1), sd_roll=np.full(n, 0.1), rec_pitch=np.zeros(n), rec_roll=np.zeros(n), tilt_why=np.array([''] * n, dtype=str),
                       runtime=np.array(json.dumps(b['runtime'])), item_sha=np.array([want[k] for k in todo], dtype=str))
            np.savez(folder / name, **arr)
            (folder / name).with_suffix('.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard=name, sha256=CO.sha(folder / name), binding=b, producer_sha256=b['code']['scripts/encounter_data/feature_produce.py'], runtime=b['runtime'], keys=todo, items={k: want[k] for k in todo})))
        return {}, dict(produced=len(todo), reused=len(want) - len(todo), audit={k: len(v) if isinstance(v, list) else v for k, v in audit.items()}, runtime=b['runtime'], binding=b)
    return prod


def _flow(tmp, ctx, te=GT.TE_PREDECLARED, ta=GT.PREDECLARED, calls=None, mcalls=None, crash_after=None, sleep_first=0.0):
    calls = [] if calls is None else calls; mcalls = [] if mcalls is None and crash_after is not None else mcalls; ctx['producer'] = _producer(ctx, _tilt_truth(ctx['V'], ctx['rec'], te), calls, sleep_first); ctx['pool_factory'] = _pool(ctx['P'], ctx['V'], ctx['rec'], ta, mcalls, crash_after)
    base = copy.deepcopy(ctx['recipe']); bp = tmp / 'base.json'; CO.save_json(bp, base); over = lambda r: dict(ctx, recipe=r, g=r['g2dx2'])
    pre = M.run(base, CO.sha(bp), tmp / 'out', log=QUIET, context_override=over); pr = tmp / 'out' / M.S_PRE.name / f'{M.S_PRE.name}.json'
    ex = copy.deepcopy(base); ex['g2dx2'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(pr), sha256=CO.sha(pr))); ep = tmp / 'exec.json'; CO.save_json(ep, ex)
    return pre, ex, ep, over


def _go(tmp, ex, ep, over): return M.run(ex, CO.sha(ep), tmp / 'out', log=QUIET, context_override=over)


def _hstate(ctx):
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try: H.load(); return H.state(), [e['name'] for e in H.entries()]
    finally: H.__exit__()


def _loaded(ctx):
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); return H


# ------------------------------------------------------------------------------------------------ the rule
def test_fresh_rule_validation_refusals(tmp_path, binding):
    ctx = _world(tmp_path, binding); e = M.dev_entry(ctx, ctx['recipe']); assert XF.validate(e) is e
    bad = [('lacks', lambda x: x.pop('allocation')), ('undeclared', lambda x: x.update(reuses=['t1b'])), ('mode', lambda x: x.update(mode='fresh')), ('reanalysis', lambda x: x.update(reanalysis_of='x')),
           ('sorted list', lambda x: x.update(units=list(reversed(x['units'])))), ('sorted list', lambda x: x.update(captures=[])), ('sha256', lambda x: x.update(recipe_sha256='abc')), ('allocation binding', lambda x: x['allocation'].pop('full_digest')),
           ('non-negative', lambda x: x.update(new_pixel_reads=True))]
    for msg, f in bad:
        x = copy.deepcopy(e); f(x)
        with pytest.raises(EX.HistoryRefused, match=msg): XF.validate(x)


def test_fresh_rule_binds_the_allocation_and_refuses_exposed_units(tmp_path, binding):
    ctx = _world(tmp_path, binding); e = M.dev_entry(ctx, ctx['recipe']); A = ctx['allocations']
    assert e['captures'] == ctx['allocation']['captures'] and set(ctx['other_captures']) <= set(e['captures']) and e['units'] == ctx['allocation']['units'] and e['new_pixel_reads'] == 80   # every provider, whole groups
    H = _loaded(ctx)
    try:
        assert XF.check(H, e, A)['name'] == ctx['allocation']['name']
        for msg, f in [('not registered with exactly', lambda x: x['allocation'].update(full_digest='0' * 64)), ('not registered with exactly', lambda x: x['allocation'].update(name='other')),
                       ('not exactly the allocation', lambda x: x.update(captures=x['captures'][1:])), ('not exactly the allocation', lambda x: x.update(units=x['units'][1:]))]:
            x = copy.deepcopy(e); f(x)
            with pytest.raises(EX.HistoryRefused, match=msg): XF.check(H, x, A)
    finally: H.__exit__()
    al2 = dict(copy.deepcopy(ctx['allocation']), role='validation'); x = copy.deepcopy(e); x['allocation']['full_digest'] = DA.full_digest(al2)
    H = _loaded(ctx)
    try:
        with pytest.raises(EX.HistoryRefused, match='not development'): XF.check(H, x, [al2])
        EX.register(H, dict(schema=EX.SCHEMA, name='other_dev', test_identity='o' * 64, mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=[e['captures'][0]], units=[e['units'][0]], closure={}))
        with pytest.raises(EX.HistoryRefused, match='exposed by another test'): XF.check(H, e, A)   # a fresh claim never re-reads exposed units
    finally: H.__exit__()


def test_fresh_rule_exact_recovery_only(tmp_path, binding):
    ctx = _world(tmp_path, binding); e = M.dev_entry(ctx, ctx['recipe']); A = ctx['allocations']; H = _loaded(ctx)
    try:
        with pytest.raises(EX.HistoryRefused, match='no exact registration'): XF.exact_registration(H, e)
        assert XF.register(H, e, A)[1] == 'registered' and XF.register(H, copy.deepcopy(e), A)[1] == 'recovered' and XF.exact_registration(H, e)['name'] == e['name']
        x = copy.deepcopy(e); x['new_pixel_reads'] = 79
        with pytest.raises(EX.HistoryRefused, match=r'another identity \(differs in \[.new_pixel_reads.\]\)'): XF.register(H, x, A)
        y = copy.deepcopy(e); y['test_identity'] = 'f' * 64
        with pytest.raises(EX.HistoryRefused, match='registered for another test'): XF.register(H, y, A)
    finally: H.__exit__()


def test_entry_identity_binds_recipe_not_release_fields(tmp_path, binding):
    ctx = _world(tmp_path, binding); e = M.dev_entry(ctx, ctx['recipe'])
    r2 = copy.deepcopy(ctx['recipe']); r2['g2dx2']['tilt_strata_deg'] = [1.5]; e2 = M.dev_entry(ctx, r2); assert e2['test_identity'] != e['test_identity'] and e2['recipe_sha256'] != e['recipe_sha256']
    r3 = copy.deepcopy(ctx['recipe']); r3['g2dx2'].update(stage='run', pixels_released=True, reviewed_base={}, preflight_record={}); assert M.dev_entry(ctx, r3) == e


def test_allocation_of_is_read_only_and_exact(tmp_path, binding):
    ctx = _world(tmp_path, binding); cfg = dict(register=ctx['alloc_cfg'], identity=ctx['allocation']['identity'], full_digest=DA.full_digest(ctx['allocation']))
    before = sorted(p.name for p in tmp_path.iterdir()); al, s, ents = M.allocation_of(cfg); assert al == ctx['allocation'] and sorted(p.name for p in tmp_path.iterdir()) == before
    for k, v in (('full_digest', '0' * 64), ('identity', '0' * 64)):
        with pytest.raises(M.Refused, match='not registered with exactly'): M.allocation_of(dict(cfg, **{k: v}))
    with pytest.raises(M.Refused, match='absent .* not at its pinned state'): M.allocation_of(dict(cfg, register=dict(ctx['alloc_cfg'], root=str(tmp_path / 'absent'), anchors=[str(tmp_path / 'absent_anchor.json')])))
    assert not (tmp_path / 'absent').exists() and not (tmp_path / 'absent_anchor.json').exists()   # never created
    with pytest.raises(DA.AllocationRefused, match='missing'): M.allocation_of(dict(cfg, register=dict(ctx['alloc_cfg'], root=str(tmp_path / 'absent'))))   # an anchor without its chain refuses


# ------------------------------------------------------------------------------------------------ preflight
def test_preflight_freezes_and_registers_nothing(tmp_path, binding):
    ctx = _world(tmp_path, binding); h0 = _hstate(ctx); pre, ex, ep, over = _flow(tmp_path, ctx); sd = tmp_path / 'out' / M.S_PRE.name
    p = CO.load_json(sd / 'preflight.json'); assert p['passed'] and p['views'] == 80 and p['entry']['captures'] == len(ctx['allocation']['captures']) and p['entry']['previously_exposed_units'] == 0 and p['validation_guard'].startswith('refused')
    assert _hstate(ctx) == h0   # nothing registered
    VP = pd.read_parquet(sd / 'items.parquet'); assert {'fov_deg', 'crop_version', 'pixel_sha256', 'jpeg_sha256', 'heading_deg', 'pitch_rad', 'roll_rad', 'source_record_sha256', 'face_deg', 'provider_view', 'block', 'split'} <= set(VP.columns) and (VP.fov_deg == 90.0).all()
    S = pd.read_parquet(sd / 'strata.parquet'); assert len(S) == 20 and set(p['strata']['frozen']) == {'1.0', '2.0'} and all(v['ge']['captures'] + v['lt']['captures'] == 20 for v in p['strata']['frozen'].values())
    assert CO.load_json(sd / 'plan.json')['total_bound'] == dict(cpu_seconds=1800.0, wall_seconds=900.0, storage_bytes=2 ** 30)
    again = M.run(copy.deepcopy(ctx['recipe']), CO.sha(tmp_path / 'base.json'), tmp_path / 'out', log=QUIET, context_override=over); assert again == pre   # authenticated reuse
    with pytest.raises(RuntimeError, match='another recipe'): M.run(copy.deepcopy(ctx['recipe']), '0' * 64, tmp_path / 'out', log=QUIET, context_override=over)


def test_preflight_refuses_moved_history_and_exposed_allocation(tmp_path, binding):
    ctx = _world(tmp_path, binding); H = _loaded(ctx)
    try: EX.register(H, dict(schema=EX.SCHEMA, name='later', test_identity='l' * 64, mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['zz'], units=['capture:zz'], closure={}))
    finally: H.__exit__()
    base = copy.deepcopy(ctx['recipe']); over = lambda r: dict(ctx, recipe=r, g=r['g2dx2'])
    with pytest.raises(EX.HistoryRefused, match='not at its pinned state'): M.run(base, '2' * 64, tmp_path / 'out', log=QUIET, context_override=over)
    ctx2 = _world(tmp_path / 'w2', binding); H = _loaded(ctx2); u = ctx2['allocation']['units'][0]
    try: EX.register(H, dict(schema=EX.SCHEMA, name='overlap', test_identity='v' * 64, mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['zz'], units=[u], closure={})); st = H.state()
    finally: H.__exit__()
    r = copy.deepcopy(ctx2['recipe']); r['exposure_history']['expected'] = st; ctx2['history'] = r['exposure_history']; over2 = lambda q: dict(ctx2, recipe=q, g=q['g2dx2'])
    with pytest.raises(EX.HistoryRefused, match='exposed by another test'): M.run(r, '1' * 64, tmp_path / 'w2' / 'out', log=QUIET, context_override=over2)
    assert not (tmp_path / 'w2' / 'out' / M.S_PRE.name / 'preflight.json').exists()


# ------------------------------------------------------------------------------------------------ run known answers
def test_run_registers_first_and_the_fresh_panel_decides(tmp_path, binding):
    ctx = _world(tmp_path, binding, prior_te=OTHER_TE); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls); _go(tmp_path, ex, ep, over); sd = tmp_path / 'out' / M.S_RUN.name
    res = CO.load_json(sd / 'results.json'); dg = CO.load_json(sd / 'diagnostics.json'); xp = CO.load_json(sd / 'exposure.json')
    assert calls == [80] and res['verified'] == 80 and res['te']['selected'] == GT.TE_PREDECLARED and res['ta']['selected'] == GT.PREDECLARED and xp['registration'] == 'registered' and xp['rule'] == XF.RULE
    assert dg['pooled']['prior_views'] == 120 and dg['pooled']['te']['selected'] != GT.TE_PREDECLARED and 'diagnostic only' in dg['pooled']['role']   # the pooled panel differs; the decision is the fresh panel alone
    Tt = pd.read_parquet(sd / 'tilt.parquet'); assert all(v['ge']['views'] + v['lt']['views'] == len(Tt) for v in dg['strata'].values())
    a = M.attempts(sd); assert [x['event'] for x in a] == ['start', 'end'] and a[1]['status'] == 'completed'
    st, names = _hstate(ctx); assert names[-1] == xp['name'] and st['events'] == ctx['history']['expected']['events'] + 1


def test_gate_refusals_before_registration(tmp_path, binding):
    ctx = _world(tmp_path, binding); pre, ex, ep, over = _flow(tmp_path, ctx); h0 = _hstate(ctx)
    def go(x, o=over, env=None):
        p = tmp_path / 'x.json'; CO.save_json(p, x)
        if env is not None: os.environ['CUDA_VISIBLE_DEVICES'] = env
        try: return M.run(x, CO.sha(p), tmp_path / 'out', log=QUIET, context_override=o)
        finally: os.environ['CUDA_VISIBLE_DEVICES'] = ''
    cases = [('not released', lambda x: x['g2dx2'].update(pixels_released=False), None, over), ('CPU-only', lambda x: None, '0', over), ('beyond the release fields', lambda x: x['g2dx2'].update(workers=3), None, over),
             ('preflight record is missing', lambda x: x['g2dx2']['preflight_record'].update(sha256='0' * 64), None, over), ('reviewed base recipe is missing', lambda x: x['g2dx2']['reviewed_base'].update(sha256='0' * 64), None, over),
             ('other inputs', lambda x: None, None, lambda r: dict(ctx, recipe=r, g=r['g2dx2'], VP=ctx['VP'].assign(crop_version=3))), ('other inputs', lambda x: None, None, lambda r: dict(ctx, recipe=r, g=r['g2dx2'], P=ctx['P'].iloc[1:])),
             ('other inputs', lambda x: None, None, lambda r: dict(ctx, recipe=r, g=r['g2dx2'], S=ctx['S'].assign(recorded_tilt_deg=0.0)))]
    for msg, f, env, o in cases:
        x = copy.deepcopy(ex); f(x)
        with pytest.raises(RuntimeError, match=msg): go(x, o, env)
        assert _hstate(ctx) == h0, msg
    pf = tmp_path / 'out' / M.S_PRE.name / 'entry.json'; keep = pf.read_bytes(); pf.write_bytes(keep + b' ')
    with pytest.raises(RuntimeError, match='preflight output entry'): go(copy.deepcopy(ex))
    pf.write_bytes(keep); assert _hstate(ctx) == h0


def test_completed_reuse_is_read_only_and_refuses_tamper(tmp_path, binding):
    ctx = _world(tmp_path, binding); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls); h_before = copy.deepcopy(_hstate(ctx)); snap = tmp_path / 'snap'; shutil.copytree(tmp_path / 'h', snap / 'h'); shutil.copy(tmp_path / 'anchor.json', snap / 'anchor.json')
    r1 = _go(tmp_path, ex, ep, over); h1 = _hstate(ctx); r2 = _go(tmp_path, ex, ep, over); assert r2 == r1 and calls == [80] and _hstate(ctx) == h1 and len(M.attempts(tmp_path / 'out' / M.S_RUN.name)) == 2
    f = tmp_path / 'out' / M.S_RUN.name / 'results.json'; keep = f.read_bytes(); f.write_bytes(keep.replace(b'"verified": 80', b'"verified": 81'))
    with pytest.raises(RuntimeError, match='missing or differs from its receipt'): _go(tmp_path, ex, ep, over)
    f.write_bytes(keep); shutil.rmtree(tmp_path / 'h'); shutil.copytree(snap / 'h', tmp_path / 'h'); shutil.copy(snap / 'anchor.json', tmp_path / 'anchor.json')   # the history without the registration
    with pytest.raises(EX.HistoryRefused, match='no exact registration'): _go(tmp_path, ex, ep, over)
    assert _hstate(ctx) == h_before   # reuse never registers


# ------------------------------------------------------------------------------------------------ resume, cache, resources
def test_crash_in_matching_resumes_without_reproduction(tmp_path, binding):
    ctx = _world(tmp_path, binding); calls, mcalls = [], []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls, mcalls=mcalls, crash_after=1)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    ctx['pool_factory'] = _pool(ctx['P'], ctx['V'], ctx['rec'], GT.PREDECLARED, mcalls); _go(tmp_path, ex, ep, over)
    sd = tmp_path / 'out' / M.S_RUN.name; a = M.attempts(sd); assert calls == [80, 0] and [x.get('status') for x in a if x['event'] == 'end'][0].startswith('RuntimeError') and a[-1]['status'] == 'completed'
    assert CO.load_json(sd / 'exposure.json')['registration'] == 'recovered' and sum(mcalls) == len(ctx['P']) + 7   # the chunk written before the crash is reused


@pytest.mark.parametrize('damage', ['corrupt', 'incomplete'])
def test_damaged_feature_shard_is_quarantined_and_reproduced(tmp_path, binding, damage):
    ctx = _world(tmp_path, binding); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls, crash_after=0)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    fd = tmp_path / 'out' / M.S_RUN.name / 'features'; f = fd / 'features_000.npz'
    if damage == 'corrupt': f.write_bytes(f.read_bytes()[:-8] + b'\0' * 8)
    else: f.with_suffix('.json').unlink()
    ctx['pool_factory'] = _pool(ctx['P'], ctx['V'], ctx['rec'], GT.PREDECLARED); _go(tmp_path, ex, ep, over)
    assert calls == [80, 80] and list((fd / 'features_quarantined').rglob('features_000.npz')) and CO.load_json(tmp_path / 'out' / M.S_RUN.name / 'results.json')['verified'] == 80


def test_corrupt_match_chunk_refuses(tmp_path, binding):
    ctx = _world(tmp_path, binding); pre, ex, ep, over = _flow(tmp_path, ctx, mcalls=[], crash_after=1)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    c = tmp_path / 'out' / M.S_RUN.name / 'matches_chunks' / 'chunk_0000.parquet'; c.write_bytes(c.read_bytes() + b'\0')
    with pytest.raises(RuntimeError, match='differs from its binding digest'): _go(tmp_path, ex, ep, over)


def test_attempt_cap_refuses_a_further_attempt(tmp_path, binding):
    ctx = _world(tmp_path, binding, caps=dict(max_attempts=1)); pre, ex, ep, over = _flow(tmp_path, ctx, mcalls=[], crash_after=0)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    with pytest.raises(M.CapReached, match='1 attempts already made'): _go(tmp_path, ex, ep, over)
    assert len(M.attempts(tmp_path / 'out' / M.S_RUN.name)) == 2


def test_wall_deadline_stops_and_the_same_recipe_resumes(tmp_path, binding):
    ctx = _world(tmp_path, binding, caps=dict(wall_seconds=2.0)); ctx['g']['resources']['cost'].update(producer_seconds_per_view=0.001, match_seconds_per_pair_max=0.001); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls, sleep_first=5.0)
    t0 = time.time()
    with pytest.raises(M.CapReached, match='wall deadline'): _go(tmp_path, ex, ep, over)
    assert time.time() - t0 < 4.5; _go(tmp_path, ex, ep, over); a = M.attempts(tmp_path / 'out' / M.S_RUN.name); assert a[1]['status'].startswith('CapReached') and a[-1]['status'] == 'completed'


def test_phase_cap_stops_and_a_changed_cap_cannot_reclaim_the_units(tmp_path, binding):
    ctx = _world(tmp_path, binding, caps=dict(storage_bytes=1)); pre, ex, ep, over = _flow(tmp_path, ctx)
    with pytest.raises(M.CapReached, match=r"after production: \['storage_bytes'\]"): _go(tmp_path, ex, ep, over)
    ctx2 = dict(ctx); r = copy.deepcopy(ctx['recipe']); r['g2dx2']['resources']['caps']['storage_bytes'] = 2 ** 30; r['exposure_history']['expected'] = _hstate(ctx)[0]; ctx2['recipe'] = r; ctx2['history'] = r['exposure_history']
    with pytest.raises(EX.HistoryRefused, match='exposed by another test'): _flow(tmp_path / 'b', ctx2)   # the stopped entry holds the units; a re-planned recipe needs review


def test_execution_recipe_maker_changes_only_release_fields(tmp_path, binding):
    ctx = _world(tmp_path, binding); pre, ex, ep, over = _flow(tmp_path, ctx); o = tmp_path / 'made.json'; mk = Path(__file__).with_name('make_g2_dev_parity_execution_recipe.py')
    p = subprocess.run([sys.executable, str(mk), '--executor', 'g2dx2', '--stage', 'run', '--base', str(tmp_path / 'base.json'), '--record', str(tmp_path / 'out' / M.S_PRE.name / f'{M.S_PRE.name}.json'), '--out', str(o)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    made = CO.load_json(o); assert M.recipe_core(made) == M.recipe_core(CO.load_json(tmp_path / 'base.json')) and made['g2dx2']['pixels_released'] is True and made['g2dx2']['stage'] == 'run'
    M.run(made, CO.sha(o), tmp_path / 'out', log=QUIET, context_override=over); assert CO.load_json(tmp_path / 'out' / M.S_RUN.name / 'results.json')['te']['selected'] == GT.TE_PREDECLARED
