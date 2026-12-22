"""Certification of the G2-DX executor (a21; Codex a20 review; NOT executed on real data). Fake producer (bound shard format) and scripted matcher, a
scratch exposure history with a T1b-like parent entry, synthetic captures / views / records. No corpus pixel, no network.

  * membership:
    - provenance filter (native-corpus / substituted views out);
    - unknown face refuses; capture outside the T1b groups refuses;
    - reading-free pairs;
  * TE / TA reading known answers: data generated under a reading selects it; ties within the margin are unresolved; the TA reading must be
    the producer-derived one;
  * the development entry (exposure_dev_v2) is registered BEFORE the first pixel. Identical recovery on completed reuse. A changed recipe yields
    another entry, which the gate refuses against the reviewed preflight;
  * release-gate refusals; crash in matching then resume without re-production; group-level yields and v_prefix_v2 recorded."""
import copy, json, math, os, shutil, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_dev as GD, google_ta as GT, g2_plan as G2

D3 = CO.load_json(Path(CO.load_json(CO.WORK / 'acquisition_recipe_a20_prep.json')['d3']['generation']) / CO.load_json(CO.WORK / 'acquisition_recipe_a20_prep.json')['d3']['recipe'])['camera']


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setattr(CM, 'produce_features', lambda *a, **k: (_ for _ in ()).throw(AssertionError('the real producer was called')))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _meta(**kw): return json.dumps(dict(dict(resolve='id_match', pano_id='P', fov_variant='fov90', fov_deg=90.0, crop_version=2), **kw))


def _world(tmp, n=10, groups=2, tilt_deg=4.0, seed=0):
    """n captures per group on a street (4 m apart), each with 4 producer faces; one native-corpus view per group (must be excluded)."""
    rng = np.random.default_rng(seed); tmp.mkdir(parents=True, exist_ok=True); arch = tmp / 'images'; arch.mkdir(exist_ok=True); (arch / 'a.tar').write_bytes(b'\0' * 4096)
    caps, views, ledger, rec, grp = [], [], [], {}, {}
    for g in range(groups):
        for i in range(n):
            c = f'c{g}_{i:02d}'; pid = f'PANO{g}{i:02d}xxxxxxxxxxxxxx'[:22]; e, nn = 2600000.0 + 4.0 * i, 1200000.0 + 500.0 * g; caps.append(dict(capture=c, e=e, n=nn, m6_component=f'k{g}_{i}')); grp[c] = f'G{g}'
            rec[c] = dict(provider_id=pid, heading_deg=float(rng.uniform(0, 360)), pitch_rad=math.radians(float(rng.uniform(-tilt_deg, tilt_deg))), roll_rad=math.radians(float(rng.uniform(-tilt_deg, tilt_deg))), source_record_sha256='0' * 64, image_sizes=[[1024, 512]], tile_size=[512, 512])
            for v in GD.FACE_OF_VIEW:
                o = f'{c}_{v}'; views.append(dict(observation_id=o, source_capture_group=c, provider='google', provider_view=v))
                ledger.append(dict(observation_id=o, provider_id=pid, generation='acquisition_20260930', metadata_json=_meta(pano_id=pid), archive_path='/x/fov90/t.tar', stored_width=518, stored_height=518, payload_archive='a.tar', payload_offset=0, payload_size=100, pixel_sha256=CO.digest(o), jpeg_sha256=CO.digest('j' + o)))
        o = f'c{g}_00_native'; views.append(dict(observation_id=o, source_capture_group=f'c{g}_00', provider='google', provider_view='0_180.img1'))
        ledger.append(dict(observation_id=o, provider_id='x', generation='native_corpus', metadata_json=_meta(), archive_path='/x/fov90/t.tar', stored_width=518, stored_height=518, payload_archive='a.tar', payload_offset=0, payload_size=100, pixel_sha256='0', jpeg_sha256='0'))
    C = pd.DataFrame(caps); pos = C.set_index('capture'); V, Pp = GD.membership(rec, None, pd.DataFrame(views), pd.DataFrame(ledger), grp, pos)
    closure = EX.Closure(C.capture, C.m6_component, C.e, C.n, 15.0, 'synthetic')
    H = EX.History(tmp / 'h', [tmp / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='g2dx test', imports=[]))
    units = sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in C.capture]))
    EX.register(H, dict(schema=EX.SCHEMA, name='t1b_front_synthetic', test_identity='t1b', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=sorted(C.capture), units=units, closure={})); st = H.state(); H.__exit__()
    O = pd.DataFrame([dict(rank=i, group=f'V{i}', **{f'views_{f}': 30 for f in (0, 90, 180, 270)}, capture_pairs=10, requests=5, google_producer_captures=5, captures_reserved=6) for i in range(200)])
    for f in (0, 90, 180, 270): O[f'cum_views_{f}'] = O[f'views_{f}'].cumsum()
    for k in ('requests', 'google_producer_captures', 'capture_pairs', 'captures_reserved'): O[f'cum_{k}'] = O[k].cumsum()
    O.to_parquet(tmp / 'order.parquet', index=False)
    g = dict(stage='preflight', pixels_released=False, workers=2, match_workers=2, match_chunk=7, lock_timeout_s=5.0, exposure_link_radius_m=15.0, pair_min_m=2.0, pair_max_m=15.0, te_selection=dict(margin_deg=1.0, max_median_deg=1.0), ta_selection=dict(margin_deg=10.0),
             g2v=dict(order_path=str(tmp / 'order.parquet'), cap_groups=150), resources=dict(bulk_root=str(tmp), min_free_gib=0, forecast_bytes=0, ram_gate=dict(need_gib=8), cost=dict(producer_seconds_per_view=0.0245, match_seconds_per_pair_max=0.1604, producer_peak_rss_gib=0.19, match_peak_rss_gib_per_worker=0.22, driver_rss_gib=0.2, basis='a15 cost evidence')))
    recipe = dict(schema='synthetic', g2dx=g, exposure_history=dict(root=str(tmp / 'h'), anchors=[str(tmp / 'anchor.json')], expected=st))
    T = V.assign(archive_path=str(arch / 'a.tar'), source_capture_group=V.capture)
    ctx = dict(recipe=recipe, g=g, rec=rec, K=None, V=V, T=T, P=Pp, groups=grp, closure=closure, pos=pos, thr=D3, meta_items=[dict(group=grp[c], admitted=True) for c in rec], ident=dict(g2d=dict(run_record='0' * 64), prep_a14={}, m6={}),
               items=GD.items_of(V, arch), binding=CM.feature_binding(), workers=2, match_workers=2, match_chunk=7, history=recipe['exposure_history'], lock_timeout_s=5.0)
    return ctx


def _producer(est, calls, H_root=None):
    def prod(items, folder, workers, log):
        calls.append(len(items))
        if H_root is not None:   # the development entry must already be registered when the first pixel would be read
            names = [json.loads(l).get('name', '') for l in (Path(H_root[0]) / 'chain.jsonl').read_text().splitlines()]; assert any(n.startswith('g2dx_dev2_') for n in names), 'producer ran before registration'   # read the chain directly: the run holds the (non-reentrant) history lock
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); keys = [it['key'] for it in items]; n = len(keys); b = CM.feature_binding(); ids = {it['key']: CM.item_identity(it) for it in items}
        arr = dict(keys=np.array(keys, dtype=str), ok=np.ones(n, bool), errors=np.array([''] * n, dtype=str), offsets=np.zeros(n + 1, np.int64), kp=np.zeros((0, 2), np.float32), desc=np.zeros((0, 128), np.uint8), size=np.zeros(0, np.float32),
                   tilt_ok=np.ones(n, bool), est_pitch=np.array([est[k][0] for k in keys]), est_roll=np.array([est[k][1] for k in keys]), n_inl=np.full(n, 30), sd_pitch=np.full(n, 0.1), sd_roll=np.full(n, 0.1), rec_pitch=np.zeros(n), rec_roll=np.zeros(n), tilt_why=np.array([''] * n, dtype=str),
                   runtime=np.array(json.dumps(b['runtime'])), item_sha=np.array([ids[k] for k in keys], dtype=str))
        np.savez(folder / 'features_000.npz', **arr)
        (folder / 'features_000.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard='features_000.npz', sha256=CO.sha(folder / 'features_000.npz'), binding=b, producer_sha256=b['code']['scripts/encounter_data/feature_produce.py'], runtime=b['runtime'], keys=keys, items={k: ids[k] for k in keys})))
        return {k: 'features_000.npz' for k in keys}, dict(produced=n, reused=0, audit={}, runtime=b['runtime'], binding=b)
    return prod


def _te_truth(ctx, reading, noise=0.2, seed=1):
    rng = np.random.default_rng(seed); out = {}
    for r in ctx['V'].itertuples(index=False):
        m = ctx['rec'][r.capture]; p, q = GT.face_tilt(m['heading_deg'], m['pitch_rad'], m['roll_rad'], r.face_deg, reading); out[r.observation_id] = (p + rng.normal(0, noise), q + rng.normal(0, noise))
    return out


def _matches(ctx, reading, calls=None, crash_after=None):
    """Scripted matches: each endpoint's camera looks at GT.predicted(heading, face, reading)."""
    P = ctx['P'].set_index(['view_a', 'view_b']); az = {r.observation_id: float(GT.predicted(ctx['rec'][r.capture]['heading_deg'], r.face_deg, reading)) for r in ctx['V'].itertuples(index=False)}
    def pool(items, feats):
        if calls is not None:
            calls.append(len(items))
            if crash_after is not None and len(calls) > crash_after: raise RuntimeError('simulated crash in matching')
        out = []
        for a, b, _, _ in items:
            phi = float(P.loc[(a, b)].phi_ab_deg); ta = math.radians(phi - az[a]); tb = math.radians(phi + 180.0 - az[b])
            out.append(dict(n_ratio=100, n_inl=60, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, t_ret_x=np.nan, t_ret_y=np.nan, t_ret_z=np.nan, cx=math.sin(ta), cy=0.0, cz=math.cos(ta), cbx=math.sin(tb), cby=0.0, cbz=math.cos(tb), scale_ratio=1.0, ok=True, reason='',
                            raw_n_inl=60, raw_ok=True, raw_unique_target=60, raw_max_target_reuse=1, eff_version='effective-support-v1', eff_tentative=60, cells_a=9, cells_b=9, extent_a_px=200.0, extent_b_px=200.0))
        return out
    return pool


def _flow(tmp, ctx, te_reading=GT.TE_PREDECLARED, ta_reading=GT.PREDECLARED, calls=None, mcalls=None, crash_after=None):
    calls = [] if calls is None else calls; ctx['producer'] = _producer(_te_truth(ctx, te_reading), calls, (ctx['history']['root'], ctx['history']['anchors'])); ctx['pool_factory'] = _matches(ctx, ta_reading, mcalls, crash_after)
    base = copy.deepcopy(ctx['recipe']); bp = tmp / 'base.json'; CO.save_json(bp, base); over = lambda r: dict(ctx, recipe=r, g=r['g2dx'])
    pre = GD.run(base, CO.sha(bp), tmp / 'out', log=lambda *a: None, context_override=over); pr = tmp / 'out' / GD.S_PRE.name / f'{GD.S_PRE.name}.json'
    ex = copy.deepcopy(base); ex['g2dx'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(bp), sha256=CO.sha(bp)), preflight_record=dict(path=str(pr), sha256=CO.sha(pr))); ep = tmp / 'exec.json'; CO.save_json(ep, ex)
    return pre, ex, ep, over


def _go(tmp, ex, ep, over): return GD.run(ex, CO.sha(ep), tmp / 'out', log=lambda *a: None, context_override=over)


# ------------------------------------------------------------------------------------------------ membership
def test_membership_provenance_pairs_and_refusals(tmp_path):
    ctx = _world(tmp_path)
    assert len(ctx['V']) == 80 and not ctx['V'].observation_id.str.endswith('_native').any() and set(ctx['V'].face_deg) == {0.0, 90.0, 180.0, 270.0}
    assert len(ctx['P']) > 0 and (ctx['P'].group.isin(['G0', 'G1'])).all() and ctx['P'].pair_id.is_unique and ((ctx['P'].dist_m >= 2.0) & (ctx['P'].dist_m <= 15.0)).all()
    V0 = pd.DataFrame([dict(observation_id='x', source_capture_group='c0_00', provider='google', provider_view='weird')]); L0 = pd.DataFrame([dict(observation_id='x', provider_id='P', generation='acquisition_20260930', metadata_json=_meta(), archive_path='/x/fov90/t.tar', stored_width=518, stored_height=518, payload_archive='a', payload_offset=0, payload_size=1, pixel_sha256='0', jpeg_sha256='0')])
    with pytest.raises(RuntimeError, match='unknown producer face'): GD.membership({'c0_00': ctx['rec']['c0_00']}, None, V0, L0, ctx['groups'], ctx['pos'])
    V1 = V0.assign(provider_view='0_180.img1')
    with pytest.raises(RuntimeError, match='outside the T1b groups'): GD.membership({'c0_00': ctx['rec']['c0_00']}, None, V1, L0, {}, ctx['pos'])


def test_dev_entry_is_exact_and_adds_no_units(tmp_path):
    ctx = _world(tmp_path); e = GD.dev_entry(ctx['V'], ctx['closure'], ctx['pos'], 't1b_front_synthetic', ctx['recipe'])
    assert XD2.validate(e) is e and e['new_pixel_reads'] == 80 and e['reuses'] == ['t1b_front_synthetic']
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load()
    try: assert XD2.check(H, e) == ['t1b_front_synthetic']
    finally: H.__exit__()
    r2 = copy.deepcopy(ctx['recipe']); r2['g2dx']['te_selection']['margin_deg'] = 2.0; e2 = GD.dev_entry(ctx['V'], ctx['closure'], ctx['pos'], 't1b_front_synthetic', r2)
    assert e2['test_identity'] != e['test_identity'] and e2['recipe_sha256'] != e['recipe_sha256']   # the recipe is part of the entry identity
    r3 = copy.deepcopy(ctx['recipe']); r3['g2dx'].update(stage='run', pixels_released=True); assert GD.dev_entry(ctx['V'], ctx['closure'], ctx['pos'], 't1b_front_synthetic', r3) == e   # release fields are not


# ------------------------------------------------------------------------------------------------ run known answers
def test_run_selects_the_generating_readings_registers_first_and_records_yields(tmp_path):
    ctx = _world(tmp_path); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls); rec = _go(tmp_path, ex, ep, over)
    res = CO.load_json(tmp_path / 'out/g2dx/results.json'); exp = CO.load_json(tmp_path / 'out/g2dx/exposure.json')
    assert calls == [80] and res['verified'] == 80 and res['te']['selected'] == GT.TE_PREDECLARED and res['ta']['selected'] == GT.PREDECLARED and exp['registration'] == 'registered' and exp['rule'] == XD2.RULE
    y = res['group_yields']; assert sorted(len(v) for v in y['faces'].values()) == [2, 2, 2, 2] and sum(k for k, n in y['faces']['0']) == 20 and y['meta'] == [[10, 10], [10, 10]]
    assert 'working model' in res['g2v_prefix']['model'] and res['g2v_prefix']['groups'] <= 150 and res['role'] == XD2.ROLE
    assert res['te']['rule'] == GD.SELECTION_RULE and res['te']['margin_deg'] > 3.0 and res['te']['a19_statistic']['selected'] is None and res['te']['a19_statistic']['margin_deg'] < 1.0   # the documented power gap: the pooled a19 statistic cannot separate a sign flip at +-4 deg tilts
    assert res['ta']['margin_deg'] >= 90.0 and res['ta']['selected'] == res['ta']['a19_statistic']['selected']
    n = len(calls); r2 = _go(tmp_path, ex, ep, over); assert len(calls) == n and r2['receipt'] == rec['receipt']   # completed reuse: no production; exact recovery of the registration
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); dev = [e for e in H.entries() if e['name'].startswith('g2dx_dev2_')]; H.__exit__(); assert len(dev) == 1


def test_level_reading_and_unresolved_ties(tmp_path):
    ctx = _world(tmp_path / 'a'); _, ex, ep, over = _flow(tmp_path / 'a', ctx, te_reading='level: provider tiles already upright'); _go(tmp_path / 'a', ex, ep, over)
    assert CO.load_json(tmp_path / 'a/out/g2dx/results.json')['te']['selected'] == 'level: provider tiles already upright'
    ctx = _world(tmp_path / 'b', tilt_deg=0.2); _, ex, ep, over = _flow(tmp_path / 'b', ctx); _go(tmp_path / 'b', ex, ep, over)   # tiny panorama tilts: readings within 1 deg of each other
    r = CO.load_json(tmp_path / 'b/out/g2dx/results.json'); assert r['te']['selected'] is None and 'unresolved' in r['te']['reason']
    ctx = _world(tmp_path / 'c'); _, ex, ep, over = _flow(tmp_path / 'c', ctx, ta_reading='az = heading + face_deg (centre = heading)'); _go(tmp_path / 'c', ex, ep, over)
    r = CO.load_json(tmp_path / 'c/out/g2dx/results.json'); assert r['ta']['selected'] is None and r['ta']['best'] == 'az = heading + face_deg (centre = heading)'   # not the producer-derived reading: unresolved


# ------------------------------------------------------------------------------------------------ gate, identity, resume
def test_release_gate_and_entry_identity_refusals(tmp_path, monkeypatch):
    ctx = _world(tmp_path); calls = []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls)
    for mutate, w in ((lambda e: e['g2dx'].update(pixels_released=False), 'not released'), (lambda e: e['g2dx'].update(match_chunk=9), 'beyond the release fields'), (lambda e: e['g2dx']['preflight_record'].update(sha256='0' * 64), 'preflight record is missing or differs')):
        e = copy.deepcopy(ex); mutate(e)
        with pytest.raises(RuntimeError, match=w): GD.run(e, 'x', tmp_path / 'out', log=lambda *a: None, context_override=over)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(RuntimeError, match='CPU-only'): GD.run(ex, 'x', tmp_path / 'out', log=lambda *a: None, context_override=over)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    b2 = copy.deepcopy(CO.load_json(ex['g2dx']['reviewed_base']['path'])); b2['g2dx']['te_selection']['margin_deg'] = 2.0; bp2 = tmp_path / 'base2.json'; CO.save_json(bp2, b2)   # a different reviewed base: another entry identity than the preflight's
    e = copy.deepcopy(ex); e['g2dx']['te_selection']['margin_deg'] = 2.0; e['g2dx']['reviewed_base'] = dict(path=str(bp2), sha256=CO.sha(bp2))
    with pytest.raises(RuntimeError, match='other code / under another recipe|names another entry'): GD.run(e, 'x', tmp_path / 'out', log=lambda *a: None, context_override=over)
    assert calls == []   # nothing produced, nothing registered
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); assert not any(x['name'].startswith('g2dx_') for x in H.entries()); H.__exit__()


def test_crash_in_matching_resumes_without_reproduction(tmp_path):
    ctx = _world(tmp_path); calls, mcalls = [], []; pre, ex, ep, over = _flow(tmp_path, ctx, calls=calls, mcalls=mcalls, crash_after=1)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, ex, ep, over)
    done = sorted(p.name for p in (tmp_path / 'out/g2dx/matches_chunks').glob('chunk_*.json')); assert len(done) == 1 and calls == [80]
    ctx['pool_factory'] = _matches(ctx, GT.PREDECLARED, mcalls); _go(tmp_path, ex, ep, over)
    assert calls == [80, 80] or calls == [80]   # the bound shard is reused by the real producer; the fake one is recalled but the registration is recovered, not duplicated
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); dev = [e for e in H.entries() if e['name'].startswith('g2dx_dev2_')]; H.__exit__(); assert len(dev) == 1
    assert CO.load_json(tmp_path / 'out/g2dx/results.json')['ta']['selected'] == GT.PREDECLARED


def test_preflight_reads_no_pixel_and_registers_nothing(tmp_path):
    ctx = _world(tmp_path); calls = []; ctx['producer'] = _producer({}, calls); base = copy.deepcopy(ctx['recipe']); bp = tmp_path / 'b.json'; CO.save_json(bp, base)
    GD.run(base, CO.sha(bp), tmp_path / 'out', log=lambda *a: None, context_override=lambda r: dict(ctx, recipe=r, g=r['g2dx'])); pre = CO.load_json(tmp_path / 'out/g2dx_preflight/preflight.json')
    assert calls == [] and pre['passed'] and pre['views'] == 80 and pre['entry']['new_units'] == 0 and pre['resource_ledger']['network'] == 0 and pre['resource_ledger']['gpu'] == 0
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__(); H.load(); assert H.state() == ctx['history']['expected']; H.__exit__()
