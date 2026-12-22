"""Synthetic certification of the T1b front adapter (a15; Codex a14 review: CPU build released, T1b pixels NOT released). A separate process (own
import-closure identity). No T1b pixel is read anywhere here.
  * The execution core runs on synthetic crops in a scratch tar, a scratch exposure history and a synthetic closure. The real producer and real
    matcher run in bounded workers; fake bound shards and scripted matches give exact TA / TE known answers.
  * Exercised:
      - whole-reservation registration before the first pixel;
      - partial resume of production and matching;
      - corrupt / missing / changed caches;
      - changed inputs;
      - gate refusals.
  * The production recipe runs only through its metadata preflight (producer monkeypatched to fail if reached) and its release gate. The live
    exposure history and both ledgers must be byte-identical afterwards."""
import copy, io, json, math, os, shutil, signal, socket, subprocess, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, native_te as NT, t1b_front as TB
from encounter_data import camera as CM

BASE = CO.WORK / 'acquisition_recipe_a15_t1b_front.json'
D3 = CO.load_json(Path(CO.load_json(BASE)['d3']['generation']) / CO.load_json(BASE)['d3']['recipe'])['camera']
AZ, TILT, RY = D3['absolute_azimuth'], D3['tilt'], D3['relative_yaw']
READING = CO.load_json(BASE)['t1b_front']['reading']


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 300 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(300)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


PRE = {}   # scratch copy of the frozen 8-event exposure history (generations/a16/records): the state the T1b preflight was made at, before the a17 T1b registration


@pytest.fixture(scope='session', autouse=True)
def pre_t1b_history(tmp_path_factory):
    """After the released T1b run (a17) the live history holds its registration, on which a new preflight correctly reports history_at_pin false.
    The production preflight and gate tests replay against a writable copy of the history frozen in generations/a16."""
    d = tmp_path_factory.mktemp('pre_t1b'); src = CO.WORK / 'generations/a16/records'; shutil.copytree(src / 'exposure_history', d / 'exposure_history'); shutil.copy2(src / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in (d / 'exposure_history').rglob('*'): f.chmod(0o755 if f.is_dir() else 0o644)
    (d / 'exposure_history').chmod(0o755); (d / 'external_anchor.json').chmod(0o644)
    PRE.update(root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')]); yield


def _pin(r):
    if PRE: r['exposure_history'] = dict(r['exposure_history'], root=PRE['root'], anchors=PRE['anchors'])
    return r


def _guarded():
    r = CO.load_json(BASE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json'] + [Path(a) for a in r['exposure_history']['anchors']]
    for rp, sec in ((CO.WORK / 'acquisition_recipe_a5_refresh_execution.json', 'provider_screen'), (CO.WORK / 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')): fs.append(Path(CO.load_json(rp)[sec]['ledger']['path']))
    return {str(f): CO.sha(f) for f in fs}


# ------------------------------------------------------------------------------------------------ synthetic world
def _crops(tmp, n):
    from PIL import Image, ImageDraw
    tmp.mkdir(parents=True, exist_ok=True); tp = tmp / 'crops.tar'
    with tarfile.open(tp, 'w') as tf:
        for i in range(n):
            im = Image.new('RGB', (518, 518), (200, 200, 200)); d = ImageDraw.Draw(im); rng = np.random.default_rng(300 + i)
            for _ in range(160): x0, y0 = rng.integers(0, 488, 2); w, h = rng.integers(6, 28, 2); g = int(rng.integers(30, 230)); (d.rectangle if rng.random() < 0.5 else d.ellipse)((int(x0), int(y0), int(x0 + w), int(y0 + h)), fill=(g, g, g))
            for x in range(20 + 7 * i, 518, 40): d.line((x, 10, x, 508), fill=(20, 20, 20), width=3)
            b = io.BytesIO(); im.save(b, 'JPEG', quality=95); data = b.getvalue(); ti = tarfile.TarInfo(f'x{i}.jpg'); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    with tarfile.open(tp) as tf: members = [(tf.getmember(f'x{i}.jpg').offset_data, tf.getmember(f'x{i}.jpg').size) for i in range(n)]
    script = "import sys,hashlib,json; sys.path.insert(0,'scripts/cloud/biel'); from pixels import decode\nfor p,o,n in json.load(sys.stdin):\n f=open(p,'rb'); f.seek(o); a,w,h=decode(f.read(n)); print(hashlib.sha256(a.tobytes()).hexdigest())"
    cp = subprocess.run([CM.PINNED_PYTHON, '-c', script], input=json.dumps([(str(tp), o, s) for o, s in members]), text=True, capture_output=True, cwd=str(CO.SOURCE_ROOT), check=True)
    return tp, members, cp.stdout.split()


def _world(tmp, n=6, spacing=3.0, headings=None, producer=None, real_pixels=True, unread_near_exposed=False):
    """n read front views on a line (one group g0) plus one RESERVED-NOT-READ capture u0, an unrelated exposed capture z far away (or within 15 m of
    u0 with unread_near_exposed), a scratch history holding z's entry, and the execution context."""
    tmp.mkdir(parents=True, exist_ok=True)
    if real_pixels: tp, members, digests = _crops(tmp, n)
    else: tp = tmp / 'never_read.tar'; tp.write_bytes(b'\0' * 4096); members = [(0, 10)] * n; digests = ['a' * 64] * n
    hd = headings or [0.3 + 0.37 * i for i in range(n)]; rows = []
    for i in range(n):
        o, s = members[i]
        rows.append(dict(observation_id=f'v{i}', capture=f'c{i}', source_capture_group=f'c{i}', group='g0', face=2.0, face_name='front', captured_at='2021-09-02T10:00:00+00:00', camera_e=spacing * i, camera_n=0.0, heading_rad=hd[i], pitch_rad=0.0, roll_rad=0.0,
                         fov_deg_recorded=64.0, pixel_sha256=digests[i], payload_archive=tp.name, payload_offset=int(o), payload_size=int(s), archive_path=str(tp), apple_sidecar_source='archive_metadata_json', resolve='metadata', crop_version=2))
    T = pd.DataFrame(rows); zpos = (spacing * n + 100.0 + (0 if unread_near_exposed else 9000.0), 0.0); upos = (spacing * n + 95.0, 0.0)
    caps = pd.DataFrame(dict(capture=[f'c{i}' for i in range(n)] + ['u0', 'z'], e=[spacing * i for i in range(n)] + [upos[0], zpos[0]], n=[0.0] * (n + 2), m6_component=[f'k{i}' for i in range(n)] + ['ku', 'kz']))
    cp = tmp / 'captures.parquet'; caps.to_parquet(cp, index=False); cl = EX.Closure(caps.capture, caps.m6_component, caps.e, caps.n, 15.0, 'syn')
    R = pd.DataFrame(dict(capture=[f'c{i}' for i in range(n)] + ['u0'], provider='apple', group='g0', reserved_role='t1b', read=[True] * n + [False]))
    hcfg = dict(root=str(tmp / 'hist'), anchors=[str(tmp / 'hist_anchor.json')], expected=dict(events=0, head=EX.GENESIS))
    other = dict(schema='x', name='other_test', test_identity='other', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['z'], views=1, units=sorted(cl.units('z', *zpos)), cohorts={}, closure={})
    H = EX.open_history(hcfg, dict(authorization='synthetic', statement='t1b certification', imports=[('other_test', other, {})])); hcfg['expected'] = H.state(); H.__exit__()
    units = TB.units_of(R, cp, cl); P = TB.pairs_of(T, cp, dict(min_m=2.0, max_m=15.0)); binding = CM.feature_binding()
    ctx = dict(T=T, R=R, P=P, items=NT.items_of(T), units=units, tid='syn-t1b-' + CO.digest(dict(u=units, p=TB.pairs_digest(P), h=hd))[:12], cev=dict(syn=True), history=hcfg, thresholds=dict(absolute_azimuth=AZ, tilt=TILT), relative_yaw=RY, reading=READING, faces=[2],
               domain=dict(route='archive_metadata_json'), workers=2, match_workers=2, match_chunk=4, resources=dict(bulk_root=str(tmp), min_free_gib=0, forecast_bytes=0, history_lock_timeout_s=10), lock_timeout_s=10.0, binding=binding,
               producer=producer or CM.produce_features, expected=dict(reserved_captures_digest=CO.digest(sorted(R.capture))), pairs_digest=TB.pairs_digest(P), cap_path=cp)
    return ctx


def _events(ctx):
    f = Path(ctx['history']['root']) / 'chain.jsonl'
    return [(e['event'], e.get('name')) for e in (json.loads(l) for l in f.read_bytes().split(b'\n') if l)] if f.exists() else []


def _exec(ctx, sd, **kw): return TB.execute(ctx, sd, 'rsha', dict(x=1), log=lambda *a: None, **kw)


# ------------------------------------------------------------------------------------------------ the execution core (real producer, real matcher)
def test_registers_entire_reservation_before_pixels_and_never_replaces(tmp_path):
    ctx = _world(tmp_path); bad = 'v1'; ctx['items'] = [dict(it, expected_pixel_sha256='0' * 64) if it['key'] == bad else it for it in ctx['items']]; real = ctx['producer']; seen = {}
    def watched(items, folder, workers, log):
        seen['events'] = _events(ctx); return real(items, folder, workers, log)
    ctx['producer'] = watched; rec = _exec(ctx, tmp_path / 'out'); sd = tmp_path / 'out'
    assert ('register', f't1b_front_{ctx["tid"][:16]}') in seen['events']   # registered BEFORE the producer read any pixel
    ex = CO.load_json(sd / 'exposure.json'); assert ex['captures'] == sorted(ctx['R'].capture) and 'u0' in ex['cohorts']['reserved_not_read'] and 'capture:u0' in ex['units'] and set(ex['units']) == set(ctx['units'])   # the WHOLE reservation, read or not
    res = CO.load_json(sd / 'results.json'); fm = CO.load_json(sd / 'features_manifest.json'); M = pd.read_parquet(sd / 'matches.parquet')
    assert res['views'] == 6 and res['verified'] == 5 and res['refused'] == 1 and fm['refused'] == [bad]   # counted, never replaced
    assert len(M) == len(ctx['P']) and (M[(M.view_a == bad) | (M.view_b == bad)].reason == 'pixel_identity_unverified').all()   # an unverified endpoint never enters geometry
    assert res['per_face']['front']['general_rotation_qualified_d3_anchor_rule'] is False and res['thresholds'] == dict(absolute_azimuth=AZ, tilt=TILT) and res['thresholds_unchanged'] and rec['receipt']['stage'] == 't1b_front'


def test_overlap_through_a_reserved_unread_capture_refuses_before_pixels(tmp_path):
    ctx = _world(tmp_path, unread_near_exposed=True, real_pixels=False)   # only the unread reserved capture u0 lies within 15 m of the exposed capture z
    def never(*a, **k): raise AssertionError('producer reached despite an overlapping reservation')
    ctx['producer'] = never; ev = _events(ctx)
    with pytest.raises(EX.HistoryRefused, match='exposed by another test'): _exec(ctx, tmp_path / 'out')
    assert _events(ctx) == ev and not (tmp_path / 'out/exposure.json').exists()


def test_partial_resume_of_production_and_matching(tmp_path):
    ctx = _world(tmp_path); real = ctx['producer']; calls = []
    def crash_once(items, folder, workers, log):
        calls.append(1)
        if len(calls) == 1: raise RuntimeError('simulated crash after registration')
        return real(items, folder, workers, log)
    ctx['producer'] = crash_once
    with pytest.raises(RuntimeError, match='simulated crash'): _exec(ctx, tmp_path / 'out')
    ev1 = _events(ctx); seen = []
    def pool(items, feats):
        seen.append(len(items))
        if len(seen) == 2: raise RuntimeError('simulated crash in matching')
        return [CM.match_pose(feats[a], feats[b], fa, fb) for a, b, fa, fb in items]
    ctx['pool_factory'] = pool
    with pytest.raises(RuntimeError, match='crash in matching'): _exec(ctx, tmp_path / 'out')
    cdir = tmp_path / 'out/matches_chunks'; assert (cdir / 'chunk_0000.json').exists() and not (cdir / 'chunk_0001.json').exists()
    (cdir / 'chunk_0001.parquet').write_bytes(b'incomplete')   # an interrupted chunk without its sidecar is recomputed
    seen.clear(); ctx['pool_factory'] = lambda items, feats: (seen.append(len(items)), [CM.match_pose(feats[a], feats[b], fa, fb) for a, b, fa, fb in items])[1]
    _exec(ctx, tmp_path / 'out'); ev2 = _events(ctx)
    assert ev1 == ev2 and sum(e == 'register' for e, _ in ev2) == 1 and CO.load_json(tmp_path / 'out/exposure.json')['registration'] == 'recovered'
    assert sum(seen) == len(ctx['P']) - 4 and len(pd.read_parquet(tmp_path / 'out/matches.parquet')) == len(ctx['P'])   # chunk 0 (4 pairs) reused
    def never(*a, **k): raise AssertionError('producer reached on completed reuse')
    ctx['producer'] = never; assert _exec(ctx, tmp_path / 'out')['receipt']['stage'] == 't1b_front' and _events(ctx) == ev2


def test_corrupt_missing_or_changed_matching_cache_refuses(tmp_path):
    ctx = _world(tmp_path); _exec(ctx, tmp_path / 'out'); sd = tmp_path / 'out'
    F = CM.Features(sd / 'features', {it['key'] for it in ctx['items']}, identities={it['key']: CM.item_identity(it) for it in ctx['items']}, binding=ctx['binding']); cdir = sd / 'matches_chunks'
    TB.match_pairs(ctx['P'], F, sd / 'features', cdir, 1, ctx['match_chunk'], lambda *a: None, lambda *a: (_ for _ in ()).throw(AssertionError('recomputed')))   # all chunks verified and reused
    f = cdir / 'chunk_0001.parquet'; good = f.read_bytes(); f.write_bytes(good[:-8] + b'\x00' * 8)
    with pytest.raises(RuntimeError, match='corrupt'): TB.match_pairs(ctx['P'], F, sd / 'features', cdir, 1, ctx['match_chunk'], lambda *a: None)
    f.unlink()
    with pytest.raises(RuntimeError, match='missing although its sidecar exists'): TB.match_pairs(ctx['P'], F, sd / 'features', cdir, 1, ctx['match_chunk'], lambda *a: None)
    f.write_bytes(good)
    with pytest.raises(RuntimeError, match='changed input'): TB.match_pairs(ctx['P'].iloc[1:], F, sd / 'features', cdir, 1, ctx['match_chunk'], lambda *a: None)   # another pair list
    with pytest.raises(RuntimeError, match='changed input'): TB.match_pairs(ctx['P'].iloc[:4], F, sd / 'features', cdir, 1, ctx['match_chunk'], lambda *a: None)   # chunks beyond the list
    shard = sorted((sd / 'features').glob('features_*.npz'))[0]; b = shard.read_bytes(); shard.write_bytes(b[:-8] + b'\x00' * 8)
    with pytest.raises(RuntimeError, match='differs from its binding digest'): CM.Features(sd / 'features', {it['key'] for it in ctx['items']}, identities={it['key']: CM.item_identity(it) for it in ctx['items']}, binding=ctx['binding'])


# ------------------------------------------------------------------------------------------------ exact known answers (fake bound shards, scripted matches)
def _fake_producer(tilts, drop=()):
    def prod(items, folder, workers, log):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); keys = [it['key'] for it in items if it['key'] not in drop]; n = len(keys); b = CM.feature_binding(); ids = {it['key']: CM.item_identity(it) for it in items}; t = [tilts[k] for k in keys]
        arr = dict(keys=np.array(keys, dtype=str), ok=np.array([x.get('verified', True) for x in t], bool), errors=np.array([''] * n, dtype=str), offsets=np.zeros(n + 1, np.int64), kp=np.zeros((0, 2), np.float32), desc=np.zeros((0, 128), np.uint8), size=np.zeros(0, np.float32),
                   tilt_ok=np.array([x['ok'] for x in t], bool), est_pitch=np.array([x['ep'] for x in t]), est_roll=np.array([x['er'] for x in t]), n_inl=np.full(n, 30), sd_pitch=np.full(n, 0.1), sd_roll=np.full(n, 0.1), rec_pitch=np.zeros(n), rec_roll=np.zeros(n), tilt_why=np.array([''] * n, dtype=str),
                   runtime=np.array(json.dumps(b['runtime'])), item_sha=np.array([ids[k] for k in keys], dtype=str))
        np.savez(folder / 'features_000.npz', **arr)
        (folder / 'features_000.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard='features_000.npz', sha256=CO.sha(folder / 'features_000.npz'), binding=b, producer_sha256=b['code']['scripts/encounter_data/feature_produce.py'], runtime=b['runtime'], keys=keys, items={k: ids[k] for k in keys})))
        return {k: 'features_000.npz' for k in keys}, dict(produced=n, reused=0, audit={}, runtime=b['runtime'], binding=b)
    return prod


def _scripted(ctx, az_of_view, n_inl=60, cy=0.0, ok=True):
    """Match results with an exact camera geometry: B's direction in A's axes from the bearing phi_ab and A's true azimuth (and vice versa)."""
    P = ctx['P'].set_index(['view_a', 'view_b'])
    def pool(items, feats):
        out = []
        for a, b, _, _ in items:
            phi = float(P.loc[(a, b)].phi_ab_deg); ta = math.radians(phi - az_of_view[a]); tb = math.radians(phi + 180.0 - az_of_view[b])
            out.append(dict(n_ratio=100, n_inl=n_inl, yaw_deg=float(CM.wrap_deg(az_of_view[b] - az_of_view[a])), pitch_deg=0.0, roll_deg=0.0, t_ret_x=np.nan, t_ret_y=np.nan, t_ret_z=np.nan, cx=math.sin(ta), cy=cy, cz=math.cos(ta), cbx=math.sin(tb), cby=cy, cbz=math.cos(tb), scale_ratio=1.0, ok=ok, reason='' if ok else 'scripted_failure',
                            raw_n_inl=n_inl, raw_ok=ok, raw_unique_target=n_inl, raw_max_target_reuse=1, eff_version='effective-support-v1', eff_tentative=n_inl, cells_a=9, cells_b=9, extent_a_px=200.0, extent_b_px=200.0))
        return out
    return pool


def _known(tmp, n, az_rule, tilt=(0.4, 0.3, True), **kw):
    ctx = _world(tmp, n=n, spacing=2.5, real_pixels=False); tilts = {it['key']: dict(ep=tilt[0], er=tilt[1], ok=tilt[2]) for it in ctx['items']}; ctx['producer'] = _fake_producer(tilts)
    az = {r.observation_id: az_rule(r.heading_rad) for r in ctx['T'].itertuples(index=False)}; ctx['pool_factory'] = _scripted(ctx, az, **kw); _exec(ctx, tmp / 'out'); return CO.load_json(tmp / 'out/results.json'), ctx


def test_ta_and_te_known_answers_under_the_fixed_reading(tmp_path):
    west = lambda h: -math.degrees(h); east = lambda h: math.degrees(h)
    r, ctx = _known(tmp_path / 'a', 110, west); f = r['per_face']['front']   # a long line: >= 30 fixed-reading observations; 110 views >= 100 TE faces
    assert f['ta_fresh_t1b']['supported'] and f['ta_fresh_t1b']['best_equals_fixed'] and f['ta_fresh_t1b']['median_abs_deg'] < 1e-6 and f['te_fresh_t1b']['supported'] and f['general_rotation_qualified_d3_anchor_rule'] and r['faces_general_rotation_qualified_d3_anchor_rule'] == ['front']
    r, _ = _known(tmp_path / 'b', 110, east); f = r['per_face']['front']   # the other handedness: the best reading is not the fixed one
    assert not f['ta_fresh_t1b']['supported'] and not f['ta_fresh_t1b']['best_equals_fixed'] and f['te_fresh_t1b']['supported'] and not f['general_rotation_qualified_d3_anchor_rule']   # TE alone never qualifies
    r, _ = _known(tmp_path / 'c', 110, west, n_inl=39); assert r['matches']['admitted'] == 0 and not r['per_face']['front']['ta_fresh_t1b']['supported']   # below 40 effective inliers: not admitted
    r, _ = _known(tmp_path / 'd', 110, west, cy=0.6); assert r['matches']['admitted'] == 0   # |c_y| > 0.5: not admitted (a1 rule)
    r, _ = _known(tmp_path / 'e', 110, west, tilt=(0.9, 0.55, True)); f = r['per_face']['front']   # hypot(0.9, 0.55) > 1.0 deg
    assert f['ta_fresh_t1b']['supported'] and not f['te_fresh_t1b']['supported'] and abs(f['te_fresh_t1b']['median_residual_hypot_deg'] - math.hypot(0.9, 0.55)) < 1e-9 and not f['general_rotation_qualified_d3_anchor_rule']
    r, _ = _known(tmp_path / 'f', 99, west); f = r['per_face']['front']; assert f['te_fresh_t1b']['faces'] == 99 and not f['te_fresh_t1b']['supported']   # the unchanged minimum of 100 faces


def test_too_few_pairs_fail_the_count_criteria(tmp_path):
    r, _ = _known(tmp_path, 4, lambda h: -math.degrees(h)); f = r['per_face']['front']['ta_fresh_t1b']   # 6 pairs: 12 observations >= 10 per face, < 30 in total
    assert f['median_abs_deg'] < 1e-6 and f['fixed_reading_observations'] < AZ['min_pairs'] and not f['supported']   # perfect residuals, too few observations


def test_missing_or_corrupted_features_refuse(tmp_path):
    ctx = _world(tmp_path / 'a', real_pixels=False); tilts = {it['key']: dict(ep=0.1, er=0.1, ok=True) for it in ctx['items']}; ctx['producer'] = _fake_producer(tilts, drop=('v2',))
    with pytest.raises(RuntimeError, match='no feature record'): _exec(ctx, tmp_path / 'a/out')
    ctx = _world(tmp_path / 'b', real_pixels=False); inner = _fake_producer({it['key']: dict(ep=0.1, er=0.1, ok=True) for it in ctx['items']})
    def corrupting(items, folder, workers, log):
        r = inner(items, folder, workers, log); f = Path(folder) / 'features_000.npz'; b = f.read_bytes(); f.write_bytes(b[:-4] + b'\x01\x02\x03\x04'); return r
    ctx['producer'] = corrupting
    with pytest.raises(RuntimeError, match='differs from its binding digest'): _exec(ctx, tmp_path / 'b/out')


def test_history_beyond_the_pin_and_resources_refuse_before_registration(tmp_path):
    ctx = _world(tmp_path, real_pixels=False); H = EX.open_history(ctx['history'])
    try: EX.register(H, dict(schema='x', name='later_test', test_identity='later', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['q'], views=1, units=['capture:q'], cohorts={}, closure={}))
    finally: H.__exit__()
    def never(*a, **k): raise AssertionError('producer reached on a stale pool')
    ctx['producer'] = never
    with pytest.raises(EX.HistoryRefused, match='later event other than'): _exec(ctx, tmp_path / 'out')
    ctx = _world(tmp_path / 'b', real_pixels=False); ev = _events(ctx)
    class U: free = 10
    ctx['disk_usage'] = lambda p: U; ctx['resources'] = dict(ctx['resources'], min_free_gib=1); ctx['producer'] = never
    with pytest.raises(RuntimeError, match='before registration'): _exec(ctx, tmp_path / 'b/out')
    assert _events(ctx) == ev


# ------------------------------------------------------------------------------------------------ production recipe: metadata preflight, changed inputs, release gate
def _prod_preflight(tmp, monkeypatch, recipe=None):
    def never(*a, **k): raise AssertionError('the producer must never run in a preflight')
    monkeypatch.setattr(CM, 'produce_features', never); r = _pin(recipe or copy.deepcopy(CO.load_json(BASE))); rp = tmp / 'base.json'; CO.save_json(rp, r)
    return r, rp, TB.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None)


def test_production_preflight_is_exact_and_metadata_only(tmp_path, monkeypatch):
    before = _guarded(); r, rp, rec = _prod_preflight(tmp_path, monkeypatch); sd = tmp_path / 'out' / TB.S_PRE.name; pre = CO.load_json(sd / 'preflight.json'); x = r['t1b_front']['expected']
    assert pre['passed'] and pre['pixels_read'] == 0 and not pre['exposure_registered'] and (pre['views'], pre['reserved_captures'], pre['groups'], pre['pairs']) == (668, 1098, 76, 2277)
    P = pd.read_parquet(sd / 'pairs.parquet'); R = pd.read_parquet(sd / 'reservation.parquet')
    assert TB.pairs_digest(P) == x['pairs_digest'] and (P.face == 2).all() and P.group.notna().all() and P.dist_m.between(2.0, 15.0).all() and CO.digest(sorted(R.capture)) == x['reserved_captures_digest'] and int(R.read.sum()) == 668
    led = pre['checks']['resource_ledger']; assert led['gpu'] == 0 and led['network'] == 0 and led['ram_gate_covers_forecast'] and led['matching']['pairs'] == 2277
    assert _guarded() == before


@pytest.mark.parametrize('mutate, w', [
    (lambda t: t['expected'].update(membership_digest='0' * 64), 'membership digest'), (lambda t: t['expected'].update(reserved_captures_digest='0' * 64), 'reservation differs'),
    (lambda t: t['expected'].update(dependence_units_digest='0' * 64), 'dependence units differ'), (lambda t: t['expected'].update(pairs_digest='0' * 64), 'pair list differs'),
    (lambda t: t['pair_rule'].update(max_m=14.0), 'pair list differs'), (lambda t: t['thresholds']['tilt'].update(min_faces=90), 'thresholds differ'), (lambda t: t.update(reading='east_positive (cw azimuth = +heading) | H1_back_front_left_right'), 'reading differs'),
    (lambda t: t['prep'].update(manifest_sha256='0' * 64), 'manifest'), (lambda t: t['files']['cost_evidence'].update(sha256='0' * 64), 'cost_evidence .* differs from its pinned digest'),
])
def test_changed_inputs_refuse(tmp_path, monkeypatch, mutate, w):
    r = copy.deepcopy(CO.load_json(BASE)); mutate(r['t1b_front'])
    with pytest.raises(Exception, match=w): _prod_preflight(tmp_path, monkeypatch, r)


def test_release_gate_refusals(tmp_path, monkeypatch):
    before = _guarded(); r, rp, rec = _prod_preflight(tmp_path, monkeypatch); pp = tmp_path / 'out' / TB.S_PRE.name / f'{TB.S_PRE.name}.json'
    def never(*a, **k): raise AssertionError('execute reached')
    monkeypatch.setattr(TB, 'execute', never)
    def ex(**kw):
        e = copy.deepcopy(r); e['t1b_front'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(rp), sha256=CO.sha(rp)), preflight_record=dict(path=str(pp), sha256=CO.sha(pp))); [kw_f(e) for kw_f in kw.values()]; return e
    run = lambda e: TB.run(e, 'x', tmp_path / 'out', log=lambda *a: None)
    with pytest.raises(TB.PixelsNotReleased): run(copy.deepcopy(dict(r, t1b_front=dict(r['t1b_front'], stage='run'))))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(RuntimeError, match='CUDA_VISIBLE_DEVICES'): run(ex())
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with pytest.raises(RuntimeError, match='beyond the release fields'): run(ex(a=lambda e: e['t1b_front'].update(match_workers=8)))
    with pytest.raises(RuntimeError, match='preflight record is missing or differs'): run(ex(a=lambda e: e['t1b_front']['preflight_record'].update(sha256='0' * 64)))
    with pytest.raises(RuntimeError, match='reviewed base recipe is missing'): run(ex(a=lambda e: e['t1b_front']['reviewed_base'].update(sha256='0' * 64)))
    with pytest.raises(AssertionError, match='execute reached'): run(ex())   # every check passes: only then would execution start
    assert _guarded() == before
    CO.import_closure(TB.CODE, TB.PACKAGES)


# ------------------------------------------------------------------------------------------------ a17: the executed T1b
EXEC = CO.WORK / 'acquisition_recipe_a17_t1b_front_execution.json'


def test_executed_t1b_completed_reuse_reads_no_pixel_and_is_registered(monkeypatch, tmp_path):
    """The released run is complete and registered.
      * Live: since the a24 G2-P development registration, the live history extends T1b's pin by another test's event, so rerunning the T1b execution
        recipe refuses before any write or pixel (stale pool; by design, as T1 after T1b in a12).
      * Pinned: against a scratch copy of the history frozen in generations/a23 (T1b's own registration last), the rerun passes the gate,
        authenticates every output against its receipt, requires the whole-reservation registration and reads no pixel.
    Nothing live changes."""
    before = _guarded()
    def never(*a, **k): raise AssertionError('producer reached on completed reuse')
    monkeypatch.setattr(CM, 'produce_features', never); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with pytest.raises(EX.HistoryRefused, match='later event other than'): TB.run(CO.load_json(EXEC), CO.sha(EXEC), CO.BULK / 'a15_t1b_front', log=lambda *a: None)
    assert _guarded() == before
    src = CO.WORK / 'generations/a23/records'; d = tmp_path / 'pre_a24'; shutil.copytree(src / 'exposure_history', d / 'exposure_history'); shutil.copy2(src / 'exposure_history_external_anchor.json', d / 'external_anchor.json')
    for f in [d / 'exposure_history', *(d / 'exposure_history').rglob('*'), d / 'external_anchor.json']: f.chmod(0o755 if f.is_dir() else 0o644)
    real = NT.open_history_bounded   # the recipe stays byte-identical (its base / preflight pins hold); only the history it opens is the frozen copy
    monkeypatch.setattr(NT, 'open_history_bounded', lambda cfg, t: real(dict(cfg, root=str(d / 'exposure_history'), anchors=[str(d / 'external_anchor.json')]), t))
    rec = TB.run(CO.load_json(EXEC), CO.sha(EXEC), CO.BULK / 'a15_t1b_front', log=lambda *a: None); assert rec['receipt']['stage'] == 't1b_front' and _guarded() == before
    sd = CO.BULK / 'a15_t1b_front/t1b_front'; res = CO.load_json(sd / 'results.json'); ex = CO.load_json(sd / 'exposure.json'); M = pd.read_parquet(sd / 'matches.parquet')
    assert (res['views'], res['verified'] + res['refused'], res['reserved_captures'], len(M)) == (668, 668, 1098, 2277) and len(ex['captures']) == 1098 and len(ex['units']) == 2155 and ex['registration'] == 'registered'
    assert res['thresholds'] == dict(absolute_azimuth=AZ, tilt=TILT) and res['reading'] == READING and set(res['per_face']) == {'front'}
