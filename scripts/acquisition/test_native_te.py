"""Synthetic certification of native_te (a11; Codex a10 review: CPU build released, T1 pixels NOT released). A separate process (own import-closure
identity). No T1 pixel is read anywhere here:
  * the execution core runs on synthetic crops in a scratch tar (expected digests computed in the bound runtime), a scratch exposure history and a
    synthetic closure, with the real producer and with a fake bound-shard producer for exact tilt known answers;
  * the production recipe is exercised only through its preflight (metadata; producer monkeypatched to fail if reached) and its release gate (execute
    monkeypatched to fail if reached); the live exposure history and ledgers must be byte-identical afterwards."""
import copy, io, json, math, os, shutil, signal, socket, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, native_te as NT
from encounter_data import camera as CM

BASE = CO.WORK / 'acquisition_recipe_a11_native_te.json'
TILT = dict(ok_min_inliers=15, ok_sd_deg=0.5, support_median_abs_deg=1.0, support_share_within_3deg=0.8, min_faces=100)
A1 = dict(per_face={n: dict(ta_supported=n in ('back', 'front'), tilt_faces=68 if n == 'back' else 65, tilt_median_residual_deg=1.0068 if n == 'back' else 0.8846, tilt_share_within_3deg=0.88, tilt_supported=False) for n in ('back', 'front', 'left', 'right')})


@pytest.fixture(autouse=True)
def hard_time_bound():
    """Every test is bounded (a11 progress finding: a self-deadlocked test must fail, never hang)."""
    def boom(*a): raise TimeoutError('test exceeded its 300 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(300)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse)


def _guarded():
    r = CO.load_json(BASE); h = Path(r['exposure_history']['root']); fs = [h / 'chain.jsonl', h / 'anchor.json'] + [Path(a) for a in r['exposure_history']['anchors']]
    for rp, sec in ((CO.WORK / 'acquisition_recipe_a5_refresh_execution.json', 'provider_screen'), (CO.WORK / 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')): fs.append(Path(CO.load_json(rp)[sec]['ledger']['path']))
    return {str(f): CO.sha(f) for f in fs}


# ------------------------------------------------------------------------------------------------ synthetic world
def _crops(tmp, n):
    """n synthetic 518 x 518 JPEG crops (vertical lines: a level camera) in one tar, with their expected pixel digests computed in the BOUND runtime."""
    from PIL import Image, ImageDraw
    tmp.mkdir(parents=True, exist_ok=True); tp = tmp / 'crops.tar'; members = []
    with tarfile.open(tp, 'w') as tf:
        for i in range(n):
            im = Image.new('RGB', (518, 518), (200, 200, 200)); d = ImageDraw.Draw(im); rng = np.random.default_rng(100 + i)
            for _ in range(160): x0, y0 = rng.integers(0, 488, 2); w, h = rng.integers(6, 28, 2); g = int(rng.integers(30, 230)); (d.rectangle if rng.random() < 0.5 else d.ellipse)((int(x0), int(y0), int(x0 + w), int(y0 + h)), fill=(g, g, g))
            for x in range(20 + 7 * i, 518, 40): d.line((x, 10, x, 508), fill=(20, 20, 20), width=3)
            b = io.BytesIO(); im.save(b, 'JPEG', quality=95); data = b.getvalue(); ti = tarfile.TarInfo(f'x{i}.jpg'); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
    with tarfile.open(tp) as tf: members = [(tf.getmember(f'x{i}.jpg').offset_data, tf.getmember(f'x{i}.jpg').size) for i in range(n)]
    script = "import sys,hashlib,json; sys.path.insert(0,'scripts/cloud/biel'); from pixels import decode\nfor p,o,n in json.load(sys.stdin):\n f=open(p,'rb'); f.seek(o); a,w,h=decode(f.read(n)); print(hashlib.sha256(a.tobytes()).hexdigest())"
    cp = subprocess.run([CM.PINNED_PYTHON, '-c', script], input=json.dumps([(str(tp), o, s) for o, s in members]), text=True, capture_output=True, cwd=str(CO.SOURCE_ROOT), check=True)
    return tp, members, cp.stdout.split()


def _world(tmp, n_caps=3, positions=None, producer=None):
    """Membership (n_caps captures x back / front), a synthetic closure (plus an unrelated capture 'z' far away), a scratch history holding an
    unrelated entry for 'z', and the execution context."""
    tp, members, digests = _crops(tmp, 2 * n_caps); rows = []; pos = positions or {f'c{i}': (1000.0 * i, 0.0) for i in range(n_caps)}
    for i in range(n_caps):
        for j, f in enumerate((0, 2)):
            k = 2 * i + j; o, s = members[k]
            rows.append(dict(observation_id=f'o{i}_{f}', source_capture_group=f'c{i}', face=float(f), face_name=NT.FACE_NAME[f], captured_at='2021-09-02T10:00:00+00:00', camera_e=float(pos[f'c{i}'][0]), camera_n=float(pos[f'c{i}'][1]), pitch_rad=0.0, roll_rad=0.0, fov_deg_recorded=64.0,
                             pixel_sha256=digests[k], payload_archive=tp.name, payload_offset=int(o), payload_size=int(s), archive_path=str(tp), group=f'c{i}'))
    T = pd.DataFrame(rows)
    caps = sorted(pos) + ['z']; cl = EX.Closure(caps, [f'k_{c}' for c in caps], [pos[c][0] for c in caps[:-1]] + [9000.0], [pos[c][1] for c in caps[:-1]] + [0.0], 15.0, 'syn')
    hcfg = dict(root=str(tmp / 'hist'), anchors=[str(tmp / 'hist_anchor.json')], expected=dict(events=0, head=EX.GENESIS))
    other = dict(schema='x', name='other_test', test_identity='other', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['z'], views=1, units=sorted(cl.units('z')), cohorts={}, closure={})
    H = EX.open_history(hcfg, dict(authorization='synthetic', statement='native_te certification', imports=[('other_test', other, {})])); st = H.state(); H.__exit__(); hcfg['expected'] = st
    units = NT.units_of(T, cl); binding = CM.feature_binding()
    ctx = dict(T=T, items=NT.items_of(T), units=units, tid='synthetic-test-identity-' + CO.digest(units)[:8], cev=dict(syn=True), history=hcfg, cfg=dict(tilt=TILT), faces=[0, 2], a1=A1, domain='synthetic native domain', days=['2021-09-02'], workers=2,
               resources=dict(bulk_root=str(tmp), min_free_gib=0, forecast_bytes=0), lock_timeout_s=10.0, binding=binding, producer=producer or CM.produce_features)
    return ctx


def _events(ctx):
    """Lock-free observation of the append-only, fsynced chain (an observer never takes the history lock: execute may be holding it)."""
    f = Path(ctx['history']['root']) / 'chain.jsonl'
    return [(e['event'], e.get('name')) for e in (json.loads(l) for l in f.read_bytes().split(b'\n') if l)] if f.exists() else []


# ------------------------------------------------------------------------------------------------ the execution core on synthetic crops (real producer)
def test_registers_before_pixels_refuses_decode_mismatch_and_never_replaces(tmp_path):
    ctx = _world(tmp_path); bad = 'o1_2'; ctx['items'] = [dict(it, expected_pixel_sha256='0' * 64) if it['key'] == bad else it for it in ctx['items']]
    real = ctx['producer']; seen = {}
    def watched(items, folder, workers, log):
        seen['events_at_first_pixel'] = _events(ctx); return real(items, folder, workers, log)
    ctx['producer'] = watched
    rec = NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)
    assert ('register', f't1_native_te_{ctx["tid"][:16]}') in seen['events_at_first_pixel']   # registered BEFORE the producer read any pixel
    sd = tmp_path / 'out'; res = CO.load_json(sd / 'results.json'); fm = CO.load_json(sd / 'features_manifest.json')
    assert res['views'] == 6 and res['verified'] == 5 and res['refused'] == 1 and fm['refused'] == [bad]   # counted, never replaced
    Tt = pd.read_parquet(sd / 'tilt.parquet'); assert not Tt[Tt.observation_id == bad].est_ok.any()
    for n in ('back', 'front'):
        q = res['per_face'][n]; assert q['te_fresh_t1']['faces'] <= 3 and q['te_fresh_t1']['supported'] is False and q['general_rotation_qualified_d3_anchor_rule'] is False   # below the unchanged minimum of 100
        assert q['te_a1_preserved']['faces'] == A1['per_face'][n]['tilt_faces'] and 'never pooled' in q['te_a1_preserved']['statement']
    ok = Tt[Tt.est_ok]; assert len(ok) and (np.hypot(ok.est_pitch - ok.rec_pitch, ok.est_roll - ok.rec_roll) < 3.0).all()   # level synthetic crops, level metadata
    assert rec['receipt']['stage'] == 'native_te' and res['thresholds'] == TILT and res['thresholds_unchanged']


def test_resume_is_idempotent_and_completed_reuse_requires_the_registration(tmp_path):
    ctx = _world(tmp_path); real = ctx['producer']; calls = []
    def crash_once(items, folder, workers, log):
        calls.append(1)
        if len(calls) == 1: raise RuntimeError('simulated crash after registration')
        return real(items, folder, workers, log)
    ctx['producer'] = crash_once
    with pytest.raises(RuntimeError, match='simulated crash'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)
    ev1 = _events(ctx); NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None); ev2 = _events(ctx)
    assert ev1 == ev2 and sum(e == 'register' for e, _ in ev2) == 1 and CO.load_json(tmp_path / 'out/exposure.json')['registration'] == 'recovered'   # no second registration
    def never(*a, **k): raise AssertionError('producer reached on completed reuse')
    ctx['producer'] = never; rec = NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None); assert rec['receipt']['stage'] == 'native_te' and _events(ctx) == ev2
    f = tmp_path / 'out/results.json'; d = CO.load_json(f); d['faces_general_rotation_qualified_d3_anchor_rule'] = ['back', 'front']; CO.save_json(f, d)
    with pytest.raises(RuntimeError, match='differs from its receipt'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)


def test_shared_unit_with_another_test_refuses_before_any_pixel(tmp_path):
    ctx = _world(tmp_path, positions={'c0': (0.0, 0.0), 'c1': (1000.0, 0.0), 'c2': (8995.0, 0.0)})   # c2 within 15 m of the exposed capture z
    def never(*a, **k): raise AssertionError('producer reached despite overlapping units')
    ctx['producer'] = never; ev = _events(ctx)
    with pytest.raises(EX.HistoryRefused, match='exposed by another test'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)
    assert _events(ctx) == ev and not (tmp_path / 'out/exposure.json').exists()


def test_history_beyond_the_pin_refuses_unless_own_registration(tmp_path):
    ctx = _world(tmp_path); H = EX.open_history(ctx['history'])
    try: EX.register(H, dict(schema='x', name='later_test', test_identity='later', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['q'], views=1, units=['capture:q'], cohorts={}, closure={}))
    finally: H.__exit__()
    def never(*a, **k): raise AssertionError('producer reached on a stale pool')
    ctx['producer'] = never
    with pytest.raises(EX.HistoryRefused, match='later event other than'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)


def test_resource_checks_refuse_before_registration(tmp_path):
    ctx = _world(tmp_path); ev = _events(ctx)
    class U: free = 10
    ctx['disk_usage'] = lambda p: U; ctx['resources'] = dict(ctx['resources'], min_free_gib=1)
    with pytest.raises(RuntimeError, match='before registration'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)
    ctx = _world(tmp_path / 'b'); ctx['T'] = ctx['T'].assign(payload_offset=ctx['T'].payload_offset + 10 ** 9)
    r = NT.resource_checks(ctx['T'], ctx['resources']); assert not r['ok'] and 'beyond the archive end' in r['archive_problems'][0]
    ctx['T'] = ctx['T'].assign(archive_path=str(tmp_path / 'missing.tar')); assert 'missing' in NT.resource_checks(ctx['T'], ctx['resources'])['archive_problems'][0]
    assert _events(_world(tmp_path / 'c')) and ev == ev


# ------------------------------------------------------------------------------------------------ exact tilt known answers (fake bound shards; no pixel at all)
def _fake_producer(tilts):
    """A producer writing ONE bound shard with exact tilt values per key (the real feature binding and per-key input identities): exercises the reader,
    the verified / refused split, scoring and qualification with known answers."""
    def prod(items, folder, workers, log):
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); keys = [it['key'] for it in items]; n = len(keys); b = CM.feature_binding(); ids = {it['key']: CM.item_identity(it) for it in items}
        t = [tilts[k] for k in keys]
        arr = dict(keys=np.array(keys, dtype=str), ok=np.array([x.get('verified', True) for x in t], bool), errors=np.array(['' if x.get('verified', True) else 'pixel digest differs: refused' for x in t], dtype=str), offsets=np.zeros(n + 1, np.int64), kp=np.zeros((0, 2), np.float32), desc=np.zeros((0, 128), np.uint8), size=np.zeros(0, np.float32),
                   tilt_ok=np.array([x['ok'] for x in t], bool), est_pitch=np.array([x['ep'] for x in t]), est_roll=np.array([x['er'] for x in t]), n_inl=np.full(n, 30), sd_pitch=np.full(n, 0.1), sd_roll=np.full(n, 0.1), rec_pitch=np.zeros(n), rec_roll=np.zeros(n), tilt_why=np.array([''] * n, dtype=str),
                   runtime=np.array(json.dumps(b['runtime'])), item_sha=np.array([ids[k] for k in keys], dtype=str))
        np.savez(folder / 'features_000.npz', **arr)
        (folder / 'features_000.json').write_text(json.dumps(dict(schema='encounter-feature-shard-binding-v2', shard='features_000.npz', sha256=CO.sha(folder / 'features_000.npz'), binding=b, producer_sha256=b['code']['scripts/encounter_data/feature_produce.py'], runtime=b['runtime'], keys=keys, items=ids)))
        return {k: 'features_000.npz' for k in keys}, dict(produced=n, reused=0, audit={}, runtime=b['runtime'], binding=b)
    return prod


def _known(tmp, back, front, a1=A1):
    """back / front: lists of (est_pitch, est_roll, est_ok[, verified]) per view; metadata level (rec 0, 0). Items point to a dummy archive (never read)."""
    tmp.mkdir(parents=True, exist_ok=True); arch = tmp / 'never_read.tar'; arch.write_bytes(b'\0' * 4096); rows, tilts = [], {}
    for f, spec in ((0, back), (2, front)):
        for i, s in enumerate(spec):
            k = f'v{f}_{i:03d}'; rows.append(dict(observation_id=k, source_capture_group=f'c{i}', face=float(f), face_name=NT.FACE_NAME[f], captured_at='2021-09-02T10:00:00+00:00', camera_e=float(100 * i), camera_n=0.0, pitch_rad=0.0, roll_rad=0.0, fov_deg_recorded=64.0,
                                                  pixel_sha256='a' * 64, payload_archive=arch.name, payload_offset=0, payload_size=10, archive_path=str(arch), group=f'c{i}'))
            tilts[k] = dict(ep=s[0], er=s[1], ok=s[2], verified=s[3] if len(s) > 3 else True)
    T = pd.DataFrame(rows); caps = sorted(set(T.source_capture_group)); cl = EX.Closure(caps, [f'k_{c}' for c in caps], [100.0 * int(c[1:]) for c in caps], [0.0] * len(caps), 15.0, 'syn')
    hcfg = dict(root=str(tmp / 'hist'), anchors=[], expected=dict(events=0, head=EX.GENESIS)); H = EX.open_history(hcfg, dict(authorization='synthetic', statement='known answers', imports=[])); hcfg['expected'] = H.state(); H.__exit__()
    units = NT.units_of(T, cl); ctx = dict(T=T, items=NT.items_of(T), units=units, tid='known-' + CO.digest(dict(units=units, t=tilts))[:12], cev={}, history=hcfg, cfg=dict(tilt=TILT), faces=[0, 2], a1=a1, domain='synthetic', days=['2021-09-02'], workers=1,
                                         resources=dict(bulk_root=str(tmp), min_free_gib=0, forecast_bytes=0), lock_timeout_s=10.0, binding=CM.feature_binding(), producer=_fake_producer(tilts))
    NT.execute(ctx, tmp / 'out', 'rsha', dict(x=1), log=lambda *a: None); return CO.load_json(tmp / 'out/results.json')


def test_per_face_criteria_known_answers(tmp_path):
    good = [(0.5, 0.3, True)] * 100; few = [(0.5, 0.3, True)] * 99 + [(0.0, 0.0, False)] * 30
    r = _known(tmp_path / 'a', good, few)
    assert r['per_face']['back']['te_fresh_t1']['supported'] and r['per_face']['back']['general_rotation_qualified_d3_anchor_rule']   # own TA (a1 r3) + own fresh TE
    assert not r['per_face']['front']['te_fresh_t1']['supported'] and r['per_face']['front']['te_fresh_t1']['faces'] == 99 and r['faces_general_rotation_qualified_d3_anchor_rule'] == ['back']   # count fails; estimator-not-ok views never count
    med = [(0.9, 0.55, True)] * 120; r = _known(tmp_path / 'b', med, good)   # hypot(0.9, 0.55) = 1.055 > 1.0
    assert not r['per_face']['back']['te_fresh_t1']['supported'] and abs(r['per_face']['back']['te_fresh_t1']['median_residual_hypot_deg'] - math.hypot(0.9, 0.55)) < 1e-9 and r['per_face']['front']['te_fresh_t1']['supported']
    share = [(0.2, 0.1, True)] * 79 + [(4.0, 0.0, True)] * 21; r = _known(tmp_path / 'c', share, good)   # 79 % within 3 deg < 80 %
    assert not r['per_face']['back']['te_fresh_t1']['supported'] and abs(r['per_face']['back']['te_fresh_t1']['share_within_3deg'] - 0.79) < 1e-9
    refused = [(0.5, 0.3, True)] * 100 + [(0.5, 0.3, True, False)] * 5; r = _known(tmp_path / 'd', refused, good)   # unverified views count nowhere, even with an ok-looking estimate
    assert r['per_face']['back']['te_fresh_t1']['faces'] == 100 and r['refused'] == 5
    noTA = dict(per_face={n: dict(A1['per_face'][n], ta_supported=False) for n in A1['per_face']}); r = _known(tmp_path / 'e', good, good, noTA)
    assert r['per_face']['back']['te_fresh_t1']['supported'] and r['faces_general_rotation_qualified_d3_anchor_rule'] == []   # TE alone never qualifies a face


def test_score_and_qualify_are_unpooled_and_domain_restricted():
    Tt = pd.DataFrame(dict(observation_id=['a', 'b'], face=[0, 0], est_ok=[True, True], est_pitch=[0.1, 0.2], est_roll=[0.0, 0.0], rec_pitch=[0.0, 0.0], rec_roll=[0.0, 0.0]))
    te = NT.score(Tt, [0, 2], dict(tilt=TILT), {'a'}); assert te['back']['faces'] == 1 and te['front'] == dict(faces=0, supported=False, median_residual_hypot_deg=None)
    q = NT.qualify(te, A1, [0, 2], 'D', ['2021-09-02']); assert q['back']['domain'] == 'D' and q['back']['capture_days'] == ['2021-09-02'] and q['back']['te_a1_preserved']['faces'] == 68 and q['back']['te_fresh_t1']['faces'] == 1


# ------------------------------------------------------------------------------------------------ production recipe: preflight (metadata only) and the release gate
PROD_PREFLIGHT = CO.BULK / 'a11_native_te/native_te_preflight/native_te_preflight.json'   # the reviewed, pinned preflight (727cc5e0...)
EXEC = CO.WORK / 'acquisition_recipe_a11_native_te_execution.json'


@pytest.fixture(scope='module')
def prod_preflight(tmp_path_factory):
    """The production preflight replayed against a writable copy of the frozen pre-T1 history (generations/a11/records): after the released T1
    registration the live history holds one more event, on which a new preflight correctly reports history_at_pin false."""
    before = _guarded(); out = tmp_path_factory.mktemp('pre'); d = tmp_path_factory.mktemp('pre_t1'); src = CO.WORK / 'generations/a11/records'
    shutil.copytree(src / 'exposure_history', d / 'h'); shutil.copy2(src / 'exposure_history_external_anchor.json', d / 'ext.json')
    for f in [d / 'h', d / 'ext.json'] + list((d / 'h').rglob('*')): f.chmod(0o755 if f.is_dir() else 0o644)
    r = CO.load_json(BASE); r['exposure_history'] = dict(r['exposure_history'], root=str(d / 'h'), anchors=[str(d / 'ext.json')]); rp = d / 'recipe.json'; CO.save_json(rp, r)
    orig = CM.produce_features
    def never(*a, **k): raise AssertionError('producer reached by the preflight')
    CM.produce_features = never
    try: rec = NT.run(r, CO.sha(rp), out, log=lambda *a: None)
    finally: CM.produce_features = orig
    return dict(out=out, rec=rec, before=before, pre=CO.load_json(out / 'native_te_preflight/preflight.json'))


def test_production_preflight_binds_the_frozen_plan_and_reads_nothing(prod_preflight):
    p = prod_preflight['pre']; base = CO.load_json(BASE)
    assert p['passed'] and p['pixels_read'] == 0 and not p['exposure_registered'] and p['views'] == 1190 and p['captures'] == 614 and p['views_by_face'] == dict(back=600, front=590)
    assert p['checks']['membership_digest'] == base['native_te']['expected']['membership_digest'] and p['checks']['units_digest'] == base['native_te']['expected']['dependence_units_digest'] and p['checks']['history_at_pin'] and not p['checks']['units_met_by_entries']
    I = pd.read_parquet(prod_preflight['out'] / 'native_te_preflight/items.parquet'); assert len(I) == 1190 and I.key.is_unique and set(I.face_name) == {'back', 'front'}
    assert _guarded() == prod_preflight['before']


def _exec_recipe(tmp, prod_preflight, mutate=None):
    import importlib.util
    spec = importlib.util.spec_from_file_location('mk', str(Path(__file__).resolve().parent / 'make_native_te_execution_recipe.py')); mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
    out = tmp / 'exec.json'; mk.make(BASE, PROD_PREFLIGHT, out); r = CO.load_json(out)   # the reviewed base + the pinned production preflight
    if mutate: mutate(r)
    CO.save_json(out, r); return r, CO.sha(out)


def test_release_gate(prod_preflight, tmp_path, monkeypatch):
    before = _guarded(); reached = []
    monkeypatch.setattr(NT, 'execute', lambda *a, **k: reached.append(1) or 'EXECUTED')
    r = CO.load_json(BASE); r['native_te']['stage'] = 'run'
    with pytest.raises(NT.PixelsNotReleased): NT.run(r, 'x', tmp_path / 'o1', log=lambda *a: None)
    r, s = _exec_recipe(tmp_path / 'a', prod_preflight, lambda r: r['native_te'].update(workers=8))
    with pytest.raises(RuntimeError, match=r"beyond the release fields: \['workers'\]"): NT.run(r, s, tmp_path / 'o2', log=lambda *a: None)
    r, s = _exec_recipe(tmp_path / 'b', prod_preflight, lambda r: r['native_te']['preflight_record'].update(sha256='0' * 64))
    with pytest.raises(RuntimeError, match='preflight record is missing or differs'): NT.run(r, s, tmp_path / 'o3', log=lambda *a: None)
    r, s = _exec_recipe(tmp_path / 'c', prod_preflight, lambda r: r['native_te']['reviewed_base'].update(sha256='0' * 64))
    with pytest.raises(RuntimeError, match='reviewed base recipe'): NT.run(r, s, tmp_path / 'o4', log=lambda *a: None)
    r, s = _exec_recipe(tmp_path / 'd', prod_preflight)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(RuntimeError, match='CUDA_VISIBLE_DEVICES'): NT.run(r, s, tmp_path / 'o5', log=lambda *a: None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    assert NT.run(r, s, tmp_path / 'o6', log=lambda *a: None) == 'EXECUTED' and reached == [1]   # a correct release reaches execution (stubbed here: no pixel)
    monkeypatch.setattr(NT, 'test_identity', lambda *a, **k: 'drifted')
    with pytest.raises(RuntimeError, match='differ from the reviewed preflight'): NT.run(r, s, tmp_path / 'o7', log=lambda *a: None)
    assert reached == [1] and _guarded() == before


def test_binding_refusals(tmp_path):
    r = CO.load_json(BASE); r['native_te']['expected']['membership_digest'] = '0' * 64
    with pytest.raises(RuntimeError, match='membership_digest differs from the reviewed'): NT.run(r, 'x', tmp_path / 'a', log=lambda *a: None)
    r = CO.load_json(BASE); r['native_te']['plan']['manifest_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='generation manifest'): NT.run(r, 'x', tmp_path / 'b', log=lambda *a: None)
    r = CO.load_json(BASE); r['native_te']['thresholds'] = dict(r['native_te']['thresholds'], min_faces=60)
    with pytest.raises(RuntimeError, match='thresholds unchanged'): NT.run(r, 'x', tmp_path / 'c', log=lambda *a: None)
    r = CO.load_json(BASE); r['native_te']['pixels_released'] = True
    with pytest.raises(RuntimeError, match='pixels_released false'): NT.run(r, 'x', tmp_path / 'd', log=lambda *a: None)
    T = pd.read_parquet(Path(CO.load_json(BASE)['native_te']['plan']['record']).parent / 't1_membership.parquet'); p = tmp_path / 'm.parquet'; T.iloc[1:].to_parquet(p)
    with pytest.raises(RuntimeError, match='membership digest differs'): NT.membership(p, CO.load_json(BASE)['native_te']['expected']['membership_digest'], '/x/images.parquet')


def test_import_closure_and_recipe_core():
    CO.import_closure(NT.CODE, NT.PACKAGES)
    r = CO.load_json(BASE); e = copy.deepcopy(r); e['native_te'].update(stage='run', pixels_released=True, reviewed_base={}, preflight_record={}); assert NT.recipe_core(e) == NT.recipe_core(r)
    e['native_te']['faces'] = [0]; assert NT.recipe_core(e) != NT.recipe_core(r)


# ------------------------------------------------------------------------------------------------ bounded, non-re-entrant history locking (a11 progress finding)
def test_reentrant_history_acquisition_refuses_at_once(tmp_path):
    """The deadlock Codex observed: code inside execute reopening the history it holds. It now refuses immediately (no wait on itself)."""
    ctx = _world(tmp_path); real = ctx['producer']; t = {}
    def reopening(items, folder, workers, log):
        t0 = time.monotonic()
        try: NT.open_history_bounded(ctx['history'], 30.0)
        finally: t['s'] = time.monotonic() - t0
        return real(items, folder, workers, log)
    ctx['producer'] = reopening
    with pytest.raises(EX.HistoryRefused, match='already held by this process'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)
    assert t['s'] < 1.0 and not NT._HELD   # refused at once; the outer lock was released on the way out
    ctx['producer'] = real; NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)   # the registration made before the refusal is recovered, then the run completes
    assert sum(e == 'register' for e, _ in _events(ctx)) == 1 and CO.load_json(tmp_path / 'out/exposure.json')['registration'] == 'recovered'


def test_history_lock_held_elsewhere_refuses_within_the_bound(tmp_path):
    ctx = _world(tmp_path); ctx['lock_timeout_s'] = 1.5; lock = Path(ctx['history']['root']).parent / f'.{Path(ctx["history"]["root"]).name}.lock'
    holder = subprocess.Popen([sys.executable, '-c', f"import fcntl,time,sys; f=open({str(lock)!r},'w'); fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == 'locked'
        def never(*a, **k): raise AssertionError('producer reached without the history lock')
        ctx['producer'] = never; ev = _events(ctx); t0 = time.monotonic()
        with pytest.raises(EX.HistoryRefused, match='not acquired within'): NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)
        assert 1.4 <= time.monotonic() - t0 < 10.0 and _events(ctx) == ev and not NT._HELD
        t0 = time.monotonic()
        with pytest.raises(EX.HistoryRefused, match='not acquired within'): NT.preflight(dict(ctx, membership_digest='x', thresholds_equal_d3=True), tmp_path / 'pre', 'rsha', dict(x=1), log=lambda *a: None)
        assert time.monotonic() - t0 < 10.0
    finally: holder.kill(); holder.wait()
    ctx['producer'] = CM.produce_features; ctx['lock_timeout_s'] = 10.0; NT.execute(ctx, tmp_path / 'out', 'rsha', dict(x=1), log=lambda *a: None)   # released by the other process: the same run proceeds


# ------------------------------------------------------------------------------------------------ a12: the executed T1
def test_executed_t1_outputs_authenticate_and_live_reuse_refuses_after_t1b(monkeypatch):
    """The released run is complete and registered. Since the a17 T1b registration the live history extends T1's pin by another test's event, so
    rerunning the T1 execution recipe refuses before any write or pixel (stale pool; by design). The executed outputs still authenticate against
    their receipt, this code and the live history's registration."""
    before = _guarded()
    def never(*a, **k): raise AssertionError('producer reached')
    monkeypatch.setattr(CM, 'produce_features', never); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with pytest.raises(EX.HistoryRefused, match='later event other than'): NT.run(CO.load_json(EXEC), CO.sha(EXEC), CO.BULK / 'a11_native_te', log=lambda *a: None)
    assert _guarded() == before
    sd = CO.BULK / 'a11_native_te/native_te'; rec = CO.load_json(sd / 'native_te.json')['receipt']; res = CO.load_json(sd / 'results.json'); fm = CO.load_json(sd / 'features_manifest.json'); ex = CO.load_json(sd / 'exposure.json')
    assert rec['stage'] == 'native_te' and rec['recipe_sha256'] == CO.sha(EXEC) and rec['code'] == CO.code_hashes(NT.CODE) and all(CO.sha(sd / e['path']) == e['sha256'] for e in rec['outputs'].values())
    h = CO.load_json(EXEC)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); EX.require_registered(H, ex['test_identity'], ex['units'])
    finally: H.__exit__()
    assert res['views'] == 1190 and res['verified'] + res['refused'] == 1190 and len(fm['refused']) == res['refused'] and ex['registration'] == 'registered' and ex['name'] == CO.load_json(PROD_PREFLIGHT.parent / 'preflight.json')['entry_name']
    Tt = pd.read_parquet(sd / 'tilt.parquet'); ok = Tt[Tt.est_ok & ~Tt.observation_id.isin(set(fm['refused']))]
    for f, n in ((0, 'back'), (2, 'front')): assert res['per_face'][n]['te_fresh_t1']['faces'] == int((ok.face == f).sum()) and res['per_face'][n]['te_a1_preserved']['supported'] is False
