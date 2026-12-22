"""Certification of the G2-P parity executor (a21; Codex a20 review; NOT executed on real data). Fake tile server behind the REAL transport and
ledger, scratch authorizations (P1 and G2-D as frozen scratch copies), a scratch exposure history, synthetic equirects rendered by the PINNED producer.
No corpus pixel, no real tile, no network.

  * tile plan known answers: zoom choice, grid, refusals without sizes / above the tile cap / not 2:1;
  * the pinned streetlevel tile header set;
  * tile interpreter: non-JPEG and wrong-size bodies are final failures; good bodies are stored content-addressed;
  * fetch: one attempt per tile, redirects charged, completed reuse with zero requests; a corrupt stored body refuses before any reservation;
    the closed phases unchanged;
  * compare: identical producer re-render PASSES; a 1 px shift, a 0.5 deg rotation or a heavy JPEG fail; the development entry is registered
    before the first stored crop is read; a missing tile never gets stitched around."""
import copy, gzip, io, json, math, re, shutil, socket, sys, importlib.util
from pathlib import Path
from urllib.parse import unquote, urlsplit, parse_qsl
import numpy as np, pandas as pd, pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_parity as GP, screen_budget as SB, transport as TR, raw_records as RR

W = CO.WORK; G2D = W / 'acquisition_recipe_a19_g2_d.json'; P1_RECIPE = W / 'acquisition_recipe_a17_p4_refresh_execution.json'; P1_FROZEN = W / 'generations/a17/records/provider_ledger/a1_screen_ledger.jsonl'
G2D_EXEC = W / 'acquisition_recipe_a21_g2_d_execution.json'


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


def _producer():
    src = CO.load_json(W / 'acquisition_recipe_a19_prep.json')['prep19']['files_producer']; assert CO.sha(src['path']) == src['working_sha256']
    spec = importlib.util.spec_from_file_location('reproject_fix_pinned_test', src['path']); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.equi_to_pers


def _equirect(seed, w=1024, h=512):
    rng = np.random.default_rng(seed); lo = rng.uniform(0, 255, (h // 16, w // 16, 3)).astype(np.float32)
    return Image.fromarray(np.asarray(Image.fromarray(lo.astype(np.uint8)).resize((w, h), Image.BICUBIC)))


def _jpeg(im, q=95): b = io.BytesIO(); im.save(b, format='JPEG', quality=q); return b.getvalue()


class Router:
    def __init__(self, respond): self.calls = []; self.respond = respond
    def factory(self, host, timeout):
        router = self
        class Resp:
            def __init__(s, status, body, hdrs): s.status = status; s.data = gzip.compress(body, mtime=0) if status == 200 else body; s.h = {'content-length': str(len(s.data)), **({'content-encoding': 'gzip'} if status == 200 else {}), **hdrs}; s.length = len(s.data)
            def getheader(s, k): return s.h.get(k.lower())
            def read1(s, n): c = s.data[:n]; s.data = s.data[n:]; s.length = len(s.data); return c
        class Conn:
            sock = None; raw = None; deadline = None
            def request(s, method, target, headers=None): router.calls.append((host, target, dict(headers or {}))); s.r = Resp(*router.respond(host, target, headers or {}))
            def getresponse(s): return s.r
            def close(s): pass
        return Conn()


class Clock:
    def __init__(self): self.t = 1.9e9
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


# ------------------------------------------------------------------------------------------------ pure parts
def test_tile_plan_known_answers_and_refusals():
    six = [[512, 256], [1024, 512], [2048, 1024], [4096, 2048], [8192, 4096], [16384, 8192]]
    rec = dict(a=dict(provider_id='PA', image_sizes=six, tile_size=[512, 512]), b=dict(provider_id='PB', image_sizes=[[512, 256], [1024, 512]], tile_size=[512, 512]), c=dict(provider_id='PC', image_sizes=None, tile_size=[512, 512]),
               d=dict(provider_id='PD', image_sizes=[[512, 256], [1024, 600]], tile_size=[512, 512]))
    T, ref = GP.tile_plan(rec, ['a', 'b', 'c', 'd', 'e'], 32)
    assert (T[T.capture == 'a'].zoom == 3).all() and len(T[T.capture == 'a']) == 32 and set(zip(T[T.capture == 'a'].x, T[T.capture == 'a'].y)) == {(x, y) for x in range(8) for y in range(4)}   # zoom 3 = 4096 x 2048 = 8 x 4 tiles
    assert len(T[T.capture == 'b']) == 2 and (T[T.capture == 'b'].zoom == 1).all() and T.key.is_unique and T.key.iloc[0] == 'g2p_PA_3_0_0'
    why = {r['capture']: r['why'] for r in ref}; assert 'never guessed' in why['c'] and '2:1' in why['d'] and 'no admitted' in why['e']
    assert GP.tile_plan(rec, ['a'], 31)[0].empty and '32 tiles > 31' in GP.tile_plan(rec, ['a'], 31)[1][0]['why']
    assert GP.pinned_headers_ok() and set(GP.entry_for(T.iloc[0])['params']) == {'cb_client', 'panoid', 'x', 'y', 'zoom', 'nbt', 'fover'}


def test_tile_interpreter(tmp_path):
    st = RR.Store(tmp_path / 'raw'); t = pd.DataFrame([dict(key='k', tile_w=512, tile_h=512)]).iloc[0]; f = GP.tile_interpreter(t, st)
    ok = dict(outcome='ok', status=200, body=_jpeg(_equirect(1, 512, 512)), headers={})
    s, res, note = f(ok); assert s == 'ok' and st.get_bytes(res['records'][0]['tile_sha256']) == ok['body']
    assert f(dict(ok, body=b'<html>'))[:3:2] == ('final_failure', 'not_a_jpeg') and f(dict(ok, body=_jpeg(_equirect(1, 256, 256))))[0] == 'final_failure' and f(dict(ok, body=b'\xff\xd8broken'))[2] == 'undecodable'


def test_compare_known_answers():
    render = _producer(); eq = _equirect(7); tiles = {(x, 0): _jpeg(eq.crop((x * 512, 0, x * 512 + 512, 512)), q=100) for x in range(2)}
    tr = pd.Series(dict(width=1024, height=512, tile_w=512, tile_h=512)); PINS = CO.load_json(G2D)['provider_screen']['streetlevel_pins']; stitched = GP.stitch(tiles, 1024, 512, 512, 512, PINS)
    views = pd.DataFrame([dict(observation_id=v, provider_view=v) for v in GP.YAW])
    stored = {v: np.asarray(Image.open(io.BytesIO(_jpeg(render(stitched, GP.YAW[v], 90.0), q=90))).convert('RGB')) for v in GP.YAW}   # the producer's own JPEG quality (90)
    rows = GP.compare_capture(tiles, tr, views, render, lambda v: stored[v.provider_view], PINS); assert all(r['passed'] for r in rows) and max(r['shift_px'] for r in rows) < 0.1
    shifted = {v: np.roll(s, 1, axis=1) for v, s in stored.items()}; assert not any(r['passed'] for r in GP.compare_capture(tiles, tr, views, render, lambda v: shifted[v.provider_view], PINS))
    rot = {v: np.asarray(Image.fromarray(s).rotate(0.5, resample=Image.BICUBIC)) for v, s in stored.items()}; assert not any(r['passed'] for r in GP.compare_capture(tiles, tr, views, render, lambda v: rot[v.provider_view], PINS))
    bad = {v: np.asarray(Image.open(io.BytesIO(_jpeg(render(stitched, GP.YAW[v], 90.0), q=3))).convert('RGB')) for v in GP.YAW}; assert not any(r['passed'] for r in GP.compare_capture(tiles, tr, views, render, lambda v: bad[v.provider_view], PINS))


# ------------------------------------------------------------------------------------------------ fetch + compare on scratch authorizations
def _closed_phase(tmp, recipe_path, ledger_src, name):
    r = copy.deepcopy(CO.load_json(recipe_path)); led = tmp / f'{name}.jsonl'; led.write_bytes(Path(ledger_src).read_bytes()); ps = r['provider_screen']
    with SB.ScreenLedger(led, caps=ps['caps'], anchor=tmp / 'tmp_anchor.json') as L0: st = L0.state()
    (tmp / 'tmp_anchor.json').unlink(missing_ok=True); ps['ledger'] = dict(path=str(led), registered_state=st); ps['authorization'] = dict(ps['authorization'], id=f'{ps["authorization"]["id"]}-scratch-{name}'); reg = tmp / f'reg_{name}'; SB.register(r, lambda *a: None, reg)
    rp = tmp / f'{name}_recipe.json'; CO.save_json(rp, r); return dict(name=name, recipe=dict(path=str(rp), sha256=CO.sha(rp)), final_state=st, registry=str(reg))


def _env(tmp):
    tmp.mkdir(parents=True, exist_ok=True); g2d = CO.load_json(G2D_EXEC)['provider_screen']['ledger']['path']
    priors = [_closed_phase(tmp, P1_RECIPE, P1_FROZEN, 'p1'), _closed_phase(tmp, G2D_EXEC, g2d, 'g2d')]
    rec = {'c1': dict(provider_id='PANOAAAAAAAAAAAAAAAAAA', image_sizes=[[512, 256], [1024, 512]], tile_size=[512, 512]), 'c2': dict(provider_id='PANOBBBBBBBBBBBBBBBBBB', image_sizes=[[512, 256], [1024, 512]], tile_size=[512, 512])}
    T, _ = GP.tile_plan(rec, ['c1', 'c2'], 32); base = CO.load_json(G2D); ps = copy.deepcopy(base['provider_screen'])
    ps.update(authorization=dict(id=f'synthetic-g2p-{tmp.name}', tranche='G2', phase='G2-P'), ledger=dict(path=str(tmp / 'g2p.jsonl'), registered_state=dict(events=0, head='0' * 64)), raw_store_root=str(tmp / 'raw'), network=False)
    n = len(T); ps['caps'] = dict(total=dict(attempts=n + 1, decoded_bytes=4 * 2 ** 20, wire_bytes=4 * 2 ** 20, active_s=n * 100), per_attempt=dict(decoded_bytes=2 ** 20, wire_bytes=2 ** 20, deadline_s=90.0), per_key_attempts=2, capability_attempts=0, max_wait_s=900.0, providers=dict(google=dict(attempts=n + 1, interval_s=1.0)))
    H = EX.History(tmp / 'h', [tmp / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='g2p test', imports=[])); EX.register(H, dict(schema=EX.SCHEMA, name='t1b_front_synthetic', test_identity='t1b', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c1', 'c2'], units=['capture:c1', 'capture:c2'], closure={})); hs = H.state(); H.__exit__()
    entry = dict(schema=EX.SCHEMA, name='g2p_dev2_synthetic', test_identity=CO.digest('g2p'), mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, reuses=['t1b_front_synthetic'], captures=['c1', 'c2'], units=['capture:c1', 'capture:c2'], new_pixel_reads=8, reanalysis_of=None, recipe_sha256=CO.digest('r'), source_identity=CO.digest(CO.code_hashes(GP.CODE)), closure=dict(m6='synthetic'))
    views = {c: [dict(observation_id=f'{c}_{v}', provider_view=v) for v in GP.YAW] for c in ('c1', 'c2')}
    r = dict(schema='synthetic-g2p', provider_screen=ps, exposure_history=dict(root=str(tmp / 'h'), anchors=[str(tmp / 'anchor.json')], expected=hs),
             g2p=dict(stage='plan', captures=['c1', 'c2'], max_tiles_per_panorama=32, expected=dict(tiles=n, tiles_digest=CO.digest(T.key.tolist())), prior_phases=priors, g2d={}, development_entry=entry, views=views, lock_timeout_s=5.0))
    SB.register(r, lambda *a: None, tmp / 'reg'); eqs = {rec[c]['provider_id']: _equirect(i + 3) for i, c in enumerate(('c1', 'c2'))}
    return r, rec, T, eqs


def _respond(eqs, behave):
    def respond(host, target, headers):
        q = dict(parse_qsl(urlsplit(target).query)); key = (q['panoid'], q['x']); b = behave.get(key, 'ok')
        if b == 'redirect': return 302, b'', {'location': 'https://elsewhere.example/x'}
        x = int(q['x']); im = eqs[q['panoid']].crop((x * 512, 0, x * 512 + 512, 512)); return 200, (b'<html>' if b == 'html' else _jpeg(im, q=100)), {}
    return respond


def _run(tmp, r, rec, router=None, **kw):
    clock = Clock(); http = (lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory)) if router else None
    return GP.run(r, kw.pop('rsha', 'x'), tmp / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp / 'reg', rec_override=lambda rr: rec, **kw)


def _stage(r, rp, sd, stage, network):
    e = copy.deepcopy(r); e['g2p'].update(stage=stage, reviewed_base=dict(path=str(rp), sha256=CO.sha(rp)), preflight_record=dict(path=str(sd / 'g2p_plan.json'), sha256=CO.sha(sd / 'g2p_plan.json'))); e['provider_screen']['network'] = network; return e


def test_fetch_resume_corruption_redirect_and_compare_end_to_end(tmp_path):
    p1_live = CO.sha(CO.load_json(P1_RECIPE)['provider_screen']['ledger']['path']); r, rec, T, eqs = _env(tmp_path); rp = tmp_path / 'base.json'; CO.save_json(rp, r)
    GP.run(r, CO.sha(rp), tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg', rec_override=lambda rr: rec); sd = tmp_path / 'out/g2p_plan'; pl = CO.load_json(sd / 'plan.json')
    assert pl['tiles'] == 4 and pl['attempts']['max_attempts'] == 5 and [p['name'] for p in pl['prior']] == ['p1', 'g2d'] and pl['headers'] == sorted(GP.TILE_HEADERS)
    with pytest.raises(GP.GR.NetworkNotReleased): _run(tmp_path, _stage(r, rp, sd, 'fetch', False), rec)
    router = Router(_respond(eqs, {('PANOBBBBBBBBBBBBBBBBBB', '1'): 'redirect'})); ex = _stage(r, rp, sd, 'fetch', True); _run(tmp_path, ex, rec, router)
    rep = CO.load_json(tmp_path / 'out/g2p_fetch/report.json'); assert rep['bodies'] == 3 and len(router.calls) == 4 and rep['states'][f'g2p_PANOBBBBBBBBBBBBBBBBBB_1_1_0'] == 'final_failure'   # 4 first attempts; a refused redirect is charged and final (never retried)
    assert all(c[2].get('Referer') == 'https://www.google.com/' and c[2].get('Origin') == 'https://www.google.com' for c in router.calls)   # the pinned streetlevel tile headers
    n = len(router.calls); _run(tmp_path, ex, rec, router); assert len(router.calls) == n   # completed reuse: zero requests
    body = next(p for p in (tmp_path / 'raw/bytes').rglob('*') if p.is_file()); good = body.read_bytes(); body.chmod(0o644); body.write_bytes(good[:-10] + b'0' * 10)
    shutil.rmtree(tmp_path / 'out/g2p_fetch')
    with pytest.raises(Exception, match='digest|differs|corrupt'): _run(tmp_path, ex, rec, router)
    assert len(router.calls) == n; body.write_bytes(good); _run(tmp_path, ex, rec, router); assert len(router.calls) == n   # restored: rebuilt from the ledger, zero requests
    render = _producer(); stored = {}
    for c, pid in (('c1', 'PANOAAAAAAAAAAAAAAAAAA'), ('c2', 'PANOBBBBBBBBBBBBBBBBBB')):
        for v in GP.YAW: stored[f'{c}_{v}'] = np.asarray(Image.open(io.BytesIO(_jpeg(render(eqs[pid], GP.YAW[v], 90.0), q=90))).convert('RGB'))
    reads = []
    def read_crop(v):
        names = [json.loads(l).get('name', '') for l in (tmp_path / 'h/chain.jsonl').read_text().splitlines()]; assert 'g2p_dev2_synthetic' in names, 'a stored crop was read before registration'
        reads.append(v.observation_id); return stored[v.observation_id]
    _run(tmp_path, _stage(r, rp, sd, 'compare', False), rec, render=render, read_crop=read_crop)
    vd = CO.load_json(tmp_path / 'out/g2p_compare/verdict.json'); Mx = pd.read_parquet(tmp_path / 'out/g2p_compare/metrics.parquet')
    assert vd['recovered'] is False and set(Mx[Mx.capture == 'c1'].passed) == {True} and Mx[Mx.capture == 'c2'].why.iloc[0].startswith('a tile is missing') and len(reads) == 4   # c2 lost a tile (refused redirect): never stitched around
    assert 'functional parity' in vd['scope'] and CO.sha(CO.load_json(P1_RECIPE)['provider_screen']['ledger']['path']) == p1_live
