"""Certification of the G2-P parity executor v3 (a23; Codex a22 review A22-P1). The complete v2 battery is run against v3 unchanged (only the module
import differs), plus the A22-P1 completed-reuse cases at the end. NOT executed beyond the plan. Fixtures:
  - the a21 fake tile server behind the REAL transport and ledger;
  - scratch authorizations, with P1 and G2-D as frozen scratch copies;
  - a scratch exposure history;
  - synthetic equirects rendered by the PINNED producer.
No corpus pixel, no real tile, no network.

  * A22-P1: completed compare reuse checks the history rule FIRST.
      - A later fresh registration or a later non-registration (import) event refuses reuse, with no crop read and nothing registered.
      - Unchanged history and a later development-only registration are accepted.
      - The exact-registration check is kept: an absent own registration refuses and is never added.
      - The reviewer's probe_reuse scenario refuses.
  * A21-P1: the reviewer's probe (tampered plan.json, pinned receipt unchanged) now refuses, for fetch AND compare, before any reservation. So
    does each of:
      - a missing plan output;
      - a tampered tile table;
      - a plan whose tile geometry differs from the live plan (same keys);
      - a plan made from other inputs;
      - a capacity outside the caps.
  * verify_bodies on crafted ledgers, each refused:
      - a substituted body (another tile's bytes);
      - a body hash differing from the completion;
      - a missing, empty or multiple result record;
      - wrong dimensions (recorded or stored);
      - changed dependencies or request coordinates;
      - a foreign endpoint;
      - two ok completions;
      - a missing stored body;
      - records on a non-ok completion.
    The exact binding passes.
  * Ledger history:
      - a foreign extension refuses fetch reuse and compare before registration;
      - an own-key event after the completed fetch refuses compare;
      - compare without a completed fetch refuses.
  * Development identity:
      - an entry that does not follow from the recipe and code refuses before anything is opened;
      - compare registers before the first crop;
      - completed compare reuse is read-only and refuses when the registration is absent, never registering it;
      - a later fresh registration refuses compare, a later development-only one does not."""
import copy, hashlib, importlib.util, io, json, shutil, socket, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_parity_v3 as GP2, g2_dev_v2 as GD2, screen_budget as SB, transport as TR, raw_records as RR, providers as P   # v3 under the v2 battery

_spec = importlib.util.spec_from_file_location('g2p_a21_test_helpers', Path(__file__).with_name('test_g2_parity.py')); H21 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(H21)   # the a21 fake server and fixtures, unchanged


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


REC = {'c1': dict(provider_id='PANOAAAAAAAAAAAAAAAAAA', image_sizes=[[512, 256], [1024, 512]], tile_size=[512, 512]), 'c2': dict(provider_id='PANOBBBBBBBBBBBBBBBBBB', image_sizes=[[512, 256], [1024, 512]], tile_size=[512, 512])}


def _env(tmp):
    tmp.mkdir(parents=True, exist_ok=True); g2d = CO.load_json(H21.G2D_EXEC)['provider_screen']['ledger']['path']
    priors = [H21._closed_phase(tmp, H21.P1_RECIPE, H21.P1_FROZEN, 'p1'), H21._closed_phase(tmp, H21.G2D_EXEC, g2d, 'g2d')]
    rec = copy.deepcopy(REC); T, _ = GP2.tile_plan(rec, ['c1', 'c2'], 32); ps = copy.deepcopy(CO.load_json(H21.G2D)['provider_screen'])
    ps.update(authorization=dict(id=f'synthetic-g2p-v3-{tmp.name}', tranche='G2', phase='G2-P'), ledger=dict(path=str(tmp / 'g2p.jsonl'), registered_state=dict(events=0, head='0' * 64)), raw_store_root=str(tmp / 'raw'), network=False)
    n = len(T); ps['caps'] = dict(total=dict(attempts=n + 3, decoded_bytes=4 * 2 ** 20, wire_bytes=4 * 2 ** 20, active_s=n * 100), per_attempt=dict(decoded_bytes=2 ** 20, wire_bytes=2 ** 20, deadline_s=90.0), per_key_attempts=2, capability_attempts=0, max_wait_s=900.0, providers=dict(google=dict(attempts=n + 3, interval_s=1.0)))
    H = EX.History(tmp / 'h', [tmp / 'anchor.json']); H.__enter__(); H.initialize(dict(authorization='scratch', statement='g2p v2 test', imports=[]))
    EX.register(H, dict(schema=EX.SCHEMA, name='t1b_front_synthetic', test_identity='t1b', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c1', 'c2', 'c3'], units=['capture:c1', 'capture:c2', 'capture:c3'], closure={})); hs = H.state(); H.__exit__()
    views = {c: [dict(observation_id=f'{c}_{v}', provider_view=v) for v in GP2.YAW] for c in ('c1', 'c2')}
    r = dict(schema='synthetic-g2p-v2', provider_screen=ps, exposure_history=dict(root=str(tmp / 'h'), anchors=[str(tmp / 'anchor.json')], expected=hs),
             g2p=dict(stage='plan', captures=['c1', 'c2'], max_tiles_per_panorama=32, expected=dict(tiles=n, tiles_digest=CO.digest(T.key.tolist())), prior_phases=priors, g2d={}, views=views, lock_timeout_s=5.0))
    r['g2p']['development_entry'] = GP2.development_entry(r, ['capture:c1', 'capture:c2'], ['t1b_front_synthetic'], dict(m6='synthetic'))
    SB.register(r, lambda *a: None, tmp / 'reg'); eqs = {rec[c]['provider_id']: H21._equirect(i + 3) for i, c in enumerate(('c1', 'c2'))}
    rp = tmp / 'base.json'; CO.save_json(rp, r); return r, rp, rec, T, eqs


def _run(tmp, r, rec, router=None, **kw):
    clock = H21.Clock(); http = (lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory)) if router else None; live = kw.pop('rec', rec)
    return GP2.run(r, kw.pop('rsha', 'x'), tmp / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp / 'reg', rec_override=lambda rr: live, **kw)


def _stage(r, rp, tmp, stage, network):
    sd = tmp / 'out/g2p_plan'; e = copy.deepcopy(r); e['g2p'].update(stage=stage, reviewed_base=dict(path=str(rp), sha256=CO.sha(rp)), preflight_record=dict(path=str(sd / 'g2p_plan.json'), sha256=CO.sha(sd / 'g2p_plan.json'))); e['provider_screen']['network'] = network; return e


def _plan(tmp):
    r, rp, rec, T, eqs = _env(tmp); GP2.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None, registry=tmp / 'reg', rec_override=lambda rr: rec); return r, rp, rec, T, eqs


def _state(tmp, r):
    with SB.ledger_for(r, tmp / 'reg') as L: return L.state()


def _hist(r):
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return H.state(), [e['name'] for e in H.entries()]
    finally: H.__exit__()


def _render_crops(eqs):
    render = H21._producer(); stored = {}
    for c, pid in (('c1', 'PANOAAAAAAAAAAAAAAAAAA'), ('c2', 'PANOBBBBBBBBBBBBBBBBBB')):
        for v in GP2.YAW: stored[f'{c}_{v}'] = np.asarray(Image.open(io.BytesIO(H21._jpeg(render(eqs[pid], GP2.YAW[v], 90.0), q=90))).convert('RGB'))
    return render, stored


# ------------------------------------------------------------------------------------------------ A21-P1: the plan is authenticated before use
def test_reviewer_probe_and_plan_output_tampering_refuse_before_any_side_effect(tmp_path):
    r, rp, rec, T, eqs = _plan(tmp_path); sd = tmp_path / 'out/g2p_plan'; st0 = _state(tmp_path, r); h0 = _hist(r)
    for stage, net in (('fetch', True), ('compare', False)):
        ex = _stage(r, rp, tmp_path, stage, net)
        p = sd / 'plan.json'; good = p.read_bytes(); d = CO.load_json(p); d['attempts']['max_attempts'] = 999; d['criterion']['max_mean_abs'] = 999; CO.save_json(p, d)   # the reviewer's probe
        with SB.ledger_for(ex, tmp_path / 'reg') as L:
            with pytest.raises(GP2.BindingRefused, match='plan output plan differs from its receipt'): GP2.gate(ex, L, T, _inputs(ex, tmp_path, T), stage)
        with pytest.raises(GP2.BindingRefused, match='differs from its receipt'): _run(tmp_path, ex, rec)
        p.write_bytes(good)
        t = sd / 'tiles.parquet'; tg = t.read_bytes(); t.unlink()
        with pytest.raises(GP2.BindingRefused, match='output tiles is missing'): _run(tmp_path, ex, rec)
        Tp = pd.read_parquet(io.BytesIO(tg)); Tp.iloc[[0, 1]] = Tp.iloc[[1, 0]].values; Tp.to_parquet(t, index=False)
        with pytest.raises(GP2.BindingRefused, match='differs from its receipt'): _run(tmp_path, ex, rec)
        t.write_bytes(tg)
    rec2 = copy.deepcopy(rec); rec2['c1']['image_sizes'] = [[512, 256], [1000, 500]]   # same keys (2 x 1 tiles), other canvas geometry
    with pytest.raises(GP2.BindingRefused, match='identity, order or geometry'): _run(tmp_path, _stage(r, rp, tmp_path, 'fetch', True), rec2)
    ex = _stage(r, rp, tmp_path, 'fetch', True); ex['provider_screen']['timeouts'] = dict(ex['provider_screen']['timeouts'], read_timeout=1.0)
    with pytest.raises(GP2.BindingRefused, match='beyond the release fields|differs from the identity of this recipe'): _run(tmp_path, ex, rec)   # a non-release change also changes the development identity, which refuses first
    assert _state(tmp_path, r) == st0 and _hist(r) == h0 and not (tmp_path / 'raw').exists()   # no reservation, no registration, no body


def _inputs(recipe, tmp, T):
    cfg = recipe['provider_screen']; priors = GP2.GP1.prior_check(recipe)
    deps = CO.digest(dict(code=CO.code_hashes(GP2.CODE), streetlevel=cfg['streetlevel_pins'], headers=GP2.TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    return dict(ledger_binding=SB.binding(recipe), tiles_digest=CO.digest(T.key.tolist()), deps=deps, prior=[{k: p[k] for k in ('name', 'ledger')} for p in priors])


def test_plan_from_other_inputs_or_out_of_cap_capacity_refuses(tmp_path):
    r, rp, rec, T, eqs = _plan(tmp_path); ex = _stage(r, rp, tmp_path, 'fetch', True); good = _inputs(ex, tmp_path, T)
    with SB.ledger_for(ex, tmp_path / 'reg') as L:
        with pytest.raises(GP2.BindingRefused, match='other inputs'): GP2.authenticated_plan(ex, CO.sha(rp), dict(good, deps='0' * 64), T)
        pl, cap = GP2.authenticated_plan(ex, CO.sha(rp), good, T); assert cap == len(T) + 3 and pl['tiles'] == len(T)
        ex2 = copy.deepcopy(ex); ex2['provider_screen']['caps']['total']['attempts'] = len(T) - 1
        with pytest.raises(GP2.BindingRefused, match='outside the phase caps'): GP2.authenticated_plan(ex2, CO.sha(rp), good, T)
        with pytest.raises(GP2.BindingRefused, match='another recipe'): GP2.authenticated_plan(ex, '0' * 64, good, T)


# ------------------------------------------------------------------------------------------------ verify_bodies on crafted ledgers
def _tile_jpeg(eqs, pano, x, size=512): return H21._jpeg(eqs[pano].crop((x * 512, 0, x * 512 + 512, 512)).resize((size, size)), q=100)


def _craft(tmp, r, T, deps, events):
    """events: per tile key, a list of (request mutation, record mutation, result) applied to an exact well-formed attempt."""
    store = RR.Store(r['provider_screen']['raw_store_root'])
    with SB.ledger_for(r, tmp / 'reg') as L:
        for t in T.itertuples(index=False):
            for mut_req, mut_rec, body, result in events.get(t.key, []):
                req = P.request_identity('google', t.key, GP2.entry_for(t), deps); req = mut_req(copy.deepcopy(req)) if mut_req else req
                a, per = L.reserve('google', GP2.TILE_KIND, t.key, req, lambda: 1.9e9)
                if body is None: continue
                d = store.put_bytes(body); rd = dict(key=t.key, state='ok', note='tile', retry_after=None, host=GP2.GP1.TILE_HOST, path=GP2.GP1.TILE_PATH, status=200, headers={}, decoded_bytes=len(body), accounted_bytes=len(body), wire_bytes=len(body), sha256=d, outcome='ok', seconds=0.1)
                rs = result(t, d, body) if callable(result) else result
                L.complete(a, len(body), mut_rec(rd) if mut_rec else rd, result=rs)
    return store


def _good(t, d, body): return dict(records=[dict(key=t.key, pano=str(t.pano), zoom=int(t.zoom), x=int(t.x), y=int(t.y), width=512, height=512, bytes=len(body), tile_sha256=d, body_sha256=d)])


def test_verify_bodies_binds_request_body_record_and_coordinates(tmp_path):
    cases = dict(
        exact=(None, None, None, None),
        substituted=(None, None, 'other_tile', None),
        body_hash=(None, None, None, lambda t, d, b: dict(records=[dict(_good(t, d, b)['records'][0], tile_sha256='0' * 64)])),
        no_record=(None, None, None, dict(records=[])), no_result=(None, None, None, None if False else 'none'),
        two_records=(None, None, None, lambda t, d, b: dict(records=_good(t, d, b)['records'] * 2)),
        dims=(None, None, None, lambda t, d, b: dict(records=[dict(_good(t, d, b)['records'][0], width=256)])), stored_size=(None, None, 'small', None),
        deps=(lambda q: dict(q, deps='0' * 64), None, None, None), coords=(lambda q: dict(q, params=dict(q['params'], x='1')), None, None, None),
        endpoint=(None, lambda rd: dict(rd, host='elsewhere.example'), None, None), two_ok='two_ok', missing_body='missing', nonok_records='nonok')
    want = dict(substituted='bind its tile identity', body_hash='bind its body hash', no_record='exactly one', no_result='exactly one', two_records='exactly one', dims='bind its dimensions', stored_size='not the tile size', deps='another request identity',
                coords='another request identity', endpoint='bind its endpoint', two_ok='2 ok completions', missing_body='stored bytes .* are missing', nonok_records='non-ok completion carries')
    for name, spec in cases.items():
        tmp = tmp_path / name; r, rp, rec, T, eqs = _env(tmp); deps = _inputs(r, tmp, T)['deps']; t0 = T.iloc[0]; pano = str(t0.pano)
        body = _tile_jpeg(eqs, pano, int(t0.x)); other = _tile_jpeg(eqs, pano, 1)
        if spec == 'two_ok': ev = [(None, None, body, _good)] * 2
        elif spec == 'missing': ev = [(None, None, body, _good)]
        elif spec == 'nonok': ev = [(None, lambda rd: dict(rd, state='final_failure'), body, _good)]
        else:
            mq, mr, b, res = spec; b = other if b == 'other_tile' else _tile_jpeg(eqs, pano, int(t0.x), 256) if b == 'small' else body
            res = _good if res is None else (None if res == 'none' else res)
            if name == 'substituted': res = lambda t, d, bb: _good(T.iloc[1], d, bb)   # the other tile's (valid, stored) bytes and record
            if name == 'stored_size': res = lambda t, d, bb: dict(records=[dict(_good(t, d, bb)['records'][0], width=512, height=512)])
            ev = [(mq, mr, b, res)]
        store = _craft(tmp, r, T, deps, {t0.key: ev})
        if spec == 'missing': next(p for p in Path(r['provider_screen']['raw_store_root']).rglob('*') if p.is_file()).unlink()
        with SB.ledger_for(r, tmp / 'reg') as L:
            if name == 'exact': assert GP2.verify_bodies(L, T, store, deps) == {t0.key: hashlib.sha256(body).hexdigest()}; continue
            with pytest.raises(GP2.BindingRefused, match=want[name]): GP2.verify_bodies(L, T, store, deps)


def test_v2_interpreter_records_the_tile_it_answers(tmp_path):
    st = RR.Store(tmp_path / 'raw'); t = pd.DataFrame([dict(key='g2p_P_1_1_0', pano='P', zoom=1, x=1, y=0, tile_w=512, tile_h=512)]).iloc[0]; f = GP2.tile_interpreter(t, st); body = H21._jpeg(H21._equirect(1, 512, 512))
    s, res, note = f(dict(outcome='ok', status=200, body=body, headers={}, sha256=hashlib.sha256(body).hexdigest()))
    assert s == 'ok' and res['records'][0] == dict(key=t.key, pano='P', zoom=1, x=1, y=0, width=512, height=512, bytes=len(body), tile_sha256=hashlib.sha256(body).hexdigest(), body_sha256=hashlib.sha256(body).hexdigest())
    assert f(dict(outcome='ok', status=200, body=body, headers={}, sha256='0' * 64))[2] == 'stored digest differs from the transport body hash'


# ------------------------------------------------------------------------------------------------ fetch, compare, ledger history and identity
def test_fetch_compare_reuse_and_history_bindings(tmp_path):
    r, rp, rec, T, eqs = _plan(tmp_path); router = H21.Router(H21._respond(eqs, {('PANOBBBBBBBBBBBBBBBBBB', '1'): 'redirect'})); fx = _stage(r, rp, tmp_path, 'fetch', True); cx = _stage(r, rp, tmp_path, 'compare', False)
    render, stored = _render_crops(eqs); reads = []
    def read_crop(v):
        names = [json.loads(l).get('name', '') for l in Path(r['exposure_history']['root'], 'chain.jsonl').read_text().splitlines()]; assert r['g2p']['development_entry']['name'] in names, 'a stored crop was read before registration'
        reads.append(v.observation_id); return stored[v.observation_id]
    with pytest.raises(GP2.BindingRefused, match='needs the completed fetch record'): _run(tmp_path, cx, rec, render=render, read_crop=read_crop)
    _run(tmp_path, fx, rec, router); rep = CO.load_json(tmp_path / 'out/g2p_fetch/report.json'); assert rep['bodies'] == 3 and len(router.calls) == 4 and rep['ledger_after'] == _state(tmp_path, r)
    n = len(router.calls); _run(tmp_path, fx, rec, router); assert len(router.calls) == n   # completed reuse: zero requests
    bad = copy.deepcopy(cx); bad['g2p']['development_entry'] = dict(bad['g2p']['development_entry'], recipe_sha256='0' * 64)
    with pytest.raises(GP2.BindingRefused, match='differs from the identity of this recipe and code'): _run(tmp_path, bad, rec, render=render, read_crop=read_crop)
    snap = tmp_path / 'hist_snapshot'; shutil.copytree(tmp_path / 'h', snap / 'h'); shutil.copy2(tmp_path / 'anchor.json', snap / 'anchor.json')
    _run(tmp_path, cx, rec, render=render, read_crop=read_crop); vd = CO.load_json(tmp_path / 'out/g2p_compare/verdict.json'); assert vd['recovered'] is False and len(reads) == 4 and 'never camera qualification' in vd['scope']   # c2 lost a tile: not stitched
    k = len(reads); _run(tmp_path, cx, rec, render=render, read_crop=read_crop); assert len(reads) == k   # completed compare reuse: read-only, no crop read
    h_after = _hist(r); shutil.rmtree(tmp_path / 'h'); shutil.copytree(snap / 'h', tmp_path / 'h'); shutil.copy2(snap / 'anchor.json', tmp_path / 'anchor.json')   # the history as it was before the registration
    with pytest.raises(EX.HistoryRefused, match='no exact registration'): _run(tmp_path, cx, rec, render=render, read_crop=read_crop)
    assert r['g2p']['development_entry']['name'] not in _hist(r)[1] and len(reads) == k   # reuse never registers
    shutil.rmtree(tmp_path / 'h'); shutil.copytree(snap / 'h', tmp_path / 'h'); shutil.copy2(snap / 'anchor.json', tmp_path / 'anchor.json')
    with SB.ledger_for(r, tmp_path / 'reg') as L: L.reserve('google', GP2.TILE_KIND, T.key.iloc[0], dict(foreign=True), lambda: 1.9e9)   # an own-key event after the completed fetch
    with pytest.raises(GP2.BindingRefused, match='not exactly at its completed fetch state|another request identity'): _run(tmp_path, cx, rec, render=render, read_crop=read_crop)
    with SB.ledger_for(r, tmp_path / 'reg') as L: L.reserve('google', GP2.TILE_KIND, 'g2p_FOREIGN_1_0_0', dict(foreign=True), lambda: 1.9e9)   # a foreign key
    for x in (fx, cx):
        with pytest.raises(GP2.BindingRefused, match='moved since the reviewed plan'): _run(tmp_path, x, rec, router, render=render, read_crop=read_crop)
    assert len(router.calls) == n and len(reads) == k and r['g2p']['development_entry']['name'] not in _hist(r)[1]


def test_compare_history_rule_admits_only_development_registrations(tmp_path):
    r, rp, rec, T, eqs = _plan(tmp_path); router = H21.Router(H21._respond(eqs, {})); _run(tmp_path, _stage(r, rp, tmp_path, 'fetch', True), rec, router); cx = _stage(r, rp, tmp_path, 'compare', False); render, stored = _render_crops(eqs)
    snap = tmp_path / 'snap'; shutil.copytree(tmp_path / 'h', snap / 'h'); shutil.copy2(tmp_path / 'anchor.json', snap / 'anchor.json')
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load()
    EX.register(H, dict(schema=EX.SCHEMA, name='fresh_later', test_identity='fl', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c9'], units=['capture:c9'], closure={})); H.__exit__()
    with pytest.raises(EX.HistoryRefused, match='not a development-only entry'): _run(tmp_path, cx, rec, render=render, read_crop=lambda v: (_ for _ in ()).throw(AssertionError('crop read')))
    shutil.rmtree(tmp_path / 'h'); shutil.copytree(snap / 'h', tmp_path / 'h'); shutil.copy2(snap / 'anchor.json', tmp_path / 'anchor.json')
    other = dict(r['g2p']['development_entry'], name='g2dx_dev2_other', test_identity=CO.digest('other'), captures=['c3'], units=['capture:c3'])
    H = NT_open(h); XD2.register(H, other); H.__exit__()
    _run(tmp_path, cx, rec, render=render, read_crop=lambda v: stored[v.observation_id]); vd = CO.load_json(tmp_path / 'out/g2p_compare/verdict.json'); assert vd['recovered'] is True and vd['views'] == 8
    names = _hist(r)[1]; assert names[-2:] == ['g2dx_dev2_other', r['g2p']['development_entry']['name']]


def NT_open(h):
    H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); return H


# ------------------------------------------------------------------------------------------------ A22-P1: completed compare reuse checks the history rule first
def _completed_compare(tmp):
    r, rp, rec, T, eqs = _plan(tmp); _run(tmp, _stage(r, rp, tmp, 'fetch', True), rec, H21.Router(H21._respond(eqs, {}))); cx = _stage(r, rp, tmp, 'compare', False); render, stored = _render_crops(eqs)
    pre = tmp / 'snap_pre'; shutil.copytree(tmp / 'h', pre / 'h'); shutil.copy2(tmp / 'anchor.json', pre / 'anchor.json')   # before the own registration
    _run(tmp, cx, rec, render=render, read_crop=lambda v: stored[v.observation_id]); assert CO.load_json(tmp / 'out/g2p_compare/verdict.json')['recovered'] is True
    post = tmp / 'snap_post'; shutil.copytree(tmp / 'h', post / 'h'); shutil.copy2(tmp / 'anchor.json', post / 'anchor.json')   # with the own registration
    return r, rec, cx, pre, post


def _restore(tmp, snap): shutil.rmtree(tmp / 'h'); shutil.copytree(snap / 'h', tmp / 'h'); shutil.copy2(snap / 'anchor.json', tmp / 'anchor.json')


def _no_pixel(*a): raise AssertionError('a crop / render was attempted on completed reuse')


def test_completed_compare_reuse_refuses_later_fresh_and_non_registration_events(tmp_path):
    r, rec, cx, pre, post = _completed_compare(tmp_path); h = r['exposure_history']
    H = NT_open(h); EX.register(H, dict(schema=EX.SCHEMA, name='fresh_later', test_identity='fl', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c9'], units=['capture:c9'], closure={})); H.__exit__()   # the reviewer's probe_reuse scenario
    n0 = _hist(r)
    with pytest.raises(EX.HistoryRefused, match='not a development-only entry'): _run(tmp_path, cx, rec, render=_no_pixel, read_crop=_no_pixel)
    assert _hist(r) == n0   # nothing registered
    _restore(tmp_path, post); e = dict(schema=EX.SCHEMA, name='imported_later', test_identity='il', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c8'], units=['capture:c8'], closure={})
    H = NT_open(h); H._append(dict(event='import', name=e['name'], entry=e, entry_sha256=EX.entry_digest(e), evidence={}), e); H.__exit__()   # a later non-registration event
    n1 = _hist(r)
    with pytest.raises(EX.HistoryRefused, match='later non-registration event'): _run(tmp_path, cx, rec, render=_no_pixel, read_crop=_no_pixel)
    assert _hist(r) == n1


def test_completed_compare_reuse_accepts_unchanged_and_development_only_extensions_and_keeps_exact_registration(tmp_path):
    r, rec, cx, pre, post = _completed_compare(tmp_path); h = r['exposure_history']; done = CO.load_json(tmp_path / 'out/g2p_compare/g2p_compare.json')
    assert _run(tmp_path, cx, rec, render=_no_pixel, read_crop=_no_pixel) == done   # unchanged history: authenticated reuse, no crop read
    other = dict(r['g2p']['development_entry'], name='g2dx_dev2_other', test_identity=CO.digest('other'), captures=['c3'], units=['capture:c3'])
    H = NT_open(h); XD2.register(H, other); H.__exit__()
    assert _run(tmp_path, cx, rec, render=_no_pixel, read_crop=_no_pixel) == done   # a later development-only registration: accepted
    _restore(tmp_path, pre)   # the own registration absent (a valid earlier history)
    with pytest.raises(EX.HistoryRefused, match='no exact registration'): _run(tmp_path, cx, rec, render=_no_pixel, read_crop=_no_pixel)
    assert r['g2p']['development_entry']['name'] not in _hist(r)[1]   # reuse never registers
