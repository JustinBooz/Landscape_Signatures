"""Certification of the P4 exact-id metadata driver (a15 build; a16 source-evidence repair, Codex A15-P1; NO request released). A separate process (own
import-closure identity). Real sockets are refused; fake connections stand behind the REAL transport, interpreter and ledger. Requests run only against
scratch copies of the authorization ledger.

Exercised:
  * the plan on the frozen pre-run ledger (a scratch copy): exact, the live ledger untouched;
  * the release gate;
  * charging of retries, refused redirects and server waits;
  * the slack-only retry rule;
  * exact-id refusal and the position envelope;
  * resume with zero new requests;
  * a cap stop that never overspends.
The live ledger must be byte-identical afterwards."""
import copy, gzip, json, math, re, shutil, socket, sys
from pathlib import Path
from urllib.parse import unquote
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, p4_refresh as PR, screen_budget as SB, transport as TR, raw_records as RR

BASE = CO.WORK / 'acquisition_recipe_a15_p4_refresh.json'


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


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
            def request(s, method, target, headers=None): router.calls.append((host, target)); s.r = Resp(*router.respond(host, target, headers or {}))
            def getresponse(s): return s.r
            def close(s): pass
        return Conn()


class Clock:
    def __init__(self): self.t = 1.9e9
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


def _live(): r = CO.load_json(BASE); return Path(r['provider_screen']['ledger']['path'])


PRE_P4 = CO.WORK / 'generations/a16/records/provider_ledger/a1_screen_ledger.jsonl'   # the authorization ledger frozen BEFORE the released a17 P4 run (490 events): the state the plan was made at


def _env(tmp, caps=None, empty=False):
    """A scratch copy of the authorization ledger (its full current state), its own registry and raw store; or, with caps, a FRESH synthetic
    authorization with an empty ledger (cap-stop known answers)."""
    r = copy.deepcopy(CO.load_json(BASE)); led = tmp / 'ledger.jsonl'; ps = r['provider_screen']
    if caps is None:
        led.write_bytes(PRE_P4.read_bytes())   # the frozen pre-P4 state (the live ledger holds the executed a17 run)
        with SB.ScreenLedger(led, caps=ps['caps'], anchor=tmp / 'tmp_anchor.json') as L0: st = L0.state()
        (tmp / 'tmp_anchor.json').unlink(missing_ok=True)
    else:
        ps['caps'] = caps; ps['authorization'] = dict(ps['authorization'], id='synthetic-cap-stop'); st = dict(events=0, head='0' * 64)
    ps['ledger'] = dict(path=str(led), registered_state=st); ps['raw_store_root'] = str(tmp / 'raw'); SB.register(r, lambda *a: None, tmp / 'reg'); return r


def _plan(tmp, r):
    rp = tmp / 'base.json'; CO.save_json(rp, r); PR.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None, registry=tmp / 'reg'); return rp, tmp / 'out' / PR.S_PLAN_NAME


def _exec_recipe(r, rp, sd):
    e = copy.deepcopy(r); e['p4_refresh'].update(stage='run', reviewed_base=dict(path=str(rp), sha256=CO.sha(rp)), preflight_record=dict(path=str(sd / f'{PR.S_PLAN_NAME}.json'), sha256=CO.sha(sd / f'{PR.S_PLAN_NAME}.json'))); e['provider_screen']['network'] = True; return e


def _photometa(pid, lat, lon, heading=40.0):
    msg = [[1], [None, pid], [None, None, None, [[[[256, 512]], [[2048, 4096]]], [512, 512]]], None, None, [[None, [[None, None, lat, lon], [430.0], [heading, 90.0, 0.0]]]], [None] * 7 + [[2021, 8]]]
    return (")]}'\n" + json.dumps([None, [msg]])).encode()


def _respond_factory(K, behave):
    from pyproj import Transformer
    tr = Transformer.from_crs(2056, 4326, always_xy=True); pos = {r.provider_id: (r.e, r.n) for r in K.itertuples(index=False)}; seen = {}
    def respond(host, target, headers):
        pid = re.search(r'2s([A-Za-z0-9_\-]{8,})', unquote(target)).group(1); n = seen[pid] = seen.get(pid, 0) + 1; b = behave.get(pid, 'ok')
        if b == '429_then_ok' and n == 1 or b == '429': return 429, b'slow down', {'retry-after': '2'}
        if b == 'redirect': return 302, b'', {'location': 'https://elsewhere.example/x'}
        e, nn = pos[pid]
        if b == 'far': e += 60.0
        lon, lat = tr.transform(e, nn); return 200, _photometa('AAAAAAAAAAAAAAAAAAAAAA' if b == 'other_id' else pid, lat, lon), {}
    return respond


# ------------------------------------------------------------------------------------------------ the plan (live ledger, read-only)
def test_plan_on_the_frozen_pre_p4_ledger_is_read_only_and_exact(tmp_path):
    h0 = CO.sha(_live()); r = _env(tmp_path); rp, sd = _plan(tmp_path, r); pl = CO.load_json(sd / 'plan.json'); K = pd.read_parquet(sd / 'keys.parquet')
    assert pl['admitted']['digest'] == CO.load_json(CO.BULK / 'a16_p4/p4_plan/plan.json')['admitted']['digest']   # the reviewed plan, reproduced from the frozen pre-run ledger
    with SB.ledger_for(r, tmp_path / 'reg') as L: c = L.caps; ga = L.totals('google')[0]; ta = L.totals()[0]
    cap = min(c['providers']['google']['attempts'] - ga, c['total']['attempts'] - ta); assert pl['capacity_first_attempts'] == cap and pl['network'] is False and 'NO request' in pl['status']
    adm = K[K.admitted]; assert len(adm) <= cap and pl['attempts']['retry_slack'] == cap - len(adm) and not pl['full_scope']['fits']
    assert (adm.scope == 'planned_setting_capture').sum() == 61 and K[K.scope == 'planned_setting_capture'].admitted.all()   # scope A first, whole
    co = K[K.scope == 'fresh_validation_cohort']; assert (co.groupby('group').admitted.nunique() == 1).all()   # complete groups only
    left = cap - 61; exp = []
    for g, gg in co.sort_values(['group_order', 'capture']).groupby('group_order', sort=True):
        if len(gg) <= left: exp.append(gg.group.iloc[0]); left -= len(gg)
    assert sorted(set(adm[adm.scope == 'fresh_validation_cohort'].group)) == sorted(exp) and pl['admitted']['digest'] == CO.digest(adm.key.tolist())
    assert K.key.str.startswith('a15p4_pano_').all() and (K.key == 'a15p4_pano_' + K.provider_id).all() and K.block_positive.all() and len(pl['a1_projection_cross_check']) == 11
    assert CO.sha(_live()) == h0   # nothing reserved, nothing appended


# ------------------------------------------------------------------------------------------------ the release gate
def test_release_gate_refusals(tmp_path):
    r = _env(tmp_path); rp, sd = _plan(tmp_path, r); h = CO.sha(Path(r['provider_screen']['ledger']['path'])); run = lambda e: PR.run(e, 'x', tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg', http=lambda *a, **k: (_ for _ in ()).throw(AssertionError('request sent')))
    e = _exec_recipe(r, rp, sd); e['provider_screen']['network'] = False
    with pytest.raises(PR.NetworkNotReleased): run(e)
    e = copy.deepcopy(r); e['provider_screen']['network'] = True
    with pytest.raises(RuntimeError, match='network false'): run(e)
    e = _exec_recipe(r, rp, sd); e['p4_refresh']['position_tolerance_m'] = 30.0
    with pytest.raises(RuntimeError, match='beyond the release fields'): run(e)
    e = _exec_recipe(r, rp, sd); e['p4_refresh']['preflight_record']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='plan record is missing or differs'): run(e)
    with SB.ledger_for(r, tmp_path / 'reg') as L:   # another spender moves the ledger after the reviewed plan
        a, per = L.reserve('google', 'pano', 'pano_unrelated', dict(provider='google', key='pano_unrelated', deps='other')); L.complete(a, 10, dict(key='pano_unrelated', state='ok', wire_bytes=10, seconds=0.1))
    with pytest.raises(RuntimeError, match='moved since the reviewed plan'): run(_exec_recipe(r, rp, sd))
    assert CO.sha(Path(r['provider_screen']['ledger']['path'])) != h   # only the scratch copy moved


# ------------------------------------------------------------------------------------------------ execution on a scratch ledger copy
def test_run_charges_retries_and_redirects_refuses_other_ids_and_resumes(tmp_path):
    h_live = CO.sha(_live()); r = _env(tmp_path); rp, sd = _plan(tmp_path, r); K = pd.read_parquet(sd / 'keys.parquet'); adm = K[K.admitted].sort_values('order'); ids = adm.provider_id.tolist()
    behave = {ids[0]: '429_then_ok', ids[1]: 'redirect', ids[2]: 'other_id', ids[3]: 'far', ids[4]: '429'}
    router = Router(_respond_factory(K, behave)); http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory); clock = Clock(); e = _exec_recipe(r, rp, sd)
    with SB.ledger_for(r, tmp_path / 'reg') as L: before = (L.totals()[0], L.totals('google')[0])
    PR.run(e, 'x', tmp_path / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp_path / 'reg')
    rep = CO.load_json(tmp_path / 'out' / PR.S_RUN_NAME / 'report.json'); it = {x['key']: x for x in rep['items']}; k = lambda i: 'a15p4_pano_' + ids[i]; cap = CO.load_json(sd / 'plan.json')['capacity_first_attempts']
    with SB.ledger_for(r, tmp_path / 'reg') as L:
        after = (L.totals()[0], L.totals('google')[0]); per_key = {x: L.totals('google', key=x)[0] for x in adm.key}; caps = L.caps
    assert after[0] - before[0] == len(router.calls) == len(adm) + 1 == cap and after[1] <= caps['providers']['google']['attempts'] and max(per_key.values()) <= caps['per_key_attempts']   # every request charged; the slack (1) spent on the first retryable key
    assert it[k(0)]['state'] == 'ok' and it[k(0)]['attempts'] == 2 and it[k(0)]['admitted_record']   # 429, then retried from the slack
    assert it[k(4)]['state'] == 'budget_exhausted' and it[k(4)]['attempts'] == 1 and it[k(4)]['note'] == 'http_429'   # a second retryable key: the slack is spent, not retried; the ledger reports the exhausted allowance
    assert it[k(1)]['state'] == 'final_failure' and it[k(1)]['note'] == 'redirect_refused' and it[k(1)]['attempts'] == 1   # refused unread, charged
    assert it[k(2)]['state'] == 'final_failure' and it[k(2)]['note'] == 'returned_another_panorama' and not it[k(2)]['admitted_record']   # exact identity
    assert it[k(3)]['state'] == 'ok' and not it[k(3)]['admitted_record'] and it[k(3)]['source_record_sha256'] is None   # outside its own envelope: nothing stored
    good = [x for x in rep['items'] if x['admitted_record']]; st = RR.Store(tmp_path / 'raw'); assert len(good) == len(adm) - 4
    for x in good[:5]: rec = st.get(x['source_record_sha256']); assert rec['provider_id'] == x['key'].replace('a15p4_pano_', '') and rec['request']['key'] == x['key']
    n = len(router.calls); PR.run(e, 'x', tmp_path / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp_path / 'reg'); assert len(router.calls) == n   # completed: reuse, zero requests
    shutil.rmtree(tmp_path / 'out' / PR.S_RUN_NAME); PR.run(e, 'x', tmp_path / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp_path / 'reg')
    assert len(router.calls) == n and CO.load_json(tmp_path / 'out' / PR.S_RUN_NAME / 'report.json')['items'] == rep['items']   # resumed from the ledger alone: zero requests
    assert CO.sha(_live()) == h_live


def test_cap_stop_never_overspends(tmp_path):
    caps = copy.deepcopy(CO.load_json(BASE)['provider_screen']['caps']); caps['providers']['google']['attempts'] = 3; caps['total']['wire_bytes'] = caps['per_attempt']['wire_bytes'] + 250   # synthetic answers measure ~170 B on the wire: the third reservation cannot fit
    r = _env(tmp_path, caps=caps); rp, sd = _plan(tmp_path, r); pl = CO.load_json(sd / 'plan.json'); K = pd.read_parquet(sd / 'keys.parquet')
    assert pl['capacity_first_attempts'] == 3 and pl['admitted']['keys'] == 3 and pl['admitted']['cohort'] == 0   # scope A prefix only
    router = Router(_respond_factory(K, {})); http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory); clock = Clock()
    PR.run(_exec_recipe(r, rp, sd), 'x', tmp_path / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp_path / 'reg')
    rep = CO.load_json(tmp_path / 'out' / PR.S_RUN_NAME / 'report.json'); states = [x['state'] for x in rep['items']]
    with SB.ledger_for(r, tmp_path / 'reg') as L: tot = L.totals(); c = L.caps
    assert tot[2] <= c['total']['wire_bytes'] and tot[0] == 2 == len(router.calls) and states == ['ok', 'ok', 'budget_exhausted']   # the byte cap stops the plan before any overspend; the third admitted key is never sent


# ------------------------------------------------------------------------------------------------ source evidence on every resume path (a16; Codex A15-P1)
def _small(tmp, google=12):
    caps = copy.deepcopy(CO.load_json(BASE)['provider_screen']['caps']); caps['providers']['google']['attempts'] = google
    r = _env(tmp, caps=caps); rp, sd = _plan(tmp, r); K = pd.read_parquet(sd / 'keys.parquet'); router = Router(_respond_factory(K, {})); clock = Clock()
    http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory); e = _exec_recipe(r, rp, sd)
    go = lambda: PR.run(e, 'x', tmp / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp / 'reg')
    return r, sd, K, router, go


def _ledger_state(r, tmp):
    with SB.ledger_for(r, tmp / 'reg') as L: return L.state()


def _admitted_records(tmp):
    rep = CO.load_json(tmp / 'out' / PR.S_RUN_NAME / 'report.json'); st = RR.Store(tmp / 'raw')
    return [st.path(x['source_record_sha256']) for x in rep['items'] if x['source_record_sha256']]


@pytest.mark.parametrize('damage, w', [('delete', 'is missing'), ('corrupt', 'corrupt')])
def test_completed_reuse_and_ledger_rebuild_authenticate_every_source_record(tmp_path, damage, w):
    r, sd, K, router, go = _small(tmp_path); go(); n = len(router.calls); recs = _admitted_records(tmp_path); assert n == 12 and len(recs) == 12
    rep0 = CO.load_json(tmp_path / 'out' / PR.S_RUN_NAME / 'report.json'); assert all(x['source_verified'] for x in rep0['items']) and rep0['sources']['n'] == 12
    go(); assert len(router.calls) == n   # valid completed reuse: authenticated, zero requests
    f = recs[5]; good = f.read_bytes(); st0 = _ledger_state(r, tmp_path)
    if damage == 'delete': f.unlink()
    else: f.write_bytes(good.replace(b'"google"', b'"googlE"', 1))
    with pytest.raises(RR.SourceRecordRefused, match=w): go()   # completed reuse
    shutil.rmtree(tmp_path / 'out' / PR.S_RUN_NAME)
    with pytest.raises(RR.SourceRecordRefused, match=w): go()   # ledger-only rebuild
    assert len(router.calls) == n and _ledger_state(r, tmp_path) == st0 and not (tmp_path / 'out' / PR.S_RUN_NAME / 'report.json').exists()   # no refetch, no reservation, nothing dropped or rewritten
    f.write_bytes(good); go(); assert len(router.calls) == n   # restored: rebuilt from the ledger and the authenticated store with zero requests
    rep1 = CO.load_json(tmp_path / 'out' / PR.S_RUN_NAME / 'report.json'); assert rep1['items'] == rep0['items'] and rep1['sources'] == rep0['sources']


def test_partial_resume_authenticates_before_any_new_reservation(tmp_path, monkeypatch):
    r, sd, K, router, go = _small(tmp_path); real = PR.attempt_once; calls = []
    def crashing(*a, **k):
        calls.append(1)
        if len(calls) == 7: raise RuntimeError('simulated crash between attempts')
        return real(*a, **k)
    monkeypatch.setattr(PR, 'attempt_once', crashing)
    with pytest.raises(RuntimeError, match='simulated crash'): go()
    monkeypatch.setattr(PR, 'attempt_once', real); n = len(router.calls); assert n == 6
    st = RR.Store(tmp_path / 'raw'); f = sorted((tmp_path / 'raw').glob('*/*.json'))[0]; good = f.read_bytes(); f.unlink(); st0 = _ledger_state(r, tmp_path)
    with pytest.raises(RR.SourceRecordRefused, match='is missing'): go()
    assert len(router.calls) == n and _ledger_state(r, tmp_path) == st0   # refused BEFORE any new reservation or request
    f.write_bytes(good); go(); assert len(router.calls) == 12   # restored: the resume completes the remaining 6 keys only
    assert len(_admitted_records(tmp_path)) == 12


@pytest.mark.parametrize('field, mutate, w', [
    ('request key', lambda rec: rec['request'].update(key='a15p4_pano_SOMEOTHERPANO000000000'), 'request key'),
    ('panorama', lambda rec: rec.update(provider_id='SOMEOTHERPANO000000000'), 'panorama'),
    ('body', lambda rec: rec['request'].update(body_sha256='0' * 64), 'response body'),
    ('parser', lambda rec: rec['parser'].update(providers_py_sha256='1' * 64), 'parser'),
    ('endpoint', lambda rec: rec['request'].update(path='/other/endpoint'), 'endpoint'),
    ('admission', lambda rec: rec['admission'].update(plan_ids='p4:another_capture'), 'admission envelope'),
])
def test_wrong_bound_source_records_refuse(tmp_path, monkeypatch, field, mutate, w):
    r, sd, K, router, go = _small(tmp_path); target = 'a15p4_pano_' + K[K.admitted].sort_values('order').provider_id.iloc[3]; real = RR.Store.put
    def put(self, rec):
        if rec.get('request', {}).get('key') == target: rec = copy.deepcopy(rec); mutate(rec)
        return real(self, rec)
    monkeypatch.setattr(RR.Store, 'put', put)
    with pytest.raises(PR.SourceEvidenceRefused, match=w): go()   # a writer binding fault is caught before the receipt
    assert not (tmp_path / 'out' / PR.S_RUN_NAME / f'{PR.S_RUN_NAME}.json').exists()
    monkeypatch.setattr(RR.Store, 'put', real); n = len(router.calls); st0 = _ledger_state(r, tmp_path)
    with pytest.raises(PR.SourceEvidenceRefused, match=w): go()   # and on resume, before any new reservation
    assert len(router.calls) == n and _ledger_state(r, tmp_path) == st0


def test_admitted_answer_without_a_source_record_refuses(tmp_path, monkeypatch):
    r, sd, K, router, go = _small(tmp_path); real = PR.P.Sink.put
    monkeypatch.setattr(PR.P.Sink, 'put', lambda self, *a, **k: None if self.key.endswith(K[K.admitted].sort_values('order').provider_id.iloc[2]) else real(self, *a, **k))
    with pytest.raises(PR.SourceEvidenceRefused, match='references no source record'): go()
    monkeypatch.setattr(PR.P.Sink, 'put', real); n = len(router.calls)
    with pytest.raises(PR.SourceEvidenceRefused, match='references no source record'): go()
    assert len(router.calls) == n


# ------------------------------------------------------------------------------------------------ a17: the executed P4 run
EXEC = CO.WORK / 'acquisition_recipe_a17_p4_refresh_execution.json'


def test_executed_p4_completed_reuse_authenticates_sources_and_sends_nothing():
    """The released run is complete: rerunning the exact execution recipe passes the gate (the live ledger extends the plan's state only by this
    plan's own keys), authenticates all admitted source records and the receipt's source manifest, and sends no request."""
    h0 = CO.sha(_live()); r = CO.load_json(EXEC)
    rec = PR.run(r, CO.sha(EXEC), CO.BULK / 'a16_p4', log=lambda *a: None, http=lambda *a, **k: (_ for _ in ()).throw(AssertionError('request sent on completed reuse')))
    rep = CO.load_json(CO.BULK / 'a16_p4' / PR.S_RUN_NAME / 'report.json'); st = RR.Store(r['provider_screen']['raw_store_root'])
    assert rec['receipt']['stage'] == PR.S_RUN_NAME and rec['sources'] == rep['sources'] and rep['sources']['n'] == len([x for x in rep['items'] if x['source_record_sha256']]) and len(rep['items']) == 106
    for x in rep['items']:
        if x['source_record_sha256']: s = st.get(x['source_record_sha256']); assert s['request']['key'] == x['key'] and s['provider_id'] == x['key'].replace('a15p4_pano_', '')
    assert CO.sha(_live()) == h0
