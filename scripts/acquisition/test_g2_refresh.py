"""Certification of the G2 phase metadata driver (a19; Codex a18 review A18-P1; NO request released). A separate process (own import-closure identity).
Real sockets are refused; fake connections stand behind the REAL transport, interpreter and ledger. Every run uses a scratch phase authorization,
a scratch copy of the CLOSED a1 ledger as prior phase P1 (its frozen a17 copy), and a scratch raw store; the live ledger, the live registry and the
reviews tree must be byte-identical afterwards.

Exercised:
  * the plan on the real G2-D key table: exact keys, caps, cumulative accounting, no reservation;
  * refusals: release gate, prior phase moved, phase ledger moved, foreign authorization phase, key list / digest, the old ledger as phase ledger,
    caps too small, a non-positive block key;
  * a run: retries only from the slack, refused redirects charged, exact-id refusal, the position envelope, completed reuse and ledger-only rebuild
    with zero requests, cumulative totals;
  * a crash between attempts, then a resume that authenticates the stored source records before any new reservation;
  * a byte cap that stops the phase without overspending."""
import copy, gzip, json, math, re, shutil, socket, sys
from pathlib import Path
from urllib.parse import unquote
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, g2_refresh as GR, p4_refresh as PR, screen_budget as SB, transport as TR, raw_records as RR

BASE = CO.WORK / 'acquisition_recipe_a19_g2_d.json'
P1_RECIPE = CO.WORK / 'acquisition_recipe_a17_p4_refresh_execution.json'
P1_FROZEN = CO.WORK / 'generations/a17/records/provider_ledger/a1_screen_ledger.jsonl'   # the closed a1 ledger as frozen after the a17 run (807 events)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)


def _guarded():
    p1 = CO.load_json(P1_RECIPE)['provider_screen']['ledger']['path']; reg = CO.WORK / 'provider_authorizations'
    return dict(p1=CO.sha(p1), registry=sorted(p.name for p in reg.iterdir()), ledgers=sorted(p.name for p in (CO.WORK / 'provider_ledger').iterdir()), reviews=sorted(str(p) for p in (CO.WORK / 'reviews').rglob('*')))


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


def _caps(keys, per_attempt, mean, retry_share, deadline, interval, max_wait):
    """The g2_plan.metadata_caps formula (re-stated here: the driver's import closure excludes the planning module)."""
    n = int(keys + math.ceil(retry_share * keys)); tb = int(n * mean + per_attempt)
    return dict(total=dict(attempts=n, decoded_bytes=tb, wire_bytes=tb, active_s=int(math.ceil(n * (deadline + interval)))), per_attempt=dict(decoded_bytes=int(per_attempt), wire_bytes=int(per_attempt), deadline_s=float(deadline)),
                per_key_attempts=2, capability_attempts=0, max_wait_s=float(max_wait), providers=dict(google=dict(attempts=n, interval_s=float(interval))))


def _prep_record(tmp, K):
    """A synthetic prep stage record holding a key table (pinned by record digest and receipt output digest, as the real one is)."""
    d = tmp / 'prep'; d.mkdir(parents=True, exist_ok=True); CO.save_parquet(K, d / 'g2d_keys.parquet')
    CO.save_json(d / 'prep_a19.json', dict(receipt=dict(stage='prep_a19', outputs=dict(g2d_keys=dict(path='g2d_keys.parquet', sha256=CO.sha(d / 'g2d_keys.parquet'))))))
    return dict(record=str(d / 'prep_a19.json'), record_sha256=CO.sha(d / 'prep_a19.json'), output='g2d_keys')


def _env(tmp, n_keys=8, caps=None, K=None):
    """Scratch: a copy of the closed a1 ledger registered as P1 (its own recipe + registry), and a fresh G2-D authorization for the first n_keys of
    the real G2-D key table (or K)."""
    tmp.mkdir(parents=True, exist_ok=True); p1 = copy.deepcopy(CO.load_json(P1_RECIPE)); led1 = tmp / 'p1.jsonl'; led1.write_bytes(P1_FROZEN.read_bytes()); ps1 = p1['provider_screen']
    with SB.ScreenLedger(led1, caps=ps1['caps'], anchor=tmp / 'tmp_anchor.json') as L0: st1 = L0.state()
    (tmp / 'tmp_anchor.json').unlink(missing_ok=True); ps1['ledger'] = dict(path=str(led1), registered_state=st1); SB.register(p1, lambda *a: None, tmp / 'reg1'); p1r = tmp / 'p1_recipe.json'; CO.save_json(p1r, p1)
    r = copy.deepcopy(CO.load_json(BASE)); prep = CO.load_json(Path(r['g2']['keys']['record'])); kp = Path(r['g2']['keys']['record']).parent / prep['receipt']['outputs']['g2d_keys']['path']
    if K is None: K = pd.read_parquet(kp).sort_values('order').head(n_keys).reset_index(drop=True); K['order'] = range(len(K))
    ps = r['provider_screen']; ps['ledger'] = dict(path=str(tmp / 'g2d.jsonl'), registered_state=dict(events=0, head='0' * 64)); ps['raw_store_root'] = str(tmp / 'raw')
    ps['caps'] = caps or _caps(len(K), 262144, 32768, 0.25, 90.0, 1.0, 900.0); ps['authorization'] = dict(ps['authorization'], id=f'synthetic-{tmp.name}')
    r['g2'].update(keys=_prep_record(tmp, K), expected=dict(keys=len(K), digest=CO.digest(('g2d_pano_' + K.provider_id.astype(str)).tolist())),
                   prior_phases=[dict(name='P1', recipe=dict(path=str(p1r), sha256=CO.sha(p1r)), final_state=st1, registry=str(tmp / 'reg1'))])
    SB.register(r, lambda *a: None, tmp / 'reg'); return r, K, led1


def _plan(tmp, r):
    rp = tmp / 'base.json'; CO.save_json(rp, r); GR.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None, registry=tmp / 'reg'); return rp, tmp / 'out' / GR.S_PLAN_NAME


def _exec(r, rp, sd):
    e = copy.deepcopy(r); e['g2'].update(stage='run', reviewed_base=dict(path=str(rp), sha256=CO.sha(rp)), preflight_record=dict(path=str(sd / f'{GR.S_PLAN_NAME}.json'), sha256=CO.sha(sd / f'{GR.S_PLAN_NAME}.json'))); e['provider_screen']['network'] = True; return e


def _go(tmp, e, router, clock):
    http = lambda *a, **k: TR.get(*a, **k, connection_factory=router.factory)
    return GR.run(e, 'x', tmp / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp / 'reg')


def _state(r, tmp):
    with SB.ledger_for(r, tmp / 'reg') as L: return L.state()


# ------------------------------------------------------------------------------------------------ the plan
def test_plan_on_the_real_g2d_table_is_exact_cumulative_and_reserves_nothing(tmp_path):
    g0 = _guarded(); base = CO.load_json(BASE); prep = CO.load_json(Path(base['g2']['keys']['record'])); kp = Path(base['g2']['keys']['record']).parent / prep['receipt']['outputs']['g2d_keys']['path']
    K = pd.read_parquet(kp); r, K, led1 = _env(tmp_path, K=K.sort_values('order').reset_index(drop=True)); r['provider_screen']['caps'] = base['provider_screen']['caps']   # the reviewed caps for 299 keys
    shutil.rmtree(tmp_path / 'reg'); SB.register(r, lambda *a: None, tmp_path / 'reg'); rp, sd = _plan(tmp_path, r); pl = CO.load_json(sd / 'plan.json')
    assert pl['keys']['n'] == 299 == base['g2']['expected']['keys'] and pl['keys']['digest'] == base['g2']['expected']['digest'] and pl['network'] is False and 'NO request' in pl['status']
    assert pl['attempts'] == dict(first_attempts=299, retry_slack=30, max_attempts=329, worst_case_active_s=pl['attempts']['worst_case_active_s'], active_fits=True)
    p1 = pl['cumulative']['prior'][0]; assert p1['attempts'] == 272 and p1['google_attempts'] == 199 and p1['ledger']['events'] == 807 and p1['state'] == 'final'
    assert pl['cumulative']['maximum_after_this_phase']['attempts'] == 272 + 329 and pl['cumulative']['maximum_after_this_phase']['google_attempts'] == 199 + 329
    assert _state(r, tmp_path) == dict(events=0, head='0' * 64) and CO.sha(led1) == CO.sha(P1_FROZEN) and _guarded() == g0


# ------------------------------------------------------------------------------------------------ refusals
def test_release_gate_and_prior_phase_refusals(tmp_path):
    r, K, led1 = _env(tmp_path); rp, sd = _plan(tmp_path, r); never = lambda *a, **k: (_ for _ in ()).throw(AssertionError('request sent'))
    run = lambda e: GR.run(e, 'x', tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg', http=never)
    e = _exec(r, rp, sd); e['provider_screen']['network'] = False
    with pytest.raises(GR.NetworkNotReleased): run(e)
    e = copy.deepcopy(r); e['provider_screen']['network'] = True
    with pytest.raises(RuntimeError, match='network false'): run(e)
    e = _exec(r, rp, sd); e['g2']['position_tolerance_m'] = 30.0
    with pytest.raises(RuntimeError, match='beyond the release fields'): run(e)
    e = _exec(r, rp, sd); e['g2']['preflight_record']['sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='plan record is missing or differs'): run(e)
    with SB.ledger_for(r, tmp_path / 'reg') as L:   # another spender moves the phase ledger after the reviewed plan
        a, per = L.reserve('google', 'pano', 'pano_unrelated', dict(provider='google', key='pano_unrelated', deps='other')); L.complete(a, 10, dict(key='pano_unrelated', state='ok', wire_bytes=10, seconds=0.1))
    with pytest.raises(RuntimeError, match='moved since the reviewed plan'): run(_exec(r, rp, sd))
    r2, K2, led2 = _env(tmp_path / 'b'); rp2, sd2 = _plan(tmp_path / 'b', r2); p1 = CO.load_json(r2['g2']['prior_phases'][0]['recipe']['path'])
    with SB.ledger_for(p1, tmp_path / 'b/reg1') as L:   # the CLOSED allowance moves
        a, per = L.reserve('google', 'pano', 'pano_late', dict(provider='google', key='pano_late', deps='other')); L.complete(a, 10, dict(key='pano_late', state='ok', wire_bytes=10, seconds=0.1))
    with pytest.raises(RuntimeError, match='not at its pinned final state'): GR.run(_exec(r2, rp2, sd2), 'x', tmp_path / 'b/out', log=lambda *a: None, registry=tmp_path / 'b/reg', http=never)
    shutil.rmtree(tmp_path / 'b/out')
    with pytest.raises(RuntimeError, match='not at its pinned final state'): _plan(tmp_path / 'b', r2)   # and a new plan


def test_authorization_key_ledger_and_cap_refusals(tmp_path):
    r, K, led1 = _env(tmp_path); run = lambda e: GR.run(e, 'x', tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg')
    e = copy.deepcopy(r); e['provider_screen']['authorization']['phase'] = 'G2-V'
    with pytest.raises(RuntimeError, match='does not name this G2 phase'): run(e)
    e = copy.deepcopy(r); e['g2']['expected']['digest'] = '0' * 64
    with pytest.raises(RuntimeError, match='differs from the reviewed phase table'): run(e)
    e = copy.deepcopy(r); e['g2']['keys']['record_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='stage record differs from its pin'): run(e)
    e = copy.deepcopy(r); e['g2']['phase'] = 'G2-X'
    with pytest.raises(RuntimeError, match='unknown G2 phase'): run(e)
    e = copy.deepcopy(r); p1 = CO.load_json(e['g2']['prior_phases'][0]['recipe']['path']); e['provider_screen']['ledger'] = copy.deepcopy(p1['provider_screen']['ledger']); e['provider_screen']['authorization']['id'] = 'synthetic-reuse-old'
    SB.register(e, lambda *a: None, tmp_path / 'reg')
    with pytest.raises(RuntimeError, match='closed earlier phase'): run(e)   # a new tranche never extends the old allowance
    t = tmp_path / 'small'; r3, K3, _ = _env(t, caps=_caps(4, 262144, 32768, 0.0, 90.0, 1.0, 900.0))   # caps for 4 keys, 8 keys listed
    with pytest.raises(RuntimeError, match='re-size the phase'): _plan(t, r3)
    t = tmp_path / 'neg'; Kb = pd.read_parquet(Path(CO.load_json(BASE)['g2']['keys']['record']).parent / 'g2d_keys.parquet').sort_values('order').head(3).reset_index(drop=True); Kb['order'] = range(3); Kb.loc[1, 'block_positive'] = False
    r4, _, _ = _env(t, K=Kb)
    with pytest.raises(RuntimeError, match='non-positive block'): _plan(t, r4)


# ------------------------------------------------------------------------------------------------ execution on scratch ledgers
def test_run_states_slack_retries_exact_identity_envelope_reuse_and_cumulative(tmp_path):
    g0 = _guarded(); r, K, led1 = _env(tmp_path, caps=_caps(8, 262144, 32768, 0.125, 90.0, 1.0, 900.0)); rp, sd = _plan(tmp_path, r); ids = K.provider_id.tolist()   # 8 keys + 1 retry of slack
    behave = {ids[0]: '429_then_ok', ids[1]: 'redirect', ids[2]: 'other_id', ids[3]: 'far', ids[4]: '429'}; router = Router(_respond_factory(K, behave)); clock = Clock(); e = _exec(r, rp, sd)
    _go(tmp_path, e, router, clock); rep = CO.load_json(tmp_path / 'out' / GR.S_RUN_NAME / 'report.json'); it = {x['key']: x for x in rep['items']}; k = lambda i: 'g2d_pano_' + ids[i]
    assert len(router.calls) == 9 and it[k(0)]['state'] == 'ok' and it[k(0)]['attempts'] == 2 and it[k(0)]['admitted_record']   # the single slack attempt retried the first retryable key
    assert it[k(4)]['state'] == 'budget_exhausted' and it[k(4)]['attempts'] == 1 and it[k(1)]['note'] == 'redirect_refused' and it[k(2)]['note'] == 'returned_another_panorama' and not it[k(3)]['admitted_record']
    good = [x for x in rep['items'] if x['admitted_record']]; assert len(good) == 4 and all(x['source_verified'] for x in good)
    st = RR.Store(tmp_path / 'raw')
    for x in good: rec = st.get(x['source_record_sha256']); assert rec['request']['key'] == x['key'] and 'G2-D:' in rec['admission']['plan_ids']
    c = rep['cumulative']; assert c['prior'][0]['attempts'] == 272 and c['this_phase']['attempts'] == 9 and c['total']['attempts'] == 281 and c['total']['google_attempts'] == 208
    n = len(router.calls); _go(tmp_path, e, router, clock); assert len(router.calls) == n   # completed reuse: zero requests
    shutil.rmtree(tmp_path / 'out' / GR.S_RUN_NAME); _go(tmp_path, e, router, clock); assert len(router.calls) == n and CO.load_json(tmp_path / 'out' / GR.S_RUN_NAME / 'report.json')['items'] == rep['items']   # ledger-only rebuild
    assert CO.sha(led1) == CO.sha(P1_FROZEN) and _guarded() == g0   # the closed allowance (copy) and every live file untouched


def test_crash_then_resume_authenticates_sources_before_any_new_reservation(tmp_path, monkeypatch):
    r, K, led1 = _env(tmp_path, n_keys=10); rp, sd = _plan(tmp_path, r); router = Router(_respond_factory(K, {})); clock = Clock(); e = _exec(r, rp, sd); real = PR.attempt_once; calls = []
    def crashing(*a, **k):
        calls.append(1)
        if len(calls) == 5: raise RuntimeError('simulated crash between attempts')
        return real(*a, **k)
    monkeypatch.setattr(PR, 'attempt_once', crashing)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, e, router, clock)
    monkeypatch.setattr(PR, 'attempt_once', real); n = len(router.calls); assert n == 4
    f = sorted((tmp_path / 'raw').glob('*/*.json'))[0]; good = f.read_bytes(); f.unlink(); st0 = _state(r, tmp_path)
    with pytest.raises(RR.SourceRecordRefused, match='is missing'): _go(tmp_path, e, router, clock)
    assert len(router.calls) == n and _state(r, tmp_path) == st0   # refused BEFORE any new reservation or request
    f.write_bytes(good.replace(b'"google"', b'"googlE"', 1))
    with pytest.raises(RR.SourceRecordRefused, match='corrupt'): _go(tmp_path, e, router, clock)
    f.write_bytes(good); _go(tmp_path, e, router, clock); assert len(router.calls) == 10   # the resume completes the remaining keys only: one first attempt per key
    with SB.ledger_for(r, tmp_path / 'reg') as L: assert all(L.totals('google', key='g2d_pano_' + p)[0] == 1 for p in K.provider_id)


def test_byte_cap_stops_the_phase_without_overspending(tmp_path):
    caps = _caps(3, 262144, 32768, 0.0, 90.0, 1.0, 900.0); caps['total']['wire_bytes'] = caps['per_attempt']['wire_bytes'] + 250   # synthetic answers measure ~170 B on the wire
    r, K, led1 = _env(tmp_path, n_keys=3, caps=caps); rp, sd = _plan(tmp_path, r); router = Router(_respond_factory(K, {})); clock = Clock()
    _go(tmp_path, _exec(r, rp, sd), router, clock); rep = CO.load_json(tmp_path / 'out' / GR.S_RUN_NAME / 'report.json')
    with SB.ledger_for(r, tmp_path / 'reg') as L: tot = L.totals(); c = L.caps
    assert tot[2] <= c['total']['wire_bytes'] and len(router.calls) == 2 and [x['state'] for x in rep['items']] == ['ok', 'ok', 'budget_exhausted']
