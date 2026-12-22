"""Synthetic certification of the G2-D2 stage-1 executor and the role allocation register (a28; Codex a27 review). It runs in its own process
(own import-closure identity). Real sockets are refused; fake connections stand behind the REAL transport, interpreter and ledger.

Scratch world:
  - a scratch authorization, registry, ledger, raw store and allocation register;
  - a scratch copy of the CLOSED a1 ledger as the closed prior phase;
  - a tranche of whole REAL order-tail groups taken from the reviewed dev_keys.
Expected counts come independently from prep_a27's per-group table. Every live file must be byte-identical afterwards.

Exercised:
  * allocation register known answers: once-only init; register / recovery; overlap refusals; validation guard; tampering; lock-free absent peek;
  * the preflight registers nothing (no binding, ledger, allocation or lock) and states keys, allocation, caps and cumulative totals;
  * preflight refusals:
      - inputs: tranche digests, keys digest, buffer group, existing record, history pin, order pin;
      - registry state: authorization already registered, ledger present, allocation already registered, overlapping allocation;
      - caps: attempt / active / byte caps too small, a moved closed ledger;
  * release-gate refusals before any registration or request: not released, beyond the release fields, preflight record, binding missing /
    other, ledger moved;
  * a run:
      - the allocation is registered BEFORE the first request;
      - attempts: one connection per reserved attempt (no hidden retry), retries only from the slack, <= 2 per key, refused redirects charged,
        exact identity, the envelope;
      - completed reuse and a ledger-only rebuild make zero requests;
      - cumulative totals; the validation guard on the allocated groups;
  * per-attempt decoded overflow, and total decoded / wire caps that stop the phase without overspending;
  * the persistent active-time cap: binds across restarts; a wait that does not fit defers, charged before sleeping;
  * a crash between attempts, then a resume:
      - missing / corrupt cached source records refuse before any new reservation;
      - a stray temporary file in the store is ignored;
      - the allocation is recovered, not duplicated."""
import copy, json, math, shutil, signal, socket, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
sys.path.insert(0, str(Path(__file__).resolve().parent))
from acquisition import common as CO, g2d2_refresh as M, dev_allocation as DA, p4_refresh as PR, screen_budget as SB, transport as TR, raw_records as RR, exposure as EX
import test_g2_refresh as TG   # the G2-D fixtures: Router, Clock, photometa answers, the closed a1 ledger copy

BASE = CO.WORK / 'acquisition_recipe_a28_g2d2.json'


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _live():
    W = CO.WORK; return dict(registry=sorted(p.name for p in (W / 'provider_authorizations').iterdir()), ledgers=sorted(p.name for p in (W / 'provider_ledger').iterdir()), alloc=(W / 'development_allocations').exists(),
                             alloc_lock=(W / '.development_allocations.lock').exists(), history=CO.sha(W / 'exposure_history/chain.jsonl'))


def _caps(n, slack, active=None, total_bytes=None):
    a = n + slack; tb = total_bytes if total_bytes is not None else a * 262144
    return dict(total=dict(attempts=a, decoded_bytes=tb, wire_bytes=tb, active_s=active if active is not None else int(a * 91)), per_attempt=dict(decoded_bytes=262144, wire_bytes=262144, deadline_s=90.0),
                per_key_attempts=2, capability_attempts=0, max_wait_s=900.0, providers=dict(google=dict(attempts=a, interval_s=1.0)))


def _world(tmp, n_groups=3, slack=2, caps=None, groups=None, mutate_keys=None):
    """A scratch world over the first n_groups real tranche groups (or the given groups)."""
    tmp.mkdir(parents=True, exist_ok=True); r = copy.deepcopy(CO.load_json(BASE)); o = M.tranche_outputs(r['g2']['tranche']['pin'])
    K = pd.read_parquet(o['dev_keys']).sort_values('order').reset_index(drop=True); K['group'] = K.group.astype(str); G = pd.read_parquet(o['groups']); G['group'] = G.group.astype(str)
    sel = groups or list(dict.fromkeys(K.group))[:n_groups]; Ks = K[K.group.isin(sel)].reset_index(drop=True); Ks['order'] = range(len(Ks))
    if mutate_keys: Ks = mutate_keys(Ks, G)
    plan = CO.load_json(o['dev_plan']); plan['tranche'] = dict(plan['tranche'], digest=CO.digest(Ks.capture.tolist()))
    d = tmp / 'prep'; d.mkdir(); CO.save_parquet(Ks, d / 'dev_keys.parquet'); CO.save_json(d / 'dev_plan.json', plan); shutil.copy(o['groups'], d / 'groups.parquet')
    CO.save_json(d / 'prep_a27.json', dict(receipt=dict(stage='prep_a27', outputs={k: dict(path=f'{k}.{"json" if k == "dev_plan" else "parquet"}', sha256=CO.sha(d / f'{k}.{"json" if k == "dev_plan" else "parquet"}')) for k in ('dev_keys', 'dev_plan', 'groups')})))
    Gs = G[G.group.isin(set(Ks.group))]; t = r['g2']['tranche']
    t['pin'] = dict(record=str(d / 'prep_a27.json'), record_sha256=CO.sha(d / 'prep_a27.json'))
    t['expected'] = dict(dev_keys_sha256=CO.sha(d / 'dev_keys.parquet'), dev_plan_sha256=CO.sha(d / 'dev_plan.json'), groups_sha256=CO.sha(d / 'groups.parquet'), keys=int(len(Ks)), keys_digest=CO.digest((r['g2']['key_prefix'] + Ks.provider_id.astype(str)).tolist()),
                         groups=int(Ks.group.nunique()), captures=int(Gs.captures.sum()), units=int(Gs.units.sum()), ranks=[int(Ks.order_rank.min()), int(Ks.order_rank.max())])   # independent: prep_a27 per-group counts
    p1 = copy.deepcopy(CO.load_json(TG.P1_RECIPE)); led1 = tmp / 'p1.jsonl'; led1.write_bytes(TG.P1_FROZEN.read_bytes()); ps1 = p1['provider_screen']
    with SB.ScreenLedger(led1, caps=ps1['caps'], anchor=tmp / 'tmp_anchor.json') as L0: st1 = L0.state()
    (tmp / 'tmp_anchor.json').unlink(missing_ok=True); ps1['ledger'] = dict(path=str(led1), registered_state=st1); SB.register(p1, lambda *a: None, tmp / 'reg1'); p1r = tmp / 'p1_recipe.json'; CO.save_json(p1r, p1)
    r['g2']['prior_phases'] = [dict(name='P1 scratch', recipe=dict(path=str(p1r), sha256=CO.sha(p1r)), section='provider_screen', final_state=st1, registry=str(tmp / 'reg1'))]; r['g2']['forecast_basis'] = 'P1 scratch'
    ps = r['provider_screen']; ps['ledger'] = dict(path=str(tmp / 'g2d2.jsonl'), registered_state=dict(events=0, head='0' * 64)); ps['raw_store_root'] = str(tmp / 'raw'); ps['caps'] = caps or _caps(len(Ks), slack)
    ps['authorization'] = dict(ps['authorization'], id=f'synthetic-g2d2-{tmp.name}')
    r['g2']['allocation'] = dict(r['g2']['allocation'], root=str(tmp / 'alloc'), anchors=[str(tmp / 'alloc_anchor.json')])
    return r, Ks, Gs, led1


def _pre(tmp, r):
    rp = tmp / 'base.json'; CO.save_json(rp, r); M.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None, registry=tmp / 'reg'); return rp, tmp / 'out' / M.S_PRE_NAME / f'{M.S_PRE_NAME}.json'


def _exec(r, rp, rec):
    e = copy.deepcopy(r); e['g2'].update(stage='run', reviewed_base=dict(path=str(rp), sha256=CO.sha(rp)), preflight_record=dict(path=str(rec), sha256=CO.sha(rec))); e['provider_screen']['network'] = True; return e


def _release(tmp, r): SB.register(r, lambda *a: None, tmp / 'reg')


def _go(tmp, e, router, clock, **k):
    http = lambda *a, **kk: TR.get(*a, **kk, connection_factory=router.factory)
    return M.run(e, 'x', tmp / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp / 'reg', **k)


def _reserved(r, tmp):
    with SB.ledger_for(r, tmp / 'reg') as L: return [ev for ev in L.events if ev['event'] == 'reserve' and ev.get('kind') != 'wait'], L.totals(), L.active_seconds(), L.caps


never = lambda *a, **k: (_ for _ in ()).throw(AssertionError('request sent'))


# ------------------------------------------------------------------------------------------------ the allocation register
def test_allocation_register_known_answers(tmp_path):
    cfg = dict(root=str(tmp_path / 'reg'), anchors=[str(tmp_path / 'anchor.json')], expected=dict(events=0, head='0' * 64)); init = dict(authorization=dict(review='x'), statement='t')
    st, s0, ents = DA.peek(cfg); assert st == 'absent' and not any(tmp_path.iterdir())   # nothing created, not even a lock file
    e1 = DA.make_entry('development', 'G2-D2', ['g1', 'g2'], ['c1', 'c2', 'c3'], ['u1', 'u2'], [1600, 1601], dict(sha256='o'), dict(), dict())
    R = DA.open_register(cfg, init)
    try:
        assert DA.register(R, e1)[1] == 'registered' and DA.register(R, copy.deepcopy(e1))[1] == 'recovered' and R.state()['events'] == 2
        for g, c, u in ((['g2', 'g9'], ['c9'], ['u9']), (['g8'], ['c3'], ['u8']), (['g7'], ['c7'], ['u2'])):   # shared group / capture / unit
            with pytest.raises(DA.AllocationRefused, match='already allocated'): DA.register(R, DA.make_entry('validation', 'G2-V', g, c, u, [700], dict(), dict(), dict()))
        e2 = DA.make_entry('validation', 'G2-V', ['g5'], ['c5'], ['u5'], [10], dict(), dict(), dict()); assert DA.register(R, e2)[1] == 'registered'
        ents = R.entries()
    finally: R.__exit__()
    with pytest.raises(DA.AllocationRefused, match='allocated to development'): DA.guard(ents, 'validation', units=['u1'])
    assert DA.guard(ents, 'development', groups=['g1']) and DA.guard(ents, 'validation', groups=['g5', 'g6'])
    with pytest.raises(DA.AllocationRefused, match='allocated to validation'): DA.guard(ents, 'development', captures=['c5'])
    with pytest.raises(DA.AllocationRefused, match='initialized differently'): DA.open_register(cfg, dict(init, authorization=dict(review='another')))   # never re-initialised under another authorization
    ch = tmp_path / 'reg/chain.jsonl'; good = ch.read_bytes(); ch.write_bytes(good.replace(b'"g1"', b'"gX"', 1))
    with pytest.raises(DA.AllocationRefused, match='allocation register'): DA.peek(cfg)
    ch.write_bytes(good.rsplit(b'\n', 2)[0] + b'\n')   # truncated below its anchor
    with pytest.raises(DA.AllocationRefused, match='does not extend its anchor'): DA.peek(cfg)


# ------------------------------------------------------------------------------------------------ the preflight
def test_preflight_registers_nothing_and_states_keys_allocation_caps(tmp_path):
    g0 = _live(); r, K, Gs, led1 = _world(tmp_path); rp, rec = _pre(tmp_path, r); sd = rec.parent; pre = CO.load_json(sd / 'preflight.json'); ent = CO.load_json(sd / 'allocation_entry.json'); bud = CO.load_json(sd / 'budget.json')
    x = r['g2']['tranche']['expected']; assert pre['passed'] and pre['keys']['n'] == x['keys'] and pre['allocation']['check'] == 'new' and pre['allocation']['register_state'] == 'absent'
    assert len(ent['captures']) == x['captures'] and len(ent['units']) == x['units'] and set(ent['groups']) == set(K.group) and ent['role'] == 'development'
    assert set(ent['captures']) >= set(K.capture) and bud['attempts'] == dict(first_attempts=len(K), retry_slack=2, max_attempts=len(K) + 2, worst_case_active_s=(len(K) + 2) * 91.0, active_fits=True)
    assert bud['cumulative']['prior'][0]['attempts'] == 272 and bud['forecast']['basis']['name'] == 'P1 scratch'
    f, af = SB.files(r, tmp_path / 'reg'); assert not f.exists() and not af.exists() and not (tmp_path / 'g2d2.jsonl').exists() and not (tmp_path / 'alloc').exists() and not (tmp_path / '.alloc.lock').exists()
    assert CO.sha(led1) == CO.sha(TG.P1_FROZEN) and _live() == g0


def _with(r, fn): e = copy.deepcopy(r); fn(e); return e


@pytest.mark.parametrize('what,match', [
    ('dev_keys_sha256', 'dev_keys differs from the reviewed digest'), ('keys_digest', 'key list differs from the reviewed tranche'), ('history', 'not at its pinned state'), ('order', 'frozen G2-V order differs'),
    ('network', 'network false'), ('caps_attempts', 're-size the tranche'), ('caps_active', 'active-time cap cannot hold'), ('caps_bytes', 'byte caps cannot hold'), ('phase', 'authorization does not name G2-D2')])
def test_preflight_input_and_cap_refusals(tmp_path, what, match):
    r, K, Gs, _ = _world(tmp_path); n = len(K)
    mut = dict(dev_keys_sha256=lambda e: e['g2']['tranche']['expected'].update(dev_keys_sha256='0' * 64), keys_digest=lambda e: e['g2']['tranche']['expected'].update(keys_digest='0' * 64),
               history=lambda e: e['exposure_history']['expected'].update(events=11), order=lambda e: e['g2']['order'].update(sha256='0' * 64), network=lambda e: e['provider_screen'].update(network=True),
               caps_attempts=lambda e: e['provider_screen'].update(caps=_caps(n, 0) | dict(total=dict(_caps(n, 0)['total'], attempts=n - 1), providers=dict(google=dict(attempts=n - 1, interval_s=1.0)))),
               caps_active=lambda e: e['provider_screen'].update(caps=_caps(n, 2, active=(n + 2) * 91 - 1)), caps_bytes=lambda e: e['provider_screen'].update(caps=_caps(n, 2, total_bytes=(n + 2) * 262144 - 1)),
               phase=lambda e: e['provider_screen']['authorization'].update(phase='G2-D'))
    e = _with(r, mut[what])
    with pytest.raises((M.Refused, RuntimeError, EX.HistoryRefused), match=match): _pre(tmp_path, e)


def test_preflight_refuses_buffer_groups_existing_records_and_registry_state(tmp_path):
    O = pd.read_parquet(CO.load_json(BASE)['g2']['order']['path']); buf_group = str(O.group.iloc[600])   # a buffer group (rank 600 < 586 + 100)
    def into_buffer(Ks, G): Ks = Ks.copy(); Ks.loc[0, 'order_rank'] = 600; return Ks
    r, K, _, _ = _world(tmp_path / 'a', mutate_keys=into_buffer)
    with pytest.raises(M.Refused, match='held cap and buffer are protected'): _pre(tmp_path / 'a', r)
    def with_record(Ks, G): Ks = Ks.copy(); Ks.loc[0, 'existing_record'] = 'p4'; return Ks
    r, K, _, _ = _world(tmp_path / 'b', mutate_keys=with_record)
    with pytest.raises(M.Refused, match='existing record'): _pre(tmp_path / 'b', r)
    r, K, Gs, _ = _world(tmp_path / 'c'); _release(tmp_path / 'c', r)   # the authorization is already registered
    with pytest.raises(M.Refused, match='already registered'): _pre(tmp_path / 'c', r)
    r, K, Gs, _ = _world(tmp_path / 'd'); (tmp_path / 'd/g2d2.jsonl').write_text('')
    with pytest.raises(M.Refused, match='ledger already exists'): _pre(tmp_path / 'd', r)
    r, K, Gs, _ = _world(tmp_path / 'e'); rp, rec = _pre(tmp_path / 'e', r); ent = CO.load_json(rec.parent / 'allocation_entry.json'); a = r['g2']['allocation']
    R = DA.open_register(a, a['initialize']); DA.register(R, DA.make_entry('validation', 'G2-V', ['x'], ['y'], [ent['units'][0]], [5], dict(), dict(), dict())); R.__exit__()   # another role holds one unit
    shutil.rmtree(tmp_path / 'e/out')
    with pytest.raises(DA.AllocationRefused, match='already allocated to validation'): _pre(tmp_path / 'e', r)
    r, K, Gs, _ = _world(tmp_path / 'f'); rp, rec = _pre(tmp_path / 'f', r); ent = CO.load_json(rec.parent / 'allocation_entry.json'); a = r['g2']['allocation']
    R = DA.open_register(a, a['initialize']); DA.register(R, ent); R.__exit__(); shutil.rmtree(tmp_path / 'f/out')   # the allocation itself is registered already
    with pytest.raises(M.Refused, match='allocation is already registered'): _pre(tmp_path / 'f', r)
    r, K, Gs, _ = _world(tmp_path / 'g'); p1 = CO.load_json(r['g2']['prior_phases'][0]['recipe']['path'])
    with SB.ledger_for(p1, tmp_path / 'g/reg1') as L: a_, _ = L.reserve('google', 'pano', 'pano_late', dict(provider='google', key='pano_late', deps='x')); L.complete(a_, 10, dict(key='pano_late', state='ok', wire_bytes=10, seconds=0.1))
    with pytest.raises(M.Refused, match='not at its pinned final state'): _pre(tmp_path / 'g', r)


# ------------------------------------------------------------------------------------------------ the release gate
def test_release_gate_refusals_before_any_registration_or_request(tmp_path):
    r, K, Gs, _ = _world(tmp_path); rp, rec = _pre(tmp_path, r); run = lambda e: M.run(e, 'x', tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg', http=never)
    e = _exec(r, rp, rec); e['provider_screen']['network'] = False
    with pytest.raises(M.NetworkNotReleased): run(e)
    e = _exec(r, rp, rec); e['g2']['position_tolerance_m'] = 30.0
    with pytest.raises(M.Refused, match='beyond the release fields'): run(e)
    e = _exec(r, rp, rec); e['g2']['preflight_record']['sha256'] = '0' * 64
    with pytest.raises(M.Refused, match='preflight record is missing or differs'): run(e)
    with pytest.raises(M.Refused, match='binding is missing or differs'): run(_exec(r, rp, rec))   # not registered yet
    other = _with(r, lambda x: x['provider_screen']['caps']['total'].update(active_s=1)); SB.register(other, lambda *a: None, tmp_path / 'reg_other')
    with pytest.raises(M.Refused, match='binding is missing or differs'): M.run(_exec(r, rp, rec), 'x', tmp_path / 'out', log=lambda *a: None, registry=tmp_path / 'reg_other', http=never)
    _release(tmp_path, r)
    with SB.ledger_for(r, tmp_path / 'reg') as L: a, _ = L.reserve('google', 'pano', 'pano_foreign', dict(provider='google', key='pano_foreign', deps='x')); L.complete(a, 10, dict(key='pano_foreign', state='ok', wire_bytes=10, seconds=0.1))
    with pytest.raises(M.Refused, match='moved other than by this tranche'): run(_exec(r, rp, rec))
    assert not (tmp_path / 'alloc').exists()   # every refusal came before the allocation was registered


# ------------------------------------------------------------------------------------------------ a run
def test_run_allocates_first_one_connection_per_attempt_slack_retries_reuse_and_guard(tmp_path):
    g0 = _live(); r, K, Gs, led1 = _world(tmp_path, slack=1); rp, rec = _pre(tmp_path, r); _release(tmp_path, r); ids = K.provider_id.tolist()
    behave = {ids[0]: '429_then_ok', ids[1]: 'redirect', ids[2]: 'other_id', ids[3]: 'far', ids[4]: '429'}; router = TG.Router(TG._respond_factory(K, behave)); clock = TG.Clock(); e = _exec(r, rp, rec)
    seen = []; real = router.respond
    def respond(host, target, headers):
        st, s0, ents = DA.peek(r['g2']['allocation']); seen.append(st == 'present' and any(x['role'] == 'development' for x in ents)); return real(host, target, headers)
    router.respond = respond
    _go(tmp_path, e, router, clock); rep = CO.load_json(tmp_path / 'out' / M.S_RUN_NAME / 'report.json'); it = {x['key']: x for x in rep['items']}; k = lambda i: r['g2']['key_prefix'] + ids[i]
    res, tot, act, caps = _reserved(r, tmp_path)
    assert all(seen) and len(seen) == len(router.calls) == len(res) == len(K) + 1 == tot[0] <= caps['total']['attempts']   # allocation first; one connection per reserved attempt, nothing hidden
    assert all(host == 'www.google.com' or host.endswith('google.com') for host, _ in router.calls) and max(sum(1 for x in res if x['key'] == kk) for kk in it) <= 2
    assert it[k(0)]['state'] == 'ok' and it[k(0)]['attempts'] == 2 and it[k(4)]['state'] == 'budget_exhausted' and it[k(1)]['note'] == 'redirect_refused' and it[k(2)]['note'] == 'returned_another_panorama' and not it[k(3)]['admitted_record']
    good = [x for x in rep['items'] if x['admitted_record']]; assert len(good) == len(K) - 4 and all(x['source_verified'] for x in good)
    st = RR.Store(tmp_path / 'raw')
    for x in good: assert 'G2-D2:' in st.get(x['source_record_sha256'])['admission']['plan_ids']
    c = rep['cumulative']; assert c['prior'][0]['attempts'] == 272 and c['this_phase']['attempts'] == len(K) + 1 and rep['allocation']['how'] == 'registered'
    n = len(router.calls); _go(tmp_path, e, router, clock); assert len(router.calls) == n   # completed reuse: zero requests
    shutil.rmtree(tmp_path / 'out' / M.S_RUN_NAME); _go(tmp_path, e, router, clock); rep2 = CO.load_json(tmp_path / 'out' / M.S_RUN_NAME / 'report.json')
    assert len(router.calls) == n and rep2['items'] == rep['items'] and rep2['allocation']['how'] == 'recovered'   # ledger-only rebuild; the allocation recovered, not duplicated
    st_, s1, ents = DA.peek(r['g2']['allocation']); assert s1['events'] == 2 and len(ents) == 1
    with pytest.raises(DA.AllocationRefused, match='allocated to development'): DA.guard(ents, 'validation', groups=sorted(set(K.group)))   # never back to validation
    O = pd.read_parquet(r['g2']['order']['path']); assert DA.guard(ents, 'validation', groups=O.group.astype(str).iloc[:686].tolist()) and CO.sha(r['g2']['order']['path']) == r['g2']['order']['sha256']   # held cap + buffer untouched
    assert CO.sha(led1) == CO.sha(TG.P1_FROZEN) and _live() == g0


def test_decoded_overflow_and_total_byte_caps_never_overspend(tmp_path):
    r, K, Gs, _ = _world(tmp_path / 'a', n_groups=1); rp, rec = _pre(tmp_path / 'a', r); _release(tmp_path / 'a', r); pid = K.provider_id.iloc[0]
    def big(host, target, headers): return 200, b'\x00' * 300000, {}   # gzip-compressed to ~300 B on the wire, 300,000 B decoded > the per-attempt cap
    router = TG.Router(big); _go(tmp_path / 'a', _exec(r, rp, rec), router, TG.Clock()); res, tot, act, caps = _reserved(r, tmp_path / 'a')
    rep = CO.load_json(tmp_path / 'a/out' / M.S_RUN_NAME / 'report.json'); assert tot[1] <= caps['total']['decoded_bytes'] and all(not x['admitted_record'] for x in rep['items'])
    with SB.ledger_for(r, tmp_path / 'a/reg') as L: outs = {c['record'].get('outcome') for q, c in L.history('google', r['g2']['key_prefix'] + pid) if c}
    assert 'overflow' in outs
    for which in ('decoded_bytes', 'wire_bytes'):
        t = tmp_path / which; n0 = 3
        r, K, Gs, _ = _world(t, n_groups=1); n = len(K); caps = _caps(n, 0); caps['total'][which] = 262144 + 100   # room for one reservation at the per-attempt maximum only
        r['provider_screen']['caps'] = caps; rp, rec = _pre_unchecked(t, r); _release(t, r); router = TG.Router(TG._respond_factory(K, {})); _go(t, _exec(r, rp, rec), router, TG.Clock())
        res, tot, act, c = _reserved(r, t); assert len(router.calls) == 1 and tot[1] <= c['total']['decoded_bytes'] and tot[2] <= c['total']['wire_bytes']
        rep = CO.load_json(t / 'out' / M.S_RUN_NAME / 'report.json'); assert [x['state'] for x in rep['items']][1:] == ['budget_exhausted'] * (n - 1)


def _pre_unchecked(tmp, r, monkey=None):
    """The preflight of a deliberately undersized scratch tranche (the cap-fit refusal is certified separately): budget() bypassed for this call."""
    real = M.budget; M.budget = lambda recipe, K, priors: dict(real(_with(recipe, lambda e: e['provider_screen'].update(caps=_caps(len(K), 0))), K, priors), caps=recipe['provider_screen']['caps'])
    try: return _pre(tmp, r)
    finally: M.budget = real


def test_persistent_active_time_cap_and_deferred_waits(tmp_path):
    """A completed attempt is charged its measured transport time, an open reservation its full deadline, and every wait in full BEFORE sleeping;
    a reservation needs room for a full deadline, and a wait that does not leave that room defers. With waits of 60 s and a 155 s cap, two
    attempts fit (0 + 90; 60 + 90) and the third wait defers. A restart opens no new allowance: it defers again with no request."""
    from metadata_intake import budget as BU
    r, K, Gs, _ = _world(tmp_path, n_groups=3); n = len(K); assert n >= 3
    r['provider_screen']['caps'] = _caps(n, 0, active=155); rp, rec = _pre_unchecked(tmp_path, r); _release(tmp_path, r)
    def slow(host, target, headers): return 429, b'slow down', {'retry-after': '60'}
    router = TG.Router(slow); clock = TG.Clock(); e = _exec(r, rp, rec)
    with pytest.raises(BU.ProviderDeferred): _go(tmp_path, e, router, clock)
    res, tot, act, caps = _reserved(r, tmp_path); assert len(router.calls) == 2 == len(res) and act <= caps['total']['active_s']
    with SB.ledger_for(r, tmp_path / 'reg') as L: waits = [ev for ev in L.events if ev['event'] == 'reserve' and ev.get('kind') == 'wait']
    assert [w['wait_s'] for w in waits] == [60.0]   # charged durably before the one sleep that happened; the deferred wait was never charged or slept
    shutil.rmtree(tmp_path / 'out' / M.S_RUN_NAME, ignore_errors=True)
    with pytest.raises(BU.ProviderDeferred): _go(tmp_path, e, router, clock)   # a restart: the same persistent allowance, deferred again
    assert len(router.calls) == 2 and _reserved(r, tmp_path)[2] == act


def test_crash_resume_cache_refusals_and_allocation_recovery(tmp_path, monkeypatch):
    r, K, Gs, _ = _world(tmp_path, n_groups=3); rp, rec = _pre(tmp_path, r); _release(tmp_path, r); router = TG.Router(TG._respond_factory(K, {})); clock = TG.Clock(); e = _exec(r, rp, rec); real = PR.attempt_once; calls = []
    def crashing(*a, **k):
        calls.append(1)
        if len(calls) == 4: raise RuntimeError('simulated crash between attempts')
        return real(*a, **k)
    monkeypatch.setattr(PR, 'attempt_once', crashing)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, e, router, clock)
    monkeypatch.setattr(PR, 'attempt_once', real); n = len(router.calls); assert n == 3
    f = sorted((tmp_path / 'raw').glob('*/*.json'))[0]; good = f.read_bytes(); f.unlink(); res0 = _reserved(r, tmp_path)[0]
    with pytest.raises(RR.SourceRecordRefused, match='is missing'): _go(tmp_path, e, router, clock)
    assert len(router.calls) == n and len(_reserved(r, tmp_path)[0]) == len(res0)   # refused BEFORE any new reservation or request
    f.write_bytes(good.replace(b'"google"', b'"googlE"', 1))
    with pytest.raises(RR.SourceRecordRefused, match='corrupt'): _go(tmp_path, e, router, clock)
    f.write_bytes(good); (f.parent / (f.name + '.tmp123')).write_bytes(b'partial')   # a stray temporary file from an interrupted write carries no authority
    _go(tmp_path, e, router, clock); assert len(router.calls) == len(K)   # the resume completes the remaining keys only
    with SB.ledger_for(r, tmp_path / 'reg') as L: assert all(L.totals('google', key=r['g2']['key_prefix'] + p)[0] == 1 for p in K.provider_id)
    st, s, ents = DA.peek(r['g2']['allocation']); assert s['events'] == 2 and len(ents) == 1 and CO.load_json(tmp_path / 'out' / M.S_RUN_NAME / 'report.json')['allocation']['how'] == 'recovered'
