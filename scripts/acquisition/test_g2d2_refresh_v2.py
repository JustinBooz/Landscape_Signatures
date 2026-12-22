"""Adversarial offline certification of the a29 repairs (Codex a28 review A28-P1 / A28-P2): g2d2_refresh_v2 and dev_allocation_v2. It runs in
its own process (own import-closure identity). Real sockets are refused; fake connections stand behind the REAL transport, interpreter and
ledger in the a28 scratch world (test_g2d2_refresh helpers). Every refusal is checked to leave the request count, the ledger, the run outputs and
the register unchanged, and a missing register is never recreated.

Exercised:
  * A28-P2: full-entry recovery. The exact copy recovers. The same identity with any changed field refuses at check / register / require and in
    the preflight. Fields: schema, name, source and a nested tranche pin, closure, frozen order, ranks, statement. v1's component-only recovery
    is shown for contrast;
  * A28-P1, completed execution: completed reuse refuses on
      - a missing register (chain + anchors: the review probe), only the chain, only the anchor;
      - a replaced register holding a changed entry, an empty re-initialized register, a register initialized under another authorization;
      - a completed allocation output naming another allocation;
  * A28-P1, partial execution: a resume after requests refuses with a missing register before any reservation; with the register intact it
    completes;
  * preserved paths: genuine fresh initialization (allocation before the first request), allocation-first crash resume (exact recovery, no
    duplicate), and a ledger-only output rebuild with the allocation intact (zero requests; it refuses once the register is gone)."""
import copy, json, shutil, signal, socket, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
sys.path.insert(0, str(Path(__file__).resolve().parent))
from acquisition import common as CO, g2d2_refresh_v2 as M2, dev_allocation_v2 as DA2, dev_allocation as DA1, p4_refresh as PR, g2_refresh as GR, screen_budget as SB, transport as TR, exposure as EX
import test_g2d2_refresh as T1   # the a28 scratch world (whole real tranche groups, scratch registry / ledger / store / register)
TG = T1.TG


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k): raise AssertionError('real network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(TR, '_REAL_CONNECT', refuse); monkeypatch.setattr(TR, '_REAL_CREATE', refuse)
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _pre(tmp, r):
    rp = tmp / 'base.json'; CO.save_json(rp, r); M2.run(r, CO.sha(rp), tmp / 'out', log=lambda *a: None, registry=tmp / 'reg'); return rp, tmp / 'out' / M2.S_PRE_NAME / f'{M2.S_PRE_NAME}.json'


def _go(tmp, e, router, clock):
    http = lambda *a, **kk: TR.get(*a, **kk, connection_factory=router.factory)
    return M2.run(e, 'x', tmp / 'out', log=lambda *a: None, http=http, sleep=clock.sleep, clock=clock, registry=tmp / 'reg')


def _done(tmp, n_groups=1):
    """A completed scratch run: (recipe, exec recipe, keys, router, clock)."""
    r, K, Gs, _ = T1._world(tmp, n_groups=n_groups); rp, rec = _pre(tmp, r); T1._release(tmp, r); e = T1._exec(r, rp, rec); router = TG.Router(TG._respond_factory(K, {})); clock = TG.Clock()
    _go(tmp, e, router, clock); return r, e, K, router, clock


def _snapshot(tmp, r, router):
    sd = tmp / 'out' / M2.S_RUN_NAME; files = {p.name: CO.sha(p) for p in sorted(sd.iterdir())} if sd.exists() else {}
    with SB.ledger_for(r, tmp / 'reg') as L: st = L.state()
    return dict(calls=len(router.calls), ledger=st, outputs=files)


def _register_files(r): a = r['g2']['allocation']; return Path(a['root']), [Path(x) for x in a['anchors']]


def _remove_register(r, chain=True, anchors=True):
    root, anc = _register_files(r)
    if chain: shutil.rmtree(root)
    if anchors:
        for x in anc: x.unlink(missing_ok=True)
        (root / 'anchor.json').unlink(missing_ok=True)


def _entry_of(r):
    st, s, ents = DA2.peek(r['g2']['allocation']); return ents[0]


# ------------------------------------------------------------------------------------------------ A28-P2: full-entry recovery
PROVENANCE = [('schema', lambda e: e.update(schema='other-schema')), ('name', lambda e: e.update(name='dev_g2d2_other')), ('source', lambda e: e.update(source=dict(wrong='provenance'))),
              ('source.tranche', lambda e: e['source']['tranche'].update(dev_keys_sha256='0' * 64)), ('closure', lambda e: e['closure'].update(link_radius_m=30.0)), ('frozen_order', lambda e: e['frozen_order'].update(sha256='0' * 64)),
              ('ranks', lambda e: e['ranks'].update(min=0)), ('statement', lambda e: e.update(statement='another statement'))]


@pytest.mark.parametrize('field,mutate', PROVENANCE, ids=[p[0] for p in PROVENANCE])
def test_full_entry_recovery_refuses_each_provenance_field(tmp_path, field, mutate):
    cfg = dict(root=str(tmp_path / 'reg'), anchors=[str(tmp_path / 'anchor.json')], expected=dict(events=0, head='0' * 64)); init = dict(authorization=dict(review='x'), statement='t')
    e = DA2.make_entry('development', 'G2-D2', ['g1'], ['c1', 'c2'], ['u1'], [1600, 1601], dict(path='o', sha256='s', cap_groups=586, buffer_groups=100), dict(tranche=dict(dev_keys_sha256='k'), keys_digest='d'), dict(m6='m', link_radius_m=15.0), statement='s')
    R = DA2.open_register(cfg, init)
    try:
        assert DA2.register(R, e)[1] == 'registered' and DA2.register(R, copy.deepcopy(e))[1] == 'recovered'; st = R.state()
        bad = copy.deepcopy(e); mutate(bad); assert bad['identity'] == e['identity'] and DA2.full_digest(bad) != DA2.full_digest(e)
        assert DA1.check_entry(R.entries(), bad) == 'recovered'   # the a28 behaviour (A28-P2): component identity only
        with pytest.raises(DA2.AllocationRefused, match='other content'): DA2.check_entry(R.entries(), bad)
        with pytest.raises(DA2.AllocationRefused, match='other content'): DA2.register(R, bad)
        with pytest.raises(DA2.AllocationRefused, match='other content'): DA2.require_registered(R, bad)
        assert R.state() == st and DA2.require_registered(R, copy.deepcopy(e)) == e
    finally: R.__exit__()


def test_preflight_refuses_a_registered_same_identity_entry_with_changed_provenance(tmp_path):
    r, K, Gs, _ = T1._world(tmp_path); rp, rec = _pre(tmp_path, r); ent = CO.load_json(rec.parent / 'allocation_entry.json'); a = r['g2']['allocation']
    bad = copy.deepcopy(ent); bad['source'] = dict(wrong='provenance')
    R = DA2.open_register(a, a['initialize']); R._append(dict(event='register', name=bad['name'], entry=bad, entry_sha256=EX.entry_digest(bad)), bad); R.__exit__()   # planted directly (v1 would have recovered it)
    shutil.rmtree(tmp_path / 'out')
    with pytest.raises(DA2.AllocationRefused, match='other content'): _pre(tmp_path, r)


# ------------------------------------------------------------------------------------------------ A28-P1: completed execution
DAMAGE = ['all', 'chain_only', 'anchor_only', 'changed_entry', 'empty_register', 'other_authorization', 'allocation_output']


@pytest.mark.parametrize('damage', DAMAGE)
def test_completed_reuse_refuses_missing_or_changed_evidence_without_any_mutation(tmp_path, damage):
    r, e, K, router, clock = _done(tmp_path); a = r['g2']['allocation']; ent = _entry_of(r); s0 = _snapshot(tmp_path, r, router)
    if damage == 'all': _remove_register(r)   # the review probe: every replica lost, ledger and completed outputs intact
    elif damage == 'chain_only': shutil.rmtree(Path(a['root']))
    elif damage == 'anchor_only': [Path(x).unlink() for x in a['anchors']]
    elif damage in ('changed_entry', 'empty_register', 'other_authorization'):
        _remove_register(r); init = a['initialize'] if damage != 'other_authorization' else dict(a['initialize'], authorization=dict(review='another'))
        R = DA2.open_register(a, init)
        try:
            if damage == 'changed_entry': bad = copy.deepcopy(ent); bad['statement'] = 'changed'; R._append(dict(event='register', name=bad['name'], entry=bad, entry_sha256=EX.entry_digest(bad)), bad)
            if damage == 'other_authorization': R._append(dict(event='register', name=ent['name'], entry=ent, entry_sha256=EX.entry_digest(ent)), ent)
        finally: R.__exit__()
    elif damage == 'allocation_output':
        f = tmp_path / 'out' / M2.S_RUN_NAME / 'allocation.json'; x = CO.load_json(f); x['identity'] = '0' * 64; f.chmod(0o644); CO.save_json(f, x); s0 = _snapshot(tmp_path, r, router)
    st_before = DA2.peek(a)[:2] if damage in ('changed_entry', 'empty_register', 'other_authorization', 'allocation_output') else None   # the damaged-but-valid registers
    with pytest.raises(DA2.AllocationRefused): _go(tmp_path, e, router, clock)
    assert _snapshot(tmp_path, r, router) == s0   # no request, no reservation, no output written
    if damage == 'all': assert DA2.peek(a)[0] == 'absent'   # missing history is never recreated
    elif damage == 'chain_only': assert not (Path(a['root']) / 'chain.jsonl').exists() and all(Path(x).exists() for x in a['anchors'])   # not recreated
    elif damage == 'anchor_only': assert not any(Path(x).exists() for x in a['anchors'])   # not recreated
    else: assert DA2.peek(a)[:2] == st_before   # nothing appended


# ------------------------------------------------------------------------------------------------ A28-P1: partial execution
def test_partial_run_resume_refuses_a_missing_register_before_any_reservation_and_completes_when_intact(tmp_path, monkeypatch):
    r, K, Gs, _ = T1._world(tmp_path, n_groups=3); rp, rec = _pre(tmp_path, r); T1._release(tmp_path, r); e = T1._exec(r, rp, rec); router = TG.Router(TG._respond_factory(K, {})); clock = TG.Clock(); real = PR.attempt_once; calls = []
    def crashing(*a, **k):
        calls.append(1)
        if len(calls) == 3: raise RuntimeError('simulated crash between attempts')
        return real(*a, **k)
    monkeypatch.setattr(PR, 'attempt_once', crashing)
    with pytest.raises(RuntimeError, match='simulated crash'): _go(tmp_path, e, router, clock)
    monkeypatch.setattr(PR, 'attempt_once', real); a = r['g2']['allocation']; root = Path(a['root']); keep = tmp_path / 'register_copy'; shutil.copytree(root, keep); anc = {x: Path(x).read_bytes() for x in a['anchors']}
    s0 = _snapshot(tmp_path, r, router); assert s0['calls'] == 2 and s0['ledger']['events'] > 0
    _remove_register(r)
    with pytest.raises(DA2.AllocationRefused, match='missing'): _go(tmp_path, e, router, clock)
    assert _snapshot(tmp_path, r, router) == s0 and DA2.peek(a)[0] == 'absent'   # refused before any reservation; never recreated
    shutil.copytree(keep, root); [Path(x).write_bytes(b) for x, b in anc.items()]   # the intact evidence restored (test only)
    _go(tmp_path, e, router, clock); assert len(router.calls) == len(K) and CO.load_json(tmp_path / 'out' / M2.S_RUN_NAME / 'report.json')['allocation']['how'] == 'required (existing)'
    assert DA2.peek(a)[1]['events'] == 2


# ------------------------------------------------------------------------------------------------ preserved paths
def test_fresh_initialization_allocates_before_the_first_request(tmp_path):
    r, K, Gs, _ = T1._world(tmp_path); rp, rec = _pre(tmp_path, r); T1._release(tmp_path, r); e = T1._exec(r, rp, rec); router = TG.Router(TG._respond_factory(K, {})); seen = []; real = router.respond
    def respond(host, target, headers): seen.append(DA2.peek(r['g2']['allocation'])[0] == 'present'); return real(host, target, headers)
    router.respond = respond; _go(tmp_path, e, router, TG.Clock()); rep = CO.load_json(tmp_path / 'out' / M2.S_RUN_NAME / 'report.json')
    assert all(seen) and len(seen) == len(K) and rep['allocation']['how'] == 'registered' and rep['allocation']['full_digest'] == DA2.full_digest(_entry_of(r)) and DA2.peek(r['g2']['allocation'])[1]['events'] == 2


def test_allocation_first_crash_resume_recovers_exactly(tmp_path, monkeypatch):
    r, K, Gs, _ = T1._world(tmp_path); rp, rec = _pre(tmp_path, r); T1._release(tmp_path, r); e = T1._exec(r, rp, rec); router = TG.Router(TG._respond_factory(K, {})); clock = TG.Clock(); real = GR.execute
    def crash(*a, **k): raise RuntimeError('simulated crash after the allocation, before the first reservation')
    monkeypatch.setattr(GR, 'execute', crash)
    with pytest.raises(RuntimeError, match='before the first reservation'): _go(tmp_path, e, router, clock)
    monkeypatch.setattr(GR, 'execute', real); s0 = _snapshot(tmp_path, r, router); assert s0['calls'] == 0 and s0['ledger']['events'] == 0 and DA2.peek(r['g2']['allocation'])[1]['events'] == 2
    _go(tmp_path, e, router, clock); rep = CO.load_json(tmp_path / 'out' / M2.S_RUN_NAME / 'report.json')
    assert len(router.calls) == len(K) and rep['allocation']['how'] == 'recovered' and DA2.peek(r['g2']['allocation'])[1]['events'] == 2   # exact recovery, no duplicate


def test_ledger_only_rebuild_needs_the_intact_allocation(tmp_path):
    r, e, K, router, clock = _done(tmp_path); rep = CO.load_json(tmp_path / 'out' / M2.S_RUN_NAME / 'report.json'); n = len(router.calls); st = DA2.peek(r['g2']['allocation'])[:2]
    shutil.rmtree(tmp_path / 'out' / M2.S_RUN_NAME); _go(tmp_path, e, router, clock); rep2 = CO.load_json(tmp_path / 'out' / M2.S_RUN_NAME / 'report.json')
    assert len(router.calls) == n and rep2['items'] == rep['items'] and rep2['allocation']['how'] == 'required (existing)' and DA2.peek(r['g2']['allocation'])[:2] == st
    shutil.rmtree(tmp_path / 'out' / M2.S_RUN_NAME); _remove_register(r); s0 = _snapshot(tmp_path, r, router)
    with pytest.raises(DA2.AllocationRefused, match='missing'): _go(tmp_path, e, router, clock)
    assert _snapshot(tmp_path, r, router) == s0 and DA2.peek(r['g2']['allocation'])[0] == 'absent' and not (tmp_path / 'out' / M2.S_RUN_NAME).exists()
