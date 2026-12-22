"""Tests of the ACTUAL a29 records (Codex a28 review). Nothing is requested or registered; no pixel is read. The tests check:
  * the rebuilt actual G2-D2 preflight (g2d2_refresh_v2) authenticates: stage, code, the reviewed a28 base recipe, every output;
  * its keys, allocation entry and budget are byte-identical to the a28 preflight's, so the exact 375 / 100 / 443 / 873 scope and the caps are
    unchanged;
  * it records the allocation's FULL-entry digest;
  * the a28 preflight record does not pass the v2 gate (other code), and the v2 record does not pass the a28 gate;
  * the checked maker's v2 execution recipe changes only the four release fields. Its gate refuses without the registered binding, and passes in
    memory against a SCRATCH registry. The run is never invoked;
  * the probe rerun against the v2 code refuses both defects;
  * nothing was registered or created, and live state equals the a29 before-state."""
import copy, json, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, screen_budget as SB, g2d2_refresh as G1, g2d2_refresh_v2 as M2, dev_allocation_v2 as DA2
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a28_g2d2.json'; PRE = B / 'a29_g2d2/g2d2_preflight'; REC = PRE / 'g2d2_preflight.json'; PRE28 = B / 'a28_g2d2/g2d2_preflight'

def _released():
    """After the reviewed a30 release (Codex a29 review) the live state may differ from 'nothing registered' ONLY by that release: the reviewed
    binding (equal to the preflighted one), the G2-D2 ledger at the executed a30 state, and the register holding exactly the preflighted
    allocation (2 events). Returns True when released (and checked), False when nothing is registered."""
    r = CO.load_json(BASE); f, af = SB.files(r)
    if not f.exists(): return False
    W_ = CO.WORK; x = CO.load_json(W_ / 'a30_after_state.json'); pre = CO.load_json(CO.BULK / 'a29_g2d2/g2d2_preflight/preflight.json'); ent = CO.load_json(CO.BULK / 'a29_g2d2/g2d2_preflight/allocation_entry.json')
    assert CO.load_json(f) == pre['binding_to_register'] and CO.sha(r['provider_screen']['ledger']['path']) == x['g2d2']['sha256']
    import acquisition.dev_allocation_v2 as DAv2
    st, s, ents = DAv2.peek(r['g2']['allocation']); assert st == 'present' and s == x['allocation_register']['register'] and len(ents) == 1 and DAv2.full_digest(ents[0]) == DAv2.full_digest(ent)
    return True



@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _live_inputs(e):
    pos = M2.GR.positive_blocks(e); K, plan = M2.keys_table(e, pos); priors = M2.closed_ledgers(e); ents, hs = M2.history_exact(e['exposure_history']); ent = M2.allocation_entry(e, K, ents); return K, ent, M2.inputs_identity(e, K, ent, priors, hs)


def test_rebuilt_preflight_authenticates_and_keeps_the_exact_scope():
    rc = CO.load_json(REC)['receipt']; assert rc['stage'] == M2.S_PRE_NAME and rc['code'] == CO.code_hashes(M2.CODE) and rc['recipe_sha256'] == CO.sha(BASE) == 'e39456176c078347c296bc544dae249a6415af427797845a0e7ee8de81e9feba'
    assert all(CO.sha(PRE / e['path']) == e['sha256'] for e in rc['outputs'].values())
    for f in ('keys.parquet', 'allocation_entry.json', 'budget.json'): assert CO.sha(PRE / f) == CO.sha(PRE28 / f), f
    pre = CO.load_json(PRE / 'preflight.json'); ent = CO.load_json(PRE / 'allocation_entry.json')
    assert pre['passed'] and (pre['keys']['n'], pre['keys']['groups'], pre['allocation']['captures'], pre['allocation']['units']) == (375, 100, 443, 873) and pre['allocation']['full_digest'] == DA2.full_digest(ent) and pre['attempts']['max_attempts'] == 413
    assert 'never recreated' in pre['evidence_rule']


def test_records_do_not_cross_code_identities(tmp_path, monkeypatch):
    monkeypatch.setattr(M2, 'history_exact', A33.history_exact_before)   # the pinned state, with exactly the reviewed a33 registration taken off (nothing else accepted)
    e = CO.load_json(BASE); K, ent, bi = _live_inputs(e); x = copy.deepcopy(e)
    x['g2'].update(stage='run', reviewed_base=dict(path=str(BASE), sha256=CO.sha(BASE))); x['provider_screen']['network'] = True; reg = None if _released() else tmp_path / 'scratch_registry'
    if reg is not None: SB.register(x, lambda *a: None, reg)   # a scratch registry before the release; the live (released) binding after it (read-only)
    x28 = copy.deepcopy(x); x28['g2']['preflight_record'] = dict(path=str(PRE28 / 'g2d2_preflight.json'), sha256=CO.sha(PRE28 / 'g2d2_preflight.json'))
    with pytest.raises(M2.Refused, match='other code'): M2.gate(x28, K, ent, bi, reg)   # the a28 record is not a v2 release basis
    x29 = copy.deepcopy(x); x29['g2']['preflight_record'] = dict(path=str(REC), sha256=CO.sha(REC))
    with pytest.raises(G1.Refused, match='other code'): G1.gate(x29, K, ent, bi, reg)


def test_v2_execution_recipe_and_gate_need_the_registered_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(M2, 'history_exact', A33.history_exact_before)   # the pinned state, with exactly the reviewed a33 registration taken off (nothing else accepted)
    mk = Path(__file__).with_name('make_g2_dev_parity_execution_recipe.py'); o = tmp_path / 'exec.json'
    p = subprocess.run([sys.executable, str(mk), '--executor', 'g2d2v2', '--stage', 'run', '--base', str(BASE), '--record', str(REC), '--out', str(o)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    e, b = CO.load_json(o), CO.load_json(BASE); a1, b1 = copy.deepcopy(b), copy.deepcopy(e)
    for sec, k in M2.EXECUTION_FIELDS: a1[sec].pop(k, None); b1[sec].pop(k, None)
    assert a1 == b1 and e['g2']['preflight_record']['sha256'] == CO.sha(REC) and e['provider_screen']['network'] is True
    K, ent, bi = _live_inputs(e)
    with pytest.raises(M2.Refused, match='binding is missing or differs'): M2.gate(e, K, ent, bi, tmp_path / 'empty_registry')
    reg = None if _released() else tmp_path / 'scratch_registry'
    if reg is not None: SB.register(e, lambda *a: None, reg)
    rel, pre = M2.gate(e, K, ent, bi, reg); assert pre['allocation']['full_digest'] == DA2.full_digest(ent)
    assert _released() or (not SB.files(e)[0].exists() and not Path(e['provider_screen']['ledger']['path']).exists())


def test_probe_rerun_refuses_both_defects():
    x = CO.load_json(W / 'a29_probe_v2.json'); assert x['outcome'].startswith('AllocationRefused') and 'never recreated' in x['outcome'] and x['requests_before'] == x['requests_after'] == 1
    assert x['allocation_after'][0] == 'absent' and x['changed_source_recovery'].startswith('refused') and 'source' in x['changed_source_recovery']


def test_nothing_registered_and_live_state_as_in_the_a29_before_state():
    r = CO.load_json(BASE); f, af = SB.files(r); a = r['g2']['allocation']
    assert _released() or (not f.exists() and not af.exists() and not Path(r['provider_screen']['ledger']['path']).exists() and DA2.peek(a)[0] == 'absent' and not (Path(a['root']).parent / f'.{Path(a["root"]).name}.lock').exists())
    b = CO.load_json(W / 'a29_before_state.json'); h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert A33.without(H) == b['history']   # nothing moved but the reviewed a33 registration
    finally: H.__exit__()
    extra = sorted(set(p.name for p in SB.REGISTRY.iterdir()) - set(b['registry'])); assert set(b['registry']) <= set(p.name for p in SB.REGISTRY.iterdir()) and (extra == [] or (_released() and extra == sorted(x.name for x in SB.files(CO.load_json(BASE))[::-1])))
    for k, rp, sec in (('p1', 'acquisition_recipe_a3_screen.json', 'provider_screen'), ('g2d', 'acquisition_recipe_a21_g2_d_execution.json', 'provider_screen'), ('g2p', 'acquisition_recipe_a23_g2p.json', 'provider_screen'), ('image_pilot', 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')):
        rr = CO.load_json(W / rp); rr = dict(rr, provider_screen=rr[sec])
        with SB.ledger_for(rr) as L: assert CO.sha(L.path) == b[k]['sha256'] and L.state()['events'] == b[k]['events']
