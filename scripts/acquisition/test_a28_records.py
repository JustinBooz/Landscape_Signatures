"""Tests of the ACTUAL a28 records (Codex a27 review). Nothing is requested or registered; no pixel is read. The tests check:
  * the actual G2-D2 preflight authenticates: stage, code, base recipe and every output;
  * keys: the review's exact pins (dev_keys / dev_plan digests, 375 ids, 100 whole groups at ranks 1537..1636);
  * the allocation: its 443 captures / 873 units recount independently from prep_a27's per-group table; its identity recomputes; it shares no
    unit with the exposure history or any capture outside the groups;
  * the caps are exactly the review's (413 / <= 2 / 262,144 / 108,265,472 / 90 s / 1 s / 900 s; active 37,583 s);
  * cumulative totals equal the closed ledgers;
  * nothing was registered or created: no binding, no G2-D2 ledger, no allocation register (not even a lock);
  * the checked maker's execution recipe changes only the four release fields. Its gate refuses without the registered binding, and passes in
    memory against a SCRATCH registry holding the identical binding. The run itself is never invoked;
  * live state: history and every ledger as in the a28 before-state."""
import copy, json, shutil, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, screen_budget as SB, g2d2_refresh as M, dev_allocation as DA
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a28_g2d2.json'; PRE = B / 'a28_g2d2/g2d2_preflight'; REC = PRE / 'g2d2_preflight.json'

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


def test_actual_preflight_authenticates_with_the_reviewed_keys_and_caps():
    rc = CO.load_json(REC)['receipt']; assert rc['stage'] == M.S_PRE_NAME and rc['code'] == CO.code_hashes(M.CODE) and rc['recipe_sha256'] == CO.sha(BASE) and all(CO.sha(PRE / e['path']) == e['sha256'] for e in rc['outputs'].values())
    r = CO.load_json(BASE); x = r['g2']['tranche']['expected']; assert (x['dev_keys_sha256'], x['dev_plan_sha256']) == ('447faf0985580a0e12a9162d75a4d91a9b1b0969c5e8c8985b67292b05782159', '92d9b20b224ffeb8cbc69d4e53b6cad893820df9e86dbe1405fdc557bc57363d')
    pre = CO.load_json(PRE / 'preflight.json'); K = pd.read_parquet(PRE / 'keys.parquet')
    assert pre['passed'] and (pre['keys']['n'], pre['keys']['groups'], pre['keys']['ranks']) == (375, 100, [1537, 1636]) and K.provider_id.nunique() == 375 == K.capture.nunique() and pre['keys']['digest'] == x['keys_digest']
    c = r['provider_screen']['caps']; assert (c['total']['attempts'], c['providers']['google']['attempts'], c['per_key_attempts'], c['per_attempt']['decoded_bytes'], c['per_attempt']['wire_bytes'], c['total']['decoded_bytes'], c['total']['wire_bytes'], c['per_attempt']['deadline_s'], c['providers']['google']['interval_s'], c['max_wait_s'], c['total']['active_s']) == (413, 413, 2, 262144, 262144, 108265472, 108265472, 90.0, 1.0, 900.0, 37583)
    assert pre['attempts'] == dict(first_attempts=375, retry_slack=38, max_attempts=413, worst_case_active_s=37583.0, active_fits=True)
    bud = CO.load_json(PRE / 'budget.json'); b = CO.load_json(W / 'a28_before_state.json')
    assert [p['ledger']['events'] for p in bud['cumulative']['prior']] == [b['p1']['events'], b['g2d']['events'], b['g2p']['events'], b['image_pilot']['events']] and bud['forecast']['basis']['attempts'] == 299


def test_allocation_recounts_independently_and_is_disjoint():
    ent = CO.load_json(PRE / 'allocation_entry.json'); r = CO.load_json(BASE); o = M.tranche_outputs(r['g2']['tranche']['pin']); G = pd.read_parquet(o['groups']); G['group'] = G.group.astype(str)
    Gs = G[G.group.isin(ent['groups'])]; assert len(ent['groups']) == 100 and (Gs.tier == 'order_tail').all() and int(Gs.captures.sum()) == len(ent['captures']) == 443 and int(Gs.units.sum()) == len(ent['units']) == 873
    assert ent['identity'] == DA.identity(ent['role'], ent['phase'], ent['groups'], ent['captures'], ent['units']) and ent['role'] == 'development' and Gs.order_rank.min() >= 686
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); exposed = set().union(*[set(e['units']) for e in A33.without_entries(H)]); rel = A33.released(H); xe = H.entries()[-1] if rel else None
    finally: H.__exit__()
    assert not set(ent['units']) & exposed   # disjoint from every exposure before the a33 release
    assert not rel or (xe['units'] == ent['units'] and xe['captures'] == ent['captures'] and xe['allocation']['identity'] == ent['identity'])   # a33: exposed only by its own whole-component development read
    O = pd.read_parquet(r['g2']['order']['path']); assert not set(ent['groups']) & set(O.group.astype(str).iloc[:686]) and CO.sha(r['g2']['order']['path']) == r['g2']['order']['sha256']


def test_nothing_registered_or_created():
    r = CO.load_json(BASE); f, af = SB.files(r); a = r['g2']['allocation']
    if _released(): return   # a30: exactly the reviewed release, checked
    assert not f.exists() and not af.exists() and not Path(r['provider_screen']['ledger']['path']).exists() and not Path(a['root']).exists() and not any(Path(x).exists() for x in a['anchors'])
    assert not (Path(a['root']).parent / f'.{Path(a["root"]).name}.lock').exists() and DA.peek(a)[0] == 'absent'


def test_execution_recipe_changes_only_release_fields_and_gate_needs_the_registered_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(M, 'history_exact', A33.history_exact_before)   # the pinned state, with exactly the reviewed a33 registration taken off (nothing else accepted)
    mk = Path(__file__).with_name('make_g2_dev_parity_execution_recipe.py'); o = tmp_path / 'exec.json'
    p = subprocess.run([sys.executable, str(mk), '--executor', 'g2d2', '--stage', 'run', '--base', str(BASE), '--record', str(REC), '--out', str(o)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    e, b = CO.load_json(o), CO.load_json(BASE); a1, b1 = copy.deepcopy(b), copy.deepcopy(e)
    for sec, k in M.EXECUTION_FIELDS: a1[sec].pop(k, None); b1[sec].pop(k, None)
    assert a1 == b1 and e['g2']['stage'] == 'run' and e['provider_screen']['network'] is True and e['g2']['reviewed_base']['sha256'] == CO.sha(BASE) and e['g2']['preflight_record']['sha256'] == CO.sha(REC)
    pos = M.GR.positive_blocks(e); K, plan = M.keys_table(e, pos); priors = M.closed_ledgers(e); ents, hs = M.history_exact(e['exposure_history']); ent = M.allocation_entry(e, K, ents); bi = M.inputs_identity(e, K, ent, priors, hs)
    with pytest.raises(M.Refused, match='binding is missing or differs'): M.gate(e, K, ent, bi, tmp_path / 'empty_registry')   # release must register the binding first
    if _released(): return   # a30: the binding is the live one now; a scratch copy would point at an existing ledger (correctly refused)
    SB.register(e, lambda *a: None, tmp_path / 'scratch_registry')   # SCRATCH registry only (the live registry is never touched)
    rel, pre = M.gate(e, K, ent, bi, tmp_path / 'scratch_registry'); assert rel['preflight_record']['sha256'] == CO.sha(REC) and pre['attempts']['max_attempts'] == 413
    assert not SB.files(e)[0].exists() and not Path(e['provider_screen']['ledger']['path']).exists()


def test_live_state_as_in_the_a28_before_state():
    b = CO.load_json(W / 'a28_before_state.json'); h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert A33.without(H) == b['history']   # nothing moved but the reviewed a33 registration
    finally: H.__exit__()
    extra = sorted(set(p.name for p in SB.REGISTRY.iterdir()) - set(b['registry'])); assert set(b['registry']) <= set(p.name for p in SB.REGISTRY.iterdir()) and (extra == [] or (_released() and extra == sorted(x.name for x in SB.files(CO.load_json(BASE))[::-1])))
    for k, rp, sec in (('p1', 'acquisition_recipe_a3_screen.json', 'provider_screen'), ('g2d', 'acquisition_recipe_a21_g2_d_execution.json', 'provider_screen'), ('g2p', 'acquisition_recipe_a23_g2p.json', 'provider_screen'), ('image_pilot', 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')):
        r = CO.load_json(W / rp); r = dict(r, provider_screen=r[sec])
        with SB.ledger_for(r) as L: assert CO.sha(L.path) == b[k]['sha256'] and L.state()['events'] == b[k]['events']
