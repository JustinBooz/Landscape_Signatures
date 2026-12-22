"""Tests of the ACTUAL a30 records (Codex a29 review): the executed G2-D2 stage-1 metadata run. No request, registration or pixel happens here.
The tests check:
  * the run record authenticates: v2 code, the execution recipe, every output;
  * the execution recipe is the reviewed base plus the four release fields only, pinned to the reviewed preflight record; the registered binding
    equals the preflighted one;
  * the ledger stays within every reviewed cap: attempts, <= 2 per key, decoded and wire totals, active time; no unreconciled reservation; every
    report row recomputes from the authenticated ledger answers;
  * the allocation: the exact preflighted full entry is the register's only entry, registered once (2 events); held cap / buffer disjoint; no
    exposed unit; the validation guard refuses the allocated groups;
  * completed reuse returned the identical record with zero requests; the closed ledgers and the exposure history are unchanged.
"""
import copy, json, signal, socket, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, screen_budget as SB, g2d2_refresh_v2 as M2, dev_allocation_v2 as DA, g2_refresh as GR, raw_records as RR, providers as P
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; EXR = W / 'acquisition_recipe_a30_g2d2_execution.json'; BASE = W / 'acquisition_recipe_a28_g2d2.json'; SD = B / 'a30_g2d2/g2d2_refresh'; PRE = B / 'a29_g2d2/g2d2_preflight'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def test_run_record_release_fields_and_binding():
    rc = CO.load_json(SD / 'g2d2_refresh.json')['receipt']; assert rc['stage'] == M2.S_RUN_NAME and rc['code'] == CO.code_hashes(M2.CODE) and rc['recipe_sha256'] == CO.sha(EXR)
    assert all(CO.sha(SD / x['path']) == x['sha256'] for x in rc['outputs'].values())
    a, b = CO.load_json(BASE), CO.load_json(EXR); a1, b1 = copy.deepcopy(a), copy.deepcopy(b)
    for sec, k in M2.EXECUTION_FIELDS: a1[sec].pop(k, None); b1[sec].pop(k, None)
    assert a1 == b1 and CO.sha(BASE) == 'e39456176c078347c296bc544dae249a6415af427797845a0e7ee8de81e9feba' and b['g2']['preflight_record']['sha256'] == CO.sha(PRE / 'g2d2_preflight.json') == 'f354d7eacbcd383856017e957fac4bbe576aa0fd12dfabcc6c79db351c9eaa35'
    f, af = SB.files(b); assert CO.load_json(f) == CO.load_json(PRE / 'preflight.json')['binding_to_register']


def test_ledger_within_every_cap_and_report_recomputes():
    e = CO.load_json(EXR); K = pd.read_parquet(PRE / 'keys.parquet'); rep = CO.load_json(SD / 'report.json')
    with SB.ledger_for(e) as L:
        res, done = L.attempts(); t = L.totals(); c = L.caps; att = [r for r in res.values() if r['kind'] != 'wait']
        assert t[0] == len(att) <= c['total']['attempts'] == 413 and t[1] <= c['total']['decoded_bytes'] == 108265472 and t[2] <= c['total']['wire_bytes'] == 108265472 and L.active_seconds() <= c['total']['active_s'] == 37583
        assert max(pd.Series([r['key'] for r in att]).value_counts()) <= 2 and set(r['key'] for r in att) <= set(K.key) and all(aid in done for aid, r in res.items() if r['kind'] != 'wait')
        assert all(int(d['measured_bytes']) <= 262144 and int(d['measured_wire_bytes']) <= 262144 for d in done.values() if 'measured_bytes' in d)
        src = GR.verify_sources(L, K, RR.Store(e['provider_screen']['raw_store_root']), e['provider_screen'], P.pinned(e['provider_screen']['streetlevel_pins']), M2.PHASE)
    assert {x['key']: [x['source_record_sha256']] for x in rep['items'] if x['source_record_sha256']} == src and len(rep['items']) == 375 and rep['sources']['digest'] == CO.digest(src)


def test_allocation_registered_once_exactly_and_protected():
    e = CO.load_json(EXR); a = e['g2']['allocation']; st, s, ents = DA.peek(a); ent = CO.load_json(PRE / 'allocation_entry.json')
    assert st == 'present' and s['events'] == 2 and len(ents) == 1 and DA.full_digest(ents[0]) == DA.full_digest(ent) and (len(ent['groups']), len(ent['captures']), len(ent['units'])) == (100, 443, 873)
    al = CO.load_json(SD / 'allocation.json'); assert al['how'] == 'registered' and al['full_digest'] == DA.full_digest(ent)
    O = pd.read_parquet(e['g2']['order']['path']); assert not set(ent['groups']) & set(O.group.astype(str).iloc[:686]) and CO.sha(e['g2']['order']['path']) == e['g2']['order']['sha256']
    with pytest.raises(DA.AllocationRefused, match='allocated to development'): DA.guard(ents, 'validation', groups=ent['groups'])


def test_completed_reuse_zero_requests_and_closed_state_unchanged():
    ru = CO.load_json(W / 'a30_reuse_evidence.json'); assert ru['identical_record'] and ru['before'] == ru['after'] and not any(ru['calls'].values())
    b = CO.load_json(W / 'a30_before_state.json'); af = CO.load_json(W / 'a30_after_state.json'); assert af['history'] == b['history']
    for k, rp, sec in (('p1', 'acquisition_recipe_a3_screen.json', 'provider_screen'), ('g2d', 'acquisition_recipe_a21_g2_d_execution.json', 'provider_screen'), ('g2p', 'acquisition_recipe_a23_g2p.json', 'provider_screen'), ('image_pilot', 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')):
        rr = CO.load_json(W / rp); rr = dict(rr, provider_screen=rr[sec])
        with SB.ledger_for(rr) as L: assert CO.sha(L.path) == b[k]['sha256'] and L.state()['events'] == b[k]['events']
    h = CO.load_json(EXR)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert A33.without(H) == b['history']   # nothing moved but the reviewed a33 registration
    finally: H.__exit__()
