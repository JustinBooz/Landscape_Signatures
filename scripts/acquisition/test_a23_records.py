"""Tests of the ACTUAL a23 record (Codex a22 review A22-P1): the no-network G2-P plan rebuilt under g2_parity_v3, on the binding registered in a22
(no new registration). No request, no crop / tile read, no exposure registration. Gates run on in-memory execution recipes only.

  * the v3 plan record:
      - authenticates;
      - 240 tiles equal the prep_a21 list in order and geometry;
      - capacity 240;
      - its plan equals the a22 plan except the schema and the development-entry identity;
  * the v3 gate accepts it for in-memory fetch / compare recipes, refuses the reviewer's tampered-plan probe on a scratch copy, and refuses the
    superseded a22 v2 plan record;
  * the a23 recipe:
      - differs from the a22 one only in the development-entry identity and labels;
      - its binding is the a22 registration, unchanged;
  * nothing moved: P1, G2-D, G2-P (0 events), the registry and the exposure history are unchanged;
  * the G2-DX preflight of a22 still authenticates under g2_dev_v2 (unaffected by A22-P1)."""
import copy, shutil, signal, socket, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, screen_budget as SB, exposure as EX, g2_parity_v3 as GP3, g2_dev_v2 as GD2

sys.path.insert(0, str(Path(__file__).resolve().parent)); import a30_release_state as A30   # the reviewed a30 release: the only accepted later additions
import a33_release_state as A33   # a33: the one accepted later registration
W, B = CO.WORK, CO.BULK; G2P = W / 'acquisition_recipe_a23_g2p.json'; G2P22 = W / 'acquisition_recipe_a22_g2p.json'
PLAN_REC = B / 'a23_g2p/g2p_plan/g2p_plan.json'; PLAN22 = B / 'a22_g2p/g2p_plan/g2p_plan.json'; PRE_REC = B / 'a22_g2dx/g2dx_preflight/g2dx_preflight.json'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _live():
    r = CO.load_json(G2P); h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); hs = H.state()
    finally: H.__exit__()
    return dict(history=hs, registry=sorted(p.name for p in (W / 'provider_authorizations').iterdir()), ledgers={p.name: CO.sha(p) for p in (W / 'provider_ledger').iterdir() if p.suffix == '.jsonl'})


def _inputs(r):
    rec = GP3.GD.g2d_outcome(r['g2p']['g2d'])[0]; T, ref = GP3.tile_plan(rec, r['g2p']['captures'], r['g2p']['max_tiles_per_panorama']); cfg = r['provider_screen']; priors = GP3.GP1.prior_check(r)
    deps = CO.digest(dict(code=CO.code_hashes(GP3.CODE), streetlevel=cfg['streetlevel_pins'], headers=GP3.TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    return T, ref, dict(ledger_binding=SB.binding(r), tiles_digest=CO.digest(T.key.tolist()), deps=deps, prior=[{k: p[k] for k in ('name', 'ledger')} for p in priors])


def _exec(r, base, stage, net, plan_rec):
    e = copy.deepcopy(r); e['g2p'].update(stage=stage, reviewed_base=dict(path=str(base), sha256=CO.sha(base)), preflight_record=dict(path=str(plan_rec), sha256=CO.sha(plan_rec))); e['provider_screen']['network'] = net; return e


def test_actual_v3_plan_authenticates_and_equals_a22_except_identity(tmp_path):
    before = _live(); r = CO.load_json(G2P); rc = CO.load_json(PLAN_REC)['receipt']; T, ref, bi = _inputs(r)
    assert rc['stage'] == GP3.S_PLAN.name and rc['code'] == CO.code_hashes(GP3.CODE) and rc['recipe_sha256'] == CO.sha(G2P) and not ref and len(T) == 240 and all(CO.sha(PLAN_REC.parent / e['path']) == e['sha256'] for e in rc['outputs'].values())
    pr = CO.load_json(B / 'a21/prep_a21/prep_a21.json')['receipt']; T21 = pd.read_parquet(B / 'a21/prep_a21' / pr['outputs']['g2p_tiles']['path'])
    assert pd.read_parquet(PLAN_REC.parent / 'tiles.parquet').to_dict('records') == T21[GP3.TILE_COLUMNS].to_dict('records') and CO.sha(PLAN_REC.parent / 'tiles.parquet') == CO.sha(PLAN22.parent / 'tiles.parquet')
    p, q = CO.load_json(PLAN_REC.parent / 'plan.json'), CO.load_json(PLAN22.parent / 'plan.json'); assert {k: v for k, v in p.items() if k not in ('schema', 'development_entry')} == {k: v for k, v in q.items() if k not in ('schema', 'development_entry')}
    for stage, net in (('fetch', True), ('compare', False)):
        ex = _exec(r, G2P, stage, net, PLAN_REC)
        with SB.ledger_for(ex) as L: st = L.state(); assert GP3.gate(ex, L, T, bi, stage)[2] == 240 and L.state() == st   # the gate moves nothing (a24: the live ledger holds only the released run's own tiles)
    cp = tmp_path / 'plan'; shutil.copytree(PLAN_REC.parent, cp); [f.chmod(0o644) for f in cp.iterdir()]; d = CO.load_json(cp / 'plan.json'); d['attempts']['max_attempts'] = 999; CO.save_json(cp / 'plan.json', d)
    for stage, net in (('fetch', True), ('compare', False)):
        with SB.ledger_for(r) as L:
            with pytest.raises(GP3.BindingRefused, match='plan output plan differs from its receipt'): GP3.gate(_exec(r, G2P, stage, net, cp / 'g2p_plan.json'), L, T, bi, stage)
            with pytest.raises(GP3.BindingRefused, match='another stage / code'): GP3.gate(_exec(r, G2P, stage, net, PLAN22), L, T, bi, stage)   # the superseded v2 plan
    with pytest.raises(GP3.BindingRefused, match='needs the completed fetch record'): GP3.run(_exec(r, G2P, 'compare', False, PLAN_REC), 'x', tmp_path / 'out', log=lambda *a: None)
    assert _live() == before and not (tmp_path / 'out/g2p_compare').exists()


def test_recipe_and_binding_unchanged_except_identity_and_nothing_moved():
    r, o = CO.load_json(G2P), CO.load_json(G2P22); e, e0 = r['g2p']['development_entry'], o['g2p']['development_entry']; chk = CO.load_json(W / 'a23_g2p_binding_check.json')
    assert r['provider_screen'] == o['provider_screen'] and {k: v for k, v in r['g2p'].items() if k != 'development_entry'} == {k: v for k, v in o['g2p'].items() if k != 'development_entry'}
    assert sorted(k for k in e if e[k] != e0[k]) == ['name', 'recipe_sha256', 'source_identity', 'test_identity'] and GP3.check_entry(r) == e
    assert SB.files(r) == SB.files(o) and CO.load_json(SB.files(r)[0]) == SB.binding(r) == SB.binding(o) == chk['binding']['content'] and not (W / 'generations/a23/records/provider_ledger' / Path(r['provider_screen']['ledger']['path']).name).exists()   # no G2-P event when a23 was frozen
    a, b = CO.load_json(W / 'a23_before_state.json'), CO.load_json(W / 'a23_after_state.json'); live = _live()
    x30 = A30.extras(); assert a['registry'] == b['registry'] == sorted(set(live['registry']) - x30['registry']) and b['history'] == a['history'] == dict(events=9, head='a6f21275890a903c8b173167f5c9456e6d41a1fa07ec44822c690889df875824') and b['g2p']['events'] == 0
    assert {k: v for k, v in live['ledgers'].items() if k != Path(r['provider_screen']['ledger']['path']).name and k not in x30['ledgers']} == {Path(a['p1']['path']).name: a['p1']['sha256'], Path(a['g2d']['path']).name: a['g2d']['sha256']} and a['p1']['events'] == 807 and a['g2d']['events'] == 895
    assert _only_the_released_a24_run(a['history'])   # the only later movement: the released a24 run


def test_g2dx_preflight_of_a22_is_unaffected():
    rc = CO.load_json(PRE_REC)['receipt']; assert rc['code'] == CO.code_hashes(GD2.CODE) and rc['recipe_sha256'] == CO.sha(W / 'acquisition_recipe_a21_g2dx.json') and all(CO.sha(PRE_REC.parent / e['path']) == e['sha256'] for e in rc['outputs'].values())
    assert 'g2_parity_v3.py' not in str(GD2.CODE) and CO.load_json(PRE_REC.parent / 'preflight.json')['passed']


def test_execution_recipe_maker_for_v3_on_scratch_only(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import make_g2_dev_parity_execution_recipe as MK
    before = _live(); r = CO.load_json(G2P); T, ref, bi = _inputs(r)
    for stage in ('fetch', 'compare'):
        out, _ = MK.make('g2p', stage, G2P, PLAN_REC, tmp_path / f'g2p_{stage}.json'); e = CO.load_json(out); assert e == _exec(r, G2P, stage, stage == 'fetch', PLAN_REC)
        with SB.ledger_for(e) as L: assert GP3.gate(e, L, T, bi, stage)[2] == 240
    with pytest.raises(SystemExit, match='not made under this base'): MK.make('g2p', 'fetch', G2P22, PLAN22, tmp_path / 'x.json')   # the superseded v2 record
    assert _live() == before and not any(p.name.startswith('acquisition_recipe_a23_g2p_fetch') for p in W.iterdir())


def _only_the_released_a24_run(before_history):
    """Since the a22 / a23 records were made, the live state may move ONLY by the released runs:
      - a24 G2-P: ledger events of the 240 planned tiles (and charged waits) after its empty registered state, and the exact registration of the
        a23 G2-P development entry;
      - a25 G2-DX: the exact registration of the a22 preflight's development entry (no ledger);
      - a27 G2-PJ: the exact registration of the a26 preflight's development entry (no ledger);
      - a33 G2-DX2: the exact registration of the a32 preflight's development entry (no ledger).
    After the history pin the later events must be a prefix of exactly those registrations, in that order. Before the runs this holds trivially."""
    from acquisition import p4_refresh as PR
    r = CO.load_json(W / 'acquisition_recipe_a23_g2p.json'); keys = set(pd.read_parquet(B / 'a23_g2p/g2p_plan/tiles.parquet').key); e = r['g2p']['development_entry']
    with SB.ledger_for(r) as L: ok_led = PR.own_extension(L, dict(events=0, head='0' * 64), keys)
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try:
        H.load(); later = H.events[int(before_history['events']):]
        allowed = [EX.entry_digest(e), EX.entry_digest(CO.load_json(B / 'a22_g2dx/g2dx_preflight/entry.json')), EX.entry_digest(CO.load_json(B / 'a26_g2pj/g2pj_preflight/entry.json')), A33.digest()]
        ok_hist = H.has_prefix(before_history) and all(ev['event'] == 'register' for ev in later) and [EX.entry_digest(ev['entry']) for ev in later] == allowed[:len(later)]
    finally: H.__exit__()
    return ok_led and ok_hist
