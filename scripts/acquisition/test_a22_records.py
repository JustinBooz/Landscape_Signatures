"""Tests of the ACTUAL a22 records (Codex a21 review): the no-pixel G2-DX preflight and the no-network G2-P plan, with the registration of only
the proposed G2-P authorization. No request, no crop / tile read, no exposure or other authorization registration. Gates are called on in-memory
execution recipes only; no execution recipe is written or run.

  * G2-DX preflight:
      - the record authenticates;
      - membership digests equal the reviewed recipe;
      - 0 new units;
      - the v2 gate accepts it for an in-memory run recipe, and refuses a tampered output (scratch copy).
  * G2-P plan:
      - the record authenticates;
      - 240 tiles equal the prep_a21 tile list in order and geometry;
      - capacity 240 within the caps;
      - the v2 gate accepts it for in-memory fetch / compare recipes;
      - the reviewer's probe on a scratch copy of the REAL record refuses;
      - compare refuses without a completed fetch, before the history is touched.
  * Registration:
      - exactly the proposed authorization and binding;
      - the ledger is still empty;
      - P1, G2-D and the exposure history are unchanged."""
import copy, shutil, signal, socket, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, screen_budget as SB, exposure as EX, g2_parity_v2 as GP2, g2_dev_v2 as GD2

sys.path.insert(0, str(Path(__file__).resolve().parent)); import a30_release_state as A30   # the reviewed a30 release: the only accepted later additions
import a33_release_state as A33   # a33: the one accepted later registration
W, B = CO.WORK, CO.BULK; G2DX = W / 'acquisition_recipe_a21_g2dx.json'; G2P = W / 'acquisition_recipe_a22_g2p.json'
PRE_REC = B / 'a22_g2dx/g2dx_preflight/g2dx_preflight.json'; PLAN_REC = B / 'a22_g2p/g2p_plan/g2p_plan.json'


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
    out = dict(history=hs, registry=sorted(p.name for p in (W / 'provider_authorizations').iterdir()), ledgers={p.name: CO.sha(p) for p in (W / 'provider_ledger').iterdir() if p.suffix == '.jsonl'})
    return out


def test_actual_g2dx_preflight_authenticates_and_the_v2_gate_accepts_only_it(tmp_path):
    before = _live(); r = CO.load_json(G2DX); rec = CO.load_json(PRE_REC); rc = rec['receipt']
    assert rc['stage'] == GD2.S_PRE.name and rc['code'] == CO.code_hashes(GD2.CODE) and rc['recipe_sha256'] == CO.sha(G2DX) and all(CO.sha(PRE_REC.parent / e['path']) == e['sha256'] for e in rc['outputs'].values())
    pre = CO.load_json(PRE_REC.parent / 'preflight.json'); x = r['g2dx']['expected']
    assert pre['passed'] and pre['views'] == x['views'] == 686 and pre['pairs'] == x['pairs'] == 595 and pre['pairs_digest'] == x['pairs_digest'] and pre['items_digest'] == x['items_digest'] and pre['entry']['new_units'] == 0 and pre['resource_ledger']['network'] == 0
    ctx = GD2.context(r); inputs = dict(g2d=ctx['ident']['g2d'], prep_a14=ctx['ident']['prep_a14'], m6=ctx['ident']['m6'], items=CO.digest([GD2.CM.item_identity(it) for it in ctx['items']]), pairs=CO.digest(ctx['P'].pair_id.tolist()), feature_binding=ctx['binding']['sha256'], history=ctx['history']['expected'])
    assert rc['inputs'] == inputs
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__(); H.load(); t1b = next(e['name'] for e in H.entries() if e['name'].startswith('t1b_front_')); H.__exit__()
    entry = GD2.dev_entry(ctx['V'], ctx['closure'], ctx['pos'], t1b, r); assert entry == CO.load_json(PRE_REC.parent / 'entry.json')
    ex = copy.deepcopy(r); ex['g2dx'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(G2DX), sha256=CO.sha(G2DX)), preflight_record=dict(path=str(PRE_REC), sha256=CO.sha(PRE_REC)))   # in memory only
    pd_, idg = CO.digest(ctx['P'].pair_id.tolist()), CO.digest([GD2.CM.item_identity(it) for it in ctx['items']])
    assert GD2.gate(ex, r, inputs, entry, pd_, idg) == dict(reviewed_base=ex['g2dx']['reviewed_base'], preflight_record=ex['g2dx']['preflight_record'])
    cp = tmp_path / 'pre'; shutil.copytree(PRE_REC.parent, cp); [p.chmod(0o644) for p in cp.iterdir()]; f = cp / 'pairs.parquet'; b = f.read_bytes(); f.write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
    e2 = copy.deepcopy(ex); e2['g2dx']['preflight_record'] = dict(path=str(cp / 'g2dx_preflight.json'), sha256=CO.sha(cp / 'g2dx_preflight.json'))
    with pytest.raises(RuntimeError, match='output pairs is missing or differs'): GD2.gate(e2, r, inputs, entry, pd_, idg)
    assert _live() == before


def _g2p_inputs(r):
    rec = GP2.GD.g2d_outcome(r['g2p']['g2d'])[0]; T, ref = GP2.tile_plan(rec, r['g2p']['captures'], r['g2p']['max_tiles_per_panorama']); cfg = r['provider_screen']; priors = GP2.GP1.prior_check(r)
    deps = CO.digest(dict(code=CO.code_hashes(GP2.CODE), streetlevel=cfg['streetlevel_pins'], headers=GP2.TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    return T, ref, dict(ledger_binding=SB.binding(r), tiles_digest=CO.digest(T.key.tolist()), deps=deps, prior=[{k: p[k] for k in ('name', 'ledger')} for p in priors])


def _exec(r, stage, net, plan_rec=PLAN_REC):
    e = copy.deepcopy(r); e['g2p'].update(stage=stage, reviewed_base=dict(path=str(G2P), sha256=CO.sha(G2P)), preflight_record=dict(path=str(plan_rec), sha256=CO.sha(plan_rec))); e['provider_screen']['network'] = net; return e


def test_actual_g2p_plan_authenticates_and_the_v2_gate_refuses_tampering(tmp_path):
    before = _live(); r = CO.load_json(G2P); rc = CO.load_json(PLAN_REC)['receipt']; T, ref, bi = _g2p_inputs(r)
    assert rc['stage'] == GP2.S_PLAN.name and rc['code'] == CO.code_hashes(GP2.CODE) and rc['recipe_sha256'] == CO.sha(G2P) and not ref and len(T) == 240
    p21 = CO.load_json(W / 'acquisition_recipe_a21_prep.json'); pr = CO.load_json(B / 'a21/prep_a21/prep_a21.json')['receipt']; T21 = pd.read_parquet(B / 'a21/prep_a21' / pr['outputs']['g2p_tiles']['path'])
    Tp = pd.read_parquet(PLAN_REC.parent / 'tiles.parquet'); assert Tp.to_dict('records') == T21[GP2.TILE_COLUMNS].to_dict('records')   # the prep_a21 tile list, in order and geometry
    for stage, net in (('fetch', True), ('compare', False)):
        ex = _exec(r, stage, net)
        with SB.ledger_for(ex) as L:
            st = L.state(); rel, pl, cap = GP2.gate(ex, L, T, bi, stage); assert cap == 240 and pl['ledger'] == dict(events=0, head='0' * 64) and L.state() == st   # the gate moves nothing (a24: the live ledger holds only the released run's own tiles)
    cp = tmp_path / 'plan'; shutil.copytree(PLAN_REC.parent, cp); [p.chmod(0o644) for p in cp.iterdir()]; d = CO.load_json(cp / 'plan.json'); d['attempts']['max_attempts'] = 999; CO.save_json(cp / 'plan.json', d)   # the reviewer's probe on the real record
    for stage, net in (('fetch', True), ('compare', False)):
        ex = _exec(r, stage, net, cp / 'g2p_plan.json')
        with SB.ledger_for(ex) as L:
            with pytest.raises(GP2.BindingRefused, match='plan output plan differs from its receipt'): GP2.gate(ex, L, T, bi, stage)
    with pytest.raises(GP2.BindingRefused, match='needs the completed fetch record'): GP2.run(_exec(r, 'compare', False), 'x', tmp_path / 'out', log=lambda *a: None)
    assert _live() == before and not (tmp_path / 'out/g2p_compare').exists()


def test_only_the_proposed_authorization_is_registered_and_nothing_else_moved():
    r = CO.load_json(G2P); a21 = CO.load_json(W / 'acquisition_recipe_a21_g2p.json'); chk = CO.load_json(W / 'a22_g2p_preregistration_check.json'); before = CO.load_json(W / 'a22_before_state.json'); after = CO.load_json(W / 'a22_after_state.json')
    assert r['provider_screen'] == a21['provider_screen'] and CO.load_json(SB.files(r)[0]) == SB.binding(r) == chk['binding_to_register']['content'] and SB.binding(r)['registered_state'] == dict(events=0, head='0' * 64)
    assert sorted(set(after['registry']) - set(before['registry'])) == sorted(p.name for p in SB.files(r))
    assert not (W / 'generations/a22/records/provider_ledger' / Path(r['provider_screen']['ledger']['path']).name).exists() and after['g2p']['events'] == 0   # no G2-P event when a22 was frozen
    live = _live(); x30 = A30.extras(); assert before['history'] == after['history'] == dict(events=9, head='a6f21275890a903c8b173167f5c9456e6d41a1fa07ec44822c690889df875824') and sorted(set(live['registry']) - x30['registry']) == after['registry']
    assert {k: v for k, v in live['ledgers'].items() if k != Path(r['provider_screen']['ledger']['path']).name and k not in x30['ledgers']} == {Path(before['p1']['path']).name: before['p1']['sha256'], Path(before['g2d']['path']).name: before['g2d']['sha256']}   # P1 (807) and G2-D (895) byte-identical
    assert _only_the_released_a24_run(before['history'])   # the only later movement: the released a24 run
    assert CO.load_json(W / 'acquisition_recipe_a21_g2dx.json')['g2dx']['stage'] == 'preflight' and r['g2p']['stage'] == 'plan' and r['provider_screen']['network'] is False


def test_execution_recipe_maker_on_scratch_only(tmp_path):
    """The maker for later release steps, run into scratch only: each recipe differs from its base only in the release fields and passes the v2 gates
    (in memory; nothing is executed). It refuses a record made under another base and an existing out file."""
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import make_g2_dev_parity_execution_recipe as MK
    before = _live(); r = CO.load_json(G2P); T, ref, bi = _g2p_inputs(r)
    for stage in ('fetch', 'compare'):
        out, _ = MK.make('g2p_v2', stage, G2P, PLAN_REC, tmp_path / f'g2p_{stage}.json'); e = CO.load_json(out); assert e['provider_screen']['network'] is (stage == 'fetch') and e == _exec(r, stage, stage == 'fetch')   # a22's v2 record (a23: 'g2p' is v3)
        with SB.ledger_for(e) as L: assert GP2.gate(e, L, T, bi, stage)[2] == 240
    out, _ = MK.make('g2dx', 'run', G2DX, PRE_REC, tmp_path / 'g2dx_run.json'); e = CO.load_json(out); assert e['g2dx']['stage'] == 'run' and e['g2dx']['pixels_released'] is True and GD2.recipe_core(e) == GD2.recipe_core(CO.load_json(G2DX))
    with pytest.raises(SystemExit, match='exists'): MK.make('g2dx', 'run', G2DX, PRE_REC, tmp_path / 'g2dx_run.json')
    with pytest.raises(SystemExit, match='not made under this base'): MK.make('g2p_v2', 'fetch', G2DX, PLAN_REC, tmp_path / 'x.json')
    with pytest.raises(SystemExit, match='not made under this base'): MK.make('g2p', 'fetch', G2P, PLAN_REC, tmp_path / 'z.json')   # the v2 plan record is refused by the v3 maker
    with pytest.raises(SystemExit, match='no release stage'): MK.make('g2p_v2', 'plan', G2P, PLAN_REC, tmp_path / 'y.json')
    assert _live() == before and not any(p.name.startswith('acquisition_recipe_a22_g2p_fetch') for p in W.iterdir())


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
