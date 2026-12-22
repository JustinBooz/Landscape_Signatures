"""Tests of the ACTUAL a26 records (Codex a25 review): the no-pixel G2-PJ preflight, the G2-V sizing audit and the storage verifier. No pixel,
request or registration happens here. The G2-PJ gate runs on an in-memory execution recipe only; no execution recipe is written or run.

  * the preflight record:
      - authenticates (stage, code, base recipe, every output);
      - binds the 32 pinned views and 240 cached tiles (bodies by hash = the a24 fetch report) and the producer's encoding call;
      - records the runtime;
      - the original G2-P verdict is carried unchanged (NOT recovered, 9 failed views);
      - the entry adds 0 new units and is not registered;
  * the in-memory release passes the gate; a tampered copy of the real record refuses;
  * the audit's numbers equal the frozen order / G2-DX record they cite;
  * the verifier accepts a25 (all physical) and refuses a tampered scratch copy;
  * live state: no history event since the a26 before-state; ledgers unchanged."""
import copy, json, shutil, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, screen_budget as SB, g2_parity_jpeg as GPJ
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a26_g2pj.json'; PRE = B / 'a26_g2pj/g2pj_preflight'; REC = PRE / 'g2pj_preflight.json'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _hist():
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return H.state(), [e['name'] for e in H.entries()]
    finally: H.__exit__()


def test_actual_preflight_authenticates_and_carries_the_original_verdict():
    r = CO.load_json(BASE); rc = CO.load_json(REC)['receipt']
    assert rc['stage'] == GPJ.S_PRE.name and rc['code'] == CO.code_hashes(GPJ.CODE) and rc['recipe_sha256'] == CO.sha(BASE) and all(CO.sha(PRE / e['path']) == e['sha256'] for e in rc['outputs'].values())
    pre = CO.load_json(PRE / 'preflight.json'); enc = CO.load_json(PRE / 'encoding.json'); vd = CO.load_json(B / 'a24_g2p/g2p_compare/verdict.json'); rep = CO.load_json(B / 'a24_g2p/g2p_fetch/report.json')
    assert pre['passed'] and (pre['views'], pre['panoramas'], pre['tiles']) == (32, 8, 240) and pre['bodies_digest'] == rep['bodies_digest'] and pre['fetch_ledger'] == rep['ledger_after'] and pre['original']['verdict'] == vd and len(pre['original']['failed_views']) == 9
    assert enc['encoding'] == GPJ.ENCODING and enc['producer']['call'] == GPJ.PRODUCER_CALL and enc['runtime'] == GPJ.runtime_identity() and pre['entry']['new_units'] == 0 and _only_released_g2pj_registration(CO.load_json(PRE / 'entry.json'))
    T = pd.read_parquet(PRE / 'tiles.parquet'); assert len(T) == 240 and CO.digest(dict(zip(T.key, T.body_sha256))) == rep['bodies_digest']


def test_in_memory_release_passes_the_gate_and_a_tampered_copy_refuses(tmp_path):
    r = CO.load_json(BASE); ctx = GPJ.context(r); entry = GPJ.check_entry(r, ctx['views']); producer = GPJ.producer_call_ok(ctx['bg']['producer'])
    inputs = dict(records=ctx['ident'], views=CO.digest(sorted(v['observation_id'] for v in ctx['views'])), tiles=CO.digest(ctx['T'].key.tolist()), fetch_ledger=ctx['rep']['ledger_after'], bodies=ctx['rep']['bodies_digest'], history=r['exposure_history']['expected'], encoding=GPJ.ENCODING, producer=producer)
    ex = copy.deepcopy(r); ex['g2pj'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(BASE), sha256=CO.sha(BASE)), preflight_record=dict(path=str(REC), sha256=CO.sha(REC)))
    assert GPJ.gate(ex, CO.sha(BASE), inputs, entry, GPJ.runtime_identity()) == dict(reviewed_base=ex['g2pj']['reviewed_base'], preflight_record=ex['g2pj']['preflight_record'])
    with pytest.raises(GPJ.Refused, match='runtime identity'): GPJ.gate(ex, CO.sha(BASE), inputs, entry, dict(GPJ.runtime_identity(), libjpeg='8.0'))
    cp = tmp_path / 'pre'; shutil.copytree(PRE, cp); [p.chmod(0o644) for p in cp.iterdir()]; f = cp / 'encoding.json'; d = CO.load_json(f); d['encoding']['quality'] = 95; CO.save_json(f, d)
    e2 = copy.deepcopy(ex); e2['g2pj']['preflight_record'] = dict(path=str(cp / 'g2pj_preflight.json'), sha256=CO.sha(cp / 'g2pj_preflight.json'))
    with pytest.raises(GPJ.Refused, match='preflight output encoding is missing or differs'): GPJ.gate(e2, CO.sha(BASE), inputs, entry, GPJ.runtime_identity())


def test_audit_numbers_equal_their_sources():
    a = CO.load_json(W / 'a26_g2v_sizing_audit.json'); O = pd.read_parquet(B / 'a19/prep_a19/g2v_order.parquet'); x = CO.load_json(W / 'a25_g2dx_execution_record.json')
    for k, p in a['inputs'].items(): assert CO.sha(p['path']) == p['sha256'], k
    f0 = next(u for u in a['unmet_fields'] if u['field'].startswith('estimator-ok')); assert f0['at_frozen_cap'] == int(O.iloc[585].cum_views_0) and f0['required'] == x['g2v_prefix']['needed_views']['0'] and f0['reached_at_rank'] == int(O[O.cum_views_0 >= f0['required']]['rank'].iloc[0]) > 585
    assert a['unmet_fields'][0]['observed'] == x['selection']['te']['margin_deg'] < 1.0 and a['population']['exposed_development_google']['unused'] == 0 and a['conclusion']['finite_path_in_existing_data'] is False


def test_verifier_accepts_a25_and_refuses_a_tampered_copy(tmp_path):
    v = Path(__file__).with_name('verify_generation.py'); py = sys.executable
    ok = subprocess.run([py, str(v), str(W / 'generations/a25'), '--expect-manifest', 'd1a5784c2dc7bd9c2cc56b359253ebe1106b127a4210482597eee022c6ebd402'], capture_output=True, text=True); assert ok.returncode == 0 and json.loads(ok.stdout)['ok']
    cp = tmp_path / 'g'; (cp / 'outputs').mkdir(parents=True); m = dict(files={'outputs/x.txt': CO.digest('nope')}); (cp / 'outputs/x.txt').write_text('changed'); (cp / 'source_manifest.json').write_text(json.dumps(m))
    bad = subprocess.run([py, str(v), str(cp)], capture_output=True, text=True); assert bad.returncode == 1 and json.loads(bad.stdout)['physical_mismatched'] == ['outputs/x.txt']


def _only_released_g2pj_registration(entry):
    """a26 registered nothing. Since then the history may hold ONLY the released a27 G2-PJ registration of this exact entry, as the first event
    after the a26 before-state, then only the released a33 G2-DX2 registration (a33_release_state)."""
    a = CO.load_json(W / 'a26_before_state.json'); h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); prefix = H.has_prefix(a['history']); later = H.events[int(a['history']['events']):]
    finally: H.__exit__()
    ds = [EX.entry_digest(e['entry']) for e in later]; return prefix and all(e['event'] == 'register' for e in later) and ds in ([], [EX.entry_digest(entry)], [EX.entry_digest(entry), A33.digest()])


def test_live_state_unchanged_since_the_a26_before_state():
    a = CO.load_json(W / 'a26_before_state.json'); st, names = _hist(); assert st == a['history'] or (st['events'] in (a['history']['events'] + 1, a['history']['events'] + 2) and _only_released_g2pj_registration(CO.load_json(PRE / 'entry.json')))   # a27: the released G2-PJ registration, then only the a33 G2-DX2 one
    for k, rp in (('p1', 'acquisition_recipe_a3_screen.json'), ('g2d', 'acquisition_recipe_a21_g2_d_execution.json'), ('g2p', 'acquisition_recipe_a23_g2p.json')):
        with SB.ledger_for(CO.load_json(W / rp)) as L: assert CO.sha(L.path) == a[k]['sha256'] and L.state()['events'] == a[k]['events']
