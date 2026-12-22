"""Tests of the ACTUAL a27 records (Codex a26 review). Nothing is requested or registered; no pixel is read. The tests check:
  * the G2-PJ run record authenticates:
      - stage, code, execution recipe and every output;
      - the execution recipe is the released base plus the four release fields only;
      - the base and preflight digests are the released ones;
      - the maker rebuilds the identical execution recipe;
  * the byte-identity and zero-difference counts recompute from the recorded digests; the original G2-P verdict and the a24 metrics are carried
    unchanged;
  * completed reuse returned the identical record with no crop read, stitch or render; history and ledgers moved exactly as released;
  * the prep_a27 record authenticates, and a fresh run on scratch reproduces every output byte for byte;
  * the proposed G2-D2 keys are whole tail groups beyond the buffer, with no held, protected or outside-order group and no existing record;
    the frozen G2-V rule is reported FAILED and the a26 claims are withdrawn."""
import json, shutil, signal, socket, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, screen_budget as SB, g2_parity_jpeg as GPJ, prep_a27 as P27
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; RUN = B / 'a27_g2pj/g2pj'; EXR = W / 'acquisition_recipe_a27_g2pj_execution.json'; BASE = W / 'acquisition_recipe_a26_g2pj.json'; PRE = B / 'a26_g2pj/g2pj_preflight'
PREP_R = W / 'acquisition_recipe_a27_prep.json'


def _prep_dir(): return B / CO.load_json(W / 'a27_prep_run.json')['out'] / P27.STAGE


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


def test_g2pj_run_record_and_release_fields(tmp_path):
    rc = CO.load_json(RUN / 'g2pj.json')['receipt']; assert rc['stage'] == GPJ.S_RUN.name and rc['code'] == CO.code_hashes(GPJ.CODE) and rc['recipe_sha256'] == CO.sha(EXR)
    assert all(CO.sha(RUN / e['path']) == e['sha256'] for e in rc['outputs'].values())
    assert CO.sha(BASE) == 'cda1713fda01c64c1bcd6d1ba0d9a9aeb0572018ed2cd24168505373e275ac11' and CO.sha(PRE / 'g2pj_preflight.json') == '6838eece973ba3915d2dc7732b13bfb877e315a82632156b8e29ad8edc403de1'
    a, b = CO.load_json(BASE), CO.load_json(EXR); assert GPJ.recipe_core(a) == GPJ.recipe_core(b) and {k for k in b['g2pj'] if b['g2pj'].get(k) != a['g2pj'].get(k)} == set(GPJ.EXECUTION_FIELDS)
    mk = Path(__file__).with_name('make_g2_dev_parity_execution_recipe.py'); o = tmp_path / 'x.json'
    p = subprocess.run([sys.executable, str(mk), '--executor', 'g2pj', '--stage', 'run', '--base', str(BASE), '--record', str(PRE / 'g2pj_preflight.json'), '--out', str(o)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    assert CO.load_json(o) == b   # identical content (the maker writes the same pins)


def test_byte_identity_recomputes_and_original_verdict_unchanged():
    M = pd.read_parquet(RUN / 'metrics.parquet'); V = pd.read_parquet(PRE / 'views.parquet'); X = M.merge(V, on='observation_id'); x = CO.load_json(W / 'a27_g2pj_execution_record.json')
    assert x['identity']['byte_identical'] == int((X.encoded_sha256 == X.jpeg_sha256).sum()) == 32 and int((X.encoded_mean_abs == 0).sum()) == 32 and int((X.floor_mean_abs == X.unencoded_mean_abs).sum()) == 32
    r = CO.load_json(RUN / 'results.json'); vd = CO.load_json(B / 'a24_g2p/g2p_compare/verdict.json'); assert r['original']['verdict'] == vd and vd['recovered'] is False and r['original']['passed'] == 23
    A = pd.read_parquet(B / 'a24_g2p/g2p_compare/metrics.parquet').set_index('observation_id').loc[M.observation_id]
    assert np.allclose(M.a24_mean_abs.values, A.mean_abs.values) and (M.a24_passed.values == A.passed.values).all() and r['encoded']['passed'] == 32 and r['unencoded']['reproduces_a24']


def test_reuse_and_states_moved_exactly_as_released():
    ru = CO.load_json(W / 'a27_reuse_evidence.json'); assert ru['identical_record'] and ru['history_before'] == ru['history_after'] and all(v == 0 for k, v in ru['calls'].items() if k != 'tile_header_opens')
    b, a = CO.load_json(W / 'a27_before_state.json'), CO.load_json(W / 'a27_after_state.json'); h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st, names = A33.without(H), [e['name'] for e in A33.without_entries(H)]   # the reviewed a33 registration (and nothing else) taken off
    finally: H.__exit__()
    assert st == a['history'] and a['history']['events'] == b['history']['events'] + 1 and names[-1] == CO.load_json(PRE / 'entry.json')['name'] == CO.load_json(RUN / 'exposure.json')['name']
    for k, rp in (('p1', 'acquisition_recipe_a3_screen.json'), ('g2d', 'acquisition_recipe_a21_g2_d_execution.json'), ('g2p', 'acquisition_recipe_a23_g2p.json')):
        with SB.ledger_for(CO.load_json(W / rp)) as L: assert CO.sha(L.path) == b[k]['sha256'] and L.state()['events'] == b[k]['events']


def test_prep_a27_record_and_fresh_reproduction(tmp_path):
    sd = _prep_dir(); rc = CO.load_json(sd / 'prep_a27.json')['receipt']; assert rc['stage'] == P27.STAGE and rc['code'] == CO.code_hashes(P27.CODE) and rc['recipe_sha256'] == CO.sha(PREP_R)
    assert all(CO.sha(sd / e['path']) == e['sha256'] for e in rc['outputs'].values())
    run = Path(__file__).with_name('run_acquisition.py')   # its own process: the import closure admits one stage's modules per process
    env = dict(__import__('os').environ, CUDA_VISIBLE_DEVICES=''); recipe = PREP_R; h = CO.load_json(PREP_R)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); rel = A33.released(H)
    finally: H.__exit__()
    if rel:   # A33 released: the frozen rule refuses the later development-fresh-v1 registration on the live history; the same check is re-run on a scratch copy of the authenticated 12-event pin (a scratch recipe copy pointing at it)
        p = subprocess.run([sys.executable, str(run), '--recipe', str(PREP_R), '--out', str(tmp_path / 'live'), P27.STAGE], capture_output=True, text=True, env=env); assert p.returncode != 0 and 'not at its pinned state' in p.stderr and not (tmp_path / 'live' / P27.STAGE / 'prep_a27.json').exists()
        r = CO.load_json(PREP_R); r['exposure_history'] = A33.scratch_at_pin(tmp_path, h); recipe = tmp_path / 'prep_at_pin.json'; CO.save_json(recipe, r)
    p = subprocess.run([sys.executable, str(run), '--recipe', str(recipe), '--out', str(tmp_path), P27.STAGE], capture_output=True, text=True, env=env); assert p.returncode == 0, p.stderr[-2000:]
    for k, e in rc['outputs'].items(): assert CO.sha(tmp_path / P27.STAGE / e['path']) == e['sha256'], k


def test_proposal_is_whole_tail_groups_and_claims_are_repaired():
    sd = _prep_dir(); G = pd.read_parquet(sd / 'groups.parquet'); K = pd.read_parquet(sd / 'dev_keys.parquet'); plan = CO.load_json(sd / 'dev_plan.json'); sz = CO.load_json(sd / 'sizing.json'); cap = 586
    buf = int(CO.load_json(PREP_R)['prep27']['params']['extension_buffer_groups']); gs = set(K.group); Gs = G[G.group.isin(gs)]
    assert len(K) == plan['tranche']['keys'] > 0 and CO.digest(K.capture.tolist()) == plan['tranche']['digest'] and (Gs.tier == 'order_tail').all() and Gs.order_rank.min() >= cap + buf and (K.existing_record == '').all()
    tail = G[(G.tier == 'order_tail') & (G.order_rank >= cap + buf)].sort_values('order_rank', ascending=False); assert set(tail.group.iloc[:len(gs)]) == gs   # the last groups of the order, whole
    assert int(Gs.google_producer_captures.sum()) == len(K) and plan['tranche']['capture_pairs'] == int(Gs.capture_pairs.sum())
    assert sz['frozen_rule']['status'].startswith('FAILED') and sz['frozen_rule']['te']['margin_deg'] < 1.0 and 'conclusion.finite_path_in_existing_data = false' in sz['supersedes']['withdrawn']
    a26 = CO.load_json(W / 'a26_g2v_sizing_audit.json'); assert a26['conclusion']['finite_path_in_existing_data'] is False   # the a26 record is preserved as written; a27 supersedes its claims
