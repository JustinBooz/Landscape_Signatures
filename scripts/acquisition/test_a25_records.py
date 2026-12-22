"""Tests of the ACTUAL a25 execution (Codex a24 review release): the G2-DX development run with g2_dev_v2 from the a22 preflight. No pixel is read
and nothing is computed or registered in these tests: completed reuse runs with a refusing producer, matcher and image readers.

  * the run record authenticates under the execution recipe and the v2 code; the execution recipe differs from the base only in the release
    fields and pins absolute paths;
  * features: the manifest binds every shard file (npz + sidecar digests); 686 views produced, verified + refused = 686;
  * matching: one row per frozen pair (595), the admission rule unchanged; the observations follow from the admitted pairs;
  * selection: reading-selection-v2 and the a19 pooled statistics are both recorded for TE and TA; the decisions follow from the recorded tables;
  * group yields and the v_prefix_v2 result carry the working-model label;
  * exposure: the exact a22 preflight entry is registered (0 new units); the history is the pin, then the a24 G2-P entry, then this entry;
  * completed reuse returns the identical record without production, matching or pixel reads."""
import copy, signal, socket, sys, tarfile
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, t1b_front as TB, google_ta as GT, g2_dev_v2 as GD2
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a21_g2dx.json'; EXEC = W / 'acquisition_recipe_a25_g2dx_execution.json'; SD = B / 'a25_g2dx/g2dx'; REC = SD / 'g2dx.json'; PRE = B / 'a22_g2dx/g2dx_preflight'


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _history():
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return H.state(), list(H.events)
    finally: H.__exit__()


def test_record_recipe_and_features_authenticate():
    r = CO.load_json(REC); rc = r['receipt']; ex, base = CO.load_json(EXEC), CO.load_json(BASE)
    assert rc['stage'] == GD2.S_RUN.name and rc['code'] == CO.code_hashes(GD2.CODE) and rc['recipe_sha256'] == CO.sha(EXEC) and all(CO.sha(SD / e['path']) == e['sha256'] for e in rc['outputs'].values())
    assert GD2.recipe_core(ex) == GD2.recipe_core(base) and ex['g2dx']['stage'] == 'run' and ex['g2dx']['pixels_released'] is True and all(Path(ex['g2dx'][k]['path']).is_absolute() for k in ('reviewed_base', 'preflight_record'))
    assert ex['g2dx']['preflight_record']['sha256'] == CO.sha(PRE / 'g2dx_preflight.json') == 'e9d62acffcac1b5426ae578e819586628720ce260c06587b91ec923cbf061500' and CO.sha(BASE) == '4a12509d7be94555eaf0181045f770c482fa2852f586d5fd5f230ff2ceafbea4'
    fm = CO.load_json(SD / 'features_manifest.json'); fdir = Path(fm['features_dir'])
    assert fm['shards'] and all(CO.sha(fdir / n) == v['npz'] and CO.sha(CM.sidecar_path(fdir / n)) == v['sidecar'] for n, v in fm['shards'].items())
    res = CO.load_json(SD / 'results.json'); assert fm['views'] == res['views'] == 686 and fm['verified'] + len(fm['refused']) == 686 and res['refused'] == len(fm['refused'])


def test_matching_selection_yields_and_prefix_tables():
    res = CO.load_json(SD / 'results.json'); M = pd.read_parquet(SD / 'matches.parquet'); O = pd.read_parquet(SD / 'observations.parquet'); P = pd.read_parquet(PRE / 'pairs.parquet')
    assert len(M) == len(P) == 595 == res['pairs'] and res['observations'] == len(O) and res['admitted_pairs'] <= int(M.ok.sum())
    thr = CO.load_json(Path(CO.load_json(BASE)['d3']['generation']) / CO.load_json(BASE)['d3']['recipe'])['camera']['absolute_azimuth']
    adm = M[M.ok & (M.n_inl >= thr['min_inliers']) & (M.cy.abs() <= TB.MAX_ABS_CY)]; assert len(adm) == res['admitted_pairs']   # the d3 admission, unchanged
    te, ta = res['te'], res['ta']
    for t in (te, ta): assert t['rule'] == GD2.GD.SELECTION_RULE and 'a19_statistic' in t and {'selected', 'best', 'margin_deg', 'reason'} <= set(t['a19_statistic'])
    assert set(te['readings']) == set(GT.TE_READINGS) and all({'worst_face', 'pooled', '0', '90', '180', '270'} <= set(v) and 'hypot_a19' in v['pooled'] for v in te['readings'].values())
    ws = {k: v['worst_face'] for k, v in te['readings'].items()}; best = min(ws, key=ws.get); second = sorted(ws.values())[1]
    assert te['best'] == best and abs(te['margin_deg'] - round(second - ws[best], 4)) < 1e-6 and (te['selected'] is None) == (second - ws[best] < 1.0 or ws[best] > 1.0)   # the v2 decision follows from the recorded table
    assert ta['best'] == min((k for k, v in ta['worst_face_median_abs_deg'].items() if v is not None), key=lambda k: ta['worst_face_median_abs_deg'][k]) and (ta['selected'] in (None, GT.PREDECLARED))
    y, vp = res['group_yields'], res['g2v_prefix']; assert set(y) == {'faces', 'meta', 'ta'} and 'heuristic working model' in vp['model'] and vp['rule'].startswith('predeclared (g2_sizing.v_prefix_v2)')
    assert (vp['proceed'] is False) == (vp['groups'] == 0) and 'development instrument only' in res['statement']


def test_exact_registration_and_history_order():
    xo = CO.load_json(SD / 'exposure.json'); entry = CO.load_json(PRE / 'entry.json'); assert {k: xo[k] for k in entry} == entry and xo['registration'] == 'registered'
    pin = CO.load_json(BASE)['exposure_history']['expected']; st, ev = _history(); later = ev[pin['events']:]
    g2p = CO.load_json(W / 'acquisition_recipe_a23_g2p.json')['g2p']['development_entry']
    g2pj = EX.entry_digest(CO.load_json(B / 'a26_g2pj/g2pj_preflight/entry.json'))
    assert [EX.entry_digest(e['entry']) for e in later[:2]] == [EX.entry_digest(g2p), EX.entry_digest(entry)] and all(e['event'] == 'register' for e in later) and [EX.entry_digest(e['entry']) for e in later[2:]] in ([], [g2pj], [g2pj, A33.digest()])   # pin, a24 G2-P, a25 G2-DX, then only the released a27 G2-PJ and a33 G2-DX2
    assert xo['history']['state']['events'] == pin['events'] + 2   # registered as the second event after the pin


def test_completed_reuse_computes_and_reads_nothing(monkeypatch, tmp_path):
    def no(*a, **k): raise AssertionError('production / matching / pixel read on completed reuse')
    monkeypatch.setattr(CM, 'produce_features', no); monkeypatch.setattr(TB, 'match_pairs', no); monkeypatch.setattr(tarfile, 'open', no)
    import PIL.Image as PI; monkeypatch.setattr(PI, 'open', no)
    h0 = _history()[0]; r = CO.load_json(EXEC); h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); rel = A33.released(H)
    finally: H.__exit__()
    if rel:   # A33 released: the frozen dev_history_extension rule refuses the later development-fresh-v1 registration; the recorded completed-reuse proof stays authenticated in its frozen generation, and the live re-run refuses before any work (the executor binds the recipe, history paths included, so no scratch replay exists)
        with pytest.raises(EX.HistoryRefused, match=A33.entry()['name']): GD2.run(r, CO.sha(EXEC), B / 'a25_g2dx', log=lambda *a: None)
        ru = CO.load_json(W / 'a25_reuse_evidence.json'); assert _history()[0] == h0 and ru['identical_record'] and ru['history_before'] == ru['history_after'] and not any(ru['calls'].values())
        assert CO.sha(W / 'a25_reuse_evidence.json') == CO.load_json(W / 'generations/a25/source_manifest.json')['files']['config/a25_reuse_evidence.json']; return
    assert GD2.run(r, CO.sha(EXEC), B / 'a25_g2dx', log=lambda *a: None) == CO.load_json(REC) and _history()[0] == h0
