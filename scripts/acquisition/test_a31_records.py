"""Tests of the ACTUAL a31 records (Codex a30 review). No request, no pixel, no registration; the run is never invoked. The tests check:
  * the actual G2-DX2 preflight authenticates (stage, current code, the base recipe, every output) and freezes the exact scope:
      - 800 provenance-verified producer views of 375 captures in 100 groups, 482 reading-free pairs;
      - the entry covers the allocation's 443 captures and 873 units, none previously exposed;
      - the validation guard refuses the groups;
  * it reproduces under the no-network / no-pixel guard (frozen outputs byte-identical);
  * the checked maker's execution recipe changes only the four release fields; its gate passes in memory against the real context and refuses
    with CUDA visible;
  * changed inputs refuse while the context is built, before any registration:
      - the membership, the allocation, the reading rule / thresholds, the feature binding;
      - the G2-D2 / prior / ledger pins, the allocation register state;
  * the live state equals the a31 before-state (nothing registered), and the prior failed / executed evidence is unchanged."""
import copy, json, os, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA, g2_dev2 as M
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a31_g2dx2.json'; PRE = B / 'a31_g2dx2b' / M.S_PRE.name; REC = PRE / f'{M.S_PRE.name}.json'
IM = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images'); ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 900 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(900)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


@pytest.fixture(scope='module')
def ctx():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; return M.context(CO.load_json(BASE))


def test_preflight_authenticates_and_freezes_the_exact_scope():
    r = CO.load_json(REC); rc = r['receipt']; assert rc['stage'] == M.S_PRE.name and rc['code'] == CO.code_hashes(M.CODE) and rc['recipe_sha256'] == r['recipe_sha256'] == CO.sha(BASE)
    assert set(rc['outputs']) == set(M.PRE_OUTPUTS) and all(CO.sha(PRE / e['path']) == e['sha256'] for e in rc['outputs'].values())
    p = CO.load_json(PRE / 'preflight.json'); e = CO.load_json(PRE / 'entry.json'); al = [x for x in DA.peek(CO.load_json(BASE)['g2dx2']['allocation']['register'])[2] if x['name'] == 'dev_g2d2_46380e7d3f7c3727'][0]
    assert p['passed'] and (p['views'], p['captures'], p['groups'], p['pairs']) == (800, 375, 100, 482) and p['views_by_face'] == {'0': 150, '90': 241, '180': 140, '270': 269}
    assert e['captures'] == al['captures'] and e['units'] == al['units'] and (len(e['captures']), len(e['units'])) == (443, 873) and e['allocation']['full_digest'] == DA.full_digest(al) and p['entry']['previously_exposed_units'] == 0
    assert p['validation_guard'].startswith('refused') and p['provenance'] == dict(provenance_ok=800, fov_deg=[90.0], crop_version=[2], generations=['acquisition_20260930'], blocks=p['provenance']['blocks'], splits=['train', 'val'])
    VP = pd.read_parquet(PRE / 'items.parquet'); P = pd.read_parquet(PRE / 'pairs.parquet'); S = pd.read_parquet(PRE / 'strata.parquet')
    assert VP.observation_id.is_unique and VP.pixel_sha256.notna().all() and VP.source_record_sha256.notna().all() and P.pair_id.is_unique and set(P.signs) <= {'+', '-', '+|-'} and ((P.dist_m >= 2.0) & (P.dist_m <= 15.0)).all()
    assert len(S) == 375 and p['strata']['thresholds_deg'] == [1.0, 1.5, 2.0, 3.0] and CO.load_json(PRE / 'plan.json')['feature_binding']['sha256'] == p['feature_binding']


def test_preflight_reproduces_under_the_guard(tmp_path):
    out = tmp_path / 'out'; py = sys.executable; env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); rel = A33.released(H)
    finally: H.__exit__()
    recipe, same_entry = BASE, True
    if rel:   # A33 released: the live preflight now refuses (the units are exposed); the same preflight is reproduced on a scratch copy of the authenticated 12-event pin
        q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(BASE), '--out', str(tmp_path / 'live'), 'g2_dev2'], capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert q.returncode != 0 and 'not at its pinned state' in q.stderr and not (tmp_path / 'live' / M.S_PRE.name / 'preflight.json').exists()
        r = CO.load_json(BASE); r['exposure_history'] = A33.scratch_at_pin(tmp_path, h); recipe = tmp_path / 'base_at_pin.json'; CO.save_json(recipe, r); same_entry = False   # the recipe core names the scratch history
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(recipe), '--out', str(out), 'g2_dev2'], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert q.returncode == 0, q.stderr[-2000:]; g = json.loads(q.stdout.strip().splitlines()[-1]); assert g['refused_attempts'] == []
    for f in ('items.parquet', 'pairs.parquet', 'strata.parquet', 'plan.json') + (('entry.json',) if same_entry else ()): assert CO.sha(out / M.S_PRE.name / f) == CO.sha(PRE / f), f
    a, b = CO.load_json(out / M.S_PRE.name / 'preflight.json'), CO.load_json(PRE / 'preflight.json'); a['resources'].pop('bulk_free_bytes'); b['resources'].pop('bulk_free_bytes')
    if not same_entry:
        ea, eb = CO.load_json(out / M.S_PRE.name / 'entry.json'), CO.load_json(PRE / 'entry.json'); assert sorted(k for k in eb if ea[k] != eb[k]) == ['name', 'recipe_sha256', 'test_identity']
        a.pop('entry'); b.pop('entry')
    assert a == b


def test_execution_recipe_and_gate_in_memory(tmp_path, ctx, monkeypatch):
    mk = ROOT / 'scripts/acquisition/make_g2_dev_parity_execution_recipe.py'; o = tmp_path / 'exec.json'
    p = subprocess.run([sys.executable, str(mk), '--executor', 'g2dx2', '--stage', 'run', '--base', str(BASE), '--record', str(REC), '--out', str(o)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    x, base = CO.load_json(o), CO.load_json(BASE); assert M.recipe_core(x) == M.recipe_core(base) and {k for k in x['g2dx2'] if x['g2dx2'].get(k) != base['g2dx2'].get(k)} == set(M.EXECUTION_FIELDS)
    xctx = dict(ctx, recipe=x, g=x['g2dx2']); rel = M.gate(x, base, M.inputs_of(xctx), M.dev_entry(xctx, base)); assert rel['preflight_record']['sha256'] == CO.sha(REC)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(M.Refused, match='CPU-only'): M.gate(x, base, M.inputs_of(xctx), M.dev_entry(xctx, base))


CHANGED = [('membership differs', lambda g: g['expected'].update(views_digest='0' * 64)), ('not registered with exactly', lambda g: g['allocation'].update(full_digest='0' * 64)),
           ('not at its pinned state', lambda g: g['allocation']['register'].update(expected=dict(events=0, head=EX.GENESIS))), ('reading-selection rule or thresholds', lambda g: g['te_selection'].update(margin_deg=2.0)),
           ('feature binding', lambda g: g.update(feature_binding_sha256='0' * 64)), ('G2-D2 execution recipe', lambda g: g['g2d2']['execution_recipe'].update(sha256='0' * 64)),
           ('prior G2-DX execution recipe', lambda g: g['prior_g2dx']['recipe'].update(sha256='0' * 64)), ('images ledger', lambda g: g['images_ledger'].update(sha256='0' * 64))]


@pytest.mark.parametrize('msg,change', CHANGED, ids=[c[0] for c in CHANGED])
def test_changed_inputs_refuse_while_the_context_is_built(msg, change):
    r = CO.load_json(BASE); change(r['g2dx2'])
    with pytest.raises(M.Refused, match=msg): M.context(r)


def test_live_state_unchanged_and_nothing_registered():
    b = CO.load_json(W / 'a31_before_state.json'); a = CO.load_json(W / 'a31_after_state.json'); assert a['delta']['changed'] == [] and all(p.startswith(('a31_g2dx2/g2dx2_preflight/', 'a31_g2dx2b/g2dx2_preflight/')) for p in a['delta']['bulk_added'])
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert A33.without(H) == b['history'] == h['expected'] and not any(e['name'].startswith('g2dx2_') for e in A33.without_entries(H))   # only the reviewed a33 registration may follow
    finally: H.__exit__()
    st, s, ents = DA.peek(CO.load_json(BASE)['g2dx2']['allocation']['register']); assert st == 'present' and s == b['allocation_register']['register'] and len(ents) == 1


def test_prior_failed_and_executed_evidence_unchanged():
    m25 = CO.load_json(W / 'generations/a25/source_manifest.json')['files']
    for f in ('g2dx.json', 'results.json', 'tilt.parquet', 'matches.parquet', 'exposure.json'): assert CO.sha(B / 'a25_g2dx/g2dx' / f) == m25[f'outputs/g2dx/{f}'], f
    res = CO.load_json(B / 'a25_g2dx/g2dx/results.json'); assert res['te']['selected'] is None and res['verified'] == 686
    v = CO.load_json(W / 'generations/a24/outputs/g2p_compare/verdict.json'); assert (v['views'], v['failed'], v['recovered']) == (32, 9, False)
    s = CO.load_json(W / 'generations/a27/outputs/prep_a27/sizing.json'); assert s['frozen_rule']['status'].startswith('FAILED')
    m30 = CO.load_json(W / 'generations/a30/source_manifest.json')['files']; assert CO.sha(B / 'a30_g2d2/g2d2_refresh/g2d2_refresh.json') == m30['outputs/g2d2_refresh/g2d2_refresh.json']
