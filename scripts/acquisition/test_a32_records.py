"""Tests of the ACTUAL a32 records (Codex a31 review, A31-P1). No request, no pixel, no registration; the run is never invoked. The tests check:
  * the rebuilt guarded preflight (g2_dev3) authenticates against the UNCHANGED a31 base recipe and records the completed-reuse evidence rule;
  * the scope is unchanged:
      - views (with provenance), pairs, strata and plan are byte-identical to the a31 preflight;
      - the entry differs only in its code-derived fields (name, test identity, source identity);
      - same allocation (443 captures / 873 units), none exposed; same thresholds and caps;
  * it reproduces under the no-network / no-pixel guard;
  * code identities do not cross: the a31 (g2_dev2) record is not a g2_dev3 release basis and vice versa; the checked maker (--executor g2dx3)
    changes only the release fields and its gate passes in memory against the real context;
  * the a31 probe re-run against g2_dev3 refuses without changing a file;
  * the live state equals the a32 before-state; a31 and the earlier failed / executed evidence are unchanged."""
import copy, json, os, signal, socket, subprocess, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA, g2_dev2 as M2, g2_dev3 as M3
sys.path.insert(0, str(Path(__file__).resolve().parent)); import a33_release_state as A33   # the reviewed a33 G2-DX2 release: the one accepted later registration

W, B = CO.WORK, CO.BULK; BASE = W / 'acquisition_recipe_a31_g2dx2.json'; PRE = B / 'a32_g2dx2' / M3.S_PRE.name; REC = PRE / f'{M3.S_PRE.name}.json'; PRE31 = B / 'a31_g2dx2b' / M2.S_PRE.name; REC31 = PRE31 / f'{M2.S_PRE.name}.json'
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
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; return M3.context(CO.load_json(BASE))


def test_rebuilt_preflight_authenticates_on_the_unchanged_base():
    assert CO.sha(BASE) == '6211b3b081ef6aa94b3d4fa215a596b689c3d08d56cf2e7c42fa92e2d872ae51'
    r = CO.load_json(REC); rc = r['receipt']; assert rc['stage'] == M3.S_PRE.name and rc['code'] == CO.code_hashes(M3.CODE) and rc['recipe_sha256'] == r['recipe_sha256'] == CO.sha(BASE) and 'acquisition/g2_dev3.py' in rc['code']
    assert set(rc['outputs']) == set(M3.PRE_OUTPUTS) and all(CO.sha(PRE / e['path']) == e['sha256'] for e in rc['outputs'].values())
    p = CO.load_json(PRE / 'preflight.json'); assert p['passed'] and (p['views'], p['captures'], p['groups'], p['pairs']) == (800, 375, 100, 482) and p['entry']['previously_exposed_units'] == 0 and (p['entry']['captures'], p['entry']['units']) == (443, 873)
    assert p['validation_guard'].startswith('refused') and p['evidence']['completed_reuse'] == M3.COMPLETED_RULE and 'matches_manifest' in M3.RUN_OUTPUTS


def test_scope_thresholds_strata_and_caps_unchanged_from_a31():
    for f in ('items.parquet', 'pairs.parquet', 'strata.parquet', 'plan.json'): assert CO.sha(PRE / f) == CO.sha(PRE31 / f), f
    a, b = CO.load_json(PRE31 / 'entry.json'), CO.load_json(PRE / 'entry.json'); assert sorted(k for k in a if a[k] != b[k]) == ['name', 'source_identity', 'test_identity'] and set(a) == set(b)
    pa, pb = CO.load_json(PRE31 / 'preflight.json'), CO.load_json(PRE / 'preflight.json')
    for k in ('views', 'views_digest', 'items_digest', 'pairs', 'pairs_digest', 'captures', 'groups', 'views_by_face', 'pairs_by_face', 'provenance', 'strata', 'selection', 'plan', 'feature_binding', 'g2d2', 'history', 'validation_guard'): assert pa[k] == pb[k], k
    g = CO.load_json(BASE)['g2dx2']; assert g['te_selection'] == dict(rule='reading-selection-v2', margin_deg=1.0, max_median_deg=1.0) and g['ta_selection'] == dict(rule='reading-selection-v2', margin_deg=10.0) and g['tilt_strata_deg'] == [1.0, 1.5, 2.0, 3.0]
    assert {k: g['resources']['caps'][k] for k in ('cpu_seconds', 'wall_seconds', 'storage_bytes', 'max_attempts')} == dict(cpu_seconds=3600.0, wall_seconds=1800.0, storage_bytes=512 * 2 ** 20, max_attempts=3)


def test_rebuilt_preflight_reproduces_under_the_guard(tmp_path):
    out = tmp_path / 'out'; env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); rel = A33.released(H)
    finally: H.__exit__()
    recipe, same_entry = BASE, True
    if rel:   # A33 released: the live preflight now refuses (the units are exposed); the same preflight is reproduced on a scratch copy of the authenticated 12-event pin
        q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(BASE), '--out', str(tmp_path / 'live'), 'g2_dev3'], capture_output=True, text=True, env=env, cwd=str(ROOT))
        assert q.returncode != 0 and 'not at its pinned state' in q.stderr and not (tmp_path / 'live' / M3.S_PRE.name / 'preflight.json').exists()
        r = CO.load_json(BASE); r['exposure_history'] = A33.scratch_at_pin(tmp_path, h); recipe = tmp_path / 'base_at_pin.json'; CO.save_json(recipe, r); same_entry = False   # the recipe core names the scratch history
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(recipe), '--out', str(out), 'g2_dev3'], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert q.returncode == 0, q.stderr[-2000:]; assert json.loads(q.stdout.strip().splitlines()[-1])['refused_attempts'] == []
    for f in ('items.parquet', 'pairs.parquet', 'strata.parquet', 'plan.json') + (('entry.json',) if same_entry else ()): assert CO.sha(out / M3.S_PRE.name / f) == CO.sha(PRE / f), f
    a, b = CO.load_json(out / M3.S_PRE.name / 'preflight.json'), CO.load_json(PRE / 'preflight.json'); a['resources'].pop('bulk_free_bytes'); b['resources'].pop('bulk_free_bytes')
    if not same_entry:
        ea, eb = CO.load_json(out / M3.S_PRE.name / 'entry.json'), CO.load_json(PRE / 'entry.json'); assert sorted(k for k in eb if ea[k] != eb[k]) == ['name', 'recipe_sha256', 'test_identity']
        a.pop('entry'); b.pop('entry')
    assert a == b


def _exec(tmp, executor, rec):
    o = tmp / f'{executor}.json'; mk = ROOT / 'scripts/acquisition/make_g2_dev_parity_execution_recipe.py'
    return subprocess.run([sys.executable, str(mk), '--executor', executor, '--stage', 'run', '--base', str(BASE), '--record', str(rec), '--out', str(o)], capture_output=True, text=True), o


def test_code_identities_do_not_cross_and_the_gate_passes_in_memory(tmp_path, ctx, monkeypatch):
    p, o = _exec(tmp_path, 'g2dx3', REC); assert p.returncode == 0, p.stderr
    x, base = CO.load_json(o), CO.load_json(BASE); assert M3.recipe_core(x) == M3.recipe_core(base) and {k for k in x['g2dx2'] if x['g2dx2'].get(k) != base['g2dx2'].get(k)} == set(M3.EXECUTION_FIELDS)
    xc = dict(ctx, recipe=x, g=x['g2dx2']); rel = M3.gate(x, base, M3.inputs_of(xc), M3.dev_entry(xc, base)); assert rel['preflight_record']['sha256'] == CO.sha(REC)
    p2, o2 = _exec(tmp_path, 'g2dx3', REC31); assert p2.returncode != 0   # the a31 record was made by g2_dev2
    x31 = copy.deepcopy(x); x31['g2dx2']['preflight_record'] = dict(path=str(REC31), sha256=CO.sha(REC31))
    with pytest.raises(M3.Refused, match='other code'): M3.gate(x31, base, M3.inputs_of(xc), M3.dev_entry(xc, base))
    with pytest.raises(M2.Refused, match='other code'): M2.gate(x, base, M2.inputs_of(xc), M2.dev_entry(xc, base))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(M3.Refused, match='CPU-only'): M3.gate(x, base, M3.inputs_of(xc), M3.dev_entry(xc, base))


@pytest.mark.parametrize('msg,change', [('membership differs', lambda g: g['expected'].update(pairs_digest='0' * 64)), ('not registered with exactly', lambda g: g['allocation'].update(full_digest='0' * 64))])
def test_changed_inputs_still_refuse(msg, change):
    r = CO.load_json(BASE); change(r['g2dx2'])
    with pytest.raises(M3.Refused, match=msg): M3.context(r)


def test_probe_rerun_refuses_without_changing_files():
    x = CO.load_json(W / 'a32_probe_v3.json'); assert x['accepted_missing_shard'] is False and x['refused'].startswith('Refused: completed G2-DX2 evidence: the feature store differs') and x['files_unchanged_by_refusal'] and x['producer_calls'] == [80]


def test_live_state_unchanged_and_a31_preserved():
    b = CO.load_json(W / 'a32_before_state.json'); a = CO.load_json(W / 'a32_after_state.json'); assert a['delta']['changed'] == [] and all(p.startswith('a32_g2dx2/g2dx2_preflight/') for p in a['delta']['bulk_added'])
    h = CO.load_json(BASE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert A33.without(H) == b['history'] == h['expected'] and not any(e['name'].startswith('g2dx2_') for e in A33.without_entries(H))   # only the reviewed a33 registration may follow
    finally: H.__exit__()
    st, s, ents = DA.peek(CO.load_json(BASE)['g2dx2']['allocation']['register']); assert st == 'present' and s == b['allocation_register']['register'] and len(ents) == 1
    m31 = CO.load_json(W / 'generations/a31/source_manifest.json')['files']
    for f in ('g2dx2_preflight.json', 'preflight.json', 'items.parquet', 'pairs.parquet', 'strata.parquet', 'entry.json', 'plan.json'): assert CO.sha(PRE31 / f) == m31[f'outputs/g2dx2_preflight/{f}'], f
    assert CO.sha(W / 'generations/a31/source_manifest.json') == '4daa11ba6a4e4026149436b11bbc186eddadfa611fdc1403d2711b508c4e6a17'
    v = CO.load_json(W / 'generations/a24/outputs/g2p_compare/verdict.json'); assert (v['views'], v['failed']) == (32, 9) and CO.load_json(W / 'generations/a27/outputs/prep_a27/sizing.json')['frozen_rule']['status'].startswith('FAILED')
    assert CO.load_json(B / 'a25_g2dx/g2dx/results.json')['te']['selected'] is None
