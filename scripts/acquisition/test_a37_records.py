"""Tests of the ACTUAL a37 pano_tranche_v2 preflight records (Codex a36 review). No pixel, request, registration or fitting. Checks:
  * the record authenticates (code, recipe, outputs) and reproduces under the no-network / no-pixel guard (byte-identical except the measured
    alignment timing, which is compared on every other field);
  * it is the SAME finite tranche as a36: scope, roles, views, layouts and holds are byte-identical to the a36 preflight; the entry differs only
    in its code / parameter identity (same captures, units, pixel reads, eval-role pairs);
  * the parameters are the v1 rules plus the frozen r4 depth numbers; the preflight states the cheirality, pooled-pose depth, scale and legacy
    conventions and the between-chunk cap checks;
  * the release recipe differs from the base only in the release fields and passes the run gate on the actual context (no registration, no
    pixel); a tampered release refuses;
  * a changed expected identity refuses (changed-input refusal); the live state did not move."""
import copy, json, os, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, pano_tranche_v2 as PT, pano_align_v2 as PA

W, B = CO.WORK, CO.BULK; RECIPE = W / 'acquisition_recipe_a37_pano.json'; RELEASE = W / 'acquisition_recipe_a37_pano_execution.json'; SD = B / 'a37_pano' / PT.S_PRE.name; REC = SD / f'{PT.S_PRE.name}.json'; SD36 = B / 'a36_pano/pano_preflight'
IM = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images'); ROOT = Path(__file__).resolve().parents[2]
J = lambda k: CO.load_json(SD / PT.PRE_OUTPUTS[k])


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 1200 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(1200)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def _strip(d, keys): return {k: v for k, v in d.items() if k not in keys}


def test_record_authenticates_and_passed():
    r = CO.load_json(REC); rc = r['receipt']; assert rc['stage'] == PT.S_PRE.name and rc['code'] == CO.code_hashes(PT.CODE) and rc['recipe_sha256'] == r['recipe_sha256'] == CO.sha(RECIPE)
    assert set(rc['outputs']) == set(PT.PRE_OUTPUTS) and all(CO.sha(SD / e['path']) == e['sha256'] for e in rc['outputs'].values())
    p = J('preflight'); assert p['passed'] and p['status'].startswith('preflight: no pixel') and CO.load_json(RECIPE)['pano']['pixels_released'] is False


def test_reproduces_under_the_guard(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4')
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(RECIPE), '--out', str(tmp_path), 'pano_tranche_v2'], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert q.returncode == 0, q.stderr[-2000:]; assert json.loads(q.stdout.strip().splitlines()[-1])['refused_attempts'] == []
    for k, f in PT.PRE_OUTPUTS.items():
        a, b = tmp_path / PT.S_PRE.name / f, SD / f
        if k == 'plan': assert _strip(CO.load_json(a), ('forecast', 'measured', 'caps_cover_forecast')) == _strip(CO.load_json(b), ('forecast', 'measured', 'caps_cover_forecast'))
        elif k == 'preflight': assert _strip(CO.load_json(a), ('plan',)) == _strip(CO.load_json(b), ('plan',))
        else: assert CO.sha(a) == CO.sha(b), k


def test_same_tranche_as_a36_and_identity_only_entry_change():
    for k in ('scope', 'roles', 'views', 'layouts', 'holds'): assert CO.sha(SD / PT.PRE_OUTPUTS[k]) == CO.sha(SD36 / PT.PRE_OUTPUTS[k]), k
    pins = CO.load_json(W / 'reviews/a35/plan_pins.json'); P = pd.read_parquet(SD / PT.PRE_OUTPUTS['scope']); S = pd.read_parquet(W / 'reviews/a35/a35_panorama_pilot_scope.parquet')
    assert CO.sha(W / 'reviews/a35/a35_panorama_pilot_scope.parquet') == pins['a35_panorama_pilot_scope.parquet'] and list(P.unordered) == list(S.unordered) and len(P) == 185 and P.setting.nunique() == 175
    e7, e6 = J('entry'), CO.load_json(SD36 / 'entry.json'); assert e7['name'].startswith('pano_tranche2_') and {k for k in e7 if e7[k] != e6[k]} == {'name', 'test_identity', 'recipe_sha256', 'source_identity', 'method_development'}
    assert e7['method_development']['eval_role_pairs'] == e6['method_development']['eval_role_pairs'] == 86 and e7['method_development']['params_digest'] != e6['method_development']['params_digest']


def test_parameters_and_stated_conventions():
    import importlib; CR = importlib.import_module('encounter_data.qualify').corr(); al = CO.load_json(RECIPE)['pano']['params']['align']
    assert al == PA.PARAMS and (al['depth_valid'], al['max_median_rel_depth_err'], al['min_depth_points'], al['depth_grid'], al['depth_crop']) == (CR.RULES['depth_valid'], CR.RULES['max_median_rel_depth_err'], CR.RULES['min_depth_points'], CR.RULES['grid'], CR.RULES['crop'])
    g = J('preflight')['geometry']; assert g['alignment'] == PA.VERSION and g['depth'] == PA.POOLED_DEPTH and 'both cameras' in g['cheirality'] and 'common relative' in g['depth_scale'] and 'never decides' in g['legacy_depth']
    assert 'EVERY alignment chunk' in J('plan')['cap_checks'] and J('plan')['measured']['alignment']['version'] == PA.VERSION


def test_release_recipe_passes_the_gate_without_running():
    base, rel = CO.load_json(RECIPE), CO.load_json(RELEASE); assert PT.recipe_core(base) == PT.recipe_core(rel) and {k for k in rel['pano'] if rel['pano'][k] != base['pano'].get(k)} == set(PT.EXECUTION_FIELDS)
    assert rel['pano']['reviewed_base']['sha256'] == CO.sha(RECIPE) and rel['pano']['preflight_record']['sha256'] == CO.sha(REC)
    h = base['exposure_history']; ctx = PT.context(base); entry = PT.entry_of(ctx, base); assert entry == J('entry')
    assert PT.gate(rel, base, PT.inputs_of(ctx), entry)['preflight_record'] == rel['pano']['preflight_record']
    bad = copy.deepcopy(rel); bad['pano']['preflight_record'] = dict(rel['pano']['preflight_record'], sha256='0' * 64)
    with pytest.raises(PT.Refused, match='differs from its pin'): PT.gate(bad, base, PT.inputs_of(ctx), entry)
    H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert H.state() == h['expected'] and not any(e.get('test_identity') == entry['test_identity'] for e in H.entries())   # nothing registered
    finally: H.__exit__()


def test_changed_input_refuses():
    r = CO.load_json(RECIPE); bad = copy.deepcopy(r); bad['pano']['expected']['scope_digest'] = '0' * 64
    with pytest.raises(PT.Refused, match='differ from the reviewed recipe'): PT.context(bad)


def test_inventory_corrections_and_live_state():
    assert J('inventory')['corrections'] == CO.load_json(SD36 / 'inventory.json')['corrections']
    a = CO.load_json(W / 'a37_after_state.json'); assert a['delta']['changed'] == [] and a['delta']['bulk_added'] and all(p.startswith('a37_') for p in a['delta']['bulk_added'])
