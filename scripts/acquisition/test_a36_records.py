"""Tests of the ACTUAL a36 pano preflight records (Codex a35 plan review). No pixel, request, registration or fitting. Checks:
  * the record authenticates (code, recipe, outputs) and reproduces under the no-network / no-pixel guard (byte-identical except the measured
    alignment timing, which is compared on every other field);
  * the scope is exactly the reviewer's pinned snapshot (plan_pins.json) and is re-derived from the accepted a34 routing;
  * protocol rows are protocol-specific (represented and excluded_settings never merged) and clean under each protocol's own protections;
  * whole-component holds: no protected unit; the entry registers exactly the scope's units and declares method-development exposure;
  * layouts derive from the renderer (Google exact quarter turns, Apple crop axis = face axis); unverified layouts are only the off-template FOV
    and donor crops and are never pooled; teacher-row coverage is stated;
  * a changed expected identity refuses (changed-input refusal); the inventory corrections are present; the live state did not move."""
import copy, json, os, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, pano_tranche as PT, pano_align as PA

W, B = CO.WORK, CO.BULK; RECIPE = W / 'acquisition_recipe_a36_pano.json'; SD = B / 'a36_pano' / PT.S_PRE.name; REC = SD / f'{PT.S_PRE.name}.json'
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
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(RECIPE), '--out', str(tmp_path), 'pano_tranche'], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert q.returncode == 0, q.stderr[-2000:]; assert json.loads(q.stdout.strip().splitlines()[-1])['refused_attempts'] == []
    for k, f in PT.PRE_OUTPUTS.items():
        a, b = tmp_path / PT.S_PRE.name / f, SD / f
        if k == 'plan': assert _strip(CO.load_json(a), ('forecast', 'measured', 'caps_cover_forecast')) == _strip(CO.load_json(b), ('forecast', 'measured', 'caps_cover_forecast'))
        elif k == 'preflight': assert _strip(CO.load_json(a), ('plan',)) == _strip(CO.load_json(b), ('plan',))
        else: assert CO.sha(a) == CO.sha(b), k


def test_scope_is_the_pinned_reviewed_snapshot():
    pins = CO.load_json(W / 'reviews/a35/plan_pins.json'); P = pd.read_parquet(SD / PT.PRE_OUTPUTS['scope']); S = pd.read_parquet(W / 'reviews/a35/a35_panorama_pilot_scope.parquet')
    assert CO.sha(W / 'reviews/a35/a35_panorama_pilot_scope.parquet') == pins['a35_panorama_pilot_scope.parquet'] and list(P.unordered) == list(S.unordered) and len(P) == 185 and P.setting.nunique() == 175


def test_protocol_rows_are_protocol_specific_and_clean():
    R = pd.read_parquet(SD / PT.PRE_OUTPUTS['roles']); assert set(R.protocol) == {'represented', 'excluded_settings'} and (R.violations == '').all() and R.routed.all()
    assert not R.duplicated(['pair_id', 'protocol']).any() and R.groupby(['unordered', 'protocol']).role.nunique().max() == 1   # one role per pair and protocol; never merged across protocols
    assert R[(R.protocol == 'represented') & (R.role == 'fit')].target_held_out_in_protocol.sum() == 0 and not R[R.role == 'fit'][['context_forbidden', 'target_forbidden']].any().any() and not R[R.role == 'eval'].context_forbidden.any()


def test_holds_entry_and_method_development():
    h = J('holds'); e = J('entry'); p = J('preflight')
    assert h['protected_overlap'] == 0 and h['protected']['count'] > 0 and e['units'] == sorted(e['units']) and len(e['units']) == h['units'] and CO.digest(e['units']) == h['units_digest']
    assert e['mode'] == 'principal_qualification' and e['new_pixel_reads'] == 1440 and e['method_development']['eval_role_pairs'] == 86 and e['method_development']['params_digest'] == p['params_digest']


def test_layouts_views_and_teacher_coverage():
    L = J('layouts'); assert L['ok'] and {k: round(v['azimuth_deg'], 4) for k, v in L['google'].items()} == {'0_180.img1': 0.0, '0_180.img2': 180.0, '90_270.img1': -90.0, '90_270.img2': 90.0} and abs(L['apple']['crop_vs_face_axis']['azimuth_deg']) < 1e-6
    V = pd.read_parquet(SD / PT.PRE_OUTPUTS['views']); u = V[V.layout_state == 'layout_unverified']; assert not u.pooled.any() and set(u.layout_reason.str.split(' ').str[:2].str.join(' ')) <= {'own FOV', 'crop record'}
    assert int(V.pooled.sum()) == 1396 and int(V.teacher_row.sum()) == 910 and set(V.layout_state[V.pooled]) == {'renderer_defined', 'source_template'}
    assert J('plan')['teacher_plan']['views'] == 566 and 'never extracted' not in J('plan')['teacher_plan']['state'] and 'own reviewed exact teacher plan' in J('plan')['teacher_plan']['state']


def test_changed_input_refuses():
    r = CO.load_json(RECIPE); bad = copy.deepcopy(r); bad['pano']['expected']['scope_digest'] = '0' * 64
    with pytest.raises(PT.Refused, match='differ from the reviewed recipe'): PT.context(bad)


def test_inventory_corrections_and_live_state():
    inv = J('inventory'); txt = ' '.join(inv['corrections'])
    assert 'google-mapillary' in txt and '8 Google panoramas DO have complete zoom-3 tile sets' in txt and 'per own record' in txt and 'CANDIDATE repeat captures' in txt and 'teacher row' in txt and 'does not establish absence on every mount' in txt
    a = CO.load_json(W / 'a36_after_state.json'); assert a['delta']['changed'] == [] and all(p.startswith('a36_') for p in a['delta']['bulk_added'])
