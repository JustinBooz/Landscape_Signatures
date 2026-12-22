"""Tests of the ACTUAL a34 records (prep_a34; Codex a33 review). Metadata only: no pixel, request, registration or fitting. The tests check:
  * the stage record authenticates (code, recipe, every output) and reproduces byte-identically under the no-network / no-pixel guard;
  * routing: the routing_repro counterexample (20 ordered / 10 unordered pairs at setting 373) is excluded solely by the old union and routed by
    v2 for `represented` fit, keeping its excluded_settings eval role. No protected target / duplicate is touched;
  * the metadata-cache run of the ACTUAL consumer reproduces every accepted m6 principal item; nothing is admitted, and no view carries a
    qualified query source;
  * the waterfalls are arithmetically closed and end at zero admitted pairs; the supply universe matches m6;
  * Mapillary: 204 non-quarantined records give 4 segments in 4 conservative groups, with 0 verified campaigns. The 192-capture segment matches
    the review's boundaries. No non-quarantined Mapillary capture is in any ordered pair;
  * strictness: the a33 calibration waterfall 482 / 25 / 2 and the sensitivity 25 / 18 / 8 / 2; sizing closed forms;
  * the calibration population is the reviewer's denominator (482 / 463 same-campaign / 4 within 5 m / 0 independent within 5 m); the principal
    yield is counted over UNORDERED pairs (9 / 1,776); the superseded first run is kept as made;
  * the live state did not move."""
import json, os, signal, socket, subprocess, sys
from pathlib import Path
import pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))   # source-relative
from acquisition import common as CO, prep_a34 as P34, sizing as SZ

W, B = CO.WORK, CO.BULK; RECIPE = W / 'acquisition_recipe_a34_prep.json'; SD = B / 'a34_prep2' / P34.STAGE; REC = SD / f'{P34.STAGE}.json'
IM = Path('/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images'); ROOT = Path(__file__).resolve().parents[2]
J = lambda k: CO.load_json(SD / P34.OUTPUTS[k])


@pytest.fixture(autouse=True)
def bounded_and_offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    def boom(*a): raise TimeoutError('test exceeded its 1200 s bound')
    old = signal.signal(signal.SIGALRM, boom); signal.alarm(1200)
    yield
    signal.alarm(0); signal.signal(signal.SIGALRM, old)


def test_record_authenticates():
    r = CO.load_json(REC); rc = r['receipt']; assert rc['stage'] == P34.STAGE and rc['code'] == CO.code_hashes(P34.CODE) and rc['recipe_sha256'] == r['recipe_sha256'] == CO.sha(RECIPE)
    assert set(rc['outputs']) == set(P34.OUTPUTS) and all(CO.sha(SD / e['path']) == e['sha256'] for e in rc['outputs'].values())
    assert J('record')['completion'].startswith('NOT complete') and 'no pixel' in J('record')['status']


def test_reproduces_under_the_guard(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4')
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition/run_guarded.py'), '--protect', str(IM), '--allow', str(IM / 'images.parquet'), '--', '--recipe', str(RECIPE), '--out', str(tmp_path), P34.STAGE], capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert q.returncode == 0, q.stderr[-2000:]; assert json.loads(q.stdout.strip().splitlines()[-1])['refused_attempts'] == []
    for k, f in P34.OUTPUTS.items(): assert CO.sha(tmp_path / P34.STAGE / f) == CO.sha(SD / f), k


def test_routing_counterexample_and_corrected_counts():
    r = J('routing'); rp = r['routing_repro']
    assert (rp['ordered'], rp['unordered'], rp['settings']) == (20, 10, [373]) and rp['matches_review_pairs'] and rp['in_represented_fit'] and rp['in_excluded_settings_eval']
    assert rp['excluded_solely_by_union'] == 20 and rp['v2_represented_fit_routed'] == 20 and rp['v2_excluded_settings_role'] == {'eval': 20} and rp['represented_held_target_or_duplicate_overlap'] == 0
    assert r['old']['a18_p3']['eligible_pending'] == 0 and r['corrected_purpose']['represented']['fit_excluded_solely_by_old_union'] > 0
    RP = pd.read_parquet(SD / P34.OUTPUTS['route_pairs']); assert not RP[RP.routed & RP.forbidden_target_or_duplicate].shape[0] and not RP[RP.routed & (RP.camera_validation_holdout | RP.other_role_allocation | RP.camera_reservation)].shape[0]
    assert [b['blocker'] for b in r['blockers']] == ['qualified relative camera query', 'established correspondence of the exact target view', 'verified acquisition events for evaluation captures', 'non-overlapping-view stratum has no principal admission rule']


def test_consumer_admission_is_the_accepted_code_and_admits_nothing():
    a = J('admission'); assert a['shim_authentication']['compared'] == a['shim_authentication']['equal'] == 52 and a['admitted'] == 0 and a['query_admissible'] == 0 and a['views_with_a_qualified_source'] == 0
    f = J('front_arm'); assert f['views'] == dict(level_qualified_fronts=11, refused_siblings_excluded=32, labels={'refused': 32, 'level_qualified': 11}, faces_of_qualified=[2])
    assert f['consumer_items_front_only']['admitted'] == 0 and f['with_proposed_front_source']['query_admissible'] == 20 and f['with_proposed_front_source']['admitted'] == 0


def test_supply_and_waterfalls():
    s = J('supply'); u = s['universe']; assert (u['ordered_pairs'], u['unordered_pairs'], u['settings_with_pairs'], u['verified_campaign_captures']) == (111188, 55594, 11215, 0) and s['teacher']['views'] == s['teacher']['views_with_teacher_rows'] == 224870
    W_ = pd.read_parquet(SD / P34.OUTPUTS['waterfall'])
    for (p, role), g in W_.groupby(['protocol', 'role']):
        g = g.sort_values('step'); assert (g.ordered_out == g.ordered_in - g.ordered_removed).all() and (g.ordered_in.iloc[1:].values == g.ordered_out.iloc[:-1].values).all() and g.ordered_out.iloc[-1] == 0, (p, role)
    for r in s['per_protocol_role']: assert sum(r['routed_camera_x_geometry'].values()) == r['routed_v2'] and r['teacher_rows_both_endpoints'] == r['ordered'] and r['verified_events'] == 0


def test_mapillary_events():
    e = J('events'); d = e['distinctions']; assert (d['capture_count'], d['observed_event_segments'], d['verified_campaign_identities'], d['effective_independent_groups']) == (204, 4, 0, 4)
    big = [x for x in e['segments'] if x['captures'] == 192][0]
    assert big['creator'] == '117803527943886' and big['devices'] == ['samsung|SM-A725F'] and big['first_utc'].startswith('2023-09-13T16:45:36.792') and big['last_utc'].startswith('2023-09-13T16:52:34.766') and big['max_gap_s'] == pytest.approx(10.837)
    assert sorted(big['sequences']) == ['AG9R1yH86WmPFKaDEiNlhn', 'RVmp6yBqEG1b5hvHf7cPQj'] and e['join']['in_any_ordered_pair'] == 0 and 'never sets campaign_identity_verified' in e['promotion']
    SG = pd.read_parquet(SD / P34.OUTPUTS['segments']); assert not SG.campaign_identity_verified.any() and set(SG.status) == {'proposed_source_supported'}


def test_strictness_and_sizing():
    st = J('strictness')['a33_camera_calibration']; assert (st['candidate_pairs'], st['match_pose_ok'], st['admitted_at_40_effective_inliers_and_cy']) == (482, 25, 2) and st['sensitivity_min_effective_inliers'] == {'15': 25, '20': 18, '30': 8, '40': 2}
    pop = st['population']; assert (pop['pairs'], pop['same_campaign_proxy'], pop['within_setting_radius'], pop['different_campaign_proxy_within_setting_radius'], pop['admitted']['within_setting_radius']) == (482, 463, 4, 0, 0)
    assert st['failure_reasons']['too_few_pose_inliers'] == 192 and st['failure_reasons']['too_few_ratio_matches'] == 163 and st['failure_reasons']['too_few_effective_matches'] == 33
    z = J('sizing'); f = {(x['settings'], x['settings_per_campaign'], x['rho']): x['mde'] for x in z['registered_floors']}; assert f[(20, 4, 0.1)] == pytest.approx(SZ.mde(20, 4, 0.1), abs=1e-3)
    assert all(x['settings'] == SZ.required_settings(x['delta'], x['settings_per_campaign'], x['rho'])['settings'] for x in z['required_settings']) and z['feasible_supply']['admitted_principal_items'] == 0 and 'not computed' in z['training_data']
    y = z['feasible_supply']['correspondence_yield']; assert (y['established'], y['checked']) == (9, 1776) and y['unit'].startswith('unordered')
    assert {(x['delta'], x['power']): x['independent_settings_exact_t'] for x in z['exact_t_independent_settings']}[(0.2, 0.8)] == 199


def test_live_state_did_not_move_and_the_first_run_is_kept():
    a = CO.load_json(W / 'a34_after_state.json'); assert a['delta']['changed'] == [] and all(p.startswith(('a34_prep/', 'a34_prep2/')) for p in a['delta']['bulk_added'])
    r = CO.load_json(W / 'a34_prep_run.json'); assert r['record']['sha256'] == CO.sha(REC) and CO.sha(r['superseded']['record']['path']) == r['superseded']['record']['sha256'] and r['superseded']['same_inputs']
    assert {k for k, v in r['superseded']['outputs_equal'].items() if not v} == {'sizing', 'strictness'}
