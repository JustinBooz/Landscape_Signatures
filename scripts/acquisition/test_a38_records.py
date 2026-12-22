"""Tests of the ACTUAL executed a38 pano_tranche2 run and its output analysis (Codex a37 release). Read-only (no pixel, request or registration):
  * the live source / import identities were checked against the frozen a37 submission BEFORE the first attempt;
  * the run record authenticates (registered code, the released execution recipe, every output); the scope is unchanged (185 pairs, 1,440 decodes);
    one attempt, caps checked after production and after every alignment chunk, all within caps;
  * the registration is exactly the preflight's entry and the only change to the live state; completed reuse is read-only;
  * the analysis and the teacher plan reproduce byte for byte from the run outputs; the both-criteria table is recomputed from the recorded
    measures (A37-C1: pooled 3-D and fixed-pose forward medians both <= 0.15, legacy beside them); provisional labels, zero qualified camera
    queries, zero verified campaigns; the teacher plan covers exactly the teacher-less views of alignment-qualified depth_unavailable view pairs."""
import json, math, socket, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane')); sys.path.insert(0, str(Path(__file__).resolve().parent))
from acquisition import common as CO, exposure as EX, pano_tranche_v2 as PT, pano_align_v2 as PA
import a38_release_state as RS

W, B = CO.WORK, CO.BULK; EXE = W / 'acquisition_recipe_a37_pano_execution.json'; SD = B / 'a37_pano' / PT.S_RUN.name; PRE = B / 'a37_pano' / PT.S_PRE.name; ROOT = Path(__file__).resolve().parents[2]
J = lambda p: CO.load_json(W / p)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*a, **k): raise AssertionError('network attempted in an offline test')
    monkeypatch.setattr(socket, 'getaddrinfo', refuse); monkeypatch.setattr(socket.socket, 'connect', refuse); monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')


def _attempts(): return [json.loads(l) for l in (SD / 'attempts.jsonl').read_text().splitlines() if l.strip()]


def test_identity_checked_before_any_pixel():
    idc = J('a38_identity_check.json'); att = _attempts()
    assert idc['ok'] and not idc['mismatched'] and idc['generation']['source_manifest_sha256'] == '45a0a66c8e58c134d125c85c89a357dd7759001f5bd9c3ff68ae94a0cf3b6201' and all(idc['recipe_pins'].values())
    assert idc['import_closure']['all_registered_and_frozen'] and idc['feature_binding']['equal'] and not idc['entry']['registered_before_run'] and idc['at'] < att[0]['at']


def test_run_record_scope_and_resources():
    r = CO.load_json(SD / f'{PT.S_RUN.name}.json'); rc = r['receipt']; assert rc['stage'] == PT.S_RUN.name and rc['code'] == CO.code_hashes(PT.CODE) and rc['recipe_sha256'] == CO.sha(EXE) == 'c5bd609c15ea48f218fe3b005926f1112d1bd901b0fd96d728a2cfa71d426917'
    assert all(CO.sha(SD / e['path']) == e['sha256'] for e in rc['outputs'].values())
    A = pd.read_parquet(SD / 'alignments.parquet'); P = pd.read_parquet(PRE / 'scope.parquet'); assert list(A.unordered) == list(P.unordered) and len(A) == 185 and A.setting.nunique() == 175
    fm = CO.load_json(SD / 'features_manifest.json'); assert fm['views'] == fm['verified'] == 1440 and fm['refused'] == []
    att = _attempts(); assert [a['event'] for a in att] == ['start', 'end'] and att[1]['status'] == 'completed'
    res = CO.load_json(SD / 'results.json'); caps = CO.load_json(EXE)['pano']['resources']['caps']; ch = res['usage']['alignment_chunks']
    assert [c['after'] for c in ch] == [f'chunk_{i:03d}' for i in range(math.ceil(185 / 25))] and all(u['cpu_seconds'] <= caps['cpu_seconds'] and u['wall_seconds'] <= caps['wall_seconds'] and u['storage_bytes'] <= caps['storage_bytes'] for u in [res['usage']['production'], *ch])


def test_registration_is_exactly_the_released_entry_and_reuse_is_read_only():
    e, pe = CO.load_json(SD / 'exposure.json'), CO.load_json(PRE / 'entry.json'); assert e['registration'] == 'registered' and {k: e[k] for k in pe} == pe
    h = CO.load_json(EXE)['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); assert RS.released(H)
    finally: H.__exit__()
    a = J('a38_after_state.json'); assert a['delta']['changed'] == ['history', 'history_entries'] and a['delta']['bulk_added'] and all(p.startswith('a37_pano/pano_tranche2/') for p in a['delta']['bulk_added'])
    ru = J('a38_reuse_evidence.json'); assert ru['ok'] and not any(ru['in_process']['calls'].values()) and ru['guarded']['guard']['refused_attempts'] == [] and ru['run_record']['sha256'] == CO.sha(SD / f'{PT.S_RUN.name}.json')


def _run(script, *args):
    q = subprocess.run([sys.executable, str(ROOT / 'scripts/acquisition' / script), *args], capture_output=True, text=True, cwd=str(ROOT)); assert q.returncode == 0, q.stderr[-2000:]


def test_analysis_reproduces(tmp_path):
    _run('a38_pano_analysis.py', '--run', str(SD), '--out', str(tmp_path / 'a.json'), '--candidates', str(tmp_path / 'c.parquet'))
    x, y = CO.load_json(tmp_path / 'a.json'), J('a38_pano_analysis.json')
    for d in (x, y): d.pop('at'); d['candidates'].pop('path')
    assert x == y and CO.sha(tmp_path / 'c.parquet') == y['candidates']['sha256'] == CO.sha(W / 'a38_view_candidates.parquet')


def test_both_criteria_recomputed_from_recorded_measures():
    VP = pd.read_parquet(SD / 'view_pairs.parquet'); D = VP[VP.depth_version == PA.POOLED_DEPTH]; an = J('a38_pano_analysis.json'); cr = an['depth_criteria']['criteria']
    ok_pts = (D.pose_inconsistent_points == 0) & (D.depth_points >= 15) & (D.scale.astype(float) > 0)
    pooled = D.state == 'established'; fwd = ok_pts & (D.median_forward_rel_err.astype(float) <= 0.15); both = pooled & fwd
    assert (pooled == (ok_pts & (D.median_rel_err.astype(float) <= 0.15))).all()   # the run's pooled state is exactly its recorded 3-D rule
    assert (cr['pooled_3d']['view_pairs'], cr['both_3d_and_forward']['view_pairs'], cr['forward_only']['view_pairs'], cr['legacy_established']['view_pairs']) == (int(pooled.sum()), int(both.sum()), int(fwd.sum()), int((D.legacy_depth_status == 'established').sum()))
    assert 'not ordered' in an['depth_criteria']['statement'] and 'PROVISIONAL' in an['depth_criteria']['statement']
    C = pd.read_parquet(W / 'a38_view_candidates.parquet'); assert len(C) == int(pooled.sum()) and (C.label == PA.LABEL).all() and C.status.str.startswith('provisional').all() and list(C.both_ok) == list(C.pooled_3d_ok & C.forward_ok)
    assert sum(an['depth_criteria']['crosstab_pooled_state_vs_legacy'].values()) == len(D)


def test_separate_reports_stay_separate():
    an = J('a38_pano_analysis.json'); assert an['camera_query_qualification']['qualified_by_this_run'] == 0 and an['campaigns']['verified_independent_campaigns'] == 0 and 'not a training dataset' in an['campaigns']['statement']
    C = pd.read_parquet(W / 'a38_view_candidates.parquet'); assert int(C.eval_role.sum()) == an['candidates']['eval_role_rows'] and (C.eval_role == C.roles.str.contains('eval')).all()
    assert an['aligned_pairs']['outcomes'] == CO.load_json(SD / 'results.json')['outcomes'] and an['aligned_pairs']['pose_plausibility']['max_down_vs_down_deg'] < 5


def test_teacher_plan_reproduces_and_is_tied_to_alignment(tmp_path):
    _run('a38_teacher_plan.py', '--analysis', 'a38_pano_analysis.json', '--out', str(tmp_path / 'p.json'), '--items', str(tmp_path / 'i.parquet'))
    x, y = CO.load_json(tmp_path / 'p.json'), J('a38_teacher_extraction_plan.json')
    for d in (x, y): d.pop('at'); d['scope']['items'].pop('path')
    assert x == y and y['state'].startswith('PLAN ONLY') and 'GPU' in y['not_released']
    I = pd.read_parquet(W / 'a38_teacher_extraction_items.parquet'); V = pd.read_parquet(PRE / 'views.parquet').set_index('observation_id'); VP = pd.read_parquet(SD / 'view_pairs.parquet'); A = pd.read_parquet(SD / 'alignments.parquet')
    U = VP[VP.unordered.isin(set(A.unordered[A.outcome == 'aligned_translation'])) & (VP.state == 'depth_unavailable')]
    assert set(I.observation_id) == {k for k in set(U.key_a) | set(U.key_b) if not V.teacher_row[k]} and not V.teacher_row[I.observation_id].any()
    assert (I.set_index('observation_id').pixel_sha256 == V.pixel_sha256[I.observation_id]).all() and set(I.capture) <= set(CO.load_json(SD / 'exposure.json')['captures'])
