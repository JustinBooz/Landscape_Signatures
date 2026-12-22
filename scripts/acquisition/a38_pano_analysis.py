#!/usr/bin/env python3
"""Output analysis of the released a38 pano_tranche2 run (Codex a37 release). Reads only the authenticated run outputs and the preflight tables; no
pixel, request, fitting, tuning or evaluation; writes only its two records. Everything stays registration_derived and PROVISIONAL.

Authentication: the run receipt (stage pano_tranche2, the registered code, the released execution recipe) and every output against its digest.

What it reports, each kept separate:
  * the run: attempts, resource receipts (production and every alignment chunk), features verified / refused, the registration;
  * aligned panorama pairs: translation / rotation-only / not aligned, by stratum, provider pair and protocol role, and the FAILED CRITERIA of
    every pair that is not aligned with translation (effective matches < 8; valid-cheirality model inliers < 40; pooled support; rotation
    dominance), with the cheirality evidence;
  * derived view pairs: every state;
  * depth criteria on the view pairs that reached the depth stage, three criteria side by side (A37-C1: differently normalised errors are NOT
    ordered, so neither is stricter):
      - pooled_3d: the recorded pooled-pose-depth-v1 state (relative 3-D discrepancy median <= 0.15; provisional, the run's own state);
      - both: pooled 3-D median <= 0.15 AND fixed-pose forward-depth median <= 0.15 (both recorded by the run on the same points, pose consistent,
        >= 15 depth points, positive scale) -- the table the review asks for before any principal-cohort admission;
      - legacy: the frozen per-crop refit status (correspondence._depth_check), recorded beside them and deciding nothing;
  * the exact corresponding-view candidates (pooled_3d established), with both / legacy flags, protocol roles, recorded camera-query states,
    teacher rows and the candidate-repeat relationship;
  * camera-query qualification (not done by this run: recorded states verbatim), teacher coverage, and independently evidenced campaigns (none
    verified: provider / date relationships are candidate repeat captures only).

  a38_pano_analysis.py --run <BULK>/a37_pano/pano_tranche2 --out a38_pano_analysis.json --candidates a38_view_candidates.parquet"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, pano_tranche_v2 as PT, pano_align_v2 as PA

W, B = CO.WORK, CO.BULK; RELEASE = W / 'acquisition_recipe_a37_pano_execution.json'; PRE = B / 'a37_pano' / PT.S_PRE.name
TOL, MIN_PTS = PA.PARAMS['max_median_rel_depth_err'], PA.PARAMS['min_depth_points']


def authenticate(sd):
    r = CO.load_json(sd / f'{PT.S_RUN.name}.json'); rc = r['receipt']
    if rc['stage'] != PT.S_RUN.name or rc['code'] != CO.code_hashes(PT.CODE) or rc['recipe_sha256'] != CO.sha(RELEASE): raise SystemExit('refused: the run record was not made by the registered code under the released recipe')
    for k, e in rc['outputs'].items():
        if CO.sha(sd / e['path']) != e['sha256']: raise SystemExit(f'refused: run output {k} differs from its receipt')
    return r


def failed_criteria(row):
    """The criteria a pair failed (a pair not aligned with translation; rotation-only pairs failed the translation criteria)."""
    rs, out = str(row.reason or ''), []
    if row.outcome == 'aligned_translation': return out
    if 'too_few_effective_matches' in rs: out.append('effective_matches_below_8')
    m = re.search(r'model inliers (\d+) < (\d+)', rs)
    if m: out.append('model_inliers_below_40')
    if 'pooled support fails' in rs: out.append('pooled_support_fails_on_a_ring')
    if row.outcome == 'aligned_rotation_only': out.append('rotation_dominated' if row.rotation_dominated else 'no_supported_translation_model_with_valid_cheirality')
    return out or ['other: ' + rs[:80]]


def q(s): return {f'q{int(p * 100)}': float(np.nanquantile(s, p)) for p in (0.1, 0.5, 0.9)} if len(s) else {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True); ap.add_argument('--candidates', required=True); a = ap.parse_args()
    sd = Path(a.run); out, cpath = W / a.out, W / a.candidates
    for p in (out, cpath):
        if p.exists(): raise SystemExit(f'refused: {p} exists')
    rec = authenticate(sd); A = pd.read_parquet(sd / 'alignments.parquet'); VP = pd.read_parquet(sd / 'view_pairs.parquet'); res = CO.load_json(sd / 'results.json'); fm = CO.load_json(sd / 'features_manifest.json'); ex = CO.load_json(sd / 'exposure.json')
    V = pd.read_parquet(PRE / 'views.parquet').set_index('observation_id'); R = pd.read_parquet(PRE / 'roles.parquet'); S = pd.read_parquet(PRE / 'scope.parquet').set_index('unordered')
    att = [json.loads(l) for l in (sd / 'attempts.jsonl').read_text().splitlines() if l.strip()]

    # aligned pairs and failed criteria
    A['failed'] = [failed_criteria(r) for r in A.itertuples(index=False)]; A['relationship'] = A.unordered.map(S.relationship)
    fc = {}
    for f in A.failed:
        for k in f: fc[k] = fc.get(k, 0) + 1
    by_outcome = {o: dict(pairs=int(len(g)), effective=q(g.effective), epipolar_inliers=q(g.epipolar_inliers), valid_inliers=q(g.valid_inliers), cheirality_rejected=int(g.cheirality_rejected.sum())) for o, g in A.groupby('outcome')}
    tr = A[A.outcome == 'aligned_translation']
    geo = []
    for r in tr.itertuples(index=False):   # descriptive plausibility of each aligned pose (never a criterion): upright cameras keep "down" aligned; a turn about the vertical = opposite / turned driving directions
        Rm = np.array(json.loads(r.rotation)); t = np.array(json.loads(r.translation_direction)); w, v = np.linalg.eig(Rm); ax = np.real(v[:, np.argmin(np.abs(w - 1))]); ax = ax / np.linalg.norm(ax)
        geo.append(dict(unordered=r.unordered, providers=r.providers, rotation_angle_deg=round(float(r.rotation_angle_deg), 3), axis_tilt_from_vertical_deg=round(float(np.degrees(np.arccos(min(1.0, abs(ax[2]))))), 2) if r.rotation_angle_deg > 10 else None,
                        down_vs_down_deg=round(float(np.degrees(np.arccos(np.clip((Rm @ np.array([0, 0, 1.0]))[2], -1, 1)))), 2), translation_z=round(float(t[2]), 3), valid_inliers=int(r.valid_inliers)))
    aligned = dict(outcomes=A.outcome.value_counts().astype(int).to_dict(), settings_aligned_translation=int(tr.setting.nunique()), settings_any_alignment=int(A[A.outcome != 'not_aligned'].setting.nunique()), single_crop_support=int(tr.single_crop_support.sum()),
                   by_stratum=res['by_stratum'], by_providers=res['by_providers'], per_protocol_role=res['per_protocol_role'], by_relationship={k: v for k, v in A.groupby('relationship').outcome.value_counts().unstack(fill_value=0).astype(int).to_dict('index').items()},
                   failed_criteria=dict(counts=fc, statement='per pair not aligned with translation; a pair can fail several criteria; thresholds unchanged'), by_outcome=by_outcome, cheirality=res['cheirality'], layout_flags=res['layout_flags'], pose_plausibility=dict(pairs=geo, max_down_vs_down_deg=max((g['down_vs_down_deg'] for g in geo), default=None), statement='descriptive only: upright cameras keep their down axes aligned; large turns about the vertical are opposite or turned driving directions (a twisted-pair pose would turn about a horizontal axis); not a criterion'))

    # depth criteria (A37-C1)
    VP = VP.merge(A[['unordered', 'outcome', 'setting', 'providers', 'roles', 'relationship', 'context', 'target']], on='unordered', how='left')
    D = VP[VP.depth_version == PA.POOLED_DEPTH].copy()
    valid = (D.pose_inconsistent_points.fillna(1) == 0) & (D.depth_points >= MIN_PTS) & (D.scale.astype(float) > 0)
    D['pooled_3d_ok'] = D.state == 'established'
    D['forward_ok'] = valid & (D.median_forward_rel_err.astype(float) <= TOL)
    D['both_ok'] = D.pooled_3d_ok & D.forward_ok
    D['legacy'] = D.legacy_depth_status.fillna('not_run')
    lvl = lambda m: dict(view_pairs=int(m.sum()), pairs=int(D[m].unordered.nunique()), settings=int(D[m].setting.nunique()))
    depth = dict(checked_view_pairs=int(len(D)), checked_pairs=int(D.unordered.nunique()),
                 criteria=dict(pooled_3d=lvl(D.pooled_3d_ok), both_3d_and_forward=lvl(D.both_ok), forward_only=lvl(D.forward_ok), legacy_established=lvl(D.legacy == 'established'), both_and_legacy=lvl(D.both_ok & (D.legacy == 'established'))),
                 crosstab_both_vs_legacy={f'{a}|{b}': int(v) for (a, b), v in D.groupby([D.both_ok.map({True: 'both_ok', False: 'not_both'}), D.legacy]).size().items()},
                 crosstab_pooled_state_vs_legacy={f'{a}|{b}': int(v) for (a, b), v in D.groupby([D.state, D.legacy]).size().items()},
                 pooled_not_forward=int((D.pooled_3d_ok & ~D.forward_ok).sum()), forward_not_pooled=int((D.forward_ok & ~D.pooled_3d_ok).sum()),
                 errors=dict(median_rel_err=q(D.median_rel_err.astype(float).dropna()), median_forward_rel_err=q(D.median_forward_rel_err.astype(float).dropna())),
                 statement=('A37-C1 (reviewer): the relative 3-D discrepancy |e| / |X_b| and the forward error |e_x| / z_b have different denominators and are not ordered (counterexample 0.1414 vs 0.20); '
                            'pooled-pose-depth-v1 is a distinct versioned criterion, neither stricter than nor equivalent to the accepted forward-depth criterion. pooled_3d and both are PROVISIONAL engineering states, not scientific acceptance; '
                            'the both-criteria table must be reviewed before any principal-cohort admission'))
    states = dict(all=VP.state.value_counts().astype(int).to_dict(), aligned_translation_pairs=VP[VP.outcome == 'aligned_translation'].state.value_counts().astype(int).to_dict())

    # exact candidates (pooled_3d established) with flags
    C = D[D.pooled_3d_ok].copy()
    for s_ in ('a', 'b'):
        k = C[f'key_{s_}']; C[f'provider_view_{s_}'] = k.map(V.provider_view); C[f'azimuth_{s_}'] = k.map(V.azimuth_deg); C[f'fov_{s_}'] = k.map(V.fov_deg); C[f'recorded_query_{s_}'] = k.map(V.recorded_query_source).fillna('none (no m6 record)')
    C['eval_role'] = C.roles.str.contains('eval'); C['label'] = PA.LABEL; C['status'] = 'provisional corresponding-view candidate (registration-derived; not scientific acceptance; not a verified campaign)'
    cols = ['unordered', 'setting', 'providers', 'relationship', 'roles', 'eval_role', 'context', 'target', 'view_a', 'view_b', 'key_a', 'key_b', 'provider_view_a', 'provider_view_b', 'azimuth_a', 'azimuth_b', 'fov_a', 'fov_b', 'inliers', 'cells_a', 'cells_b', 'extent_a_px', 'extent_b_px',
            'depth_points', 'median_rel_err', 'median_forward_rel_err', 'scale', 'pooled_3d_ok', 'forward_ok', 'both_ok', 'legacy', 'recorded_query_a', 'recorded_query_b', 'label', 'status']
    C = C[cols].sort_values(['unordered', 'view_a', 'view_b']).reset_index(drop=True); CO.save_parquet(C, cpath)

    # separate reports
    rq = pd.concat([C.recorded_query_a, C.recorded_query_b]).value_counts().astype(int).to_dict() if len(C) else {}
    unav = VP[(VP.outcome == 'aligned_translation') & (VP.state == 'depth_unavailable')]; miss = sorted(set(k for k in pd.concat([unav.key_a, unav.key_b]) if not bool(V.teacher_row.get(k, False))))
    in_tr = set(tr.context) | set(tr.target); vt = V[V.capture.isin(in_tr)]
    teacher = dict(scope_views=int(len(V)), scope_views_with_teacher_row=int(V.teacher_row.sum()), views_in_translation_aligned_pairs=int(len(vt)), of_which_with_teacher_row=int(vt.teacher_row.sum()),
                   depth_unavailable_view_pairs_after_alignment=dict(view_pairs=int(len(unav)), pairs=int(unav.unordered.nunique()), settings=int(unav.setting.nunique()), views_without_teacher_row=len(miss)),
                   statement='depth_unavailable view pairs passed inliers, support and layout under the pooled pose but a view has no teacher row; the teacher plan (a38_teacher_extraction_plan.json) lists exactly those views')
    campaigns = dict(verified_independent_campaigns=0, candidate_relationships_among_candidate_pairs=C.drop_duplicates('unordered').relationship.value_counts().astype(int).to_dict() if len(C) else {},
                     statement='different provider / date proxies make CANDIDATE repeat captures; no pair is a verified independent campaign; this pilot is not a training dataset')
    camq = dict(qualified_by_this_run=0, candidate_view_recorded_query_states=rq, statement='the run aligns images (registration-derived); it never qualifies a recorded camera query; the recorded m6 states of candidate views are listed verbatim; predictor-query qualification stays with the camera lane')
    tm = {}; tpath = W / 'logs/a38_pano_tranche2_time.txt'   # the gate's /usr/bin/time receipt of the run
    if tpath.exists():
        for line in tpath.read_text().splitlines():
            k, _, v = line.strip().partition(': ')
            if k in ('Elapsed (wall clock) time (h:mm:ss or m:ss)', 'User time (seconds)', 'System time (seconds)', 'Maximum resident set size (kbytes)', 'Exit status'): tm[k] = v
    run = dict(record=dict(path=str(sd / f'{PT.S_RUN.name}.json'), sha256=CO.sha(sd / f'{PT.S_RUN.name}.json')), attempts=att, usage=res['usage'], caps=CO.load_json(RELEASE)['pano']['resources']['caps'], time=tm,
               features=dict(views=fm['views'], verified=fm['verified'], refused=len(fm['refused']), produced=fm['produced'], reused=fm['reused'], shards=len(fm['shards'])), registration=dict(name=ex['name'], how=ex.get('registration'), units=len(ex['units']), captures=len(ex['captures'])))
    outd = dict(schema='a38-pano-analysis-v1', at=CO.now(), inputs={k: dict(path=str(sd / e['path']), sha256=e['sha256']) for k, e in rec['receipt']['outputs'].items()}, run=run, aligned_pairs=aligned, view_pair_states=states, depth_criteria=depth,
                candidates=dict(path=str(cpath), sha256=CO.sha(cpath), rows=int(len(C)), pairs=int(C.unordered.nunique()) if len(C) else 0, settings=int(C.setting.nunique()) if len(C) else 0, eval_role_rows=int(C.eval_role.sum()) if len(C) else 0),
                camera_query_qualification=camq, teacher_coverage=teacher, campaigns=campaigns, label=PA.LABEL,
                statement='output analysis of the authorized qualification run: no tuning on pilot eval units, no substantive evaluation, no principal-cohort admission; every eval-role pair is method-development exposed')
    CO.save_json(out, outd); print(out, CO.sha(out)); print(json.dumps(dict(outcomes=aligned['outcomes'], failed=fc, criteria=depth['criteria'], candidates=outd['candidates']['rows']), default=str))


if __name__ == '__main__': main()
