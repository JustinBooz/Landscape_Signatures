"""Focused checks of the a37 geometry repairs in pano_align_v2 (Codex a36 review A36-P1 / A36-P2). Synthetic only: no image is read.
Scenes, rings and synthetic teacher depth (forward depth along the optical axis, metres) come from test_pano_align (a36). Checks:
  * the cheirality mask names each rejection (behind camera a / b, parallel or non-finite);
  * mixed cheirality (the reviewer's reproducer: every second bearing of one ring made antipodal): the epipolar inliers keep the antipodal rays,
    pano-align-v1 counts them as inliers, v2 removes them, counts them by reason and recomputes support and every derived view pair on the
    valid mask only (the recovered pose equals the clean-ring pose);
  * positive-scene recovery stays valid (rotation, translation direction, no ray rejected, view pairs established by the pooled-pose check, the
    fitted translation length equals the true baseline in the synthetic metric depth unit);
  * rotation-only stays alignment evidence only, never depth-qualified;
  * the pooled-pose depth check refuses a WRONG supplied pose (rotation off 2 deg, translation direction off 20 deg, reversed translation) on the
    same correspondences and teacher depth where the frozen per-crop refit (correspondence._depth_check) passes; it accepts the true pose;
  * scale convention: one common depth unit (both views scaled alike) is accepted with the scale scaled alike; a per-view depth unit mismatch or
    corrupted depth fails; a view without teacher depth is depth_unavailable and the legacy check is not run for it;
  * every number is unchanged (v1 alignment rules; depth numbers = the frozen r4 rules)."""
import importlib, math, sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from acquisition import pano_align as PA, pano_align_v2 as P2
import test_pano_align as TA

FNS = TA.FNS


def _scene(Va, Vb, RwB, cB, seed):
    X, D = TA.scene(seed); RwA = TA.rot(0); cA = np.zeros(3); vA, dA = TA.render(Va, cA, RwA, X, D, 13); vB, dB = TA.render(Vb, cB, RwB, X, D, 14)
    keys = {('a', v['view']): v['key'] for v in vA} | {('b', v['view']): v['key'] for v in vB}; R, t = TA.truth(RwA, cA, RwB, cB); return vA, vB, {**dA, **dB}, keys, R, t, float(np.linalg.norm(cB - cA))


def _legacy(vA, vB, depth):
    CR = importlib.import_module('encounter_data.qualify').corr(); CR._G['cam'] = {v['key']: (P2.focal(v['fov_deg']), 259.0, 259.0) for v in vA + vB}; CR._G['depth'] = depth; return CR._depth_check


def _main(seed=18): return _scene(TA.GOOGLE, TA.GOOGLE, TA.rot(25, 0.5, 0.0), np.array([1.2, 2.2, 0.0]), seed)


def test_cheirality_mask_names_each_rejection():
    R = np.eye(3); t = np.array([0.0, 1.0, 0.0]); X = np.array([[10.0, 0.0, 0.0], [-10.0, 0.5, 0.0], [10.0, -30.0, 0.0], [5.0, 0.0, 0.0]])
    bA = X / np.linalg.norm(X, axis=1, keepdims=True); XB = X @ R.T + t; bB = XB / np.linalg.norm(XB, axis=1, keepdims=True)
    bB[1] = -bB[1]; bB[2] = (X[2] @ R.T + t) / np.linalg.norm(X[2] @ R.T + t); bB[3] = bA[3]   # behind camera a (both reversed), behind b, parallel rays (zero parallax)
    bA[1] = -bA[1]; bB[2] = -bB[2]
    ok, why = P2.cheirality_mask(R, t, bA, bB); assert ok.tolist() == [True, False, False, False] and why[1].startswith('behind_camera') and why[2] == 'behind_camera_b' and why[3] == 'parallel_or_non_finite'


def test_mixed_cheirality_regression():
    X, D = TA.scene(11); va, _ = TA.render(TA.APPLE, np.zeros(3), TA.rot(0), X, D, 1); vb, _ = TA.render(TA.GOOGLE, np.array([1., 2.8, .2]), TA.rot(137, 1.5, -1), X, D, 2)
    A, B = P2.ring(va), P2.ring(vb); B['bearing'][::2] *= -1   # the reviewer's reproducer: antipodal rays keep epipolar incidence
    r1, _ = PA.align(A, B, PA.PARAMS, FNS, None, 7); r, pairs = P2.align(A, B, P2.PARAMS, FNS, 7)
    ch = r['cheirality']; assert r1['inliers'] == ch['epipolar_inliers'] > r['inliers']   # v1 kept every epipolar inlier
    assert r['outcome'] == 'aligned_translation' and r['inliers'] == r['valid_inliers'] == ch['positive_both'] and ch['rejected'] == ch['epipolar_inliers'] - ch['positive_both'] and ch['rejected'] > 400
    assert set(ch['rejected_by_reason']) <= {'behind_camera_a', 'behind_camera_b', 'parallel_or_non_finite'} and sum(ch['rejected_by_reason'].values()) == ch['rejected']
    assert sum(p['inliers'] for p in pairs) == r['inliers'] and sum(x['points'] for x in r['support_a']['per_view'].values()) == r['inliers']   # support and view pairs on the valid mask only
    A0, B0 = P2.ring(va), P2.ring(vb); r0, p0 = P2.align(A0, B0, P2.PARAMS, FNS, 7); n0 = {(p['view_a'], p['view_b']): p['inliers'] for p in p0}
    assert r0['cheirality']['rejected'] == 0 and all(p['inliers'] <= n0[(p['view_a'], p['view_b'])] for p in pairs) and TA.rot_err(r['rotation'], r0['rotation']) < 0.3


def test_positive_scene_recovery_with_pooled_pose_depth():
    vA, vB, depth, keys, R, t, base = _scene(TA.APPLE, TA.GOOGLE, TA.rot(137, 1.5, -1.0), np.array([1.0, 2.8, 0.2]), 19)
    r, pairs = P2.align(P2.ring(vA), P2.ring(vB), P2.PARAMS, FNS, 7, keys, depth=depth)
    assert r['outcome'] == 'aligned_translation' and TA.rot_err(r['rotation'], R) < 0.3 and TA.dir_err(r['translation_direction'], t) < 3.0 and r['cheirality']['rejected'] == 0 and r['metric_scale'].startswith('not estimated')
    est = [p for p in pairs if p['state'] == 'established']; assert len(est) >= 3 and all(p['depth_version'] == P2.POOLED_DEPTH and p['pose_inconsistent_points'] == 0 and p['median_rel_err'] <= 0.15 for p in est)
    assert all(abs(p['scale'] - base) / base < 0.1 for p in est)   # the fitted translation length is the baseline in the (synthetic, metric) depth unit


def test_rotation_only_is_never_depth_qualified():
    X, D = TA.scene(13); vA, dA = TA.render(TA.GOOGLE, np.zeros(3), TA.rot(0), X, D, 5); vB, dB = TA.render(TA.APPLE, np.zeros(3), TA.rot(64, 2.0, 1.0), X, D, 6)
    keys = {('a', v['view']): v['key'] for v in vA} | {('b', v['view']): v['key'] for v in vB}; r, pairs = P2.align(P2.ring(vA), P2.ring(vB), P2.PARAMS, FNS, 7, keys, depth={**dA, **dB})
    assert r['outcome'] == 'aligned_rotation_only' and r['translation_direction'] is None and pairs and not any(p['state'] == 'established' or p['depth_version'] for p in pairs)


@pytest.mark.parametrize('wrong', ['rotation_2deg', 'direction_20deg', 'reversed'])
def test_wrong_pooled_pose_fails_where_the_per_crop_refit_passes(wrong):
    vA, vB, depth, keys, R, t, _ = _main(); A, B = P2.ring(vA), P2.ring(vB); legacy = _legacy(vA, vB, depth)
    bad = dict(rotation_2deg=(TA.rot(2) @ R, t), direction_20deg=(R, TA.rot(20) @ t), reversed=(R, -t))[wrong]
    rt, pt = P2.align(A, B, P2.PARAMS, FNS, 7, keys, depth=depth, legacy_depth_check=legacy, pose_override=(R, t))
    rw, pw = P2.align(A, B, P2.PARAMS, FNS, 7, keys, depth=depth, legacy_depth_check=legacy, pose_override=bad)
    ok_t = [p for p in pt if p['state'] == 'established']; assert len(ok_t) >= 3 and all(p['legacy_depth_status'] == 'established' for p in ok_t)   # the true pose: both agree
    checked = [p for p in pw if p['depth_version'] == P2.POOLED_DEPTH]; assert rw['pose_override'] and len(checked) >= 3
    assert not any(p['state'] == 'established' for p in pw) and all(p['state'] == 'depth_failed' for p in checked)
    assert sum(p['legacy_depth_status'] == 'established' for p in checked) >= 3 and all('NOT a pooled-pose validation' in p['legacy_note'] for p in checked)   # the per-crop refit passes; it decides nothing


def test_depth_scale_convention_and_missing_depth():
    vA, vB, depth, keys, R, t, base = _main(); A, B = P2.ring(vA), P2.ring(vB)
    k = 2.5; common = {key: (d * k, v) for key, (d, v) in depth.items()}; r, p = P2.align(A, B, P2.PARAMS, FNS, 7, keys, depth=common)
    est = [x for x in p if x['state'] == 'established']; assert len(est) >= 3 and all(abs(x['scale'] - k * base) / (k * base) < 0.1 for x in est)   # one common unit: accepted, scale scales alike
    b_keys = {v['key'] for v in vB}; mixed = {key: ((d * 2.0) if key in b_keys else d, v) for key, (d, v) in depth.items()}; _, pm = P2.align(A, B, P2.PARAMS, FNS, 7, keys, depth=mixed)
    assert not any(x['state'] == 'established' for x in pm) and any(x['state'] == 'depth_failed' for x in pm)   # a per-view unit mismatch is not absorbed
    rng = np.random.default_rng(0); bad = {key: (d * rng.uniform(0.3, 3.0, d.shape).astype(np.float32), v) for key, (d, v) in depth.items()}; _, pb = P2.align(A, B, P2.PARAMS, FNS, 7, keys, depth=bad)
    assert not any(x['state'] == 'established' for x in pb) and any(x['state'] == 'depth_failed' for x in pb)
    calls = []; legacy = lambda *a: calls.append(a) or dict(depth_status='established')
    some = {key: dv for key, dv in depth.items() if key not in {keys[('b', 0)], keys[('b', 2)]}}; _, pu = P2.align(A, B, P2.PARAMS, FNS, 7, keys, depth=some, legacy_depth_check=legacy)
    un = [x for x in pu if x['view_b'] in (0, 2) and x['inliers'] >= 40 and x['state'] not in ('below_support', 'layout_inconsistent')]; assert un and all(x['state'] == 'depth_unavailable' and x['legacy_depth_status'] is None for x in un)
    assert all(c[1] not in {keys[('b', 0)], keys[('b', 2)]} for c in calls)


def test_numbers_are_unchanged():
    CR = importlib.import_module('encounter_data.qualify').corr()
    assert {k: P2.PARAMS[k] for k in PA.PARAMS} == PA.PARAMS and (P2.PARAMS['depth_valid'], P2.PARAMS['max_median_rel_depth_err'], P2.PARAMS['min_depth_points'], P2.PARAMS['depth_grid'], P2.PARAMS['depth_crop']) == (CR.RULES['depth_valid'], CR.RULES['max_median_rel_depth_err'], CR.RULES['min_depth_points'], CR.RULES['grid'], CR.RULES['crop'])
    assert P2.VERSION != PA.VERSION and P2.POOLED_DEPTH == 'pooled-pose-depth-v1' and P2.LABEL == PA.LABEL == 'registration_derived'
