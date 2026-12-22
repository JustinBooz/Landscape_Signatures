"""Known-answer tests of the effective-support guard (encounter_data/effective.py, effective-support-v1; Codex d1 final review F1) and of the camera
matcher's use of it. Synthetic two-view scenes with exact geometry and depth: a valid textured non-planar pair (positive, F path, established through
the frozen r4 depth check), a valid spread planar pair (positive, H path), and the negatives the review names: many-to-one repeated targets, many
keypoints at one target location, a horizontal strip, a diagonal line, a tight cluster whose ordinary bounding box is inflated by a few far points,
and random outliers. CPU only; no image is read."""
import math, sys
import numpy as np, pytest
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from encounter_data import effective as EFF, camera as CM, qualify as QU
from encounter_data.common import CROP

RULES = dict(ratio=0.75, ransac_px=1.5, confidence=0.999, min_inliers=40, min_inlier_share=0.3, seed=20261012)
F0 = 400.0; K = np.array([[F0, 0, CROP / 2.0], [0, F0, CROP / 2.0], [0, 0, 1.0]])


def _pose(yaw_deg=4.0, t=(1.2, 0.05, 0.6)):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), np.asarray(t, float)


def _surface(u, v, planar=False):
    x, y = u / CROP, v / CROP
    return (10.0 + 2.0 * x + 1.0 * y) if planar else (7.0 + 5.0 * x + 6.0 * (y - 0.5) ** 2 + 2.0 * np.sin(6.0 * x))   # depth along camera a's optical axis


def _project(uv, planar=False, R=None, t=None):
    z = _surface(uv[:, 0], uv[:, 1], planar); X = (np.linalg.inv(K) @ np.c_[uv, np.ones(len(uv))].T).T * z[:, None]; Xb = X @ R.T + t; p = (K @ Xb.T).T; return p[:, :2] / p[:, 2:3], Xb[:, 2]


def _depth_maps(planar=False, R=None, t=None, g=33):
    """33 x 33 depth (along each optical axis) of the smooth surface for both cameras; camera b's map by dense forward projection (median per cell)."""
    c = (np.arange(g) + 0.5) * CROP / g; U, V = np.meshgrid(c, c); da = _surface(U, V, planar).astype(np.float32); va = np.ones((g, g), np.float32)
    d = np.linspace(0, CROP - 1, 360); U2, V2 = np.meshgrid(d, d); uv = np.c_[U2.ravel(), V2.ravel()]; pb, zb = _project(uv, planar, R, t); ok = (pb[:, 0] >= 0) & (pb[:, 0] < CROP) & (pb[:, 1] >= 0) & (pb[:, 1] < CROP)
    cell = (pb[ok, 1] * g / CROP).astype(int) * g + (pb[ok, 0] * g / CROP).astype(int); db = np.zeros(g * g, np.float32); vb = np.zeros(g * g, np.float32)
    for k in np.unique(cell): db[k] = np.median(zb[ok][cell == k]); vb[k] = 1.0
    return (da, va), (db.reshape(g, g), vb.reshape(g, g))


def _views(uv, planar=False, seed=0, distract=200, noise=0.4, R=None, t=None):
    """Keypoints / descriptors of a pair: matched points (b = exact projection + noise) with unique random descriptors, plus distractors in both."""
    rng = np.random.default_rng(seed); R, t = (R, t) if R is not None else _pose(); pb, _ = _project(uv, planar, R, t); ok = (pb[:, 0] >= 1) & (pb[:, 0] < CROP - 1) & (pb[:, 1] >= 1) & (pb[:, 1] < CROP - 1); uv, pb = uv[ok], pb[ok]
    d = rng.uniform(0, 255, (len(uv), 128)).astype(np.float32); ka = np.r_[uv, rng.uniform(0, CROP, (distract, 2))].astype(np.float32); kb = np.r_[pb + rng.normal(0, noise, pb.shape), rng.uniform(0, CROP, (distract, 2))].astype(np.float32)
    da = np.r_[d, rng.uniform(0, 255, (distract, 128))].astype(np.float32); db = np.r_[d + rng.normal(0, 2.0, d.shape), rng.uniform(0, 255, (distract, 128))].astype(np.float32); return ka, da, kb, db


def _uniform(n, rng, lo=20, hi=CROP - 20): return rng.uniform(lo, hi, (n, 2))


def test_settings_are_the_predeclared_v1_values_and_drift_refuses():
    s = EFF.settings(dict(EFF.DEFAULTS)); assert s['version'] == 'effective-support-v1' and s['min_minor_extent_px'] == pytest.approx(64.75) and s['min_effective_inliers'] == 40 and s['min_cells'] == 6
    with pytest.raises(RuntimeError, match='differ'): EFF.settings(dict(EFF.DEFAULTS, min_effective_inliers=30))


def test_valid_non_planar_pair_qualifies_on_the_F_path_and_is_established_by_the_frozen_depth_check():
    rng = np.random.default_rng(1); R, t = _pose(); ka, da, kb, db = _views(_uniform(160, rng), R=R, t=t); eff = EFF.settings()
    r, pts, dist = EFF.match(ka, da, kb, db, RULES, eff, RULES['seed'])
    assert r['raw_geometric'] and r['eff_geometric'] and r['eff_model'] == 'F' and r['eff_inliers'] >= 100 and r['raw_unique_target'] == r['raw_inliers'], r
    CR = QU.corr(); dA, dB = _depth_maps(R=R, t=t); cam = (F0, CROP / 2.0, CROP / 2.0); CR._G['cam'] = dict(a=cam, b=cam); CR._G['depth'] = dict(a=dA, b=dB)
    summ, res = EFF.pair_task(7, [('a', 'b')], dict(a=(ka, da, True), b=(kb, db, True)), RULES, eff, RULES['seed'], CR._depth_check)
    assert summ['eff_status'] == 'established' and summ['eff_unique_depth_cells'] >= 15 and summ['eff_median_rel_err'] <= 0.15, summ


def test_valid_spread_planar_pair_qualifies_on_the_H_path():
    rng = np.random.default_rng(2); R, t = _pose(); ka, da, kb, db = _views(_uniform(150, rng), planar=True, R=R, t=t)
    r, _, _ = EFF.match(ka, da, kb, db, RULES, EFF.settings(), RULES['seed']); assert r['eff_geometric'] and r['eff_inl_H'] >= 100, r


def _epipolar_fan(n_targets, per_target, rng, R, t):
    """Correspondences that EXACTLY satisfy the true epipolar geometry while only n_targets target points exist: for each target point the sources lie
    on its epipolar line in a (the configuration a many-to-one matcher turns into many 'inliers')."""
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]); Fm = np.linalg.inv(K).T @ tx @ R @ np.linalg.inv(K)   # x_b^T F x_a = 0
    tb = _uniform(n_targets, rng, 60, CROP - 60); src, tgt = [], []
    for j, pb in enumerate(tb):
        l = Fm.T @ np.r_[pb, 1.0]; xs = rng.uniform(20, CROP - 20, per_target * 3); ys = -(l[0] * xs + l[2]) / l[1]; ok = (ys > 5) & (ys < CROP - 5); xs, ys = xs[ok][:per_target], ys[ok][:per_target]
        src += list(np.c_[xs, ys]); tgt += [j] * len(xs)
    return np.asarray(src), tb, np.asarray(tgt)


def test_repeated_target_votes_fool_the_raw_rule_but_not_the_effective_count():
    """The pair-795 configuration: ~60 sources ratio-matched to 7 target keypoints, every vote consistent with F."""
    rng = np.random.default_rng(3); R, t = _pose(); src, tb, tgt = _epipolar_fan(7, 9, rng, R, t); base = rng.uniform(0, 255, (7, 128)).astype(np.float32)
    da = (base[tgt] + rng.normal(0, 1.0, (len(tgt), 128))).astype(np.float32); db = np.r_[base, rng.uniform(0, 255, (150, 128))].astype(np.float32); ka = src.astype(np.float32); kb = np.r_[tb, _uniform(150, rng)].astype(np.float32)
    r, _, _ = EFF.match(ka, da, kb, db, RULES, EFF.settings(), RULES['seed'])
    assert r['raw_geometric'] and r['raw_inliers'] >= 40 and r['raw_unique_target'] <= 7 and r['raw_max_target_reuse'] >= 6, r   # the raw (r4) rule is fooled
    assert not r['eff_geometric'] and r['eff_tentative'] <= 7, r


def test_many_target_keypoints_at_one_location_are_one_correspondence():
    """Distinct target indices (SIFT orientation duplicates) at only 7 locations: mutual matching passes them, the spatial de-duplication does not."""
    rng = np.random.default_rng(4); R, t = _pose(); src, tb, tgt = _epipolar_fan(7, 9, rng, R, t); d = rng.uniform(0, 255, (len(tgt), 128)).astype(np.float32)
    ka = src.astype(np.float32); kb = np.r_[tb[tgt] + rng.normal(0, 0.2, (len(tgt), 2)), _uniform(150, rng)].astype(np.float32); da = d; db = np.r_[d + rng.normal(0, 1.0, d.shape), rng.uniform(0, 255, (150, 128))].astype(np.float32)
    r, _, _ = EFF.match(ka, da, kb, db, RULES, EFF.settings(), RULES['seed'])
    assert r['raw_geometric'] and r['raw_unique_target'] >= 40, r   # distinct indices: the index diagnostic alone would not catch it
    assert not r['eff_geometric'] and r['eff_tentative'] <= 7, r


def test_strip_line_and_inflated_cluster_lack_two_dimensional_support():
    rng = np.random.default_rng(5); R, t = _pose(); eff = EFF.settings()
    strip = np.c_[rng.uniform(20, CROP - 20, 120), rng.uniform(470, 500, 120)]                                    # bottom strip (road edge / bonnet)
    s = np.linspace(40, CROP - 40, 120); line = np.c_[s, 0.8 * s + 30 + rng.normal(0, 1.0, 120)]                  # diagonal line
    cluster = np.r_[rng.uniform(200, 240, (110, 2)), [[25, 25], [490, 30], [30, 490], [480, 470]]]                   # tight blob + 4 far points
    for name, uv in (('strip', strip), ('line', line), ('cluster', cluster)):
        ka, da, kb, db = _views(uv, R=R, t=t, seed=6); r, _, _ = EFF.match(ka, da, kb, db, RULES, eff, RULES['seed'])
        assert r['raw_geometric'] and r['eff_inliers'] >= 40 and not r['eff_geometric'] and 'central extent' in r['eff_reason'], (name, r)


def test_random_outliers_fail_both_rules():
    rng = np.random.default_rng(7); ka = _uniform(300, rng).astype(np.float32); kb = _uniform(300, rng).astype(np.float32); d = rng.uniform(0, 255, (300, 128)).astype(np.float32)
    r, _, _ = EFF.match(ka, d, kb, d + rng.normal(0, 1.0, d.shape).astype(np.float32), RULES, EFF.settings(), RULES['seed']); assert not r['raw_geometric'] and not r['eff_geometric'], r


def test_depth_points_collapse_to_unique_cell_pairs():
    p1 = np.array([[10.0, 10.0], [11.0, 12.0], [200.0, 200.0]]); p2 = np.array([[20.0, 20.0], [21.0, 22.0], [300.0, 300.0]]); q1, q2 = EFF.depth_points((p1, p2), np.array([0.5, 0.1, 0.3]))
    assert len(q1) == 2 and [11.0, 12.0] in q1.tolist() and [10.0, 10.0] not in q1.tolist()   # the closer descriptor of the shared cell pair is kept


def _cam_tuple(k, d, ok=True): return (k, d, np.ones(len(k), np.float32), ok)


def test_camera_matcher_applies_the_same_guard_and_records_the_raw_outcome():
    """match_pose (camera stage, essential matrix): valid spread pair ok; repeated targets and a strip refused with the raw (d1) outcome kept for the audit."""
    rng = np.random.default_rng(8); R, t = _pose(); fov = math.degrees(2 * math.atan((CROP / 2.0) / F0))
    ka, da, kb, db = _views(_uniform(160, rng), R=R, t=t); m = CM.match_pose(_cam_tuple(ka, da), _cam_tuple(kb, db), fov, fov)
    assert m['ok'] and m['n_inl'] >= 100 and m['raw_ok'] and abs(m['yaw_deg'] - CM.yaw_of(R)) < 1.0, m
    src, tb, tgt = _epipolar_fan(7, 16, rng, R, t); base = rng.uniform(0, 255, (7, 128)).astype(np.float32); da2 = (base[tgt] + rng.normal(0, 1.0, (len(tgt), 128))).astype(np.float32); db2 = np.r_[base, rng.uniform(0, 255, (150, 128))].astype(np.float32)
    m2 = CM.match_pose(_cam_tuple(src.astype(np.float32), da2), _cam_tuple(np.r_[tb, _uniform(150, rng)].astype(np.float32), db2), fov, fov)
    assert m2['raw_ok'] and m2['raw_n_inl'] >= 40 and m2['raw_unique_target'] <= 7 and not m2['ok'], m2
    strip = np.c_[rng.uniform(20, CROP - 20, 120), rng.uniform(470, 500, 120)]; ka3, da3, kb3, db3 = _views(strip, R=R, t=t, seed=9); m3 = CM.match_pose(_cam_tuple(ka3, da3), _cam_tuple(kb3, db3), fov, fov)
    assert m3['raw_ok'] and not m3['ok'] and 'central extent' in m3['reason'], m3
