"""Known-answer checks of the panorama-first alignment (pano_align, pano_layouts; a36, Codex a35 review). Synthetic only: no image is read.

Scene: a street canyon box (walls y = +-8 m, ends x = +-40 m, ground z = +2.5 m below the camera, open sky), textured by points with unique
descriptors; inside a convex box nothing is occluded. Rings: Google (4 x 90 deg, azimuth 0 / 180 / -90 / 90, the renderer-derived layout) and
Apple (template yaws, 66.5 / 64.125 deg crops, i.e. the open ring with four gaps). Each ring view projects the points with the crop ray model,
keeps at most 1,000 keypoints, adds 0.3 px noise and random distractors. Checks:
  * the spherical 8-point solver on bearings over the whole sphere (backward and camera-plane directions included) recovers R and t exactly;
  * full rotated rings with translation: aligned_translation, rotation and translation direction recovered, cross-face view pairs found;
  * back-facing correspondence (A's back face against B's front face);
  * rotation-only (no translation): aligned_rotation_only, no translation claimed, view pairs never depth-qualified;
  * false matches (an unrelated scene): not aligned;
  * a wrongly declared layout is flagged and never established; a view with an unverified layout is not pooled;
  * the frozen depth check on synthetic teacher depth: established with the true depth, depth_failed with a corrupted one;
  * the renderer-derived layouts and the unchanged thresholds."""
import math, sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import pano_align as PA, pano_layouts as PL
from encounter_data import effective as EF

FNS = dict(ratio=EF.ratio_matches, mutual=EF.mutual_filter, dedup=EF.dedup, support=lambda p, g, q: EF.support(p, g, q), support_ok=lambda s, p: EF.support_ok(s, dict(min_cells=p['min_cells'], min_minor_extent_px=p['min_minor_extent_px'])), depth_points=EF.depth_points)
GOOGLE = [dict(view=i, azimuth_deg=a, fov_deg=90.0) for i, a in enumerate((0.0, 180.0, -90.0, 90.0))]
APPLE = [dict(view=f, azimuth_deg=PA.APPLE_TEMPLATE_DEG[f], fov_deg=66.5 if f in (0, 2) else 64.125) for f in range(4)]
BOX = dict(x=40.0, y=8.0, z_ground=2.5)


def rot(yaw, pitch=0.0, roll=0.0):
    a, b, c = (math.radians(x) for x in (yaw, pitch, roll))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]); Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]]); return Rz @ Ry @ Rx


def scene(seed, n=9000):
    rng = np.random.default_rng(seed); P = []
    for _ in range(n):
        s = rng.integers(5)
        if s < 2: P.append([rng.uniform(-BOX['x'], BOX['x']), (-1) ** s * BOX['y'], rng.uniform(-10, BOX['z_ground'])])
        elif s < 4: P.append([(-1) ** s * BOX['x'], rng.uniform(-BOX['y'], BOX['y']), rng.uniform(-10, BOX['z_ground'])])
        else: P.append([rng.uniform(-BOX['x'], BOX['x']), rng.uniform(-BOX['y'], BOX['y']), BOX['z_ground']])
    return np.array(P), rng.uniform(0, 100, (n, 128)).astype(np.float32)


def ray_depth(o, d):
    """Distance along unit ray d from o to the box surface (walls, ends, ground; open sky -> nan)."""
    best = np.inf
    for ax, lim in ((1, BOX['y']), (1, -BOX['y']), (0, BOX['x']), (0, -BOX['x']), (2, BOX['z_ground'])):
        if abs(d[ax]) < 1e-12: continue
        t = (lim - o[ax]) / d[ax]
        if t <= 0: continue
        q = o + t * d
        if abs(q[0]) <= BOX['x'] + 1e-9 and abs(q[1]) <= BOX['y'] + 1e-9 and -10 <= q[2] <= BOX['z_ground'] + 1e-9: best = min(best, t)
    return best if np.isfinite(best) else np.nan


def render(views, c, Rw, X, desc, seed, layout='renderer_defined', declared=None, extra_noise=0.3, distract=120):
    """Ring views of the scene from centre c with ring->world rotation Rw. declared: optional {view: azimuth} declared in the MODEL (layout probe)."""
    rng = np.random.default_rng(seed); out = []; depth = {}
    for v in views:
        R = PA.rz(v['azimuth_deg']); f = PA.focal(v['fov_deg']); cam = (X - c) @ Rw @ R; xy, ok = PA.project(cam, f); idx = np.flatnonzero(ok)
        if len(idx) > 1000: idx = rng.choice(idx, 1000, replace=False)
        kp = xy[idx] + rng.normal(0, extra_noise, (len(idx), 2)); d = desc[idx] + rng.normal(0, 1.0, (len(idx), 128)).astype(np.float32)
        kd = rng.uniform(0, 517, (distract, 2)); dd = rng.uniform(0, 100, (distract, 128)).astype(np.float32)
        az = (declared or {}).get(v['view'], v['azimuth_deg'])
        out.append(dict(key=f'{seed}:{v["view"]}', view=v['view'], azimuth_deg=az, fov_deg=v['fov_deg'], layout_state=layout, kp=np.vstack([kp, kd]), desc=np.vstack([d, dd]).astype(np.float32)))
        g = 33; dm = np.full((g, g), np.nan, np.float32); val = np.zeros((g, g), np.float32)
        for r in range(g):
            for k in range(g):
                px = np.array([[(k + 0.5) * 518 / g, (r + 0.5) * 518 / g]]); dc = PA.rays(px, f)[0]; dw = Rw @ R @ dc; t = ray_depth(c, dw)
                if np.isfinite(t): dm[r, k] = t * dc[0]; val[r, k] = 1.0   # z-depth along the optical axis (frozen check convention)
        depth[f'{seed}:{v["view"]}'] = (dm, val)
    return out, depth


def truth(RwA, cA, RwB, cB): R = RwB.T @ RwA; t = RwB.T @ (cA - cB); return R, t / np.linalg.norm(t) if np.linalg.norm(t) > 0 else t


def run(viewsA, viewsB, depth_check=None, seed=7):
    A, B = PA.ring(viewsA), PA.ring(viewsB); keys = {('a', v['view']): v['key'] for v in viewsA} | {('b', v['view']): v['key'] for v in viewsB}
    return PA.align(A, B, PA.PARAMS, FNS, depth_check, seed, keys)


def rot_err(R1, R2): return PA.angle_deg(np.asarray(R1).T @ np.asarray(R2))
def dir_err(a, b): return math.degrees(math.acos(max(-1, min(1, float(np.dot(a, b))))))
OK_DEPTH = lambda ka, kb, pts, seed: dict(depth_status='established', depth_points=len(pts[0]), median_rel_err=0.0)


def test_spherical_solver_on_the_whole_sphere():
    rng = np.random.default_rng(1); R = rot(73, 9, -14); t = np.array([0.3, -1.0, 0.2]); X = rng.normal(0, 6, (60, 3)); X[:20, 0] = -np.abs(X[:20, 0]) - 1   # backward points
    X[20:30, 0] = 1e-4 * rng.normal(size=10)   # directions in the camera plane (x ~ 0)
    bA = X / np.linalg.norm(X, axis=1, keepdims=True); XB = X @ R.T + t; bB = XB / np.linalg.norm(XB, axis=1, keepdims=True)
    E = PA.eight_point(bA, bB); Rh, th, pos = PA.decompose(E, bA, bB)
    assert rot_err(Rh, R) < 1e-6 and dir_err(th / np.linalg.norm(th), t / np.linalg.norm(t)) < 1e-6 and pos == 60
    rA, rB = PA.epipolar_residual(E, bA, bB); assert max(rA.max(), rB.max()) < 1e-9


def test_full_rings_rotated_with_translation():
    X, D = scene(11); RwA = rot(0); cA = np.zeros(3); RwB = rot(137, 1.5, -1.0); cB = np.array([1.0, 2.8, 0.2])
    vA, _ = render(APPLE, cA, RwA, X, D, 1); vB, _ = render(GOOGLE, cB, RwB, X, D, 2); rec, pairs = run(vA, vB, OK_DEPTH)
    R, t = truth(RwA, cA, RwB, cB); assert rec['outcome'] == 'aligned_translation', rec
    assert rot_err(rec['rotation'], R) < 0.3 and dir_err(rec['translation_direction'], t) < 3.0 and rec['metric_scale'].startswith('not estimated')
    est = [p for p in pairs if p['state'] == 'established']; assert len(est) >= 2 and len({(p['view_a'], p['view_b']) for p in est}) == len(est)
    assert all(p['inliers'] >= 40 and p['label'] == PA.LABEL for p in est) and rec['support_crops']['a'] >= 2   # pooled across several crops, not one heading-selected pair


def test_back_face_against_front_face():
    X, D = scene(12); RwA = rot(0); RwB = rot(180, 0.5, 0.0); cA = np.zeros(3); cB = np.array([-2.5, 1.0, 0.0])
    vA, _ = render(APPLE, cA, RwA, X, D, 3); vB, _ = render(APPLE, cB, RwB, X, D, 4); rec, pairs = run(vA, vB, OK_DEPTH)
    R, t = truth(RwA, cA, RwB, cB); assert rec['outcome'] == 'aligned_translation' and rot_err(rec['rotation'], R) < 0.3
    assert any(p['state'] == 'established' and p['view_a'] == 0 and p['view_b'] == 2 for p in pairs)   # A back (az 0) sees what B front (az 180 + 180) sees


def test_rotation_only_is_alignment_without_translation():
    X, D = scene(13); RwA = rot(0); RwB = rot(64, 2.0, 1.0); c = np.zeros(3)
    vA, _ = render(GOOGLE, c, RwA, X, D, 5); vB, _ = render(APPLE, c, RwB, X, D, 6); rec, pairs = run(vA, vB, OK_DEPTH)
    assert rec['outcome'] == 'aligned_rotation_only' and rec['rotation_dominated'] and rec['translation_direction'] is None and rot_err(rec['rotation'], RwB.T @ RwA) < 0.3
    assert pairs and all(p['state'] in ('rotation_only_not_depth_qualified', 'below_inliers', 'below_support') for p in pairs) and not any(p['state'] == 'established' for p in pairs)


def test_unrelated_scene_is_not_aligned():
    X, D = scene(14); Y, E = scene(15); vA, _ = render(GOOGLE, np.zeros(3), rot(0), X, D, 7); vB, _ = render(GOOGLE, np.array([1.0, 1.0, 0]), rot(30), Y, E, 8)
    rec, pairs = run(vA, vB, OK_DEPTH); assert rec['outcome'] == 'not_aligned' and pairs == []


def test_wrong_declared_layout_is_flagged_and_never_established():
    X, D = scene(16); RwA = rot(0); RwB = rot(45, 1.0, 0.0); cA = np.zeros(3); cB = np.array([2.0, -1.5, 0.0])
    vA, _ = render(APPLE, cA, RwA, X, D, 9); vB, _ = render(APPLE, cB, RwB, X, D, 10, declared={1: -90.0, 3: 90.0})   # side faces swapped in the model
    rec, pairs = run(vA, vB, OK_DEPTH); assert rec['outcome'] == 'aligned_translation'
    bad = [k for k, v in rec['layout'].items() if v['state'] == 'layout_inconsistent']; assert set(bad) & {'b1', 'b3'}
    assert not any(p['state'] == 'established' and p['view_b'] in (1, 3) for p in pairs)


def test_unverified_layout_is_not_pooled():
    X, D = scene(17); vA, _ = render(GOOGLE, np.zeros(3), rot(0), X, D, 11); vB, _ = render(GOOGLE, np.array([1.5, 1.0, 0]), rot(20), X, D, 12)
    vB[2] = dict(vB[2], layout_state='layout_unverified'); A, B = PA.ring(vA), PA.ring(vB); assert 2 not in B['pooled'] and len(B['pooled']) == 3
    rec, pairs = run(vA, vB, OK_DEPTH); assert all(p['view_b'] != 2 for p in pairs)
    chk = PA.layout_check(rec, A, B, dict(b=[vB[2]]), PA.PARAMS, FNS); assert chk['b2']['state'] == 'consistent_under_stated_layout' and 'never pooled' in chk['b2']['note']
    wrong = dict(vB[2], azimuth_deg=vB[2]['azimuth_deg'] + 90.0); assert PA.layout_check(rec, A, B, dict(b=[wrong]), PA.PARAMS, FNS)['b2']['state'] == 'layout_inconsistent'


def test_frozen_depth_check_on_synthetic_teacher_depth():
    import importlib; CR = importlib.import_module('encounter_data.qualify').corr()
    X, D = scene(18); RwA = rot(0); RwB = rot(25, 0.5, 0.0); cA = np.zeros(3); cB = np.array([1.2, 2.2, 0.0])
    vA, dA = render(GOOGLE, cA, RwA, X, D, 13); vB, dB = render(GOOGLE, cB, RwB, X, D, 14); depth = {**dA, **dB}
    CR._G['cam'] = {v['key']: (PA.focal(v['fov_deg']), 259.0, 259.0) for v in vA + vB}; CR._G['depth'] = depth
    rec, pairs = run(vA, vB, CR._depth_check); assert rec['outcome'] == 'aligned_translation' and any(p['state'] == 'established' for p in pairs)
    rng = np.random.default_rng(0); CR._G['depth'] = {k: (d * rng.uniform(0.3, 3.0, d.shape).astype(np.float32), v) for k, (d, v) in depth.items()}   # corrupted relative depth
    rec2, pairs2 = run(vA, vB, CR._depth_check); assert not any(p['state'] == 'established' for p in pairs2) and any(p['state'] == 'depth_failed' for p in pairs2)


def test_renderer_layouts_and_unchanged_thresholds():
    d = PL.derive(); assert d['ok'] and {k: round(v['azimuth_deg'], 4) for k, v in d['google'].items()} == {'0_180.img1': 0.0, '0_180.img2': 180.0, '90_270.img1': -90.0, '90_270.img2': 90.0}
    assert abs(d['apple']['crop_vs_face_axis']['azimuth_deg']) < 1e-6 and d['apple']['producer_has_face_path'] and 'ASSUMED' in d['projection_centre']['apple']
    import importlib; CR = importlib.import_module('encounter_data.qualify').corr(); E = EF.DEFAULTS
    assert (PA.PARAMS['ratio'], PA.PARAMS['dedup_px'], PA.PARAMS['min_inliers'], PA.PARAMS['support_grid'], PA.PARAMS['min_cells'], PA.PARAMS['min_minor_extent_px'], PA.PARAMS['threshold_px']) == (E['ratio'], E['dedup_px'], E['min_effective_inliers'], E['support_grid'], E['min_cells'], E['min_minor_extent_px'], CR.RULES['ransac_px'])
