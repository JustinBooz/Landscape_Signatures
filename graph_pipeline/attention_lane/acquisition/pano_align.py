"""Panorama-first alignment `pano-align-v1` (a36; user ruling 2026-10-29 "panoramas should be aligned, not crops"; Codex a35 plan review).
Pure computation: no I/O, no pixels. Outputs are REGISTRATION-DERIVED (target-derived) evidence: they never enter a predictor's query fields.

Ring model. A capture's panorama is represented by its stored crops (its available coverage; never called a full panorama). Ring frame: x forward
(azimuth 0), y right, z down, i.e. the equilib camera frame of the renderer. A crop pixel (x, y) (0-based index) of a crop with focal
f = 259 / tan(fov / 2) maps to the camera ray (1, (x - 259) / f, (y - 259) / f) (m4 reference crop model, crop_provenance/rays.py), and to the
ring frame through the crop's intra-ring rotation R_v = Rz(a_v) (a_v = rightward azimuth of the crop axis; pitch = roll = 0 in the renderer frame).
  * Google: the renderer cuts all crops from ONE equirectangular with equilib Equi2Pers at a stated yaw; a_v is DERIVED from the installed renderer
    (layout_google), so the projection centre is the equirectangular's single centre.
  * Apple: the renderer centres each crop on its own face (position.yaw omitted); a_v is the face camera's template yaw in the stitcher convention
    (m4: back 0, left +90, front 180, right -90 deg, pitch = roll = 0, identical for 1,080 panoramas). The historical camera object is unresolved
    and the faces are separate physical cameras whose offsets are not recorded: one projection centre per capture is an ASSUMPTION, stated.
  * A view whose layout is not source-defined is excluded from pooling and only checked afterwards (layout_state), never assumed.

Pooled matching (unchanged effective-support-v1 rules): the ratio test (0.75) and the mutual nearest-neighbour test over the POOLED descriptors of
the two rings, then greedy spatial de-duplication (1.5 px) within each crop pair; each surviving one-to-one correspondence becomes a pair of
unit bearings in the two ring frames.

Solver (spherical, central): x_B = R x_A + t, E = [t]x R, b_B' E b_A = 0 on UNIT bearings (any direction on the sphere, including backward and
camera-plane directions; nothing is divided by z). Linear 8-point on bearings, essential projection, RANSAC with an angular residual
(sin of the angle between a bearing and its epipolar plane, both sides) at the angle of 1.5 px at each crop's focal length (the accepted pixel
threshold, measured at the principal point), local refit on inliers, four-fold decomposition with spherical cheirality (both depths positive).
A rotation-only model (b_B = R b_A, 3-point Kabsch RANSAC, same angular threshold) runs on the same correspondences.

Outcomes (kept distinct):
  * aligned_translation: >= 40 essential inliers, pooled support on both rings, NOT rotation-dominated (rotation-only explains < 90 % of the
    essential inliers). R and the translation DIRECTION are estimated; the metric translation scale is NOT (the recorded coordinate separation is
    unverified metadata and is never used as scale);
  * aligned_rotation_only: rotation-dominated or no translation model, >= 40 rotation inliers with pooled support on both rings: alignment
    evidence only, INELIGIBLE for translation / depth-qualified correspondence;
  * not_aligned (reason).
Pooled support of a ring: the unchanged per-view rule (>= 6 occupied cells of the crop's 8 x 8 grid AND central extent >= 64.75 px) holds in at
least one of its crops for the model's inliers in that crop. Derived view support: a view pair (a crop of A, a crop of B) is corresponding only on
ITS OWN inliers: >= 40 effective inliers, the per-view support rule on both crops, and (aligned_translation only) the frozen depth check on those
inliers collapsed to unique depth cells. No view pair inherits another's verdict; no threshold is lowered. Depth scale: the frozen check fits one
relative scale per view pair between the teacher depths (relative units); no metric depth or translation is claimed."""
import math
import numpy as np

VERSION = 'pano-align-v1'
LABEL = 'registration_derived'
OUT, C0 = 518, 259.0   # crop size; principal point index (m4 reference model)
APPLE_TEMPLATE_DEG = {0: 0.0, 1: 90.0, 2: 180.0, 3: -90.0}   # m4 side_camera_convention.json (stitcher yaw, rightward azimuth)
PARAMS = dict(ratio=0.75, mutual=True, dedup_px=1.5, threshold_px=1.5, min_inliers=40, support_grid=8, min_cells=6, extent_quantiles=[0.1, 0.9], min_minor_extent_px=OUT / 8.0,
              confidence=0.999, max_iterations=20000, rotation_dominance_share=0.9, layout_min_matches=20, layout_inlier_ratio=0.5, overlap_grid=9)


def focal(fov_deg): return C0 / math.tan(math.radians(float(fov_deg)) / 2.0)


def rz(a_deg):
    a = math.radians(a_deg); c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rays(xy, f):
    """Unit camera rays of crop pixels (x right, y down; equilib camera frame x forward, y right, z down)."""
    xy = np.asarray(xy, float).reshape(-1, 2); v = np.c_[np.ones(len(xy)), (xy[:, 0] - C0) / f, (xy[:, 1] - C0) / f]; return v / np.linalg.norm(v, axis=1, keepdims=True)


def project(b_cam, f):
    """Camera-frame directions -> crop pixel (x, y) and an in-frame mask (x forward > 0, inside the square crop)."""
    b = np.asarray(b_cam, float); ok = b[:, 0] > 1e-9; x = np.full(len(b), np.nan); y = np.full(len(b), np.nan)
    x[ok] = C0 + f * b[ok, 1] / b[ok, 0]; y[ok] = C0 + f * b[ok, 2] / b[ok, 0]; ok &= (x >= -0.5) & (x <= OUT - 0.5) & (y >= -0.5) & (y <= OUT - 0.5); return np.c_[x, y], ok


# -------------------------------------------------------------------------------------------------------------------- spherical geometry
def skew(t): return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


def eight_point(bA, bB):
    """Essential matrix from >= 8 unit-bearing correspondences (b_B' E b_A = 0), projected to the essential manifold."""
    M = np.einsum('ij,ik->ijk', bB, bA).reshape(len(bA), 9); _, _, vt = np.linalg.svd(M); E = vt[-1].reshape(3, 3)
    u, s, v = np.linalg.svd(E); return u @ np.diag([1.0, 1.0, 0.0]) @ v


def epipolar_residual(E, bA, bB):
    """Per correspondence: sin of the angle between each bearing and its epipolar plane, (side A, side B)."""
    nB = bA @ E.T; nA = bB @ E
    rB = np.abs(np.sum(bB * nB, 1)) / np.maximum(np.linalg.norm(nB, axis=1), 1e-12); rA = np.abs(np.sum(bA * nA, 1)) / np.maximum(np.linalg.norm(nA, axis=1), 1e-12); return rA, rB


def decompose(E, bA, bB):
    """The (R, t) of the four decompositions with the most correspondences of positive depth on both sides (spherical cheirality)."""
    u, _, vt = np.linalg.svd(E)
    if np.linalg.det(u) < 0: u = -u
    if np.linalg.det(vt) < 0: vt = -vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]); best = None
    for R in (u @ W @ vt, u @ W.T @ vt):
        for t in (u[:, 2], -u[:, 2]):
            lA, lB = depths(R, t, bA, bB); good = int(((lA > 0) & (lB > 0)).sum())
            if best is None or good > best[0]: best = (good, R, t)
    return best[1], best[2], best[0]


def depths(R, t, bA, bB):
    """Least-squares depths (lambda_A, lambda_B) with lambda_B b_B = lambda_A R b_A + t."""
    a = bA @ R.T; aa = np.sum(a * a, 1); bb = np.sum(bB * bB, 1); ab = np.sum(a * bB, 1); ta = a @ t; tb = bB @ t; det = ab * ab - aa * bb
    with np.errstate(divide='ignore', invalid='ignore'): lA = (bb * ta - ab * tb) / det; lB = (ab * ta - aa * tb) / det
    return np.nan_to_num(lA, nan=-1.0), np.nan_to_num(lB, nan=-1.0)


def kabsch(bA, bB):
    H = bA.T @ bB; u, _, vt = np.linalg.svd(H); d = np.sign(np.linalg.det(vt.T @ u.T)); return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def angle_deg(R): return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


def _iterations(w, s, conf, cap):
    if w <= 0: return cap
    if w >= 1: return 1
    q = w ** s
    if q < 1e-15: return cap   # 1 - q rounds to 1: the estimate is unbounded
    return int(min(cap, math.ceil(math.log(1 - conf) / math.log1p(-q))))


def ransac_essential(bA, bB, thrA, thrB, p, seed):
    """RANSAC (8-point on bearings) + local refit. Returns (E, inlier mask) or (None, mask of False)."""
    n = len(bA); rng = np.random.default_rng(seed); best = np.zeros(n, bool); E_best = None; it = 0; need = p['max_iterations']
    if n < 8: return None, best
    while it < need:
        idx = rng.choice(n, 8, replace=False); E = eight_point(bA[idx], bB[idx]); rA, rB = epipolar_residual(E, bA, bB); inl = (rA <= thrA) & (rB <= thrB); it += 1
        if inl.sum() > best.sum(): best, E_best = inl, E; need = min(need, _iterations(best.mean(), 8, p['confidence'], p['max_iterations']))
    if E_best is None or best.sum() < 8: return None, np.zeros(n, bool)
    for _ in range(5):   # local refit on the inliers
        E = eight_point(bA[best], bB[best]); rA, rB = epipolar_residual(E, bA, bB); inl = (rA <= thrA) & (rB <= thrB)
        if inl.sum() < best.sum(): break
        best, E_best = inl, E
    return E_best, best


def ransac_rotation(bA, bB, thr, p, seed):
    """Rotation-only model (3-point Kabsch RANSAC + refit): inlier when the angle between b_B and R b_A is within the threshold."""
    n = len(bA); rng = np.random.default_rng(seed + 1); best = np.zeros(n, bool); R_best = None; it = 0; need = p['max_iterations']
    if n < 3: return None, best
    while it < need:
        idx = rng.choice(n, 3, replace=False); R = kabsch(bA[idx], bB[idx]); c = np.sum((bA @ R.T) * bB, 1); inl = c >= np.cos(thr); it += 1
        if inl.sum() > best.sum(): best, R_best = inl, R; need = min(need, _iterations(best.mean(), 3, p['confidence'], p['max_iterations']))
    if R_best is None or best.sum() < 3: return None, np.zeros(n, bool)
    for _ in range(5):
        R = kabsch(bA[best], bB[best]); inl = np.sum((bA @ R.T) * bB, 1) >= np.cos(thr)
        if inl.sum() < best.sum(): break
        best, R_best = inl, R
    return R_best, best


# -------------------------------------------------------------------------------------------------------------------- rings and matching
def ring(views):
    """views: list of dict(key, view, azimuth_deg, fov_deg, layout_state, kp (N, 2), desc (N, 128)). Pools only source-defined layouts."""
    pooled = [v for v in views if v['layout_state'] in ('renderer_defined', 'source_template')]
    K, D, V, B = [], [], [], []
    for v in pooled:
        kp = np.asarray(v['kp'], float).reshape(-1, 2)
        if not len(kp): continue
        K.append(kp); D.append(np.asarray(v['desc'], np.float32)); V.append(np.full(len(kp), int(v['view']))); B.append(rays(kp, focal(v['fov_deg'])) @ rz(v['azimuth_deg']).T)
    cat = lambda L, s: np.concatenate(L) if L else np.zeros(s)
    return dict(views={int(v['view']): v for v in views}, pooled=[int(v['view']) for v in pooled], kp=cat(K, (0, 2)), desc=cat(D, (0, 128)).astype(np.float32), view=cat(V, (0,)).astype(int), bearing=cat(B, (0, 3)))


def pooled_matches(A, B, p, ratio_fn, mutual_fn, dedup_fn):
    """One-to-one correspondences over the pooled rings: ratio (pooled second best) + mutual, then de-duplication within each crop pair."""
    good = ratio_fn(A['desc'], B['desc'], p['ratio']); em = mutual_fn(good, A['desc'], B['desc']) if p['mutual'] else good; keep = []
    groups = {}
    for g in em: groups.setdefault((int(A['view'][g[0]]), int(B['view'][g[1]])), []).append(g)
    for k in sorted(groups): keep += dedup_fn(groups[k], A['kp'], B['kp'], p['dedup_px'])
    keep.sort(key=lambda g: (g[0], g[1])); return good, em, keep


def view_support(kp, mask, grid, q, support_fn):
    return support_fn(kp[mask], grid, q) if mask.any() else support_fn(np.zeros((0, 2)), grid, q)


def ring_support(R_, idx, p, support_fn, support_ok):
    """Pooled support of one ring for the inliers idx: per crop support; ok when at least one crop passes the unchanged per-view rule."""
    out = {}
    for v in sorted(set(int(x) for x in R_['view'][idx])) if len(idx) else []:
        m = R_['view'][idx] == v; s = support_fn(R_['kp'][idx][m], p['support_grid'], tuple(p['extent_quantiles'])); out[v] = dict(points=int(m.sum()), cells=s['cells'], minor_extent_px=round(float(s['minor_extent_px']), 2), ok=bool(support_ok(s, p)))
    return dict(per_view=out, ok=any(x['ok'] for x in out.values()), crops=len(out))


def predicted_overlap(R, va, vb, grid):
    """Share of crop va's rays (grid x grid samples) that a ROTATION-ONLY prediction places inside crop vb (translation and depth not modelled)."""
    g = np.linspace(0.5, OUT - 1.5, grid); xy = np.array([(x, y) for y in g for x in g]); bA = rays(xy, focal(va['fov_deg'])) @ rz(va['azimuth_deg']).T
    bB = bA @ R.T @ rz(vb['azimuth_deg']); _, ok = project(bB, focal(vb['fov_deg'])); return float(ok.mean())


def align(A, B, p, fns, depth_check=None, seed=0, keys=None):
    """Align two rings. fns: dict(ratio, mutual, dedup, support, support_ok, depth_points) (the accepted effective-support functions).
    depth_check(key_a, key_b, (pa, pb), seed) -> dict(depth_status, ...) is the frozen check (called only for aligned_translation view pairs)."""
    rec = dict(version=VERSION, label=LABEL, pooled_views_a=A['pooled'], pooled_views_b=B['pooled'], outcome='not_aligned', reason='', rotation=None, translation_direction=None, metric_scale='not estimated (no verified metric scale)')
    good, em, keep = pooled_matches(A, B, p, fns['ratio'], fns['mutual'], fns['dedup']); rec.update(ratio_matches=len(good), mutual=len(em), effective=len(keep))
    if len(keep) < 8: rec['reason'] = 'too_few_effective_matches'; return rec, []
    ia = np.array([g[0] for g in keep]); ib = np.array([g[1] for g in keep]); bA, bB = A['bearing'][ia], B['bearing'][ib]
    fa = np.array([focal(A['views'][int(v)]['fov_deg']) for v in A['view'][ia]]); fb = np.array([focal(B['views'][int(v)]['fov_deg']) for v in B['view'][ib]])
    thrA, thrB = np.sin(np.arctan(p['threshold_px'] / fa)), np.sin(np.arctan(p['threshold_px'] / fb)); thr_rot = float(np.arctan(p['threshold_px'] / np.minimum(fa, fb)).min())
    E, inE = ransac_essential(bA, bB, thrA, thrB, p, seed); Rr, inR = ransac_rotation(bA, bB, thr_rot, p, seed)
    nE, nR = int(inE.sum()), int(inR.sum()); rec.update(essential_inliers=nE, rotation_inliers=nR)
    rot_dom = bool(nE == 0 or nR >= p['rotation_dominance_share'] * nE); rec['rotation_dominated'] = rot_dom
    sE_a, sE_b = ring_support(A, ia[inE], p, fns['support'], fns['support_ok']), ring_support(B, ib[inE], p, fns['support'], fns['support_ok'])
    sR_a, sR_b = ring_support(A, ia[inR], p, fns['support'], fns['support_ok']), ring_support(B, ib[inR], p, fns['support'], fns['support_ok'])
    if E is not None and nE >= p['min_inliers'] and sE_a['ok'] and sE_b['ok'] and not rot_dom:
        R, t, pos = decompose(E, bA[inE], bB[inE]); rec.update(outcome='aligned_translation', rotation=R.tolist(), translation_direction=(t / np.linalg.norm(t)).tolist(), cheirality_positive=int(pos), inliers=nE, support_a=sE_a, support_b=sE_b); inl = inE
    elif Rr is not None and nR >= p['min_inliers'] and sR_a['ok'] and sR_b['ok']:
        R = Rr; rec.update(outcome='aligned_rotation_only', rotation=R.tolist(), inliers=nR, support_a=sR_a, support_b=sR_b, reason='rotation-dominated: translation not identified; ineligible for translation / depth-qualified correspondence' if rot_dom else 'no supported translation model'); inl = inR
    else:
        why = []
        if max(nE, nR) < p['min_inliers']: why.append(f'model inliers {max(nE, nR)} < {p["min_inliers"]}')
        if not ((sE_a['ok'] and sE_b['ok']) or (sR_a['ok'] and sR_b['ok'])): why.append('pooled support fails on a ring')
        rec['reason'] = '; '.join(why) or 'no model'; return rec, []
    rec['rotation_angle_deg'] = round(angle_deg(R), 4); rec['support_crops'] = dict(a=rec['support_a']['crops'], b=rec['support_b']['crops']); rec['single_crop_support'] = bool(rec['support_a']['crops'] == 1 or rec['support_b']['crops'] == 1)
    # per-view layout consistency (pooled views): share of each view's tentative correspondences that the model explains
    glob_ratio = float(inl.mean()); lay = {}
    for side, ix, R_ in (('a', ia, A), ('b', ib, B)):
        for v in R_['pooled']:
            m = R_['view'][ix] == v; n = int(m.sum()); k = int(inl[m].sum())
            lay[f'{side}{v}'] = dict(matches=n, model_inliers=k, state='insufficient_evidence' if n < p['layout_min_matches'] else ('consistent' if k / n >= p['layout_inlier_ratio'] * glob_ratio else 'layout_inconsistent'))
    rec['layout'] = lay
    # derived view pairs: each on its own inliers
    pairs = []
    for va in A['pooled']:
        for vb in B['pooled']:
            m = (A['view'][ia] == va) & (B['view'][ib] == vb) & inl; n = int(m.sum()); pa, pb = A['kp'][ia[m]], B['kp'][ib[m]]
            sa = fns['support'](pa, p['support_grid'], tuple(p['extent_quantiles'])); sb = fns['support'](pb, p['support_grid'], tuple(p['extent_quantiles']))
            row = dict(view_a=va, view_b=vb, key_a=(keys or {}).get(('a', va)), key_b=(keys or {}).get(('b', vb)), inliers=n, cells_a=sa['cells'], cells_b=sb['cells'], extent_a_px=round(float(sa['minor_extent_px']), 2), extent_b_px=round(float(sb['minor_extent_px']), 2),
                       predicted_overlap_rotation=round(predicted_overlap(np.asarray(R), A['views'][va], B['views'][vb], p['overlap_grid']), 4), label=LABEL)
            bad_layout = lay.get(f'a{va}', {}).get('state') == 'layout_inconsistent' or lay.get(f'b{vb}', {}).get('state') == 'layout_inconsistent'
            if n < p['min_inliers']: st = 'below_inliers'
            elif not (fns['support_ok'](sa, p) and fns['support_ok'](sb, p)): st = 'below_support'
            elif bad_layout: st = 'layout_inconsistent'
            elif rec['outcome'] != 'aligned_translation': st = 'rotation_only_not_depth_qualified'
            elif depth_check is None: st = 'geometric_depth_not_checked'
            else:
                dist = np.array([keep[i][2] for i in np.flatnonzero(m)]); d = depth_check(row['key_a'], row['key_b'], fns['depth_points']((pa, pb), dist), seed); row.update(depth_points=int(d.get('depth_points', 0)), median_rel_err=d.get('median_rel_err'))
                st = d.get('depth_status') or 'geometric_only'
            row['state'] = st; pairs.append(row)
    rec['corresponding_view_pairs'] = sum(1 for r in pairs if r['state'] == 'established'); return rec, pairs


def layout_check(rec, A, B, extra, p, fns):
    """Views EXCLUDED from pooling (layout not source-defined): their tentative correspondences against the other ring, tested under the solved
    model with the STATED layout (aligned_translation: the epipolar residual at the 1.5 px angle on both sides; aligned_rotation_only: the
    rotation residual at the same angle). Reported only: never pooled, never established, never fitted into a predictor query."""
    out = {}
    if rec.get('rotation') is None: return out
    R = np.asarray(rec['rotation']); t = np.asarray(rec['translation_direction']) if rec.get('translation_direction') is not None else None
    for side, Y in (('a', B), ('b', A)):
        for v in extra.get(side, []):
            kp = np.asarray(v['kp'], float).reshape(-1, 2); d = np.asarray(v['desc'], np.float32); key = f'{side}{v["view"]}'
            g = fns['mutual'](fns['ratio'](d, Y['desc'], p['ratio']), d, Y['desc']) if len(kp) >= 8 else []
            if len(g) < p['layout_min_matches']: out[key] = dict(state='insufficient_evidence', matches=len(g), note='never pooled; not a qualification'); continue
            bx = (rays(kp[[x[0] for x in g]], focal(v['fov_deg'])) @ rz(v['azimuth_deg']).T); by = Y['bearing'][[x[1] for x in g]]
            fy = np.array([focal(Y['views'][int(u)]['fov_deg']) for u in Y['view'][[x[1] for x in g]]]); fx = focal(v['fov_deg'])
            bA, bB, fA, fB = (bx, by, fx, fy) if side == 'a' else (by, bx, fy, fx)
            if t is not None:
                rA, rB = epipolar_residual(skew(t) @ R, bA, bB); ok = (rA <= np.sin(np.arctan(p['threshold_px'] / fA))) & (rB <= np.sin(np.arctan(p['threshold_px'] / fB))); model = 'essential'
            else:
                ok = np.sum((bA @ R.T) * bB, 1) >= np.cos(np.arctan(p['threshold_px'] / np.minimum(fA, fB))); model = 'rotation'
            k = int(ok.sum()); out[key] = dict(matches=len(g), model_inliers=k, model=model, state='consistent_under_stated_layout' if k / len(g) >= 0.25 else 'layout_inconsistent', note='never pooled; not a qualification')
    return out
