"""Panorama-first alignment `pano-align-v2` (a37; Codex a36 review A36-P1 / A36-P2). pano_align (v1) is receipt-bound by the a36 preflight
and unchanged; its ring model, layouts, bearings, matching, spherical 8-point, decomposition, RANSAC and support helpers are reused as they are.
Outputs stay REGISTRATION-DERIVED (target-derived) evidence and never enter a predictor's query fields.

A36-P1, cheirality. Antipodal rays satisfy the epipolar equation but are different visible rays. After the essential matrix is decomposed, the
inlier mask is intersected with VALID TRIANGULATION in both cameras: finite depths, both depths > 0 (lambda_A on b_A, lambda_B on b_B with
lambda_B b_B = lambda_A R b_A + t) and a non-degenerate pair of rays (|det| > DET_MIN; parallel rays have no triangulation). E is refit on that
mask and the mask recomputed until stable. Everything downstream uses this mask: the inlier count, pooled support, the rotation-dominance test,
the per-view layout check and every derived view pair. The rejected rays are counted by reason and returned (cheirality evidence).

A36-P2, depth against the POOLED pose. `pooled_pose_depth_check` (version POOLED_DEPTH) validates teacher depth against the FIXED panorama pose
transformed into each view's coordinates, with no refit of any geometry:
  * view frames: equilib camera axes (x forward, y right, z down); x_ring = Rz(a_v) x_cam; the pooled pose x_ringB = R x_ringA + lambda t_hat;
  * a correspondence (p_a, p_b) gives X_a = z_a (1, (x_a - 259) / f_a, (y_a - 259) / f_a) from the teacher depth z_a of view a (z = the forward /
    optical-axis depth, the teacher's convention) and X_b = z_b (1, ...) from view b;
  * in view-b coordinates X_b ~ M X_a + lambda c with M = Rz(a_b)' R Rz(a_a), c = Rz(a_b)' t_hat;
  * pose consistency first: every checked correspondence must be explained by the SUPPLIED pose (epipolar residual within the unchanged 1.5 px
    angle on both sides and valid triangulation in both cameras); in a tranche the points are inliers of that very pose, so this holds by
    construction; a pose that does not explain them is depth_failed (reason names the count), never re-fitted;
  * SCALE CONVENTION: the teacher depths of the two views are taken in one common relative unit (as in the frozen r4 check); the single unknown
    translation length lambda is fitted per view pair by least squares in 3-D, lambda = sum c.(X_b - M X_a) / (n c.c); lambda <= 0 refuses
    (it contradicts the cheirality-checked pose); no metric unit is claimed;
  * error: the relative 3-D discrepancy |M X_a + lambda c - X_b| / |X_b| per point on unique depth-cell pairs (effective_support depth_points),
    valid where both teacher validities >= 0.5 and depths > 0 (unchanged r4 numbers); established when the median error <= 0.15 over >= 15 points
    (unchanged numbers), otherwise depth_failed / geometric_only as the r4 check names them. The frozen r4 error compares the forward component only;
    that is enough there because R, t are refitted to those very points, but against a FIXED pose the forward component alone lets the free scale
    absorb a wrong pose (a 70 deg translation-direction error or a 6 deg rotation error passed it in the a37 probe). The 3-D discrepancy is never
    smaller than the forward-component error at the same scale, so the unchanged 0.15 is at least as strict; the forward-only median is reported
    alongside (median_forward_rel_err) for comparability and decides nothing.
The frozen per-crop check (correspondence._depth_check, which refits an essential matrix per crop pair) may still be called for comparability; its
result is recorded separately as LEGACY and never decides a state or counts as pooled-pose validation."""
import math
import numpy as np
from . import pano_align as P1

VERSION = 'pano-align-v2'
POOLED_DEPTH = 'pooled-pose-depth-v1'
LABEL = P1.LABEL
DET_MIN = 1e-9
PARAMS = dict(P1.PARAMS, depth_valid=0.5, max_median_rel_depth_err=0.15, min_depth_points=15, depth_grid=33, depth_crop=518, cheirality_refits=5)   # depth numbers = the frozen r4 RULES (checked by the tranche)
rays, rz, focal, project, ring, pooled_matches, ring_support, predicted_overlap, angle_deg = P1.rays, P1.rz, P1.focal, P1.project, P1.ring, P1.pooled_matches, P1.ring_support, P1.predicted_overlap, P1.angle_deg
OUT, C0, APPLE_TEMPLATE_DEG = P1.OUT, P1.C0, P1.APPLE_TEMPLATE_DEG


def triangulation(R, t, bA, bB):
    """(lambda_A, lambda_B, determinant) of the least-squares ray intersection lambda_B b_B = lambda_A R b_A + t."""
    a = bA @ R.T; aa = np.sum(a * a, 1); bb = np.sum(bB * bB, 1); ab = np.sum(a * bB, 1); ta = a @ t; tb = bB @ t; det = ab * ab - aa * bb
    with np.errstate(divide='ignore', invalid='ignore'): lA = (bb * ta - ab * tb) / det; lB = (ab * ta - aa * tb) / det
    return lA, lB, det


def cheirality_mask(R, t, bA, bB):
    """Valid triangulation in both cameras and the rejection reasons (first failing reason per ray)."""
    lA, lB, det = triangulation(R, t, bA, bB); fin = np.isfinite(lA) & np.isfinite(lB); deg = np.abs(det) <= DET_MIN
    ok = fin & ~deg & (lA > 0) & (lB > 0)
    why = np.where(~fin | deg, 'parallel_or_non_finite', np.where(lA <= 0, 'behind_camera_a', np.where(lB <= 0, 'behind_camera_b', '')))
    return ok, why


def essential_with_cheirality(bA, bB, thrA, thrB, p, seed):
    """RANSAC essential (v1), decomposition, then the epipolar inlier mask intersected with valid triangulation; E refit on the valid mask until
    stable. Returns (E, R, t, epipolar mask, valid mask, record)."""
    E, inE = P1.ransac_essential(bA, bB, thrA, thrB, p, seed); rec = dict(epipolar_inliers=int(inE.sum()), positive_both=0, rejected=0, rejected_by_reason={}, refits=0)
    if E is None or inE.sum() < 8: return None, None, None, inE, np.zeros(len(bA), bool), rec
    R, t, _ = P1.decompose(E, bA[inE], bB[inE]); ok, why = cheirality_mask(R, t, bA, bB); valid = inE & ok
    for k in range(int(p['cheirality_refits'])):
        if valid.sum() < 8: break
        E2 = P1.eight_point(bA[valid], bB[valid]); rA, rB = P1.epipolar_residual(E2, bA, bB); ep2 = (rA <= thrA) & (rB <= thrB)
        R2, t2, _ = P1.decompose(E2, bA[ep2], bB[ep2]) if ep2.sum() >= 8 else (R, t, 0); ok2, why2 = cheirality_mask(R2, t2, bA, bB); v2 = ep2 & ok2
        if v2.sum() <= valid.sum(): break
        E, R, t, inE, valid, why = E2, R2, t2, ep2, v2, why2; rec['refits'] = k + 1
    rej = inE & ~valid; rec.update(epipolar_inliers=int(inE.sum()), positive_both=int(valid.sum()), rejected=int(rej.sum()), rejected_by_reason={str(k): int(v) for k, v in zip(*np.unique(why[rej], return_counts=True))} if rej.any() else {})
    return E, R, t, inE, valid, rec


def view_pair_geometry(R, t, va, vb):
    """M, c of the pooled pose in the two views' camera frames (x_b ~ M x_a + lambda c)."""
    Ra, Rb = rz(va['azimuth_deg']), rz(vb['azimuth_deg']); return Rb.T @ np.asarray(R) @ Ra, (Rb.T @ np.asarray(t)) if t is not None else None


def pooled_pose_depth_check(pa, pb, va, vb, R, t, depth_a, depth_b, p):
    """POOLED_DEPTH: teacher depth against the fixed pooled pose in view coordinates (module docstring). pa / pb: crop pixels (N, 2)."""
    d = dict(depth_version=POOLED_DEPTH, depth_status='', depth_reason='', depth_points=0, pose_inconsistent_points=0, median_rel_err=np.nan, median_forward_rel_err=np.nan, scale=np.nan)
    if t is None: d['depth_reason'] = 'no translation in the pooled pose'; return d
    if depth_a is None or depth_b is None: d['depth_status'] = 'depth_unavailable'; d['depth_reason'] = 'no teacher depth'; return d
    g, cr = int(p['depth_grid']), float(p['depth_crop']); cell = lambda q: (np.clip((q[:, 1] * g / cr).astype(int), 0, g - 1), np.clip((q[:, 0] * g / cr).astype(int), 0, g - 1))   # the frozen cell lookup
    ra, ka = cell(pa); rb, kb = cell(pb); za, wa = depth_a[0][ra, ka], depth_a[1][ra, ka]; zb, wb = depth_b[0][rb, kb], depth_b[1][rb, kb]
    ok = (wa >= p['depth_valid']) & (wb >= p['depth_valid']) & np.isfinite(za) & np.isfinite(zb) & (za > 0) & (zb > 0); d['depth_points'] = int(ok.sum())
    if ok.sum() < p['min_depth_points']: d['depth_status'] = 'geometric_only'; d['depth_reason'] = f'fewer_than_{int(p["min_depth_points"])}_valid_points'; return d
    fa, fb = focal(va['fov_deg']), focal(vb['fov_deg']); bA = rays(pa[ok], fa) @ rz(va['azimuth_deg']).T; bB = rays(pb[ok], fb) @ rz(vb['azimuth_deg']).T; tt = np.asarray(t, float) / np.linalg.norm(t)
    rA, rB = P1.epipolar_residual(P1.skew(tt) @ np.asarray(R, float), bA, bB); tol = 1 + 1e-9
    cons = (rA <= np.sin(np.arctan(p['threshold_px'] / fa)) * tol) & (rB <= np.sin(np.arctan(p['threshold_px'] / fb)) * tol) & cheirality_mask(np.asarray(R, float), tt, bA, bB)[0]; d['pose_inconsistent_points'] = int((~cons).sum())
    if (~cons).any(): d['depth_status'] = 'depth_failed'; d['depth_reason'] = f'the supplied pooled pose does not explain {int((~cons).sum())} of {int(ok.sum())} checked correspondences (epipolar 1.5 px / cheirality)'; return d
    Xa = za[ok, None] * np.c_[np.ones(ok.sum()), (pa[ok, 0] - C0) / fa, (pa[ok, 1] - C0) / fa]; Xb = zb[ok, None] * np.c_[np.ones(ok.sum()), (pb[ok, 0] - C0) / fb, (pb[ok, 1] - C0) / fb]
    M, c = view_pair_geometry(R, tt, va, vb); Y = Xa @ M.T; cc = float(c @ c)
    lam = float(np.sum((Xb - Y) @ c) / (ok.sum() * cc)) if cc > 1e-12 else 0.0; d['scale'] = lam
    if lam <= 0: d['depth_status'] = 'depth_failed'; d['depth_reason'] = 'non_positive_translation_scale (contradicts the pooled pose)'; return d
    Yp = Y + lam * c; err = np.linalg.norm(Yp - Xb, axis=1) / np.linalg.norm(Xb, axis=1); d['median_rel_err'] = float(np.median(err)); d['median_forward_rel_err'] = float(np.median(np.abs(Yp[:, 0] - zb[ok]) / zb[ok]))
    d['depth_status'] = 'established' if d['median_rel_err'] <= p['max_median_rel_depth_err'] else 'depth_failed'
    if d['depth_status'] == 'depth_failed': d['depth_reason'] = f'median_relative_depth_error_above_{p["max_median_rel_depth_err"]}'
    return d


def align(A, B, p, fns, seed=0, keys=None, *, depth=None, legacy_depth_check=None, pose_override=None):
    """Align two rings (v2). depth: {view key: (depth33, valid33)} teacher depth for the pooled-pose check (missing key -> depth_unavailable).
    legacy_depth_check(key_a, key_b, pts, seed): the frozen per-crop refit, recorded as legacy only (called only where both views have depth).
    pose_override=(R, t): a probe for the pooled-pose regression only (the inlier selection still uses the estimated model; the depth check and the
    predicted overlap use the override); it is recorded as pose_override and no stage passes it."""
    rec = dict(version=VERSION, label=LABEL, pooled_views_a=A['pooled'], pooled_views_b=B['pooled'], outcome='not_aligned', reason='', rotation=None, translation_direction=None, metric_scale='not estimated (no verified metric scale)', cheirality=None)
    good, em, keep = pooled_matches(A, B, p, fns['ratio'], fns['mutual'], fns['dedup']); rec.update(ratio_matches=len(good), mutual=len(em), effective=len(keep))
    if len(keep) < 8: rec['reason'] = 'too_few_effective_matches'; return rec, []
    ia = np.array([g[0] for g in keep]); ib = np.array([g[1] for g in keep]); bA, bB = A['bearing'][ia], B['bearing'][ib]
    fa = np.array([focal(A['views'][int(v)]['fov_deg']) for v in A['view'][ia]]); fb = np.array([focal(B['views'][int(v)]['fov_deg']) for v in B['view'][ib]])
    thrA, thrB = np.sin(np.arctan(p['threshold_px'] / fa)), np.sin(np.arctan(p['threshold_px'] / fb)); thr_rot = float(np.arctan(p['threshold_px'] / np.minimum(fa, fb)).min())
    E, Re, te, inE, valid, chi = essential_with_cheirality(bA, bB, thrA, thrB, p, seed); Rr, inR = P1.ransac_rotation(bA, bB, thr_rot, p, seed)
    nV, nR = int(valid.sum()), int(inR.sum()); rec.update(essential_inliers=chi['epipolar_inliers'], valid_inliers=nV, rotation_inliers=nR, cheirality=chi)
    rot_dom = bool(nV == 0 or nR >= p['rotation_dominance_share'] * nV); rec['rotation_dominated'] = rot_dom
    sV_a, sV_b = ring_support(A, ia[valid], p, fns['support'], fns['support_ok']), ring_support(B, ib[valid], p, fns['support'], fns['support_ok'])
    sR_a, sR_b = ring_support(A, ia[inR], p, fns['support'], fns['support_ok']), ring_support(B, ib[inR], p, fns['support'], fns['support_ok'])
    if E is not None and nV >= p['min_inliers'] and sV_a['ok'] and sV_b['ok'] and not rot_dom:
        R, t = Re, te / np.linalg.norm(te); rec.update(outcome='aligned_translation', rotation=R.tolist(), translation_direction=t.tolist(), inliers=nV, support_a=sV_a, support_b=sV_b); inl = valid
    elif Rr is not None and nR >= p['min_inliers'] and sR_a['ok'] and sR_b['ok']:
        R, t = Rr, None; rec.update(outcome='aligned_rotation_only', rotation=R.tolist(), inliers=nR, support_a=sR_a, support_b=sR_b, reason='rotation-dominated: translation not identified; ineligible for translation / depth-qualified correspondence' if rot_dom else 'no supported translation model with valid cheirality'); inl = inR
    else:
        why = []
        if max(nV, nR) < p['min_inliers']: why.append(f'model inliers {max(nV, nR)} < {p["min_inliers"]} (valid-cheirality essential {nV}, rotation {nR}; epipolar before cheirality {chi["epipolar_inliers"]})')
        if not ((sV_a['ok'] and sV_b['ok']) or (sR_a['ok'] and sR_b['ok'])): why.append('pooled support fails on a ring')
        rec['reason'] = '; '.join(why) or 'no model'; return rec, []
    rec['rotation_angle_deg'] = round(angle_deg(R), 4); rec['support_crops'] = dict(a=rec['support_a']['crops'], b=rec['support_b']['crops']); rec['single_crop_support'] = bool(rec['support_a']['crops'] == 1 or rec['support_b']['crops'] == 1)
    if pose_override is not None: R, t = np.asarray(pose_override[0], float), (np.asarray(pose_override[1], float) / np.linalg.norm(pose_override[1]) if pose_override[1] is not None else None); rec['pose_override'] = True
    glob_ratio = float(inl.mean()); lay = {}
    for side, ix, R_ in (('a', ia, A), ('b', ib, B)):
        for v in R_['pooled']:
            m = R_['view'][ix] == v; n = int(m.sum()); k = int(inl[m].sum())
            lay[f'{side}{v}'] = dict(matches=n, model_inliers=k, state='insufficient_evidence' if n < p['layout_min_matches'] else ('consistent' if k / n >= p['layout_inlier_ratio'] * glob_ratio else 'layout_inconsistent'))
    rec['layout'] = lay; pairs = []
    for va in A['pooled']:
        for vb in B['pooled']:
            m = (A['view'][ia] == va) & (B['view'][ib] == vb) & inl; n = int(m.sum()); pa, pb = A['kp'][ia[m]], B['kp'][ib[m]]
            sa = fns['support'](pa, p['support_grid'], tuple(p['extent_quantiles'])); sb = fns['support'](pb, p['support_grid'], tuple(p['extent_quantiles']))
            ka, kb = (keys or {}).get(('a', va)), (keys or {}).get(('b', vb))
            row = dict(view_a=va, view_b=vb, key_a=ka, key_b=kb, inliers=n, cells_a=sa['cells'], cells_b=sb['cells'], extent_a_px=round(float(sa['minor_extent_px']), 2), extent_b_px=round(float(sb['minor_extent_px']), 2),
                       predicted_overlap_rotation=round(predicted_overlap(np.asarray(R), A['views'][va], B['views'][vb], p['overlap_grid']), 4), label=LABEL, depth_version=None, depth_points=0, median_rel_err=None, median_forward_rel_err=None, scale=None, pose_inconsistent_points=None, depth_reason='', legacy_depth_status=None, legacy_note=None)
            bad_layout = lay.get(f'a{va}', {}).get('state') == 'layout_inconsistent' or lay.get(f'b{vb}', {}).get('state') == 'layout_inconsistent'
            if n < p['min_inliers']: st = 'below_inliers'
            elif not (fns['support_ok'](sa, p) and fns['support_ok'](sb, p)): st = 'below_support'
            elif bad_layout: st = 'layout_inconsistent'
            elif rec['outcome'] != 'aligned_translation': st = 'rotation_only_not_depth_qualified'
            else:
                dist = np.array([keep[i][2] for i in np.flatnonzero(m)]); qa, qb = fns['depth_points']((pa, pb), dist)
                d = pooled_pose_depth_check(qa, qb, A['views'][va], B['views'][vb], R, t, (depth or {}).get(ka), (depth or {}).get(kb), p)
                row.update(depth_version=d['depth_version'], depth_points=d['depth_points'], median_rel_err=d['median_rel_err'], median_forward_rel_err=d['median_forward_rel_err'], scale=d['scale'], pose_inconsistent_points=d['pose_inconsistent_points'], depth_reason=d['depth_reason']); st = d['depth_status'] or 'geometric_only'
                if legacy_depth_check is not None and ka in (depth or {}) and kb in (depth or {}):
                    lg = legacy_depth_check(ka, kb, (qa, qb), seed); row.update(legacy_depth_status=lg.get('depth_status') or 'geometric_only', legacy_note='frozen per-crop refit (correspondence._depth_check): comparability only, NOT a pooled-pose validation')
            row['state'] = st; pairs.append(row)
    rec['corresponding_view_pairs'] = sum(1 for r in pairs if r['state'] == 'established'); return rec, pairs


def layout_check(rec, A, B, extra, p, fns):
    """As v1 (views excluded from pooling, tested under the solved model with the stated layout), with valid triangulation required for the
    essential test. Reported only: never pooled, never established."""
    out = {}
    if rec.get('rotation') is None: return out
    R = np.asarray(rec['rotation']); t = np.asarray(rec['translation_direction']) if rec.get('translation_direction') is not None else None
    for side, Y in (('a', B), ('b', A)):
        for v in extra.get(side, []):
            kp = np.asarray(v['kp'], float).reshape(-1, 2); d = np.asarray(v['desc'], np.float32); key = f'{side}{v["view"]}'
            g = fns['mutual'](fns['ratio'](d, Y['desc'], p['ratio']), d, Y['desc']) if len(kp) >= 8 else []
            if len(g) < p['layout_min_matches']: out[key] = dict(state='insufficient_evidence', matches=len(g), note='never pooled; not a qualification'); continue
            bx = rays(kp[[x[0] for x in g]], focal(v['fov_deg'])) @ rz(v['azimuth_deg']).T; by = Y['bearing'][[x[1] for x in g]]
            fy = np.array([focal(Y['views'][int(u)]['fov_deg']) for u in Y['view'][[x[1] for x in g]]]); fx = focal(v['fov_deg'])
            bA, bB, fA, fB = (bx, by, fx, fy) if side == 'a' else (by, bx, fy, fx)
            if t is not None:
                rA, rB = P1.epipolar_residual(P1.skew(t) @ R, bA, bB); ok = (rA <= np.sin(np.arctan(p['threshold_px'] / fA))) & (rB <= np.sin(np.arctan(p['threshold_px'] / fB))) & cheirality_mask(R, t, bA, bB)[0]; model = 'essential_with_cheirality'
            else:
                ok = np.sum((bA @ R.T) * bB, 1) >= np.cos(np.arctan(p['threshold_px'] / np.minimum(fA, fB))); model = 'rotation'
            k = int(ok.sum()); out[key] = dict(matches=len(g), model_inliers=k, model=model, state='consistent_under_stated_layout' if k / len(g) >= 0.25 else 'layout_inconsistent', note='never pooled; not a qualification')
    return out
