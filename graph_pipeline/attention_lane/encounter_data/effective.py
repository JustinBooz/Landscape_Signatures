"""Effective correspondence support, version effective-support-v1 (Codex d1 final review, delivery predictive-data-d1-final-review-20261026, F1).

The accepted r4 matcher (place_model/eval2/correspondence._match_views) ratio-matches every source descriptor independently, so many source keypoints
can vote for ONE target keypoint, and every vote is counted as an inlier and as a depth point (pair 795: 45 F inliers from 7 target keypoints). The
r4 source is not modified; this wrapper is applied BEFORE any geometry or depth support is counted, for BOTH the fundamental (F) and homography (H)
models and for the camera stage's essential-matrix matcher:

  1. tentative matches: the r4 ratio test (0.75) a -> b, kept only when they are MUTUAL nearest neighbours (the target's nearest source is the
     source): one-to-one by construction;
  2. spatial de-duplication: greedy in ascending descriptor distance, a match is dropped when its source OR target point lies within `dedup_px` of an
     already kept match (SIFT emits several keypoints at one location with different orientations; they are one correspondence);
  3. RANSAC F and H on the effective set (r4 parameters and seed); the better model's inliers are the effective inliers;
  4. two-dimensional support on BOTH images: at least `min_cells` occupied cells of the 8 x 8 support grid AND a central (10-90 %) extent of at least
     `min_minor_extent_px` along the minor principal axis and along both image axes (rules out lines, strips and point clusters whose ordinary bounding
     box is inflated by a few outliers);
  5. geometric = the r4 rule on the raw matches (kept, never relaxed) AND >= `min_effective_inliers` effective inliers AND the support rule;
  6. depth: the frozen r4 depth check on the effective inliers collapsed to unique (source 33-cell, target 33-cell) pairs, because two
     correspondences in one cell pair read the same depth samples and are not independent depth evidence.

Thresholds are engineering settings predeclared in the recipe (qualification.effective_support) before the requalification; they reuse the registered
numbers (40 inliers, 6 occupied cells of the 8 x 8 grid, the 15-point depth rule) and add one: a central extent of one support-grid cell (CROP / 8 =
64.75 px) in every direction. Nothing is tuned to retain a count."""
import numpy as np
from .common import CROP

VERSION = 'effective-support-v1'
DEFAULTS = dict(version=VERSION, ratio=0.75, mutual=True, dedup_px=1.5, min_effective_inliers=40, support_grid=8, min_cells=6, extent_quantiles=[0.1, 0.9], min_minor_extent_px=CROP / 8.0, depth_unique_cells=True, depth_grid=33)


def settings(cfg=None):
    """The predeclared settings: the recipe block must equal the code defaults key by key (a silent drift between recipe and code refuses)."""
    if cfg is None: return dict(DEFAULTS)
    diff = {k: (cfg.get(k), v) for k, v in DEFAULTS.items() if not (cfg.get(k) == v or (isinstance(v, float) and isinstance(cfg.get(k), (int, float)) and abs(cfg[k] - v) < 1e-9))}
    if diff: raise RuntimeError(f'effective-support settings differ from {VERSION}: {diff}')
    return dict(DEFAULTS)


def ratio_matches(da, db, ratio):
    """The r4 ratio test a -> b: list of (source index, target index, distance)."""
    import cv2
    if len(da) < 2 or len(db) < 2: return []
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(np.asarray(da, np.float32), np.asarray(db, np.float32), k=2)
    return [(x[0].queryIdx, x[0].trainIdx, float(x[0].distance)) for x in m if len(x) == 2 and x[0].distance < ratio * x[1].distance]


def mutual_filter(good, da, db):
    """Keep a ratio match only when the target's nearest source descriptor is its source (mutual nearest neighbours)."""
    import cv2
    if not good: return []
    back = cv2.BFMatcher(cv2.NORM_L2).knnMatch(np.asarray(db, np.float32), np.asarray(da, np.float32), k=1); nn = {x[0].queryIdx: x[0].trainIdx for x in back if len(x)}
    return [g for g in good if nn.get(g[1]) == g[0]]


def dedup(matches, ka, kb, px):
    """Greedy spatial de-duplication in ascending distance on BOTH images (a match whose source or target lies within px of a kept one is dropped)."""
    keep = []; sa = np.zeros((0, 2)); sb = np.zeros((0, 2))
    for q, t, d in sorted(matches, key=lambda g: g[2]):
        pa, pb = np.asarray(ka[q], float), np.asarray(kb[t], float)
        if len(keep) and (np.min(np.hypot(*(sa - pa).T)) <= px or np.min(np.hypot(*(sb - pb).T)) <= px): continue
        keep.append((q, t, d)); sa = np.vstack([sa, pa]); sb = np.vstack([sb, pb])
    return keep


def support(p, grid=8, q=(0.1, 0.9)):
    """Two-dimensional support of a point set on one image: occupied grid cells, the central extents along both image axes and along the principal
    axes (minor_extent_px = the smallest of them), the robust bounding-box share and the number of distinct locations."""
    p = np.asarray(p, float).reshape(-1, 2); out = dict(points=int(len(p)), unique_xy=int(len(np.unique(np.round(p, 2), axis=0))) if len(p) else 0, cells=0, extent_x_px=0.0, extent_y_px=0.0, extent_major_px=0.0, extent_minor_px=0.0, minor_extent_px=0.0, robust_bbox_share=0.0)
    if len(p) == 0: return out
    cw = CROP / float(grid); out['cells'] = int(len(np.unique((np.clip(p[:, 1] // cw, 0, grid - 1) * grid + np.clip(p[:, 0] // cw, 0, grid - 1)).astype(int))))
    lo, hi = np.quantile(p, q[0], axis=0), np.quantile(p, q[1], axis=0); ex, ey = float(hi[0] - lo[0]), float(hi[1] - lo[1]); out.update(extent_x_px=ex, extent_y_px=ey, robust_bbox_share=float(ex * ey / (CROP * CROP)))
    if len(p) >= 3:
        c = p - np.median(p, axis=0); w, v = np.linalg.eigh(np.cov(c.T)); pr = p @ v; e = np.quantile(pr, q[1], axis=0) - np.quantile(pr, q[0], axis=0); out.update(extent_minor_px=float(e[0]), extent_major_px=float(e[1]))
    out['minor_extent_px'] = float(min(ex, ey, out['extent_minor_px'])) if len(p) >= 3 else 0.0; return out


def support_ok(s, eff): return bool(s['cells'] >= eff['min_cells'] and s['minor_extent_px'] >= eff['min_minor_extent_px'])


def support_reason(sa, sb, eff):
    w = []
    for side, s in (('source', sa), ('target', sb)):
        if s['cells'] < eff['min_cells']: w.append(f'{side} support {s["cells"]} cells < {eff["min_cells"]}')
        if s['minor_extent_px'] < eff['min_minor_extent_px']: w.append(f'{side} central extent {s["minor_extent_px"]:.1f} px < {eff["min_minor_extent_px"]:.2f} (line / strip / cluster)')
    return '; '.join(w)


def reuse(idx):
    """Unique count and maximum multiplicity of an index list (the review's repeated-target diagnostic)."""
    if not len(idx): return 0, 0
    _, c = np.unique(np.asarray(idx), return_counts=True); return int(len(c)), int(c.max())


def _fit(p1, p2, rules, seed):
    import cv2
    def robust(fn):
        try: return fn()
        except cv2.error: return None, None
    cv2.setRNGSeed(seed); Fm, mF = robust(lambda: cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, rules['ransac_px'], rules['confidence']))
    cv2.setRNGSeed(seed); Hm, mH = robust(lambda: cv2.findHomography(p1, p2, cv2.RANSAC, rules['ransac_px'], confidence=rules['confidence']))
    if Fm is None or Fm.shape != (3, 3): mF = None
    if Hm is None: mH = None
    sF = (mF.ravel() == 1) if mF is not None else np.zeros(len(p1), bool); sH = (mH.ravel() == 1) if mH is not None else np.zeros(len(p1), bool); return sF, sH


def match(ka, da, kb, db, rules, eff, seed):
    """Raw (r4 rule) and effective statistics of one view pair. Returns (record, effective inlier points (p1, p2) or None, their distances).
    The raw part reproduces the frozen matcher's counts (ratio matches, F / H inliers, geometric) and adds the repeated-target diagnostic; the
    effective part applies steps 1-5 of the module docstring."""
    r = dict(eff_version=eff['version'], raw_ratio_matches=0, raw_inl_F=0, raw_inl_H=0, raw_inliers=0, raw_geometric=False, raw_unique_target=0, raw_max_target_reuse=0, raw_unique_source=0,
             eff_tentative=0, eff_inl_F=0, eff_inl_H=0, eff_model='', eff_inliers=0, eff_geometric=False, eff_reason='', eff_cells_a=0, eff_cells_b=0, eff_extent_a_px=0.0, eff_extent_b_px=0.0, eff_bbox_a=0.0, eff_bbox_b=0.0)
    if len(ka) < 8 or len(kb) < 8: r['eff_reason'] = 'too_few_keypoints'; return r, None, None
    good = ratio_matches(da, db, rules['ratio']); r['raw_ratio_matches'] = len(good)
    if len(good) >= 8:
        p1 = np.asarray([ka[g[0]] for g in good], np.float64); p2 = np.asarray([kb[g[1]] for g in good], np.float64); sF, sH = _fit(p1, p2, rules, seed)
        r['raw_inl_F'], r['raw_inl_H'] = int(sF.sum()), int(sH.sum()); sel = sF if r['raw_inl_F'] >= r['raw_inl_H'] else sH; r['raw_inliers'] = int(sel.sum())
        r['raw_geometric'] = bool(r['raw_inliers'] >= rules['min_inliers'] and r['raw_inliers'] / len(good) >= rules['min_inlier_share'])
        r['raw_unique_source'], _ = reuse([g[0] for g, s in zip(good, sel) if s]); r['raw_unique_target'], r['raw_max_target_reuse'] = reuse([g[1] for g, s in zip(good, sel) if s])
    em = dedup(mutual_filter(good, da, db), ka, kb, eff['dedup_px']) if eff.get('mutual', True) else dedup(good, ka, kb, eff['dedup_px']); r['eff_tentative'] = len(em)
    if len(em) < 8: r['eff_reason'] = 'too_few_effective_matches' if r['raw_geometric'] else ('raw: below r4 rule' if len(good) >= 8 else 'too_few_ratio_matches'); return r, None, None
    p1 = np.asarray([ka[g[0]] for g in em], np.float64); p2 = np.asarray([kb[g[1]] for g in em], np.float64); dist = np.asarray([g[2] for g in em]); sF, sH = _fit(p1, p2, rules, seed)
    r['eff_inl_F'], r['eff_inl_H'] = int(sF.sum()), int(sH.sum()); useF = r['eff_inl_F'] >= r['eff_inl_H']; sel = sF if useF else sH; r['eff_model'] = 'F' if useF else 'H'; r['eff_inliers'] = int(sel.sum())
    sa, sb = support(p1[sel], eff['support_grid'], eff['extent_quantiles']), support(p2[sel], eff['support_grid'], eff['extent_quantiles'])
    r.update(eff_cells_a=sa['cells'], eff_cells_b=sb['cells'], eff_extent_a_px=sa['minor_extent_px'], eff_extent_b_px=sb['minor_extent_px'], eff_bbox_a=sa['robust_bbox_share'], eff_bbox_b=sb['robust_bbox_share'])
    why = []
    if not r['raw_geometric']: why.append('raw: below r4 rule')
    if r['eff_inliers'] < eff['min_effective_inliers']: why.append(f'effective inliers {r["eff_inliers"]} < {eff["min_effective_inliers"]} (raw {r["raw_inliers"]}, unique targets {r["raw_unique_target"]})')
    sw = support_reason(sa, sb, eff)
    if sw: why.append(sw)
    r['eff_geometric'] = not why; r['eff_reason'] = '; '.join(why); return r, (p1[sel], p2[sel]), dist[sel]


def depth_points(pts, dist, grid=33):
    """Effective inliers collapsed to unique (source cell, target cell) pairs of the 33 x 33 depth grid (lowest descriptor distance kept)."""
    p1, p2 = pts; ca = (np.clip((p1[:, 1] * grid / CROP).astype(int), 0, grid - 1) * grid + np.clip((p1[:, 0] * grid / CROP).astype(int), 0, grid - 1)); cb = (np.clip((p2[:, 1] * grid / CROP).astype(int), 0, grid - 1) * grid + np.clip((p2[:, 0] * grid / CROP).astype(int), 0, grid - 1))
    order = np.argsort(dist, kind='stable'); seen = set(); keep = []
    for i in order:
        k = (int(ca[i]), int(cb[i]))
        if k in seen: continue
        seen.add(k); keep.append(i)
    keep = np.sort(np.asarray(keep, int)); return (p1[keep], p2[keep])


def pair_task(pid, vps, F, rules, eff, seed, depth_check):
    """Effective-support pano-pair verdict over its view pairs (the r4 _pair_task structure: the geometric view pair with most EFFECTIVE inliers is
    the corresponding pair and alone receives the depth check). depth_check(ga, gb, pts, seed) is the frozen r4 check. Returns (summary, view records)."""
    res = []; best = None
    for ga, gb in vps:
        ka, da, _ = F[ga]; kb, db, _ = F[gb]; r, pts, dist = match(ka, da, kb, db, rules, eff, seed); r.update(gi_a=ga, gi_b=gb, pair_id=pid); res.append(r)
        if r['eff_geometric'] and (best is None or r['eff_inliers'] > best[0]['eff_inliers']): best = (r, pts, dist)
    summ = dict(pair_id=pid, eff_version=eff['version'], eff_corresponding_a='', eff_corresponding_b='', eff_inliers=0, eff_geometric=False, eff_status='geometric_failed', eff_reason='', eff_depth_points=0, eff_median_rel_err=np.nan, eff_depth_reason='')
    if best is None:
        rs = [r['eff_reason'] for r in res if r['raw_geometric']] or [r['eff_reason'] for r in res]; summ['eff_reason'] = (pd_mode(rs) if rs else 'no_view_pairs'); return summ, res
    r, pts, dist = best; dp = depth_points(pts, dist, eff['depth_grid']) if eff.get('depth_unique_cells', True) else pts; d = depth_check(r['gi_a'], r['gi_b'], dp, seed)
    summ.update(eff_corresponding_a=r['gi_a'], eff_corresponding_b=r['gi_b'], eff_inliers=r['eff_inliers'], eff_geometric=True, eff_status=d['depth_status'] or 'geometric_only', eff_reason=d['depth_reason'], eff_depth_points=int(d['depth_points']), eff_median_rel_err=d['median_rel_err'], eff_depth_reason=d['depth_reason'], eff_unique_depth_cells=int(len(dp[0])), eff_pose_inliers=int(d.get('pose_inliers', 0)))
    return summ, res


def pd_mode(xs):
    vals, cnt = np.unique(np.asarray(xs, dtype=object).astype(str), return_counts=True); return str(vals[np.argmax(cnt)])
