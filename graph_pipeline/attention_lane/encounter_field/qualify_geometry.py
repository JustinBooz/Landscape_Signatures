"""Qualified geometry for the principal strata (review findings F1 / E4): the correspondence check's stored SIFT features of the eligible views are
re-matched with its own function (place_model/eval2/correspondence._match_views: ratio test, fundamental / homography RANSAC, the same rules and
seed) for the pairs it ESTABLISHED, giving the inlier point coordinates it did not store. Cells holding an inlier are the qualified shared-surface
support of that view; the rest of the view is UNSUPPORTED (not 'unobserved'). This is qualification / scoring evidence derived from both images and
is never passed to a predictor. Bounded: a few pairs, CPU, seconds; nothing is downloaded or extracted."""
import sys
from pathlib import Path
import numpy as np
from .common import CORRESPONDENCE, LANE, GRID, sha_file
from .metrics import inlier_supported_cells


def _corr():
    p = str(LANE / 'place_model/eval2')
    if p not in sys.path: sys.path.insert(0, p)
    import correspondence as CR; return CR


def load_features(global_indices):
    """{native global index: (keypoints (K, 2) crop px, descriptors (K, 128), pixel_ok)} from the stored feature shards, for the requested views only."""
    want = set(int(g) for g in global_indices); out = {}; shards = {}
    for f in sorted((CORRESPONDENCE / 'features').glob('*.npz')):
        with np.load(f) as z:
            g = z['global_index']; hit = np.flatnonzero(np.isin(g, list(want)))
            if len(hit) == 0: continue
            off, kp, d, ok = z['offsets'], z['kp'], z['desc'], z['pixel_ok']; shards[f.name] = sha_file(f)
            for j in hit: out[int(g[j])] = (kp[off[j]:off[j + 1]].copy(), d[off[j]:off[j + 1]].copy(), bool(ok[j]))
    missing = sorted(want - set(out))
    if missing: raise ValueError(f'correspondence features absent for views {missing[:5]}')
    return out, shards


def inlier_cells(gi_context, gi_target, seed=20261012):
    """Re-match one established view pair with the correspondence check's function; returns (cells_context (N,) bool, cells_target (N,) bool, record)."""
    CR = _corr(); F, shards = load_features([gi_context, gi_target]); CR._G['F'] = F
    r, pts = CR._match_views(int(gi_context), int(gi_target), seed)
    if pts is None or not r['geometric']: return None, None, dict(r, shards=shards, correspondence_code_sha256=sha_file(LANE / 'place_model/eval2/correspondence.py'), status='not_geometric_on_rematch')
    p1, p2 = pts; return inlier_supported_cells(p1), inlier_supported_cells(p2), dict(r, shards=shards, correspondence_code_sha256=sha_file(LANE / 'place_model/eval2/correspondence.py'), status='geometric', inlier_points=int(len(p1)), cells_context=int(inlier_supported_cells(p1).sum()), cells_target=int(inlier_supported_cells(p2).sum()), seed=seed)
