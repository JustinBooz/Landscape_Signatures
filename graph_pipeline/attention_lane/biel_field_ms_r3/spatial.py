"""Sparse geographic indexing over camera positions: capture-level KD-trees, the scale ladder (metric radii and support scales of k nearest
captures), overlapping lattice neighbourhoods, and bounded member sampling. No dense all-pairs matrix is ever formed: every query is a
KD-tree ball / k-nearest query, and members are subsampled to a fixed cap for any O(n^2) statistic.

Scale ladder (recipe s.1): metric radii are a dyadic ladder from the finest radius at which typical observation locations have another
capture to the footprint scale; support scales are k nearest captures, k = 1, 2, 4, ... All rungs are reported with their support; a rung is
never dropped as 'insignificant'; an individual neighbourhood with fewer than two captures has an undefined distribution (badged), not a
fallback."""
import numpy as np
from scipy.spatial import cKDTree

METRIC_RADII_M = (12.5, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0)
SUPPORT_K = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


class CaptureIndex:
    """Capture-level points of a row subset: one point per capture (the mean camera position of its views; views of a capture share the
    position up to float32 rounding), with the capture's rows and per-row capture weights (1 / views; mean 1 over the subset)."""
    def __init__(self, coords, capture, idx, campaign=None, provider=None):
        idx = np.asarray(idx, np.int64); self.idx = idx; cap = capture[idx]; order = np.argsort(cap, kind='stable'); idx_s = idx[order]; cap_s = cap[order]
        u, start, cnt = np.unique(cap_s, return_index=True, return_counts=True); self.capture_ids = u; self.start = start; self.count = cnt; self.rows_by_capture = idx_s
        self.xy = np.add.reduceat(coords[idx_s], start, axis=0) / cnt[:, None]; self.tree = cKDTree(self.xy)
        self.campaign = campaign[idx_s[start]] if campaign is not None else None; self.provider = provider[idx_s[start]] if provider is not None else None
        self.n_captures = len(u); self.row_weight = np.repeat(1.0 / cnt, cnt)   # aligned with rows_by_capture
        self.capture_of_row = capture   # table capture codes by table row (for capture-cluster estimators)

    def capture_rows(self, ci):
        """Row indices (into the table) and per-row weights (1 / views, so each capture totals 1) of capture positions ci (array)."""
        ci = np.asarray(ci, np.int64)
        if not len(ci): return np.zeros(0, np.int64), np.zeros(0)
        sl = [np.arange(self.start[c], self.start[c] + self.count[c]) for c in ci]; s = np.concatenate(sl); return self.rows_by_capture[s], self.row_weight[s]

    def ball(self, xy, r, exclude_capture=None):
        """Capture positions within radius r of each query point (list of arrays); exclude_capture (per query, table capture id) is removed."""
        res = self.tree.query_ball_point(np.atleast_2d(xy), r, return_sorted=True); out = []
        for q, lst in enumerate(res):
            a = np.asarray(lst, np.int64)
            if exclude_capture is not None and len(a): a = a[self.capture_ids[a] != exclude_capture[q]]
            out.append(a)
        return out

    def knn(self, xy, k, exclude_capture=None):
        """The k nearest capture positions of each query (excluding the query's own capture if given) and the radius reached (m)."""
        xy = np.atleast_2d(xy); kk = min(self.n_captures, k + (1 if exclude_capture is not None else 0)); d, a = self.tree.query(xy, k=kk)
        d, a = np.atleast_2d(d).reshape(len(xy), -1), np.atleast_2d(a).reshape(len(xy), -1); out, rad = [], []
        for q in range(len(xy)):
            m = np.ones(a.shape[1], bool)
            if exclude_capture is not None: m &= self.capture_ids[a[q]] != exclude_capture[q]
            sel = a[q][m][:k]; out.append(sel); rad.append(float(d[q][m][:k].max()) if len(sel) else np.nan)
        return out, np.asarray(rad)


def ladder_support(index, xy, capture_of_query, campaign_of_query=None, radii=METRIC_RADII_M, ks=SUPPORT_K, sample=None, seed=0):
    """Support of every rung at query positions (other captures only): captures / campaigns / providers per metric radius, and the radius
    reached by k nearest captures. sample: bounded query subsample for the report (seeded)."""
    q = np.arange(len(xy))
    if sample is not None and len(q) > sample: q = np.sort(np.random.default_rng(seed).choice(len(q), sample, replace=False))
    out = dict(queries=int(len(q)), metric={}, support={})
    for r in radii:
        balls = index.ball(xy[q], r, capture_of_query[q]); ncap = np.array([len(b) for b in balls])
        ncamp = np.array([len(np.unique(index.campaign[b])) if index.campaign is not None and len(b) else 0 for b in balls])
        nprov = np.array([len(np.unique(index.provider[b])) if index.provider is not None and len(b) else 0 for b in balls])
        oc = np.array([len(np.unique(index.campaign[b][index.campaign[b] != campaign_of_query[i]])) if campaign_of_query is not None and len(b) else 0 for i, b in zip(q, balls)]) if campaign_of_query is not None else None
        out['metric'][str(r)] = dict(radius_m=r, captures=_q(ncap), campaigns=_q(ncamp), providers=_q(nprov), share_ge2_captures=float((ncap >= 2).mean()), share_zero=float((ncap == 0).mean()),
                                     other_campaign_captures=_q(oc) if oc is not None else None, share_with_other_campaign=float((oc > 0).mean()) if oc is not None else None)
    for k in ks:
        _, rad = index.knn(xy[q], k, capture_of_query[q]); out['support'][str(k)] = dict(k=k, radius_m=_q(rad))
    return out


def _q(a):
    a = np.asarray(a, np.float64); a = a[np.isfinite(a)]
    return dict(mean=float(a.mean()), p10=float(np.quantile(a, .1)), median=float(np.median(a)), p90=float(np.quantile(a, .9)), max=float(a.max())) if len(a) else None


def lattice_nodes(index, r, footprint, min_captures=2):
    """Overlapping neighbourhoods at radius r: disk centres on a square lattice of spacing r over the footprint (each location lies in
    several disks). Only nodes with >= min_captures captures are kept (two captures are the minimum for a distribution with spread); the
    count of lattice points without support is reported. Returns centres (N, 2), members (list of capture-position arrays), report."""
    e0, n0, w = footprint['e_min'], footprint['n_min'], footprint['width_m']; m = int(np.ceil(w / r)) + 1
    g = np.stack(np.meshgrid(e0 + np.arange(m) * r, n0 + np.arange(m) * r, indexing='ij'), -1).reshape(-1, 2)
    # only lattice points within r of some capture can be supported: prefilter by the capture tree
    near = index.tree.query_ball_point(g, r, return_length=True); keep = near >= min_captures; centres = g[keep]
    members = index.tree.query_ball_point(centres, r, return_sorted=True); members = [np.asarray(x, np.int64) for x in members]
    rep = dict(radius_m=float(r), lattice_points=int(len(g)), nodes=int(keep.sum()), unsupported_points=int((near == 0).sum()), single_capture_points=int(((near > 0) & (near < min_captures)).sum()),
               captures_per_node=_q([len(x) for x in members]) if len(members) else None)
    return centres, members, rep


def sample_members(index, members, cap, rng):
    """Capture-uniform subsample of a node's capture positions (each capture equally likely, as capture weights demand), at most cap; then the
    rows of the chosen captures with weights renormalised to sum 1. Returns (rows, weights)."""
    a = members if len(members) <= cap else rng.choice(members, cap, replace=False); rows, w = index.capture_rows(np.sort(a)); return rows, w / w.sum()
