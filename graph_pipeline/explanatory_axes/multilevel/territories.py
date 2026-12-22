"""Contiguous geographic territories of the geographic challenge (amendment §4.4): stage `territories`.

"Replace the randomly scattered validation/test tiles with five contiguous coordinate territories. Construct them from
fit-capture coordinates and capture mass only, before inspecting outcomes. Recursively partition the LV95 bounding
rectangle: a node needing k leaves splits along its longest populated coordinate extent at the weighted quantile
floor(k/2)/k; recurse to that many left leaves and the remaining right leaves. Keep tied coordinates on one side; choose
the nearest positive-gap cut and record any mass imbalance. Stop and report infeasibility if no separating coordinate
exists. Break axis/coordinate ties lexicographically." Roles: "Hash the five path IDs with purpose geo-territory-role;
the smallest hash is validation, the next is final challenge, the other three are geographic training territory."

Metadata only: coordinates, capture mass and dependence groups; no token, loss or external label. The territories are
rectangles of approximately equal fit-capture mass, not landscape regions. The geographic experiment itself (separate
fitting and selection on geographic-training captures, its own dependence pilot and buffer b_geo) follows the first
capture-track instrument; this stage freezes the territory metadata and the group table it needs:
  geographic training groups at buffer b = capture-track fit groups whose EVERY known member coordinate lies in the three
  training territories and farther than b from the closed validation / challenge rectangles; a group with a member of
  unknown location is excluded from this experiment only; actual member coordinates, never group centroids.
Targets: selection-in-validation, calibration-in-validation, test-in-challenge (their own capture-track partitions).
"""
from __future__ import annotations
import json
import time

import numpy as np

from . import config as C
from . import schema as S
from .store import StageRefused, atomic_json, log, require, rss_gb
from .hashing import hkey

TRACK = S.TRACK_CODE
BUFFERS_M = [0.0, 1000.0, 2500.0, 5000.0, 10000.0, 20000.0]      # descriptive table only; b_geo comes from the pilot
AXES = ('E', 'N')


class Infeasible(StageRefused):
    pass


def _split(coord, w, q):
    """Cut of a node along one axis at the weighted quantile q: among the gaps between consecutive distinct coordinates,
    the one whose left mass is nearest to q (ties: the lower coordinate). Returns (cut, lower, upper, left_mass_share)."""
    order = np.argsort(coord, kind='stable')
    c, ww = coord[order], w[order]
    new = np.flatnonzero(np.diff(c) > 0)                 # index of the last element of each distinct value except the last
    if not len(new):
        raise Infeasible('no separating coordinate exists along the longest populated extent')
    cum = np.cumsum(ww)
    left = cum[new] / cum[-1]
    j = int(np.argmin(np.abs(left - q)))                 # argmin returns the first (lowest coordinate) on ties
    lo, hi = float(c[new[j]]), float(c[new[j] + 1])
    return 0.5 * (lo + hi), lo, hi, float(left[j])


def build_tree(e, n, w, k):
    """Recursive weighted-quantile bisection (amendment §4.4) of the points (e, n) with masses w into k leaves.
    Returns (nodes, leaves): nodes = internal splits in pre-order (path, axis, cut, the two neighbouring coordinates, target
    and achieved left mass share, imbalance); leaves = dicts (path, bounds within the root bounding rectangle, mass share,
    points). Paths are strings of 'L' / 'R' from the root ('' = root)."""
    e, n, w = np.asarray(e, np.float64), np.asarray(n, np.float64), np.asarray(w, np.float64)
    require(len(e) > 0 and np.isfinite(e).all() and np.isfinite(n).all(), 'territories need finite fit coordinates')
    total = float(w.sum())
    nodes, leaves = [], []

    def rec(idx, kk, path, box):
        if kk == 1:
            leaves.append(dict(path=path or 'root', bounds=dict(e_min=box[0], e_max=box[1], n_min=box[2], n_max=box[3]),
                               mass_share=float(w[idx].sum() / total), points=int(len(idx))))
            return
        ext = (float(e[idx].max() - e[idx].min()), float(n[idx].max() - n[idx].min()))
        axis = 0 if ext[0] >= ext[1] else 1               # tie: E before N (lexicographic)
        require(ext[axis] > 0, 'no separating coordinate exists: all points of a node coincide')
        kl = kk // 2
        q = kl / kk
        coord = (e if axis == 0 else n)[idx]
        cut, lo, hi, left = _split(coord, w[idx], q)
        nodes.append(dict(path=path or 'root', leaves=kk, axis=AXES[axis], extent_e_m=ext[0], extent_n_m=ext[1], cut=cut,
                          lower_coordinate=lo, upper_coordinate=hi, gap_m=hi - lo, target_left_share=q,
                          left_share=left, imbalance=left - q, points=int(len(idx))))
        m = coord < cut
        bl, br = list(box), list(box)
        if axis == 0:
            bl[1], br[0] = cut, cut
        else:
            bl[3], br[2] = cut, cut
        rec(idx[m], kl, path + 'L', tuple(bl))
        rec(idx[~m], kk - kl, path + 'R', tuple(br))

    rec(np.arange(len(e)), int(k), '', (float(e.min()), float(e.max()), float(n.min()), float(n.max())))
    return nodes, leaves


def assign(e, n, nodes, leaves):
    """Leaf index of each point by the cut comparisons alone (so points outside the fit bounding rectangle fall into the
    outer territory on their side); -1 for a non-finite coordinate."""
    e, n = np.asarray(e, np.float64), np.asarray(n, np.float64)
    split = {d['path']: d for d in nodes}
    index = {l['path']: i for i, l in enumerate(leaves)}
    out = np.full(len(e), -1, np.int8)
    known = np.isfinite(e) & np.isfinite(n)

    def rec(idx, path):
        key = path or 'root'
        if key in index and key not in split:
            out[idx] = index[key]
            return
        d = split[key]
        m = (e if d['axis'] == 'E' else n)[idx] < d['cut']
        rec(idx[m], path + 'L')
        rec(idx[~m], path + 'R')

    rec(np.flatnonzero(known), '')
    return out


def roles(leaves):
    """Roles by hash rank of the path IDs (purpose geo-territory-role): validation, challenge, then training."""
    purpose = C.CONTRACT['territories']['value']['purpose']
    h = [hkey(purpose, l['path']) for l in leaves]
    order = np.argsort(np.array(h, dtype=np.uint64), kind='stable')
    names = C.CONTRACT['territories']['value']['roles']
    out = [None] * len(leaves)
    for rank, i in enumerate(order):
        out[int(i)] = names[rank] if rank < len(names) else 'train'
    return out, [int(x) for x in h]


def rect_distance(e, n, b):
    """Distance from points to the closed rectangle b (0 inside)."""
    dx = np.maximum(np.maximum(b['e_min'] - e, e - b['e_max']), 0.0)
    dy = np.maximum(np.maximum(b['n_min'] - n, n - b['n_max']), 0.0)
    return np.hypot(dx, dy)


def group_table(group, e, n, terr, role_of, leaves):
    """Per dependence group, from its members' ACTUAL coordinates: territories touched (bitmask), whether every known
    member lies in training territories, whether a member has no coordinate, and the minimum distance of any member to the
    closed validation / challenge rectangles."""
    import pandas as pd
    gid, inv = np.unique(group, return_inverse=True)
    G = len(gid)
    known = terr >= 0
    mask = np.zeros(G, np.int64)
    np.bitwise_or.at(mask, inv[known], (1 << terr[known].astype(np.int64)))
    train_bits = sum(1 << i for i, r in enumerate(role_of) if r == 'train')
    unknown = np.zeros(G, bool)
    unknown[np.unique(inv[~known])] = True
    d = np.full(len(e), np.inf)
    for i, r in enumerate(role_of):
        if r != 'train':
            d[known] = np.minimum(d[known], rect_distance(e[known], n[known], leaves[i]['bounds']))
    dmin = np.full(G, np.inf)
    np.minimum.at(dmin, inv[known], d[known])
    return pd.DataFrame(dict(group_id=gid, territory_mask=mask, all_in_train=(mask & ~train_bits) == 0,
                             unknown_member_coordinate=unknown, min_dist_reserved_m=dmin,
                             n_territories=np.array([bin(int(x)).count('1') for x in mask], np.int8)))


def geo_training_groups(groups, b):
    """Groups admissible for geographic refits at buffer b (amendment §4.4): every known member in the training territories,
    farther than b from the reserved rectangles, and no member of unknown location. Capture-track membership (fit) is
    applied by the caller."""
    g = groups
    return g['all_in_train'].to_numpy() & (~g['unknown_member_coordinate'].to_numpy()) & (g['min_dist_reserved_m'].to_numpy() > b) \
        & (g['territory_mask'].to_numpy() != 0)


def run(store, args):
    """Stage `territories`: territory tree, roles, per-capture and per-group tables, masses by track and the descriptive
    retained-mass table; frozen before any geographic model comparison."""
    import pandas as pd
    import pyarrow.parquet as pq
    rule = C.require_amendment('geographic_holdout_dependence', store.gen)
    t0 = time.time()
    store.verify('partitions')
    k = int(C.CONTRACT['territories']['value']['n'])
    cols = ['capture_id', 'group_id', 'capture_supported', 'capture_e', 'capture_n', 'capture_track', 'population',
            'source_code', 'coord_basis']
    cap = pq.read_table(store.out / 'captures_partition.parquet', columns=cols).to_pandas()
    cap = cap[cap['population']].reset_index(drop=True)
    e, n = cap['capture_e'].to_numpy(np.float64), cap['capture_n'].to_numpy(np.float64)
    fit = (cap['capture_track'].to_numpy() == TRACK['fit']) & cap['capture_supported'].to_numpy()
    require(fit.any(), 'no supported fit capture')
    require(np.isfinite(e[fit]).all() and np.isfinite(n[fit]).all(), 'supported fit captures without coordinates')
    with store.progress('territories', total=4, unit='steps', dependency='partitions') as pg:
        w = np.full(int(fit.sum()), 1.0)                                   # equal mass per supported fit capture
        nodes, leaves = build_tree(e[fit], n[fit], w, k)
        role_of, hashes = roles(leaves)
        for l, r, h in zip(leaves, role_of, hashes):
            l.update(role=r, role_hash=h)
        pg.update(add=1, force=True)
        terr = assign(e, n, nodes, leaves)
        groups = group_table(cap['group_id'].to_numpy(np.int64), e, n, terr, role_of, leaves)
        gtrack = cap.groupby('group_id')['capture_track'].first()
        groups['capture_track'] = gtrack.reindex(groups['group_id']).to_numpy(np.int8)
        pg.update(add=1, force=True)
        sup = cap['capture_supported'].to_numpy()
        track = cap['capture_track'].to_numpy()
        by = {}
        for name, code in TRACK.items():
            m = sup & (track == code)
            tot = max(int(m.sum()), 1)
            by[name] = {l['path']: dict(captures=int((m & (terr == i)).sum()), share=float((m & (terr == i)).sum() / tot),
                                        role=l['role']) for i, l in enumerate(leaves)}
        role_idx = {r: [i for i, x in enumerate(role_of) if x == r] for r in ('validation', 'challenge', 'train')}
        targets = dict(
            selection_in_validation=int((sup & (track == TRACK['selection']) & np.isin(terr, role_idx['validation'])).sum()),
            calibration_in_validation=int((sup & (track == TRACK['calibration']) & np.isin(terr, role_idx['validation'])).sum()),
            test_in_challenge=int((sup & (track == TRACK['test']) & np.isin(terr, role_idx['challenge'])).sum()))
        gfit = groups['capture_track'].to_numpy() == TRACK['fit']
        g_of = pd.Series(np.arange(len(groups)), index=groups['group_id'].to_numpy())
        cap_g = g_of.reindex(cap['group_id']).to_numpy()
        nfit = int(fit.sum())
        retained = {}
        for b in BUFFERS_M:
            ok = geo_training_groups(groups, b) & gfit
            m = fit & ok[cap_g]
            comp = {S.SOURCES[int(c)]: int(v) for c, v in zip(*np.unique(cap['source_code'].to_numpy()[m], return_counts=True))}
            cb = {S.COORD_BASIS[int(c)]: int(v) for c, v in zip(*np.unique(cap['coord_basis'].to_numpy()[m], return_counts=True))}
            retained[str(int(b))] = dict(groups=int(ok.sum()), captures=int(m.sum()), fit_mass_share=float(m.sum() / nfit),
                                         by_source=comp, by_coord_basis=cb)
        pg.update(add=1, force=True)
        d = store.out / 'territories'
        d.mkdir(parents=True, exist_ok=True)
        tcap = pd.DataFrame(dict(capture_id=cap['capture_id'].to_numpy(), territory=terr,
                                 role=np.array(role_of + ['unknown'], dtype=object)[terr]))
        tmp = d / 'capture_territory.parquet.tmp'
        tcap.to_parquet(tmp, index=False); tmp.replace(d / 'capture_territory.parquet')
        tmp = d / 'group_territory.parquet.tmp'
        groups.to_parquet(tmp, index=False); tmp.replace(d / 'group_territory.parquet')
        fit_groups = int(gfit.sum())
        out = dict(generation=store.gen.name, smoke=store.gen.smoke, rule=C.CONTRACT['territories'],
                   uncertified=bool(rule.get('placeholder')), population='supported capture-track fit captures, equal mass',
                   fit_captures=nfit, bounding_rectangle=dict(e_min=float(e[fit].min()), e_max=float(e[fit].max()),
                                                              n_min=float(n[fit].min()), n_max=float(n[fit].max())),
                   nodes=nodes, territories=leaves, supported_captures_by_track=by, targets=targets,
                   groups=dict(total=int(len(groups)), fit=fit_groups,
                               fit_touching_several_territories=int((gfit & (groups['n_territories'].to_numpy() > 1)).sum()),
                               unknown_member_coordinate=int(groups['unknown_member_coordinate'].sum())),
                   geographic_training_retained_by_buffer_m=retained,
                   note='retained mass is descriptive at these buffers; the buffer of the geographic experiment (b_geo) comes '
                        'from its own training-only dependence pilot (amendment §4.4). Outer territories are open: a capture '
                        'outside the fit bounding rectangle falls into the outer territory on its side.',
                   elapsed_s=time.time() - t0, memory=rss_gb())
        atomic_json(d / 'territories.json', out)
        pg.update(add=1, force=True)
    store.write_receipt('territories', [d / 'territories.json', d / 'capture_territory.parquet', d / 'group_territory.parquet'],
                        split_sha256=(store.read_receipt('partitions') or {}).get('split_sha256'), started=t0,
                        counts=dict(territories=len(leaves), fit_captures=nfit, targets=targets,
                                    retained_fit_share_b0=retained['0']['fit_mass_share']))
    log('territories', 'territories ' + ', '.join(f"{l['path']}:{l['role']}:{100 * l['mass_share']:.1f}%" for l in leaves))
