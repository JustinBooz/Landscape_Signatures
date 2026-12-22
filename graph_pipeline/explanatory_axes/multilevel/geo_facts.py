"""Geographic engineering facts from the ledgers (metadata only: no tokens, no fit, no decision).

Contract correction 7: "every measurement quoted below is re-established by a production receipt". This diagnostic
re-establishes the planning-session measurements under "Engineering facts that bound these designs" that concern
geography, on the frozen capture-track partition:
  lengths       the six candidate lengths as registered in spec §4.3 (10th / 50th / 90th percentiles of positive
                distances to the nearest other dependence group, and of 100,000 hashed random training-capture pairs);
  landmarks     the literal landmark hierarchy (8,192 unique training coordinates by coordinate hash, farthest-point
                traversal, 256 doubled) and the distance of captures to their nearest landmark;
  represented   the share of prior variance the landmarks represent, ||R^-1 k(Z, s)||^2 (1 - omitted kernel energy,
                review §1, uncentred form), per length and landmark count, capture-weighted on training and selection
                captures; the lengths of the planning table are measured beside the registered candidates;
  tiles         retained fit mass against the buffer under the hashed 10-km tile reservation of the planning notes;
  blocks        occupied and effective block counts of group-median blocks at 10, 20 and 40 km.
Everything geographic here is the literal pre-review text or a planning-note placeholder, measured so that the amended
specification (PENDING local_geographic_representation, geographic_holdout_dependence) can be written against receipts.
Nothing is frozen by this module: no landmark set, length, territory or block scheme is adopted.

Run from graph_pipeline/:  python -m explanatory_axes.multilevel.geo_facts --gen <generation> [--threads N]
Writes <out>/diagnostics/geo_facts.json and geo_facts.receipt.json (bound to the partitions receipt and this code).
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import config as C
from .store import Store, atomic_json, log, require, rss_gb, sha, clean, MODULE_DIR
from .hashing import hkeys, stream
from . import schema as S

TRACK = S.TRACK_CODE
EVAL_CAPTURES = 16384                 # hashed evaluation captures per stream for the representability means
PLANNING_LENGTHS_M = [50.0, 300.0, 1000.0, 3000.0, 10000.0, 35000.0, 95000.0, 190000.0]   # solver note I5 table
LANDMARK_RUNGS = [256, 512, 1024, 2048, 4096, 8192]
BUFFERS_M = [0.0, 1000.0, 2500.0, 5000.0, 10000.0, 20000.0]
TILE_M = 10000.0
RESERVED_SHARE = 0.4                  # planning notes: hashed 20 % validation + 20 % challenge tiles
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def pct(x, w=None, q=PCTS):
    """Percentiles (inverse CDF, lower value) of x under optional weights; returns {q: value}."""
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {int(k): None for k in q}
    order = np.argsort(x, kind='stable')
    xs = x[order]
    cw = np.cumsum(np.ones(len(xs)) if w is None else np.asarray(w, np.float64)[order])
    cw /= cw[-1]
    return {int(k): float(xs[min(len(xs) - 1, int(np.searchsorted(cw, k / 100.0, side='left')))]) for k in q}


def nearest_other_group(xy, group, workers):
    """Per point: distance to the nearest point of another group (zero distances allowed: 'd') and to the nearest point of
    another group at positive distance ('dpos'). k-d tree with growing k; the last round uses k = group size + 64, which
    always contains points of other groups."""
    from scipy.spatial import cKDTree
    n = len(xy)
    tree = cKDTree(xy)
    d = np.full(n, np.inf)
    dpos = np.full(n, np.inf)
    todo = np.arange(n)
    gsize = np.bincount(group)[group]
    rounds = []
    for k in (8, 64, 512, 4096, None):
        if not len(todo):
            break
        if k is None:
            k = int(min(n, gsize[todo].max() + 64))
        k = int(min(k, n))
        step = int(min(400000, max(256, 64_000_000 // k)))            # bounds a round's neighbour arrays to about 1 GB
        for a in range(0, len(todo), step):
            ix = todo[a:a + step]
            dist, nb = tree.query(xy[ix], k=k, workers=workers)
            other = group[nb] != group[ix][:, None]
            dd = np.where(other, dist, np.inf)
            d[ix] = np.minimum(d[ix], dd.min(1))
            dp = np.where(other & (dist > 0), dist, np.inf)
            dpos[ix] = np.minimum(dpos[ix], dp.min(1))
        left = todo[~np.isfinite(dpos[todo])]
        rounds.append(dict(k=k, queried=int(len(todo)), unresolved=int(len(left))))
        if k >= n:
            break
        todo = left
    return d, dpos, rounds


def point_rect_distance(e, n, tx, ty, side):
    """Distance from points (e, n) to the tile rectangles with integer origins (tx, ty) of the given side (0 inside)."""
    dx = np.maximum(np.maximum(tx * side - e, e - (tx + 1) * side), 0.0)
    dy = np.maximum(np.maximum(ty * side - n, n - (ty + 1) * side), 0.0)
    return np.hypot(dx, dy)


def tile_facts(e, n, group, mass):
    """Retained fit mass against the buffer under the hashed 10-km tile reservation of the planning notes (a placeholder
    scheme, measured not adopted): a tile (tx, ty) is reserved when H('geo-tile', 'tx_ty')/2^64 < 0.4. Reported for
    reservations drawn over occupied tiles only and over every tile of the bounding box; with and without the removal of
    whole groups that have a capture inside a reserved tile."""
    tx = np.floor(e / TILE_M).astype(np.int64)
    ty = np.floor(n / TILE_M).astype(np.int64)
    out = {}
    occupied = np.unique(np.stack([tx, ty], 1), axis=0)
    box = np.array([(x, y) for x in range(tx.min() - 2, tx.max() + 3) for y in range(ty.min() - 2, ty.max() + 3)], np.int64)
    for name, tiles in (('occupied_tiles', occupied), ('bounding_box_tiles', box)):
        u = hkeys('geo-tile', [f'{a}_{b}' for a, b in tiles]).astype(np.float64) / 2.0 ** 64
        res = {(int(a), int(b)) for (a, b), r in zip(tiles, u < RESERVED_SHARE) if r}
        dmin = np.full(len(e), np.inf)
        for ox in range(-3, 4):
            for oy in range(-3, 4):
                keys = _in_set(tx + ox, ty + oy, res)
                if keys.any():
                    dd = point_rect_distance(e[keys], n[keys], tx[keys] + ox, ty[keys] + oy, TILE_M)
                    dmin[keys] = np.minimum(dmin[keys], dd)
        inside = _in_set(tx, ty, res)
        crossing = np.zeros(group.max() + 1, bool)
        crossing[np.unique(group[inside])] = True
        cross = crossing[group]
        tot = mass.sum()
        out[name] = dict(tiles=int(len(tiles)), reserved_tiles=int(len(res)),
                         fit_mass_inside_reserved=float(mass[inside].sum() / tot),
                         fit_mass_in_crossing_groups=float(mass[cross].sum() / tot),
                         retained_by_buffer={str(int(b)): dict(
                             distance_only=float(mass[(~inside) & (dmin > b)].sum() / tot),
                             and_group_not_crossing=float(mass[(~inside) & (~cross) & (dmin > b)].sum() / tot))
                             for b in BUFFERS_M},
                         note='distance = point to nearest reserved tile rectangle; buffers above 30 km are not resolved')
    return out


def _in_set(ax, ay, pairs):
    """Vectorised membership of integer pairs in a set of (x, y)."""
    if not pairs:
        return np.zeros(len(ax), bool)
    arr = np.array(sorted(pairs), np.int64)
    off = 1 << 20
    keys = np.sort((arr[:, 0] + off) * (1 << 22) + (arr[:, 1] + off))
    q = (ax + off) * (1 << 22) + (ay + off)
    pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
    return keys[pos] == q


def block_facts(groups, captures_supported_by_group, tracks):
    """Occupied and effective counts of group-median blocks (K_eff = (sum N)^2 / sum N^2 over blocks, N = supported
    captures of the groups assigned to the block), at 10, 20 and 40 km, for all captures and per capture track."""
    out = {}
    for side in (10000.0, 20000.0, 40000.0):
        bx = np.floor(groups['median_e'].to_numpy() / side).astype(np.int64)
        by = np.floor(groups['median_n'].to_numpy() / side).astype(np.int64)
        key = (bx + (1 << 20)) * (1 << 22) + (by + (1 << 20))
        rec = {}
        for name, sel in [('all', np.ones(len(groups), bool))] + [(t, groups['capture_track'].to_numpy() == TRACK[t]) for t in tracks]:
            nb = np.bincount(np.unique(key[sel], return_inverse=True)[1], weights=captures_supported_by_group[sel])
            nb = nb[nb > 0]
            rec[name] = dict(occupied=int(len(nb)), effective=float(nb.sum() ** 2 / (nb ** 2).sum()) if len(nb) else None,
                             largest_block_share=float(nb.max() / nb.sum()) if len(nb) else None)
        out[f'{int(side // 1000)}km'] = rec
    return out


def represented_table(pool_fpt, lengths, eval_sets, device='cpu'):
    """Mean and quantiles of ||R^-1 k(Z, s)||^2 per length and nested landmark count: with landmarks in traversal order the
    leading m x m block of the Cholesky factor is the factor of the first m landmarks, so one triangular solve at the
    largest count gives every nested count as a cumulative sum of squares."""
    import torch
    from . import geo as G
    Z = torch.as_tensor(pool_fpt, dtype=torch.float64, device=device)
    rungs = [m for m in LANDMARK_RUNGS if m <= len(Z)]
    out = {}
    for L in lengths:
        K = G.matern32(G.dist(Z, Z), L)
        R = torch.linalg.cholesky(K + G.JITTER * torch.eye(len(Z), dtype=torch.float64, device=device))
        row = {}
        for name, xy in eval_sets.items():
            acc = []
            for a in range(0, len(xy), 2048):
                c = torch.as_tensor(xy[a:a + 2048], dtype=torch.float64, device=device)
                y = torch.linalg.solve_triangular(R, G.matern32(G.dist(c, Z), L).T, upper=False)      # (m, batch)
                acc.append(torch.cumsum(y * y, 0)[torch.as_tensor(rungs) - 1].T.cpu().numpy())          # (batch, rungs)
            rho = np.concatenate(acc, 0)
            row[name] = {str(m): dict(mean=float(rho[:, j].mean()), p10=float(np.quantile(rho[:, j], 0.1)),
                                      p50=float(np.quantile(rho[:, j], 0.5)), p90=float(np.quantile(rho[:, j], 0.9)),
                                      share_at_least_0_5=float((rho[:, j] >= 0.5).mean()),
                                      share_at_least_0_9=float((rho[:, j] >= 0.9).mean()))
                         for j, m in enumerate(rungs)}
        out[f'{L:.6g}'] = row
    return out, rungs


def run(store, threads=8):
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    from . import geo as G
    t0 = time.time()
    torch.set_num_threads(int(threads))
    rp = store.verify('partitions')
    out = store.out
    cols = ['capture_id', 'capture_key', 'group_id', 'capture_supported', 'capture_e', 'capture_n', 'capture_track',
            'dev_sample_rank', 'population', 'identity_stratum']
    cap = pq.read_table(out / 'captures_partition.parquet', columns=cols).to_pandas()
    cap = cap[cap['population'] & cap['capture_supported']].reset_index(drop=True)
    require(np.isfinite(cap['capture_e']).all() and np.isfinite(cap['capture_n']).all(), 'captures without coordinates')
    fit = cap[cap['capture_track'] == TRACK['fit']].reset_index(drop=True)
    sel = cap[cap['capture_track'] == TRACK['selection']].reset_index(drop=True)
    log('geo_facts', f'{len(cap):,} supported captures; fit {len(fit):,}, selection {len(sel):,}; RSS {rss_gb()["rss"]} GB')
    xy = np.stack([fit['capture_e'].to_numpy(np.float64), fit['capture_n'].to_numpy(np.float64)], 1)
    grp = np.unique(fit['group_id'].to_numpy(np.int64), return_inverse=True)[1]
    res = dict(generation=store.gen.name, smoke=store.gen.smoke, scope='supported captures of the capture-track fit '
               'partition (training); selection captures only as evaluation locations of the representability table',
               counts=dict(supported=int(len(cap)), fit=int(len(fit)), selection=int(len(sel)), fit_groups=int(grp.max() + 1)))

    # ---- candidate lengths as registered (spec §4.3)
    d, dpos, rounds = nearest_other_group(xy, grp, int(threads))
    pos = d > 0
    gmin = np.full(grp.max() + 1, np.inf)
    np.minimum.at(gmin, grp, np.where(pos, d, np.inf))
    gmin_pos = np.full(grp.max() + 1, np.inf)
    np.minimum.at(gmin_pos, grp, dpos)
    n = len(xy)
    c = np.arange(C.CONTRACT['length_pairs']['value'], dtype=np.uint64)
    ia = (stream('length-pairs-a', c) % np.uint64(n)).astype(np.int64)
    ib = (stream('length-pairs-b', c) % np.uint64(n)).astype(np.int64)
    keep = ia != ib
    dp = np.hypot(*(xy[ia[keep]] - xy[ib[keep]]).T)
    q = C.CONTRACT['length_percentiles']['value']
    near = pct(d[pos], q=q)
    pairs = pct(dp[dp > 0], q=q)
    lengths = sorted({round(v, 6) for v in list(near.values()) + list(pairs.values())})
    strata = {}
    st = fit['identity_stratum'].to_numpy()
    for name, code in S.STRATUM_CODE.items():
        m = (st == code) & pos
        strata[name] = dict(captures=int((st == code).sum()), positive=int(m.sum()), percentiles=pct(d[m], q=q))
    res['lengths'] = dict(
        rule='spec §4.3: 10th/50th/90th percentiles of positive distances to the nearest other dependence group, and of '
             '100,000 hashed random training-capture pairs; deduplicated',
        nearest_other_group=dict(
            per_capture=dict(percentiles=near, all_percentiles=pct(d[pos]), captures=int(n), zero_distance=int((~pos).sum()),
                             zero_share=float((~pos).mean())),
            per_capture_nearest_positive=dict(percentiles=pct(dpos[np.isfinite(dpos)], q=q),
                                              all_percentiles=pct(dpos[np.isfinite(dpos)]),
                                              note='nearest other-group capture at positive distance (alternative reading)'),
            per_group=dict(percentiles=pct(gmin[np.isfinite(gmin)], q=q), groups=int(np.isfinite(gmin).sum()),
                           note='minimum over the group\'s captures (solver I15: per capture or per group is open)'),
            per_group_nearest_positive=dict(percentiles=pct(gmin_pos[np.isfinite(gmin_pos)], q=q)),
            by_identity_stratum=strata, search_rounds=rounds),
        random_pairs=dict(percentiles=pairs, all_percentiles=pct(dp[dp > 0]), pairs=int(keep.sum()),
                          purpose='length-pairs-a / length-pairs-b (hashing.stream), index into fit captures by capture_id'),
        candidate_lengths_m=lengths,
        reading='percentiles per capture (each supported fit capture equal mass), zero distances excluded as non-positive')
    log('geo_facts', f'lengths {lengths}; RSS {rss_gb()["rss"]} GB')

    # ---- landmark hierarchy (literal spec placeholder)
    cu = np.unique(np.round(xy, 3), axis=0)
    keys = [f'{a:.3f}|{b:.3f}' for a, b in cu]
    hh = hkeys('landmark-pool', keys)
    order = np.argsort(hh, kind='stable')[:C.CONTRACT['landmark_pool']['value']]
    pool = cu[order]
    idx, rad, _ = G.landmarks_fpt(torch.as_tensor(pool), len(pool), start=0)
    pool_fpt = pool[idx.numpy()]
    from scipy.spatial import cKDTree
    rungs = [m for m in LANDMARK_RUNGS if m <= len(pool_fpt)]
    sxy = np.stack([sel['capture_e'].to_numpy(np.float64), sel['capture_n'].to_numpy(np.float64)], 1)
    near_lm = {}
    for m in rungs:
        tr = cKDTree(pool_fpt[:m])
        near_lm[str(m)] = dict(fit=pct(tr.query(xy, workers=int(threads))[0]),
                               selection=pct(tr.query(sxy, workers=int(threads))[0]) if len(sxy) else None,
                               covering_radius_pool_m=float(rad[m - 1]),
                               min_landmark_spacing_m=float(cKDTree(pool_fpt[:m]).query(pool_fpt[:m], k=2)[0][:, 1].min()))
    res['landmarks'] = dict(
        rule='spec §4.3: farthest-point traversal of 8,192 unique training coordinates selected by deterministic uniform '
             'coordinate hash; 256 landmarks, doubled',
        unique_training_coordinates=int(len(cu)), pool=int(len(pool)), coordinate_key='"{E:.3f}|{N:.3f}" (millimetres)',
        hash_purpose='landmark-pool', traversal_start='pool index 0 (smallest coordinate hash); the spec leaves it open',
        nearest_landmark_distance_m=near_lm,
        pool_sha256=__import__('hashlib').sha256(np.ascontiguousarray(pool_fpt).tobytes()).hexdigest())
    log('geo_facts', f'landmarks: {len(cu):,} unique coordinates, pool {len(pool)}; RSS {rss_gb()["rss"]} GB')

    # ---- representability per length and landmark count
    ev_fit = fit[fit['dev_sample_rank'].between(0, EVAL_CAPTURES - 1)]
    hs = hkeys('geo-facts-selection', sel['capture_key'].tolist()) if len(sel) else np.zeros(0, np.uint64)
    ev_sel = sel.iloc[np.argsort(hs, kind='stable')[:EVAL_CAPTURES]]
    ev = dict(fit=np.stack([ev_fit['capture_e'].to_numpy(np.float64), ev_fit['capture_n'].to_numpy(np.float64)], 1))
    if len(ev_sel):
        ev['selection'] = np.stack([ev_sel['capture_e'].to_numpy(np.float64), ev_sel['capture_n'].to_numpy(np.float64)], 1)
    all_lengths = sorted(set(lengths) | set(PLANNING_LENGTHS_M))
    table, rungs = represented_table(pool_fpt, all_lengths, ev)
    res['represented'] = dict(
        quantity='||R^-1 k(Z, s)||^2 with R R^T = k(Z, Z) + 1e-6 I: share of the prior variance k(s, s) = 1 that the '
                 'landmarks represent; omitted kernel energy = 1 - this (review §1, uncentred form)',
        evaluation=dict(fit=f'first {len(ev_fit):,} captures of the development hash order (uniform over supported fit '
                            'captures)', selection=f'{len(ev_sel):,} selection captures by hash (geo-facts-selection)'),
        landmark_counts=rungs, registered_candidate_lengths_m=lengths, planning_table_lengths_m=PLANNING_LENGTHS_M,
        by_length_m=table,
        note='a measurement grid, not a design: no length, landmark count or admission rule is adopted here')

    # ---- placeholder tile reservation and block counts
    mass = np.full(len(fit), 1.0 / len(fit))
    res['tiles'] = dict(rule='planning notes (design note §2.2): 10-km LV95 tiles, hashed 20 % validation + 20 % challenge; '
                             'PENDING geographic_holdout_dependence; measured, not adopted',
                        reserved_share=RESERVED_SHARE, hash_purpose='geo-tile', **tile_facts(xy[:, 0], xy[:, 1], grp, mass))
    groups = pq.read_table(out / 'groups_partition.parquet',
                           columns=['group_id', 'median_e', 'median_n', 'capture_track', 'n_supported_captures',
                                    'population']).to_pandas()
    groups = groups[groups['population'] & (groups['n_supported_captures'] > 0)].reset_index(drop=True)
    res['blocks'] = dict(rule='block of the group coordinate median; N = supported captures; K_eff = (sum N)^2 / sum N^2',
                         **block_facts(groups, groups['n_supported_captures'].to_numpy(np.float64), ['fit', 'selection']))
    res['elapsed_s'] = time.time() - t0
    res['memory'] = rss_gb()
    d_ = out / 'diagnostics'
    d_.mkdir(parents=True, exist_ok=True)
    atomic_json(d_ / 'geo_facts.json', res)
    atomic_json(d_ / 'geo_facts.receipt.json', dict(
        generation=store.gen.name, product=dict(path=str(d_ / 'geo_facts.json'), sha256=sha(d_ / 'geo_facts.json')),
        partitions_receipt_sha256=sha(store.receipt_path('partitions')), split_sha256=rp.get('split_sha256'),
        code={m: sha(MODULE_DIR / f'{m}.py') for m in ('geo_facts', 'geo', 'hashing', 'schema')},
        contract=dict(kernel=C.CONTRACT['kernel'], kernel_jitter=C.CONTRACT['kernel_jitter'],
                      landmark_pool=C.CONTRACT['landmark_pool'], landmarks_start=C.CONTRACT['landmarks_start'],
                      length_pairs=C.CONTRACT['length_pairs'], length_percentiles=C.CONTRACT['length_percentiles']),
        completed_local=time.strftime('%Y-%m-%d %H:%M:%S'), elapsed_s=res['elapsed_s'], memory=res['memory'], threads=threads))
    log('geo_facts', f'done in {res["elapsed_s"]:.1f} s; peak RSS {res["memory"]["peak"]} GB')
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gen', required=True, choices=[C.GEN_PRODUCTION, C.GEN_SMOKE])
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args(argv)
    run(Store(C.generation(a.gen)), a.threads)
    return 0


if __name__ == '__main__':
    sys.exit(main())
