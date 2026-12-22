"""Dependence-aware uncertainty for area-level statistics (review F3).

Overlapping lattice neighbourhoods share captures and nearby neighbourhoods share landscape, so node values are not independent: an
interval that resamples nodes independently is far too narrow (known-answer test). Scheme: a SPATIAL BLOCK BOOTSTRAP. Each node is assigned
to the square block (side L = max(2 km, 4 x radius, 2 x the estimated dependence range of the node values), on a grid anchored at the
footprint origin) that contains its centre; whole blocks are
resampled with replacement and the node mean recomputed. Blocks of side >= 4 r make most capture sharing occur inside a block (a node of
radius r reaches at most r beyond its centre); sharing across a block edge and dependence beyond L remain, so the interval is an
approximation, labelled as such. When fewer than `min_blocks` blocks hold nodes, no interval is reported (withheld, with the reason).
Means, medians and contrast rank correlations are DESCRIPTIVE summaries; they never carry an interval of their own."""
import numpy as np


def block_side(radius_m, base_m=2000.0): return float(max(base_m, 4.0 * radius_m))


def block_ids(xy, side_m, footprint):
    e0, n0 = float(footprint['e_min']), float(footprint['n_min']); ix = np.floor((np.asarray(xy)[:, 0] - e0) / side_m).astype(np.int64); iy = np.floor((np.asarray(xy)[:, 1] - n0) / side_m).astype(np.int64)
    return ix * 100000 + iy


def dependence_range(values, xy, max_pairs=20000, seed=0, threshold=0.1):
    """Distance (m) at which the empirical correlogram of node values first falls below `threshold` (bounded random node pairs, 12
    log-spaced distance bins from 50 m to 15 km); None when it never does inside the footprint."""
    v = np.asarray(values, np.float64); xy = np.asarray(xy, np.float64); n = len(v)
    if n < 10 or v.std() == 0: return None, []
    g = np.random.default_rng(seed); i = g.integers(0, n, max_pairs); j = g.integers(0, n, max_pairs); k = i != j; i, j = i[k], j[k]; d = np.linalg.norm(xy[i] - xy[j], axis=1); z = (v - v.mean()) / v.std()
    edges = np.geomspace(50.0, 15000.0, 13); cg = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() >= 30: cg.append((float(np.sqrt(lo * hi)), float((z[i[m]] * z[j[m]]).mean()), int(m.sum())))
    for dist, c, _ in cg:
        if c < threshold: return dist, cg
    return None, cg


def block_bootstrap_mean(values, xy, radius_m, footprint, B=400, seed=0, min_blocks=20, base_m=2000.0):
    """Descriptive mean / median of node values plus a spatial-block bootstrap percentile interval (or a withheld status). Block side =
    max(base, 4 x radius, 2 x the estimated dependence range of the node values); withheld when the range is not reached inside the
    footprint or fewer than `min_blocks` blocks hold nodes."""
    v = np.asarray(values, np.float64); xy = np.asarray(xy, np.float64); ok = np.isfinite(v); v, xy = v[ok], xy[ok]
    out = dict(mean=float(v.mean()) if len(v) else None, median=float(np.median(v)) if len(v) else None, nodes=int(len(v)), kind='descriptive mean over nodes')
    if not len(v): return dict(out, interval=None, interval_status='no nodes')
    rng_m, cg = dependence_range(v, xy, seed=seed); out.update(dependence_range_m=rng_m, correlogram=cg)
    if rng_m is None and len(cg): return dict(out, interval=None, interval_status='withheld: node values stay correlated across the footprint (no dependence range reached)')
    L = max(block_side(radius_m, base_m), 2.0 * (rng_m or 0.0)); b = block_ids(xy, L, footprint); ub, inv = np.unique(b, return_inverse=True); out.update(block_side_m=L, blocks=int(len(ub)))
    if len(ub) < min_blocks: return dict(out, interval=None, interval_status=f'withheld: {len(ub)} blocks of {L:.0f} m < {min_blocks}')
    s = np.bincount(inv, weights=v); c = np.bincount(inv).astype(np.float64); g = np.random.default_rng(seed); draws = []
    for _ in range(B):
        pick = g.integers(0, len(ub), len(ub)); draws.append(s[pick].sum() / max(c[pick].sum(), 1.0))
    return dict(out, interval=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], interval_status=f'spatial block bootstrap, {len(ub)} blocks of {L:.0f} m (approximate: sharing across block edges remains)')


def iid_bootstrap_mean(values, B=400, seed=0):
    """The superseded node-iid interval, kept only for the known-answer comparison."""
    v = np.asarray(values, np.float64); v = v[np.isfinite(v)]; g = np.random.default_rng(seed); d = [v[g.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]



def block_interval(values, xy, radius_m, footprint, method='t_ratio', B=400, seed=0, min_blocks=20, base_m=2000.0, threshold=0.1):
    """Descriptive mean / median plus ONE candidate dependence-aware interval (no certification label; see labelled_interval).
    method 'percentile'    spatial block bootstrap percentile interval, side max(base, 4 r, 2 x dependence range)
           't_ratio'       block ratio estimator, linearised standard error over blocks, Student t with (blocks - 1) df, same side
           't_ratio_wide'  as t_ratio with side max(base, 4 r, 3 x dependence range) (fewer, less dependent blocks)
           'hac_uniform' / 'hac_bartlett'  t_ratio with a spatial HAC variance over adjacent blocks (Conley-type)
    Withheld when the dependence range is not reached inside the footprint or fewer than min_blocks blocks hold nodes."""
    from scipy import stats
    v = np.asarray(values, np.float64); xy = np.asarray(xy, np.float64); ok = np.isfinite(v); v, xy = v[ok], xy[ok]
    out = dict(mean=float(v.mean()) if len(v) else None, median=float(np.median(v)) if len(v) else None, nodes=int(len(v)), kind='descriptive mean over nodes', method=method)
    if not len(v): return dict(out, interval=None, interval_status='no nodes', blocks=0)
    rng_m, cg = dependence_range(v, xy, seed=seed, threshold=threshold); out.update(dependence_range_m=rng_m, correlogram=cg)
    if rng_m is None and len(cg): return dict(out, interval=None, interval_status='withheld: node values stay correlated across the footprint (no dependence range reached)', blocks=0)
    mult = 3.0 if method == 't_ratio_wide' else 2.0; L = max(block_side(radius_m, base_m), mult * (rng_m or 0.0)); bid = block_ids(xy, L, footprint); ub, inv = np.unique(bid, return_inverse=True); nb = len(ub)
    out.update(block_side_m=L, blocks=int(nb), range_over_side=float((rng_m or 0.0) / L))
    if nb < min_blocks: return dict(out, interval=None, interval_status=f'withheld: {nb} blocks of {L:.0f} m < {min_blocks}')
    s = np.bincount(inv, weights=v); c = np.bincount(inv).astype(np.float64); m = s.sum() / c.sum()
    if method == 'percentile':
        g = np.random.default_rng(seed); d = []
        for _ in range(B): pick = g.integers(0, nb, nb); d.append(s[pick].sum() / max(c[pick].sum(), 1.0))
        return dict(out, interval=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], interval_status=f'percentile block bootstrap, {nb} blocks of {L:.0f} m')
    e = s - m * c; var = nb / (nb - 1) * np.sum(e ** 2) / c.sum() ** 2; t = float(stats.t.ppf(0.975, nb - 1))
    if method in ('hac_uniform', 'hac_bartlett'):
        # spatial HAC (Conley-type): add the covariance of residuals of adjacent blocks (8-neighbourhood on the block grid); never below the
        # independent-block variance. uniform: weight 1; bartlett: (1 - |dx| / 2)(1 - |dy| / 2)
        ix, iy = ub // 100000, ub % 100000; key = {(int(a), int(b_)): k for k, (a, b_) in enumerate(zip(ix, iy))}; cov = 0.0
        for k, (a, b_) in enumerate(zip(ix, iy)):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if (dx or dy) and (int(a) + dx, int(b_) + dy) in key:
                        w = 1.0 if method == 'hac_uniform' else (1 - abs(dx) / 2) * (1 - abs(dy) / 2); cov += w * e[k] * e[key[(int(a) + dx, int(b_) + dy)]]
        var = max(var, var + nb / (nb - 1) * cov / c.sum() ** 2)
    se = float(np.sqrt(var))
    return dict(out, interval=[float(m - t * se), float(m + t * se)], interval_status=f'block ratio estimator ({method}), t({nb - 1}), {nb} blocks of {L:.0f} m')


def labelled_interval(values, xy, radius_m, footprint, certification, seed=0, min_blocks=20, base_m=2000.0):
    """The evaluation's interval (review F3 r3): the certified procedure's interval, emitted only where the certification table (synthetic
    known-answer suite on seeds never used for the method choice) supports nominal 95 % coverage for the observed block count; labelled with the
    achieved coverage and its Monte Carlo interval. Without a certification table, or outside certified block counts, the interval is WITHHELD
    (fail closed) and only the descriptive mean / median are reported."""
    if not certification: r = block_interval(values, xy, radius_m, footprint, 't_ratio', seed=seed, min_blocks=min_blocks, base_m=base_m); return dict(r, interval=None, interval_status='withheld: no interval certification table bound (descriptive only)')
    r = block_interval(values, xy, radius_m, footprint, certification['method'], seed=seed, min_blocks=min_blocks, base_m=base_m)
    if r['interval'] is None: return r
    for b in certification['bins']:
        if b['blocks_min'] <= r['blocks'] <= b['blocks_max'] and b.get('range_over_side_min', 0.0) <= r.get('range_over_side', 0.0) < b.get('range_over_side_max', np.inf):
            where = f"{b['blocks_min']}-{b['blocks_max']} blocks, dependence range / block side {b.get('range_over_side_min', 0)}-{b.get('range_over_side_max', '')}"
            if b['certified']: return dict(r, certified=True, interval_status=f"{r['interval_status']}; nominal 95 %, achieved synthetic coverage {b['coverage']:.3f} (Monte Carlo 95 % {b['wilson95'][0]:.3f}-{b['wilson95'][1]:.3f}, {b['intervals']} intervals) at {where}; approximate")
            cov = 'no synthetic intervals' if not b.get('intervals') else f"synthetic coverage {b['coverage']:.3f}, Monte Carlo 95 % {b['wilson95'][0]:.3f}-{b['wilson95'][1]:.3f}"
            return dict(r, interval=None, certified=False, interval_status=f"withheld: not certified at {where} ({cov})")
    return dict(r, interval=None, certified=False, interval_status=f"withheld: {r['blocks']} blocks / range-to-side {r.get('range_over_side', 0):.2f} outside the certified bins")
