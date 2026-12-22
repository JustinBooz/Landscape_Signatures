#!/usr/bin/env python
"""F3 interval calibration on synthetic dependent node fields (CPU; no Biel row read).
  --phase development    seeds 1000-1999 only: compare candidate procedures across regimes (method choice)
  --phase certification  seeds 500000+ only (never used in development): coverage counts, Wilson Monte Carlo intervals and withholding of the
                         CHOSEN procedure per regime; writes the certification table the evaluation uses to label or withhold intervals.
Regimes: dependence (smoothing sigma in 250 m lattice cells) x support layout (full lattice, road-like lines, sparse random, clustered) x
value law (Gaussian; lognormal = positive, skewed like energy distances). Truth: the superpopulation mean (0, or e^0.5 for lognormal), with the
field scaled by its theoretical standard deviation (estimated once from separate seeds 900000+)."""
import argparse, json, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy import stats
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms_r2 import blocks as BL, common as C
FP = dict(e_min=0.0, n_min=0.0, width_m=15000.0); XS = np.arange(125.0, 15000.0, 250.0); XX, YY = np.meshgrid(XS, XS, indexing='ij'); GRID = np.stack([XX.ravel(), YY.ravel()], 1)
BLOCK_BINS = ((20, 29), (30, 49), (50, 10 ** 6)); RANGE_BINS = ((0.0, 0.25), (0.25, 0.4), (0.4, 0.51))
SIGMAS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0); LAYOUTS = ('lattice', 'roads', 'sparse', 'clustered'); LAWS = ('gauss', 'lognormal')


def scale_for(sigma, n=200):
    g = np.random.default_rng(900000 + int(sigma * 10)); return float(np.std([gaussian_filter(g.normal(size=XX.shape), sigma=sigma, mode='wrap') for _ in range(n)]))


def layout(kind, g):
    if kind == 'lattice': return np.arange(len(GRID))
    if kind == 'sparse': return np.sort(g.choice(len(GRID), 300, replace=False))
    if kind == 'clustered':
        c = g.uniform(0, 15000, (12, 2)); pts = (c[g.integers(0, 12, 400)] + g.normal(0, 600, (400, 2))) % 15000; return np.unique(np.argmin(((GRID[None] - pts[:, None]) ** 2).sum(-1), 1))
    if kind == 'roads':   # 10 random straight roads; nodes = lattice points within 200 m of a road
        p0 = g.uniform(0, 15000, (10, 2)); th = g.uniform(0, np.pi, 10); d = np.stack([np.cos(th), np.sin(th)], 1); rel = GRID[None] - p0[:, None]
        dist = np.abs(rel[..., 0] * d[:, None, 1] - rel[..., 1] * d[:, None, 0]); return np.flatnonzero((dist < 200).any(0))
    raise ValueError(kind)


def realisation(sigma, kind, law, seed, sc):
    g = np.random.default_rng(seed); f = gaussian_filter(g.normal(size=XX.shape), sigma=sigma, mode='wrap').ravel() / sc; idx = layout(kind, g)
    v = f[idx] if law == 'gauss' else np.exp(f[idx]); truth = 0.0 if law == 'gauss' else float(np.exp(0.5)); return v, GRID[idx], truth


PER = []   # per emitted interval: (method, blocks, range_over_side, covered) for binning by observables


def run(seeds, methods, radius=100.0):
    out = {}; scales = {s: scale_for(s) for s in SIGMAS}
    for s in SIGMAS:
        for kind in LAYOUTS:
            for law in LAWS:
                rec = {m: dict(given=0, covered=0, withheld=0, widths=[], blocks=[]) for m in methods}
                for seed in seeds:
                    v, xy, truth = realisation(s, kind, law, seed * 1000 + int(s * 10) * 37 + LAYOUTS.index(kind) * 7 + LAWS.index(law), scales[s])
                    for m in methods:
                        r = BL.block_interval(v, xy, radius, FP, method=m, seed=seed)
                        if r['interval'] is None: rec[m]['withheld'] += 1; continue
                        lo, hi = r['interval']; cov = int(lo <= truth <= hi); rec[m]['given'] += 1; rec[m]['covered'] += cov; rec[m]['widths'].append(hi - lo); rec[m]['blocks'].append(r['blocks'])
                        PER.append((m, r['blocks'], r['range_over_side'], cov))
                for m in methods:
                    x = rec[m]; n = x['given']; x['coverage'] = x['covered'] / n if n else None; x['wilson95'] = wilson(x['covered'], n) if n else None
                    x['median_width'] = float(np.median(x['widths'])) if n else None; x['median_blocks'] = float(np.median(x['blocks'])) if n else None; del x['widths'], x['blocks']
                out[f'sigma{s}_{kind}_{law}'] = rec
    return out


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return [float(c - h), float(c + h)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--phase', choices=['development', 'certification'], required=True); ap.add_argument('--n', type=int, default=200); ap.add_argument('--methods', default='percentile,t_ratio,t_ratio_wide'); a = ap.parse_args()
    t0 = time.time(); methods = a.methods.split(',')
    seeds = range(1000, 1000 + a.n) if a.phase == 'development' else range(500000, 500000 + a.n)
    res = run(seeds, methods); bins = {}
    for m in methods:
        P = np.array([(b_, r_, c_) for mm, b_, r_, c_ in PER if mm == m], float).reshape(-1, 3); bins[m] = []
        for bmin, bmax in BLOCK_BINS:
            for rmin, rmax in RANGE_BINS:
                k = (P[:, 0] >= bmin) & (P[:, 0] <= bmax) & (P[:, 1] >= rmin) & (P[:, 1] < rmax); n = int(k.sum()); cv = int(P[k, 2].sum())
                w = wilson(cv, n) if n else None; cert = bool(n >= 100 and cv / n >= 0.925 and w[1] >= 0.95) if n else False
                bins[m].append(dict(blocks_min=bmin, blocks_max=bmax, range_over_side_min=rmin, range_over_side_max=rmax, intervals=n, covered=cv, coverage=(cv / n) if n else None, wilson95=w, certified=cert))
    out = dict(phase=a.phase, seeds=[seeds.start, seeds.stop], methods=methods, regimes=res, bins=bins, rule='certified iff >= 100 intervals, coverage >= 0.925 and the upper Wilson 95 % bound >= 0.95 (pre-registered before certification)',
               seconds=round(time.time() - t0, 1), code=C.code_hashes(), written=C.now())
    C.save_json(f'/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2/certify/f3_{a.phase}.json', out)
    for k, v in res.items(): print(k, ' | '.join(f"{m}: {x['covered']}/{x['given']} ({'-' if x['coverage'] is None else '%.3f' % x['coverage']}), withheld {x['withheld']}" for m, x in v.items()), flush=True)
    for m, bl in bins.items():
        for b_ in bl: print(m, f"blocks {b_['blocks_min']}-{b_['blocks_max']} range/side {b_['range_over_side_min']}-{b_['range_over_side_max']}: {b_['covered']}/{b_['intervals']}", '' if not b_['intervals'] else f"{b_['coverage']:.3f} [{b_['wilson95'][0]:.3f}, {b_['wilson95'][1]:.3f}] certified={b_['certified']}")
