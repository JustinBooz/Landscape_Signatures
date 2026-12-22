#!/usr/bin/env python
"""city_regions_points — fine-grained regionalization of the ISOLATED landscape signal (capture-removed view `vitl_iso_v2`) inside
the major Swiss municipalities, at the resolution of the capture points themselves. Separate from the national study; no external
typology; no screening. Rebuilt 2026-09-24 after the user: "visual qualities can change quickly in cities, why are images being
pooled into cells and why is there a strict number of samples per cell? There must be a better way."

  * frames: every frame located in the municipality (geodata sidecar's municipal boundary) with a non-zero isolated vector;
  * unit = CAPTURE POINT: frames within the same 10 m position (the order of the positional error) are one point; frames of the
    same point from the same capture (source | day | camera, the registered drive key) are averaged first, so a point's value is
    the mean over its INDEPENDENT captures. No minimum: a point with one capture enters with weight one;
  * capture design residualized on the (point, capture) observations with the registered fixed-effects helper, within the city;
  * spatial graph: points within 30 m are neighbours, plus each point's 3 nearest neighbours (no isolates); contiguity for the
    Ward tree = third-order neighbourhood; the precision-pooled smoothing (weighted by captures) runs over first-order neighbours
    only, so a lone point borrows from the points next to it and nothing further;
  * the same contiguity-constrained Ward tree + boundary refinement as the national discovery, cut at every K from 2 to 64 and
    then ~6 % steps up to n_points / 2 — every rung reported;
  * per region, continuous columns only: points, captures, frames, area of the point cloud's bounding extent, boundary contrast and
    its size-matched percentile against a smooth-field null on the city's own variogram (a gradient-vs-boundary reading), split-half
    best Jaccard in each drive half, raw-vs-residualized Jaccard, share of frames from the largest single drive; per K: split-half
    ARI/AMI, raw-vs-residualized ARI, region extent quantiles in metres.
Outputs: graph_pipeline/outputs_v2_vitl_iso/city_regions_points_20260924/<city>/{ladder,regions,points}.parquet, null_bc.npz, meta.json
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

REPO = Path('/home/jubooz/landscape_signatures')
sys.path[:0] = [str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition'), str(REPO / 'scripts/one_off')]
os.environ.setdefault('PLACE_UNITS', 'partition')
import s44_content_regions as S
import dense_region_ladder as DL
from units import PartitionUnits

N, DIM = 16576564, 1024
ISO = REPO / 'graph_pipeline/outputs_v2_vitl_iso/embeddings_normed.mmap'
OUT = REPO / 'graph_pipeline/outputs_v2_vitl_iso/city_regions_points_20260924'
CITIES = ['Zürich', 'Genève', 'Basel', 'Lausanne', 'Bern', 'Winterthur', 'Luzern', 'St. Gallen', 'Lugano', 'Biel/Bienne']
POINT_M, NEIGHBOUR_M, KNN, GRF_MAX_LATTICE, RUNG_CAP = 10.0, 30.0, 3, 1200, None


def log(m):
    print(f"[city-points {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def slug(c):
    return c.lower().replace('ü', 'ue').replace('è', 'e').replace('é', 'e').replace('/', '_').replace(' ', '_').replace('.', '')


class PointUnits:
    """Capture points as spatial units: the registered variogram fit and smooth-field draw (borrowed unchanged), a radius +
    k-nearest neighbour graph for contiguity."""
    variograms = PartitionUnits.variograms
    grf_draw = PartitionUnits.grf_draw

    def __init__(self, xy):
        self.cx = xy[:, 0].astype(np.float64); self.cy = xy[:, 1].astype(np.float64); self.n = len(xy)
        self.bbox = (self.cx.min(), self.cx.max(), self.cy.min(), self.cy.max())
        diag = float(np.hypot(self.bbox[1] - self.bbox[0], self.bbox[3] - self.bbox[2]))
        self.GRF_SPACING_M = float(max(POINT_M, diag / GRF_MAX_LATTICE))
        t = cKDTree(xy); pairs = t.query_pairs(NEIGHBOUR_M, output_type='ndarray')
        _, nn = t.query(xy, k=KNN + 1)
        r = np.concatenate([pairs[:, 0], pairs[:, 1], np.repeat(np.arange(self.n), KNN)]); c = np.concatenate([pairs[:, 1], pairs[:, 0], nn[:, 1:].ravel()])
        A1 = sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(self.n, self.n)); A1 = A1.maximum(A1.T)
        A1.setdiag(0); A1.eliminate_zeros(); A1.data[:] = 1.0; self.A1 = A1.tocsr()
        d = np.hypot(self.cx[A1.tocoo().row] - self.cx[A1.tocoo().col], self.cy[A1.tocoo().row] - self.cy[A1.tocoo().col])
        self.edge_m = {'median': float(np.median(d)), 'p90': float(np.percentile(d, 90)), 'max': float(d.max())}

    def subset(self, idx):
        return PointUnits(np.c_[self.cx[idx], self.cy[idx]])

    def contiguity(self, order=3, queen=True):
        A1 = self.A1; A = A1.copy() + sparse.eye(self.n, format='csr'); M = A.copy()
        for _ in range(order - 1):
            M = M @ A; M.data[:] = 1.0
        M.setdiag(0); M.eliminate_zeros(); M.data[:] = 1.0
        U = sparse.triu(A1, k=1).tocoo()
        return M.tocsr(), U.row.astype(np.int64), U.col.astype(np.int64)


def observations(rows, pid, seq):
    """(point, capture) observations built block-wise over the 1024 coordinates: sums per observation, then the registered
    fixed-effects field per 128-coordinate block (the national scale has ~8 M observations)."""
    from element_atlas import ea02_fields as EA02
    from element_atlas.ea_common import capture_design, load_registration
    reg = load_registration()
    X, design = capture_design(EA02.capture_factors('7b_v2', rows, reg), max_levels=int(reg['capture_factors']['max_levels']))
    key = pd.factorize(pd.Series(pid).astype(np.int64).astype(str) + '|' + pd.Series(seq).astype(str))[0]; n_obs = key.max() + 1
    cnt = np.bincount(key, minlength=n_obs).astype(np.float64)
    Xsum = np.zeros((n_obs, X.shape[1]), np.float64); np.add.at(Xsum, key, X)
    Xo = (Xsum / cnt[:, None]).astype(np.float32); del Xsum
    first = np.unique(key, return_index=True)[1]
    return key, Xo, pid[first], first, cnt.astype(np.int64), design


def block_fields(rows, key, n_obs, cnt, Xo, opoint, masks, block=128):
    """For each 128-coordinate block: observation means from the memmap, then the field per (mask, minimum)."""
    mm = np.memmap(ISO, dtype=np.float16, mode='r', shape=(N, DIM)); out = {name: [] for name in masks}
    for j in range(0, DIM, block):
        Msum = np.zeros((n_obs, block), np.float64)
        for s0 in range(0, len(rows), 200000):
            sl = slice(s0, s0 + 200000); np.add.at(Msum, key[sl], np.asarray(mm[rows[sl], j:j + block], np.float32))
        Mb = (Msum / cnt[:, None]).astype(np.float32); del Msum
        for name, mask in masks.items():
            out[name].append(S._cell_field(Mb, opoint, Xo, mask, 1))
        log(f"  fields {j + block}/{DIM}")
    f = {}
    for name, parts in out.items():
        f[name] = dict(cells=parts[0][0], n=parts[0][1], resid=np.concatenate([p[2] for p in parts], 1), raw=np.concatenate([p[3] for p in parts], 1),
                       r2_within=float(np.nanmedian(np.concatenate([np.asarray(p[4]).ravel() for p in parts]))))
    return f


def setup_city(city):
    """city = a municipality name, or 'NATIONAL' for every frame with a non-zero isolated vector."""
    if city == 'NATIONAL':
        rows = np.arange(N)
    else:
        geo = pd.read_parquet(REPO / 'graph_pipeline/outputs_v2_7b/geodata_enriched.parquet', columns=['municipality_name'])
        rows = np.flatnonzero((geo.municipality_name == city).to_numpy())
    mm = np.memmap(ISO, dtype=np.float16, mode='r', shape=(N, DIM)); nz = np.zeros(len(rows), bool)
    for j in range(0, len(rows), 200000):
        nz[j:j + 200000] = np.abs(np.asarray(mm[rows[j:j + 200000]], np.float32)).sum(1) > 0
    rows = rows[nz]
    man = pd.read_parquet(REPO / 'graph_pipeline/outputs_v2_7b/manifest.parquet', columns=['lv95_easting', 'lv95_northing', 'source'])
    xy = man[['lv95_easting', 'lv95_northing']].to_numpy()[rows]; src = man.source.to_numpy()[rows]
    seq, halves, n_dated = S._sequence_key(rows)
    pkey = np.floor(xy[:, 0] / POINT_M).astype(np.int64) * 10_000_000 + np.floor(xy[:, 1] / POINT_M).astype(np.int64)
    pu, pid = np.unique(pkey, return_inverse=True)
    pxy = np.stack([np.bincount(pid, weights=xy[:, 0]) / np.bincount(pid), np.bincount(pid, weights=xy[:, 1]) / np.bincount(pid)], 1)
    key, Xo, opoint, ofirst, ocnt, design = observations(rows, pid, seq); ohalf = halves[ofirst]
    log(f"{city}: {len(rows):,} frames, {len(pu):,} points, {len(opoint):,} observations; building fields block-wise")
    f = block_fields(rows, key, len(opoint), ocnt.astype(np.float64), Xo, opoint, {'full': np.ones(len(opoint), bool), 'halfA': ohalf == 0, 'halfB': ohalf == 1})
    pts = f['full']['cells']                                  # every point with >= 1 capture (all of them)
    units = PointUnits(pxy[pts])
    A, qi, qj = units.contiguity(S.DILATE); keep, ncomp = S.largest_component(A); idx = np.flatnonzero(keep)
    units = units.subset(idx); A, qi, qj = units.contiguity(S.DILATE); A1 = units.A1
    F, F_raw, n_pt = f['full']['resid'][idx], f['full']['raw'][idx], f['full']['n'][idx]
    Fs, Fs_raw = S.smooth_field(F, A1, n_pt), S.smooth_field(F_raw, A1, n_pt)
    cid = pts[idx]; pos = pd.Series(np.arange(len(cid)), index=cid)
    half = {}
    for h, key in (('A', 'halfA'), ('B', 'halfB')):
        p = pos.reindex(f[key]['cells']); good = p.notna().to_numpy(); sidx = p[good].to_numpy(np.int64)
        Fh = np.zeros((len(cid), DIM), np.float32); Fh[sidx] = f[key]['resid'][good]
        if len(sidx) < 10:
            half[h] = (sidx, None, None, None); continue
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(S.DILATE); kv, _ = S.largest_component(Av); sidx = sidx[kv]
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(S.DILATE)
        half[h] = (sidx, S.smooth_field(Fh[sidx], uv.A1, n_pt[sidx]), Av, uv.A1)
    fp = pos.reindex(pid); ok = fp.notna().to_numpy()
    nfr = np.bincount(pid, minlength=len(pu))[cid]
    diag = float(np.hypot(*(np.ptp(units.cx), np.ptp(units.cy))))
    info = dict(frames=int(len(rows)), frames_with_day=int(n_dated), captures=int(len(opoint)), points=int(len(pu)), points_in_component=int(len(cid)),
                components=int(ncomp), point_m=POINT_M, neighbour_m=NEIGHBOUR_M, knn=KNN, edge_m=units.edge_m,
                captures_per_point={'p10': float(np.percentile(n_pt, 10)), 'median': float(np.median(n_pt)), 'p90': float(np.percentile(n_pt, 90)), 'max': int(n_pt.max()),
                                    'share_single_capture': float((n_pt == 1).mean())},
                frames_per_point_median=float(np.median(nfr)), capture_design=design, capture_r2_within_median=f['full']['r2_within'],
                grf_spacing_m=units.GRF_SPACING_M, variogram_max_lag_m=float(min(10_000.0, diag)), source_share={str(s): float((src == s).mean()) for s in np.unique(src)})
    return dict(units=units, A=A, A1=A1, qi=qi, qj=qj, Fs=Fs, Fs_raw=Fs_raw, F=F, n_cell=n_pt, cid=cid, half=half, layers={},
                frame_cell_idx=fp[ok].to_numpy(np.int64), frame_seq=seq[ok], Fstd=F.std(0), xy=np.c_[units.cx, units.cy], n_frames=nfr, info=info)


def run_city(city, workers, n_null):
    t0 = time.time(); d = OUT / slug(city); d.mkdir(parents=True, exist_ok=True)
    if (d / 'complete.json').exists():
        log(f"{city}: complete, skipped"); return
    g = setup_city(city); info = g['info']; n = len(g['cid']); kmax = max(8, n // 2) if RUNG_CAP is None else min(RUNG_CAP, max(8, n // 2))
    Ks = [k for k in DL.dense_ks(kmax) if k <= kmax and k < n]
    DL.G.clear(); DL.G.update(g)
    DL.G['tr_full'] = DL.tree(g['Fs'], g['A']); DL.G['tr_raw'] = DL.tree(g['Fs_raw'], g['A'])
    DL.G['half'] = {h: (sidx, DL.tree(Fhs, Av) if Fhs is not None else (None, 0), Fhs, Av1) for h, (sidx, Fhs, Av, Av1) in g['half'].items()}
    cp = info['captures_per_point']
    log(f"{city}: {info['frames']:,} frames → {info['captures']:,} captures → {info['points']:,} points ({n:,} in the largest component); "
        f"captures per point p10/median/p90 {cp['p10']:.0f}/{cp['median']:.0f}/{cp['p90']:.0f}, single-capture share {cp['share_single_capture']:.2f}; "
        f"neighbour edge median {info['edge_m']['median']:.0f} m; {len(Ks)} rungs up to K = {Ks[-1]}")
    labs, rows_l, regs = {}, [], []
    with Pool(workers) as pool:
        for K, lab, row, rg, sec in pool.imap_unordered(DL._obs_k, Ks):
            labs[K] = lab; rows_l.append(row); regs.append(rg)
    lad = pd.DataFrame(rows_l).sort_values('K').reset_index(drop=True); reg = pd.concat(regs).sort_values(['K', 'region']).reset_index(drop=True)
    xy = g['xy']; ext = []; cap = []; fr = []
    for K, r in zip(reg.K, reg.region):
        m = labs[K] == r; ext.append(float(max(np.ptp(xy[m, 0]), np.ptp(xy[m, 1]))) if m.sum() > 1 else 0.0); cap.append(int(g['n_cell'][m].sum())); fr.append(int(g['n_frames'][m].sum()))
    reg['extent_m'] = ext; reg['captures'] = cap; reg['frames'] = fr
    for q, nm in ((0.1, 'p10'), (0.5, 'median'), (0.9, 'p90')):
        lad[f'region_extent_m_{nm}'] = lad.K.map(reg.groupby('K').extent_m.quantile(q))
    pts = pd.concat([
        pd.DataFrame({'point': g['cid'], 'x': xy[:, 0], 'y': xy[:, 1], 'captures': g['n_cell'], 'frames': g['n_frames']}),
        pd.DataFrame({f'region_k{K}': labs[K] for K in sorted(labs)}),
    ], axis=1)
    rng = np.random.default_rng(0)
    pars, _ = g['units'].variograms(g['F'], rng, max_m=info['variogram_max_lag_m'], min_m=POINT_M, nlag=24)
    DL.G['pars'] = pars; DL.G['Ks'] = Ks
    acc = {K: [] for K in Ks}
    with Pool(max(1, workers // 2)) as pool:
        for _, out in pool.imap_unordered(DL._null_draw, range(n_null)):
            for K, v in out.items(): acc[K].append(v)
    nb = {K: np.concatenate(v) for K, v in acc.items()}
    pct = np.full(len(reg), np.nan); Kcol = reg.K.to_numpy()
    for K in Ks:
        v = nb[K]; v = v[np.isfinite(v[:, 0])]; vb = S.size_bin(v[:, 1])
        for i in np.flatnonzero(Kcol == K):
            bc, nn_ = reg.boundary_contrast.iat[i], reg.n_cells.iat[i]
            if not np.isfinite(bc): continue
            ob = S.size_bin(np.array([nn_]))[0]; sel = vb == ob
            if sel.sum() < 20: sel = np.abs(vb - ob) <= 1
            if sel.sum() < 20: sel = np.ones(len(v), bool)
            pct[i] = float((v[sel, 0] < bc).mean())
    reg['boundary_contrast_null_percentile'] = pct
    lad['median_boundary_null_percentile'] = lad.K.map(reg.groupby('K').boundary_contrast_null_percentile.median())
    lad.to_parquet(d / 'ladder.parquet', index=False); reg.to_parquet(d / 'regions.parquet', index=False); pts.to_parquet(d / 'points.parquet', index=False)
    np.savez_compressed(d / 'null_bc.npz', **{f'k{K}': v for K, v in nb.items()})
    meta = {'city': city, **info, 'Ks': Ks, 'n_null': n_null,
            'practical_range_m': {'p10': float(np.percentile(pars[:, 0] * 3, 10)), 'median': float(np.median(pars[:, 0] * 3)), 'p90': float(np.percentile(pars[:, 0] * 3, 90))},
            'nugget_share_median': float(np.median(pars[:, 1] / (pars[:, 1] + pars[:, 2]))), 'seconds': round(time.time() - t0, 1),
            'point_m': POINT_M, 'rung_cap': RUNG_CAP, 'grf_max_lattice': GRF_MAX_LATTICE,
            'view': f'vitl_iso_v2 (capture-removed); unit = {POINT_M:.0f} m capture point; observation = (point, capture); capture design residualized within the city; no minimum count',
            'screening': 'none'}
    json.dump(meta, open(d / 'meta.json', 'w'), indent=1, default=str); json.dump({'complete': True}, open(d / 'complete.json', 'w'))
    log(f"{city}: done in {time.time() - t0:.0f} s")


def main():
    global POINT_M, RUNG_CAP, GRF_MAX_LATTICE, OUT
    ap = argparse.ArgumentParser(); ap.add_argument('--cities', default=','.join(CITIES)); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--null', type=int, default=10); ap.add_argument('--point-m', type=float, default=10.0)
    ap.add_argument('--rung-cap', type=int, default=0); ap.add_argument('--grf-lattice', type=int, default=1200); ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    POINT_M, GRF_MAX_LATTICE, OUT = a.point_m, a.grf_lattice, Path(a.out); RUNG_CAP = a.rung_cap or None
    for c in a.cities.split(','):
        run_city(c, a.workers, a.null)


if __name__ == '__main__':
    main()
