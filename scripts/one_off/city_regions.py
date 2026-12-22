#!/usr/bin/env python
"""city_regions — fine-grained regionalization of the ISOLATED landscape signal (capture-removed view `vitl_iso_v2`) inside the
major Swiss municipalities. A separate study from the national map (user 2026-09-24): no external typology, no screening.

Design (rebuilt 2026-09-24 after the first version copied the national ladder's habits):
  * frames: every frame whose location lies in the municipality (the geodata sidecar's municipal boundary) with a non-zero
    isolated vector;
  * the observation is the INDEPENDENT CAPTURE, not the frame: frames are pooled per (cell, capture sequence) — a sequence is
    source | day | camera, the registered drive key — so a street driven 50 times in one day counts once, not fifty times;
  * units: a city-specific quadtree on the registered square grid (same keys/origin as the national partition). A square splits
    while every child that holds any capture holds >= MIN_SEQ independent captures; splitting stops at 16 m. Nothing is dropped
    by size: a square that cannot split stays whole. There is no kilometre floor; the sampling alone sets the resolution;
  * cell field: the mean isolated vector over the cell's captures after residualizing the registered capture design (the same
    fixed-effects helper the national fields use, fitted within the city); also the unresidualized mean and the two halves of the
    captures (the registered sequence hash);
  * regionalization: the same contiguity-constrained Ward tree with precision-pooled smoothing and boundary refinement as the
    national discovery, cut at every K from 2 to 64 and then ~6 % steps up to n_cells / 2 — every rung reported;
  * per region, continuous columns only: cells, captures, area, boundary contrast and its size-matched percentile against a
    20-draw smooth-field null fitted on the city's own variogram (a gradient-vs-boundary reading, never a gate), split-half best
    Jaccard in each half, raw-vs-residualized Jaccard, share of frames from the single largest drive; per K: split-half ARI/AMI,
    raw-vs-residualized ARI, region-size quantiles in metres.
Outputs: graph_pipeline/outputs_v2_vitl_iso/city_regions_20260924/<city>/{ladder,regions,cells}.parquet, null_bc.npz, meta.json
Usage: python city_regions.py [--cities "Zürich,Genève,…"] [--workers 6] [--null 20]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path('/home/jubooz/landscape_signatures')
sys.path[:0] = [str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition'), str(REPO / 'scripts/one_off')]
os.environ.setdefault('PLACE_UNITS', 'partition')
import s44_content_regions as S
import dense_region_ladder as DL
from partition import X0, Y0, ROOT, _pack
from units import PartitionUnits

N, DIM = 16576564, 1024
ISO = REPO / 'graph_pipeline/outputs_v2_vitl_iso/embeddings_normed.mmap'
OUT = REPO / 'graph_pipeline/outputs_v2_vitl_iso/city_regions_20260924'
CITIES = ['Zürich', 'Genève', 'Basel', 'Lausanne', 'Bern', 'Winterthur', 'Luzern', 'St. Gallen', 'Lugano', 'Biel/Bienne']
MIN_SEQ, FINEST_LEVEL, START_LEVEL = 8, 15, 7          # >= 8 independent captures per leaf; 16 m finest; 4,096 m start


def log(m):
    print(f"[city-regions {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def slug(c):
    return c.lower().replace('ü', 'ue').replace('è', 'e').replace('é', 'e').replace('/', '_').replace(' ', '_').replace('.', '')


def quadtree_cells(xy, seq):
    """Split a square while every non-empty child holds >= MIN_SEQ distinct captures (and at least two children are non-empty);
    stop at 16 m. Returns (cells DataFrame, leaf key per frame). No leaf is dropped: a square that cannot split stays whole."""
    s15 = ROOT / 2 ** FINEST_LEVEL
    ix15 = np.floor((xy[:, 0] - X0) / s15).astype(np.int64); iy15 = np.floor((xy[:, 1] - Y0) / s15).astype(np.int64)
    level = np.full(len(xy), START_LEVEL, np.int64); final = np.zeros(len(xy), bool)
    for L in range(START_LEVEL, FINEST_LEVEL):
        act = np.flatnonzero(~final & (level == L))
        if not len(act): continue
        sh = FINEST_LEVEL - L
        parent = _pack(L, ix15[act] >> sh, iy15[act] >> sh); child = _pack(L + 1, ix15[act] >> (sh - 1), iy15[act] >> (sh - 1))
        df = pd.DataFrame({'p': parent, 'c': child, 's': seq[act]}).drop_duplicates()
        per_child = df.groupby(['p', 'c']).size()                      # distinct captures per non-empty child
        ok = per_child.groupby(level=0).agg(['min', 'size'])
        splittable = set(ok.index[(ok['min'] >= MIN_SEQ) & (ok['size'] >= 2)])
        sp = np.isin(parent, list(splittable))
        level[act[sp]] = L + 1; final[act[~sp]] = True
    sh = FINEST_LEVEL - level
    key = (level << 56) | ((ix15 >> sh) << 28) | (iy15 >> sh)
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    L = (u >> 56).astype(int); size = ROOT / 2 ** L
    ix = (u >> 28) & ((1 << 28) - 1); iy = u & ((1 << 28) - 1)
    cells = pd.DataFrame({'cell_id': u, 'level': L, 'size_m': size, 'cx': X0 + (ix + 0.5) * size, 'cy': Y0 + (iy + 0.5) * size,
                          'n_frames': cnt, 'members': [[int(v)] for v in u]})
    return cells, u[inv]


def capture_observations(rows, cid, seq, halves):
    """Pool frames to (cell, capture) observations: mean isolated vector, mean design row, half of the capture."""
    from element_atlas import ea02_fields as EA02
    from element_atlas.ea_common import capture_design, load_registration
    reg = load_registration()
    X, design = capture_design(EA02.capture_factors('7b_v2', rows, reg), max_levels=int(reg['capture_factors']['max_levels']))
    key = pd.factorize(pd.Series(cid).astype(str) + '|' + pd.Series(seq).astype(str))[0]
    n_obs = key.max() + 1
    mm = np.memmap(ISO, dtype=np.float16, mode='r', shape=(N, DIM))
    Msum = np.zeros((n_obs, DIM), np.float64); Xsum = np.zeros((n_obs, X.shape[1]), np.float64); cnt = np.bincount(key, minlength=n_obs).astype(np.float64)
    for j in range(0, len(rows), 50000):
        sl = slice(j, j + 50000); np.add.at(Msum, key[sl], np.asarray(mm[rows[sl]], np.float32)); np.add.at(Xsum, key[sl], X[sl])
    M = (Msum / cnt[:, None]).astype(np.float32); Xo = (Xsum / cnt[:, None]).astype(np.float32)
    first = np.unique(key, return_index=True)[1]
    return M, Xo, cid[first], halves[first], cnt.astype(np.int64), design


def setup_city(city):
    geo = pd.read_parquet(REPO / 'graph_pipeline/outputs_v2_7b/geodata_enriched.parquet', columns=['municipality_name'])
    rows = np.flatnonzero((geo.municipality_name == city).to_numpy())
    mm = np.memmap(ISO, dtype=np.float16, mode='r', shape=(N, DIM))
    nz = np.zeros(len(rows), bool)
    for j in range(0, len(rows), 50000):
        nz[j:j + 50000] = np.abs(np.asarray(mm[rows[j:j + 50000]], np.float32)).sum(1) > 0
    rows = rows[nz]
    man = pd.read_parquet(REPO / 'graph_pipeline/outputs_v2_7b/manifest.parquet', columns=['lv95_easting', 'lv95_northing', 'source'])
    xy = man[['lv95_easting', 'lv95_northing']].to_numpy()[rows]; src = man.source.to_numpy()[rows]
    seq, halves, n_dated = S._sequence_key(rows)
    qcells, fcell = quadtree_cells(xy, seq)
    M, Xo, ocell, ohalf, ocnt, design = capture_observations(rows, fcell, seq, halves)
    f = {}
    for name, mask, minimum in [('full', np.ones(len(ocell), bool), MIN_SEQ), ('halfA', ohalf == 0, MIN_SEQ // 2), ('halfB', ohalf == 1, MIN_SEQ // 2)]:
        parts = [S._cell_field(M[:, j:j + 128], ocell, Xo, mask, minimum) for j in range(0, DIM, 128)]
        f[name] = dict(cells=parts[0][0], n=parts[0][1], resid=np.concatenate([p[2] for p in parts], 1), raw=np.concatenate([p[3] for p in parts], 1),
                       r2_within=float(np.nanmedian(np.concatenate([np.asarray(p[4]).ravel() for p in parts]))))
    cells = f['full']['cells']
    qc = qcells.set_index('cell_id').reindex(cells).reset_index()
    units = PartitionUnits(qc)
    A, qi, qj = units.contiguity(S.DILATE); keep, ncomp = S.largest_component(A); idx = np.flatnonzero(keep)
    units = units.subset(idx); A, qi, qj = units.contiguity(S.DILATE); A1, _, _ = units.contiguity(1)
    F, F_raw, n_cell = f['full']['resid'][idx], f['full']['raw'][idx], f['full']['n'][idx]
    Fs, Fs_raw = S.smooth_field(F, A1, n_cell), S.smooth_field(F_raw, A1, n_cell)
    cid = cells[idx]; pos = pd.Series(np.arange(len(cid)), index=cid)
    half = {}
    for h, key in (('A', 'halfA'), ('B', 'halfB')):
        p = pos.reindex(f[key]['cells']); good = p.notna().to_numpy(); sidx = p[good].to_numpy(np.int64)
        Fh = np.zeros((len(cid), DIM), np.float32); Fh[sidx] = f[key]['resid'][good]
        if len(sidx) < 10:
            half[h] = (sidx, None, None, None); continue
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(S.DILATE); kv, _ = S.largest_component(Av); sidx = sidx[kv]
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(S.DILATE); Av1, _, _ = uv.contiguity(1)
        half[h] = (sidx, S.smooth_field(Fh[sidx], Av1, n_cell[sidx]), Av, Av1)
    ci = pos.reindex(fcell); ok = ci.notna().to_numpy()
    qcm = qc.set_index('cell_id').reindex(cid)
    diag = float(np.hypot(qcm.cx.max() - qcm.cx.min(), qcm.cy.max() - qcm.cy.min()))
    units.GRF_SPACING_M = float(max(qcm.size_m.min(), diag / 1200))
    info = dict(frames=int(len(rows)), frames_in_fielded_cells=int(ok.sum()), captures=int(len(ocell)), frames_with_day=int(n_dated),
                cells_quadtree=int(len(qcells)), cells_fielded=int(len(cells)), cells_in_component=int(len(cid)), components=int(ncomp),
                cell_size_m={'min': float(qcm.size_m.min()), 'p10': float(qcm.size_m.quantile(.1)), 'median': float(qcm.size_m.median()),
                             'p90': float(qcm.size_m.quantile(.9)), 'max': float(qcm.size_m.max())},
                captures_per_cell={'min': int(n_cell.min()), 'median': float(np.median(n_cell)), 'max': int(n_cell.max())},
                capture_design=design, capture_r2_within_median=f['full']['r2_within'], grf_spacing_m=units.GRF_SPACING_M,
                variogram_max_lag_m=float(min(10_000.0, diag)), source_share={str(s): float((src == s).mean()) for s in np.unique(src)})
    return dict(units=units, A=A, A1=A1, qi=qi, qj=qj, Fs=Fs, Fs_raw=Fs_raw, F=F, n_cell=n_cell, cid=cid, half=half, layers={},
                frame_cell_idx=ci[ok].to_numpy(np.int64), frame_seq=seq[ok], Fstd=F.std(0), cells_meta=qcm, info=info)


def run_city(city, workers, n_null):
    t0 = time.time(); d = OUT / slug(city); d.mkdir(parents=True, exist_ok=True)
    if (d / 'complete.json').exists():
        log(f"{city}: complete, skipped"); return
    g = setup_city(city); info = g['info']
    ncell = len(g['cid']); kmax = max(8, ncell // 2)
    Ks = [k for k in DL.dense_ks(kmax) if k <= kmax and k < ncell]
    DL.G.clear(); DL.G.update(g)
    DL.G['tr_full'] = DL.tree(g['Fs'], g['A']); DL.G['tr_raw'] = DL.tree(g['Fs_raw'], g['A'])
    DL.G['half'] = {h: (sidx, DL.tree(Fhs, Av) if Fhs is not None else (None, 0), Fhs, Av1) for h, (sidx, Fhs, Av, Av1) in g['half'].items()}
    log(f"{city}: {info['frames']:,} frames → {info['captures']:,} captures; {info['cells_quadtree']:,} quadtree cells, {info['cells_fielded']:,} with >= {MIN_SEQ} captures, "
        f"{ncell:,} in the largest component; cell size p10/median/p90 {info['cell_size_m']['p10']:.0f}/{info['cell_size_m']['median']:.0f}/{info['cell_size_m']['p90']:.0f} m "
        f"(min {info['cell_size_m']['min']:.0f}); captures per cell median {info['captures_per_cell']['median']:.0f}; {len(Ks)} rungs up to K = {Ks[-1]}")
    labs, rows_l, regs = {}, [], []
    with Pool(workers) as pool:
        for K, lab, row, rg, sec in pool.imap_unordered(DL._obs_k, Ks):
            labs[K] = lab; rows_l.append(row); regs.append(rg)
    lad = pd.DataFrame(rows_l).sort_values('K').reset_index(drop=True); reg = pd.concat(regs).sort_values(['K', 'region']).reset_index(drop=True)
    area = (g['cells_meta'].size_m.to_numpy() ** 2) / 1e6
    reg['area_km2'] = [float(area[labs[K] == r].sum()) for K, r in zip(reg.K, reg.region)]
    reg['captures'] = [int(g['n_cell'][labs[K] == r].sum()) for K, r in zip(reg.K, reg.region)]
    reg['equivalent_side_m'] = np.sqrt(reg.area_km2 * 1e6)
    for q, nm in ((0.1, 'p10'), (0.5, 'median'), (0.9, 'p90')):
        lad[f'region_side_m_{nm}'] = lad.K.map(reg.groupby('K').equivalent_side_m.quantile(q))
    cells = pd.DataFrame({'cell': g['cid'], 'cx': g['cells_meta'].cx.to_numpy(), 'cy': g['cells_meta'].cy.to_numpy(),
                          'size_m': g['cells_meta'].size_m.to_numpy(), 'captures': g['n_cell']})
    for K in sorted(labs): cells[f'region_k{K}'] = labs[K]
    rng = np.random.default_rng(0)
    pars, _ = g['units'].variograms(g['F'], rng, max_m=info['variogram_max_lag_m'], min_m=float(info['cell_size_m']['min']), nlag=24)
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
            bc, n = reg.boundary_contrast.iat[i], reg.n_cells.iat[i]
            if not np.isfinite(bc): continue
            ob = S.size_bin(np.array([n]))[0]; sel = vb == ob
            if sel.sum() < 20: sel = np.abs(vb - ob) <= 1
            if sel.sum() < 20: sel = np.ones(len(v), bool)
            pct[i] = float((v[sel, 0] < bc).mean())
    reg['boundary_contrast_null_percentile'] = pct
    lad['median_boundary_null_percentile'] = lad.K.map(reg.groupby('K').boundary_contrast_null_percentile.median())
    lad.to_parquet(d / 'ladder.parquet', index=False); reg.to_parquet(d / 'regions.parquet', index=False); cells.to_parquet(d / 'cells.parquet', index=False)
    np.savez_compressed(d / 'null_bc.npz', **{f'k{K}': v for K, v in nb.items()})
    meta = {'city': city, **info, 'Ks': Ks, 'n_null': n_null, 'practical_range_m': {'p10': float(np.percentile(pars[:, 0] * 3, 10)), 'median': float(np.median(pars[:, 0] * 3)),
            'p90': float(np.percentile(pars[:, 0] * 3, 90))}, 'nugget_share_median': float(np.median(pars[:, 1] / (pars[:, 1] + pars[:, 2]))),
            'seconds': round(time.time() - t0, 1), 'view': 'vitl_iso_v2 (capture-removed); observation = (cell, capture sequence); capture design residualized within the city',
            'quadtree': {'finest_m': 16, 'split_rule': f'every non-empty child >= {MIN_SEQ} captures', 'dropped_by_size': 'none'}, 'screening': 'none'}
    json.dump(meta, open(d / 'meta.json', 'w'), indent=1, default=str); json.dump({'complete': True}, open(d / 'complete.json', 'w'))
    log(f"{city}: done in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cities', default=','.join(CITIES)); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--null', type=int, default=20); a = ap.parse_args()
    for c in a.cities.split(','):
        run_city(c, a.workers, a.null)


if __name__ == '__main__':
    main()
