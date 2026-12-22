#!/usr/bin/env python
"""dense_region_ladder — the same contiguity-constrained Ward tree as the registered ViT-L native discovery (s44: same fields, same
units, same contiguity radius, same precision-pooled smoothing, same boundary refinement), cut at a DENSE ladder of K with smooth
steps instead of nine rungs, and reported WITHOUT any pass/fail: per region, continuous columns (size, boundary contrast and its
size-matched percentile in a smooth-field null, split-half best Jaccard in each half, raw-vs-residualised Jaccard, top single-drive
share); per K, split-half ARI/AMI and the AMI against the Swiss landscape typology (STL, per-cell majority type), the biogeographic
regions and the cantons. User 2026-09-24: "all of the results are valid … we need to test more than 6 rungs/96 regions and the rungs
need to smooth steps … principled upper bound … at 38 how closely does it agree with stl … bioregions."

Upper bound reported two ways (both recorded, neither used as a gate): (1) variogram bound = sampled area / (median practical range)²,
the number of spatially independent patches the field can support; (2) the empirical split-half curve itself.

Usage: python dense_region_ladder.py --map iso|native [--workers 6] [--null 20] [--stage observed|null|all]
Outputs: <map ROOT>/dense_ladder/{ladder.parquet, regions.parquet, cells_labels.npz, meta.json, null_bc.npz}
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse

REPO = Path('/home/jubooz/landscape_signatures')
sys.path[:0] = [str(REPO / 'graph_pipeline'), str(REPO / 'v2/partition'), str(REPO / 'scripts/one_off')]
os.environ.setdefault('PLACE_UNITS', 'partition')
import s44_content_regions as S

MAPS = {'iso': REPO / 'graph_pipeline/outputs_v2_vitl_iso/content_regions_native_P_20260924/VITL_ISO1024',
        'tunnel': REPO / 'graph_pipeline/outputs_v2_vitl_tunnel/content_regions_native_P_20260924/VITL_TUNNEL1024',
        'native': REPO / 'graph_pipeline/outputs_v2_vitl/content_regions_native_P_20260922/VITL_NATIVE1024'}


def log(m):
    print(f"[dense-ladder {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def dense_ks(kmax):
    ks = list(range(2, 65))
    k = 64
    while True:
        k = int(round(k * 1.06))
        if k > kmax: break
        ks.append(k)
    if ks[-1] != kmax and kmax > 64: ks.append(int(kmax))
    return ks


def refine_fast(F, lab, A1, n_iter=S.REFINE_ITERS):
    """Exactly s44.refine_boundaries (same move rule, order and counts), with distances computed only for candidate
    (cell, region) pairs instead of a dense cells x K x d tensor (which does not fit in memory at large K)."""
    lab = lab.copy(); K = int(lab.max()) + 1
    Ac = A1.tocoo(); ei, ej = Ac.row, Ac.col
    for _ in range(n_iter):
        cnt = np.bincount(lab, minlength=K).astype(np.float64)
        mean = np.zeros((K, F.shape[1])); np.add.at(mean, lab, F); mean /= np.maximum(cnt, 1)[:, None]
        diff = lab[ei] != lab[ej]
        if not diff.any(): break
        bi, bj = ei[diff], ej[diff]
        cand = sparse.coo_matrix((np.ones(len(bi)), (bi, lab[bj])), shape=(len(lab), K)).tocsr(); cand.sum_duplicates()
        own = ((F - mean[lab]) ** 2).sum(1)
        cells = np.unique(bi)
        sub = cand[cells].tocoo(); okp = sub.data >= 2
        pc, pr = cells[sub.row[okp]], sub.col[okp]
        dd = np.empty(len(pc))
        for s in range(0, len(pc), 20000):
            dd[s:s + 20000] = ((F[pc[s:s + 20000]] - mean[pr[s:s + 20000]]) ** 2).sum(1)
        best = np.zeros(len(cells), np.int64); bd = np.full(len(cells), np.inf)
        pos = np.searchsorted(cells, pc)
        order = np.lexsort((pr, dd, pos))                  # per cell: smallest distance first; ties -> lowest region id (argmin)
        first = np.ones(len(order), bool); first[1:] = pos[order][1:] != pos[order][:-1]
        sel = order[first]; best[pos[sel]] = pr[sel]; bd[pos[sel]] = dd[sel]
        order = np.argsort(bd - own[cells], kind='quicksort')
        moved = 0
        for c, r, d in zip(cells[order], best[order], bd[order]):
            if d < own[c] and cnt[lab[c]] > 3 and r != lab[c]:
                cnt[lab[c]] -= 1; cnt[r] += 1; lab[c] = r; moved += 1
        if moved == 0: break
    return lab


def tree(F, A):
    from sklearn.cluster._agglomerative import ward_tree
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = ward_tree(np.ascontiguousarray(F, np.float64), connectivity=A, n_clusters=None)
    return out[0], out[2]


def cut(children, n_leaves, K, F, A1):
    from sklearn.cluster._agglomerative import _hc_cut
    return refine_fast(F, _hc_cut(K, children, n_leaves).astype(np.int32), A1)


def best_j(a, b):
    """Per region of a (>=0): best Jaccard against any region of b over cells where both are assigned. Sparse throughout
    (a dense Ka x Kb table is 20 GB at K = 50,000; that blew the memory of the city ladder on 2026-09-24)."""
    m = (a >= 0) & (b >= 0)
    if not m.any(): return np.full(int(a.max()) + 1, np.nan)
    Ka, Kb = int(a.max()) + 1, int(b.max()) + 1
    C = sparse.coo_matrix((np.ones(int(m.sum())), (a[m], b[m])), shape=(Ka, Kb)).tocsr(); C.sum_duplicates()
    na = np.asarray(C.sum(1)).ravel(); nb = np.asarray(C.sum(0)).ravel()
    Cc = C.tocoo(); J = Cc.data / (na[Cc.row] + nb[Cc.col] - Cc.data)
    out = np.zeros(Ka); np.maximum.at(out, Cc.row, J)
    return out


G = {}


def _obs_k(K):
    g = G; t0 = time.time()
    lab = cut(*g['tr_full'], K, g['Fs'], g['A1'])
    raw = cut(*g['tr_raw'], K, g['Fs_raw'], g['A1'])
    halves = {}
    for h in ('A', 'B'):
        sidx, trh, Fh, A1h = g['half'][h]
        arr = -np.ones(len(lab), np.int32)
        if K < trh[1]: arr[sidx] = cut(*trh, K, Fh, A1h)
        halves[h] = arr
    bc, n_in, n_b = S.boundary_contrast(g['Fs'], lab, g['qi'], g['qj'])
    sz = np.bincount(lab, minlength=K)
    jA, jB, jr = best_j(lab, halves['A']), best_j(lab, halves['B']), best_j(lab, raw)
    ci = g['frame_cell_idx']; seq = g['frame_seq']
    fl = lab[ci]
    top = np.full(K, np.nan)
    df = pd.DataFrame({'r': fl, 's': seq}); vc = df.groupby(['r', 's']).size()
    if len(vc):
        tot = vc.groupby(level=0).sum(); mx = vc.groupby(level=0).max()
        top[tot.index.to_numpy()] = (mx / tot).to_numpy()
    m = (halves['A'] >= 0) & (halves['B'] >= 0)
    ari_s, ami_s = S.ari_ami(halves['A'][m], halves['B'][m]) if m.any() else (np.nan, np.nan)
    row = {'K': K, 'split_half_ARI': ari_s, 'split_half_AMI': ami_s, 'raw_vs_resid_ARI': S.ari_ami(lab, raw)[0]}
    for name, arr in g['layers'].items():
        mm = arr >= 0
        row[f'AMI_{name}'], row[f'ARI_{name}'] = S.ari_ami(lab[mm], arr[mm])[::-1]
    regs = pd.DataFrame({'K': K, 'region': np.arange(K), 'n_cells': sz, 'boundary_contrast': bc, 'jaccard_half_A': jA,
                         'jaccard_half_B': jB, 'jaccard_raw_vs_resid': jr, 'top_sequence_share': top})
    return K, lab, row, regs, time.time() - t0


def _null_draw(d):
    g = G; rng = np.random.default_rng(1000 + d)
    Gd = g['units'].grf_draw(g['pars'], rng)
    Gd = (Gd - Gd.mean(0)) / np.maximum(Gd.std(0), 1e-9) * g['Fstd']
    Gs = S.smooth_field(Gd, g['A1'], g['n_cell'])
    ch, nl = tree(Gs, g['A'])
    out = {}
    for K in g['Ks']:
        lab = cut(ch, nl, K, Gs, g['A1'])
        bc, _, _ = S.boundary_contrast(Gs, lab, g['qi'], g['qj'])
        out[K] = np.stack([bc, np.bincount(lab, minlength=K)], 1)
    return d, out


def setup(D):
    z = np.load(D / 'fields.npz'); cells = z['full__cells']
    lay = pd.read_parquet(D / 'cell_layers.parquet').set_index('cell').reindex(cells)
    gx, gy = lay.gx.to_numpy(), lay.gy.to_numpy()
    units = S.make_units(cells, gx, gy)
    A, qi, qj = units.contiguity(S.DILATE); keep, _ = S.largest_component(A); idx = np.flatnonzero(keep)
    units = units.subset(idx); A, qi, qj = units.contiguity(S.DILATE); A1, _, _ = units.contiguity(1)
    F, F_raw, n_cell = z['full__resid'][idx], z['full__raw'][idx], z['full__n'][idx]
    Fs, Fs_raw = S.smooth_field(F, A1, n_cell), S.smooth_field(F_raw, A1, n_cell)
    cid = cells[idx]; pos = pd.Series(np.arange(len(cid)), index=cid)
    half = {}
    for h in ('A', 'B'):
        p = pos.reindex(z[f'half{h}__cells']); good = p.notna().to_numpy()
        sidx = p[good].to_numpy(np.int64); Fh = np.zeros((len(cid), F.shape[1]), np.float32); Fh[sidx] = z[f'half{h}__resid'][good]
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(S.DILATE); kv, _ = S.largest_component(Av); sidx = sidx[kv]
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(S.DILATE); Av1, _, _ = uv.contiguity(1)
        Fhs = S.smooth_field(Fh[sidx], Av1, n_cell[sidx])
        half[h] = (sidx, Fhs, Av, Av1)
    # layers: STL majority type per cell (frames), biogeoregion, canton
    fc = np.load(REPO / 'v2/partition/frame_cell.npy', mmap_mode='r'); stl = np.load(REPO / 'graph_pipeline/outputs_v2_7b/global_atom_landscape_20260923/stl.npy', mmap_mode='r')
    f = pd.DataFrame({'c': np.asarray(fc), 't': np.asarray(stl)}); f = f[(f.t > 0) & f.c.isin(cid)]
    maj = f.groupby(['c', 't']).size().reset_index(name='n').sort_values(['c', 'n'], ascending=[True, False]).drop_duplicates('c').set_index('c').t
    stl_cell = maj.reindex(cid).fillna(-1).to_numpy(np.int64)
    bio = lay.biogeoregion.to_numpy()[idx].astype(np.int64)
    can = pd.factorize(lay.canton.to_numpy()[idx], use_na_sentinel=True)[0].astype(np.int64)
    fd = pd.read_parquet(D / 'frame_draw.parquet'); ci = pos.reindex(fd.cell); ok = ci.notna().to_numpy()
    return dict(units=units, A=A, A1=A1, qi=qi, qj=qj, Fs=Fs, Fs_raw=Fs_raw, F=F, n_cell=n_cell, cid=cid, half=half,
                layers={'STL': stl_cell, 'biogeoregion': bio, 'canton': can}, frame_cell_idx=ci[ok].to_numpy(np.int64),
                frame_seq=fd.seq.to_numpy()[ok], Fstd=F.std(0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--map', choices=list(MAPS), required=True); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--null', type=int, default=20); ap.add_argument('--stage', choices=['observed', 'null', 'all'], default='all')
    a = ap.parse_args(); D = MAPS[a.map]; OUT = D.parent / 'dense_ladder'; OUT.mkdir(exist_ok=True)
    t0 = time.time(); g = setup(D); G.update(g)
    log(f"{a.map}: {len(g['cid']):,} cells; STL types present {len(set(g['layers']['STL'][g['layers']['STL'] >= 0]))}; "
        f"biogeoregions {len(set(g['layers']['biogeoregion'][g['layers']['biogeoregion'] >= 0]))}; setup {time.time() - t0:.0f} s")
    rng = np.random.default_rng(0)
    pars, _ = g['units'].variograms(g['F'], rng); G['pars'] = pars
    rng_km = float(np.median(pars[:, 0] * 3)) / 1000
    cp = pd.read_parquet(REPO / 'v2/partition/cells.parquet', columns=['cell_id', 'area_m2']).set_index('cell_id')
    area_km2 = float(cp.area_m2.reindex(g['cid']).sum() / 1e6)
    kmax_vario = int(area_km2 / rng_km ** 2)
    Ks = dense_ks(min(kmax_vario, 2000)); G['Ks'] = Ks
    meta = {'map': a.map, 'cells': int(len(g['cid'])), 'practical_range_km_median': rng_km, 'sampled_area_km2': area_km2,
            'kmax_variogram_bound': kmax_vario, 'Ks': Ks, 'ladder_note': 'every K 2..64, then ~6 % steps to the variogram bound (cap 2000)'}
    log(f"variogram bound: {area_km2:,.0f} km² / ({rng_km:.2f} km)² = {kmax_vario} regions; {len(Ks)} rungs up to K = {Ks[-1]}")
    json.dump(meta, open(OUT / 'meta.json', 'w'), indent=1)
    if a.stage in ('observed', 'all'):
        t1 = time.time(); G['tr_full'] = tree(g['Fs'], g['A']); G['tr_raw'] = tree(g['Fs_raw'], g['A'])
        G['half'] = {h: (sidx, tree(Fhs, Av), Fhs, Av1) for h, (sidx, Fhs, Av, Av1) in g['half'].items()}
        log(f"trees built ({time.time() - t1:.0f} s)")
        labs, rows, regs = {}, [], []
        with Pool(a.workers) as pool:
            for K, lab, row, rg, sec in pool.imap_unordered(_obs_k, Ks):
                labs[K] = lab; rows.append(row); regs.append(rg)
                if len(rows) % 10 == 0: log(f"observed {len(rows)}/{len(Ks)} rungs (K {K}: {sec:.0f} s)")
        lad = pd.DataFrame(rows).sort_values('K'); reg = pd.concat(regs).sort_values(['K', 'region'])
        lad.to_parquet(OUT / 'ladder.parquet', index=False); reg.to_parquet(OUT / 'regions.parquet', index=False)
        np.savez_compressed(OUT / 'cells_labels.npz', cell=g['cid'], **{f'k{K}': labs[K] for K in sorted(labs)})
        log(f"observed done ({time.time() - t0:.0f} s)")
    if a.stage in ('null', 'all') and a.null > 0:
        acc = {K: [] for K in Ks}
        with Pool(max(1, a.workers // 2)) as pool:
            for d, out in pool.imap_unordered(_null_draw, range(a.null)):
                for K, v in out.items(): acc[K].append(v)
                log(f"null draw {d + 1} done")
        nb = {K: np.concatenate(v) for K, v in acc.items()}
        np.savez_compressed(OUT / 'null_bc.npz', **{f'k{K}': v for K, v in nb.items()})
        reg = pd.read_parquet(OUT / 'regions.parquet'); pct = np.full(len(reg), np.nan)
        for K, grp in reg.groupby('K'):
            v = nb[K]; v = v[np.isfinite(v[:, 0])]; vb = S.size_bin(v[:, 1])
            for i, (bc, n) in zip(grp.index, grp[['boundary_contrast', 'n_cells']].to_numpy()):
                ob = S.size_bin(np.array([n]))[0]; sel = vb == ob
                if sel.sum() < 20: sel = np.abs(vb - ob) <= 1
                if sel.sum() < 20: sel = np.ones(len(v), bool)
                pct[reg.index.get_loc(i)] = float((v[sel, 0] < bc).mean()) if np.isfinite(bc) else np.nan
        reg['boundary_contrast_null_percentile'] = pct; reg.to_parquet(OUT / 'regions.parquet', index=False)
        lad = pd.read_parquet(OUT / 'ladder.parquet')
        lad['median_boundary_null_percentile'] = lad.K.map(reg.groupby('K').boundary_contrast_null_percentile.median())
        lad.to_parquet(OUT / 'ladder.parquet', index=False)
        log(f"null done ({time.time() - t0:.0f} s)")


if __name__ == '__main__':
    main()
