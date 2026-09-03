#!/usr/bin/env python
"""verify_resolution.py — does the near field actually use resolution finer than 0.5 m, and does the 5° record keep it?

Four measurements on a sample of pilot scenes (points < 300 m, cycle 2024):
 1. ACHIEVED angular sampling by range: returns per steradian per range shell -> delta_theta_eff = 1/sqrt(density);
    compared with the ladder's s*(r) prediction from the measured cloud spacing s0 and with the 0.5 m raster's.
 2. POINTS vs 0.5 m DSM in the same near field: identical 0.1° first-layer render, one from the full cloud, one
    ray-marched over the 0.5 m DSM. Difference per micro-bin = what the extra resolution actually buys.
 3. MULTI-LAYER content: fraction of 0.1° directions holding >= 2 depth layers separated by > 1 m (canopy over
    ground, façade with balconies, trees in front of walls) — structure a 2.5-D raster cannot represent at all.
 4. GRID adequacy: first-layer depth variability WITHIN one 5° x el bin (from its 0.1° micro-bins) vs across bins —
    how much near-field angular structure the coarse record aggregates away (the stage-0 bin-resolution question).
"""
import json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_pano as R

ROOT = Path(__file__).resolve().parent; OUT = ROOT / 'out'
MAZ, MEL, DEG = R.MAZ, R.MEL, R.DEG

@njit(cache=True)
def _layers(x, y, z, grp, idx, vx, vy, vz, rp, r_eff, deg, dmin, dsec, gmin, azel, shell_occ, shell_cnt, shell_edges):
    """first and second depth layer per 0.1° micro-bin (second = nearest return > first + 1 m); returns per range shell."""
    rp2 = rp * rp
    for k in range(idx.shape[0]):
        i = idx[k]
        dx = x[i] - vx; dy = y[i] - vy; dh2 = dx * dx + dy * dy
        if dh2 > rp2: continue
        dz = z[i] - vz; dh = math.sqrt(dh2); d3 = math.sqrt(dh2 + dz * dz)
        if d3 < 0.25: continue
        az = math.atan2(dx, dy) / deg
        if az < 0: az += 360.0
        el = math.atan2(dz - dh2 / (2.0 * r_eff), dh) / deg
        a = int(az * 10.0)
        if a >= 3600: a = 3599
        e = int((el + 90.0) * 10.0)
        if e >= 1800: e = 1799
        if e < 0: e = 0
        m = a * 1800 + e
        azel[k, 0] = az; azel[k, 1] = el; azel[k, 2] = d3
        if d3 < dmin[m]:
            if dmin[m] < 1e29 and dmin[m] > d3 + 1.0:
                dsec[m] = dmin[m]
            dmin[m] = d3; gmin[m] = grp[i]
        elif d3 > dmin[m] + 1.0 and d3 < dsec[m]:
            dsec[m] = d3
        for s in range(shell_edges.shape[0] - 1):
            if d3 >= shell_edges[s] and d3 < shell_edges[s + 1]:
                shell_cnt[s] += 1; shell_occ[s, m] = 1; break

def main():
    n_scenes = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rmeta = json.load(open(OUT / 'rasters' / 'rasters_meta.json'))
    dsm = R.Level('dsm05', rmeta['dsm05']); a2 = R.Level('alti2', rmeta['alti2']); g30 = R.Level('glo30', rmeta['glo30']); a05 = R.Level('alti05', rmeta['alti05'])
    sc = pd.read_parquet(OUT / 'scenes.parquet')
    rng = np.random.default_rng(1); ids = rng.permutation(len(sc))[:n_scenes]
    blk = R.PointBlock(2024); print(f'{blk.n:,} points loaded', flush=True)
    RP = 300.0
    shell_edges = np.array([0.25, 1, 2, 4, 8, 16, 32, 64, 128, 300], np.float64)
    OM = R.OMEGA
    res = dict(shell=[], cover=[], cmp=[], multilayer=[], within_bin=[], s0=[], scene_id=[])
    dmin = np.zeros(MAZ * MEL, np.float32); dsec = np.zeros(MAZ * MEL, np.float32)
    dmin_d = np.zeros(MAZ * MEL, np.float32); run_db = np.zeros(200000, np.int32)
    shell_occ = np.zeros((len(shell_edges) - 1, MAZ * MEL), np.uint8)
    e_idx = np.arange(MAZ * MEL) % MEL; om_all = OM[e_idx]
    el_mid = (np.arange(MEL) + 0.5) * 0.1 - 90.0
    BANDS = [(-90, -10), (-10, -2), (-2, 2), (2, 10), (10, 90)]
    for c, si in enumerate(ids):
        row = sc.iloc[si]; X, Y = float(row.x), float(row.y); vx, vy = X - R.BLOCK_X0, Y - R.BLOCK_Y0
        z = a05.at(X, Y); z_eye = float(z) + float(row.h_cam)
        idx = blk.gather(vx, vy, RP)
        dmin[:] = np.inf; dsec[:] = np.inf; shell = np.zeros(len(shell_edges) - 1, np.int64); shell_occ[:] = 0
        gmin = np.full(MAZ * MEL, 255, np.uint8); azel = np.zeros((len(idx), 3), np.float32)
        _layers(blk.x, blk.y, blk.z, blk.grp, idx, vx, vy, z_eye, RP, R.R_EFF, DEG, dmin, dsec, gmin, azel, shell_occ, shell, shell_edges)
        # --- 1. achieved angular sampling: EMPIRICAL nearest-neighbour angular separation between returns
        from scipy.spatial import cKDTree
        srow = []; s0_loc = blk.local_spacing(vx, vy)
        for s in range(len(shell_edges) - 1):
            r0, r1 = shell_edges[s], shell_edges[s + 1]
            sel = (azel[:, 2] >= r0) & (azel[:, 2] < r1)
            n_ = int(sel.sum())
            if n_ < 50:
                srow.append((n_, np.nan, math.degrees(s0_loc / math.sqrt(r0 * r1)))); continue
            sub = azel[sel]
            if n_ > 4000:
                sub = sub[np.random.default_rng(0).choice(n_, 4000, replace=False)]
            el_r = np.radians(sub[:, 1]); az_r = np.radians(sub[:, 0])
            P = np.stack([np.cos(el_r) * np.sin(az_r), np.cos(el_r) * np.cos(az_r), np.sin(el_r)], 1)   # unit sphere
            dd, _ = cKDTree(P).query(P, k=2)
            srow.append((n_, float(np.degrees(np.median(dd[:, 1]))), math.degrees(s0_loc / math.sqrt(r0 * r1))))
        res['shell'].append(srow)
        # --- 1b. angular COVERAGE of the near field at three scales, by elevation band
        has = np.isfinite(dmin).reshape(MAZ, MEL)
        blk05 = has.reshape(720, 5, 360, 5).any((1, 3))              # 0.5 deg blocks
        bin5 = has.reshape(72, 50, MEL).any(1)                        # 5 deg azimuth x 0.1 deg el
        crow = []
        for lo, hi in BANDS:
            m_ = (el_mid >= lo) & (el_mid < hi)
            m5 = m_.reshape(360, 5).any(1)
            crow.append((float(has[:, m_].mean()), float(blk05[:, m5].mean()), float(bin5[:, m_].mean())))
        res['cover'].append(crow)
        # --- 2. points vs 0.5 m DSM at a COMMON scale (0.5 deg blocks, nearest surface in the block)
        dmin_d[:] = np.inf
        vh = np.zeros((R.NAZ * R.NEL, R.ND)); prov = np.zeros((R.NAZ * R.NEL, 4)); hmax = np.full(MAZ, -90.0); hr = np.zeros(MAZ)
        hsrc = np.zeros(MAZ, np.uint8); bd = np.full(MAZ, -90.0); bt = np.full(MAZ, -90.0); cov = np.zeros(MAZ * MEL, np.uint8); st = np.zeros(2, np.int64)
        R._sweep(X, Y, z_eye, 0.5, RP, 0.0008, R.R_EFF, DEG, dsm.arr, dsm.x0, dsm.yt, dsm.res, dsm.n,
                 a2.arr, a2.x0, a2.yt, a2.res, a2.n, g30.arr, g30.x0, g30.yt, g30.res, g30.n,
                 1e9, 1e9, 1e9, 1e9 + 1, OM, R.CEL_OF_MICRO, vh, prov, hmax, hr, hsrc, bd, bt, cov, run_db, dmin_d, st)
        P = dmin.reshape(720, 5, 360, 5).min((1, 3)); D = dmin_d.reshape(720, 5, 360, 5).min((1, 3))
        nret = np.isfinite(dmin).reshape(720, 5, 360, 5).sum((1, 3))          # sampled micro-bins per 0.5 deg block
        gm = gmin.reshape(720, 5, 360, 5)
        gfirst = np.take_along_axis(gm.reshape(720, 5, 360, 5).reshape(720, 5, 360, 5).reshape(-1, 25),
                                    np.nanargmin(np.where(np.isfinite(dmin.reshape(-1, 25)), dmin.reshape(-1, 25), np.inf), 1)[:, None], 1).reshape(720, 360)
        both = np.isfinite(P) & np.isfinite(D); adeq = both & (nret >= 3)
        d = np.log2(P[both]) - np.log2(D[both]); da = np.log2(P[adeq]) - np.log2(D[adeq])
        gn = gfirst[adeq][da < -0.1]
        res['cmp'].append((float(np.isfinite(P).mean()), float(np.isfinite(D).mean()), int(both.sum()),
                           float(np.median(np.abs(d))), float(np.mean(d < -0.1)), float(np.mean(d > 0.1)),
                           float(np.mean(d < -1.0)), float(np.mean(d > 1.0)),
                           float(adeq.mean()), float(np.median(np.abs(da))) if adeq.any() else np.nan,
                           float(np.mean(da < -0.1)) if adeq.any() else np.nan, float(np.mean(da > 0.1)) if adeq.any() else np.nan,
                           float(np.mean(np.isin(gn, [1, 2, 6]))) if gn.size else np.nan))
        # --- 3. multi-layer content
        has1 = np.isfinite(dmin); has2 = has1 & np.isfinite(dsec)
        res['multilayer'].append((int(has1.sum()), int(has2.sum()), float(np.median(dsec[has2] - dmin[has2])) if has2.any() else np.nan))
        # --- 4. grid adequacy
        L = np.log2(np.where(np.isfinite(dmin), dmin, np.nan)).reshape(MAZ, MEL)
        cel = R.CEL_OF_MICRO; wi, ac = [], []
        for ce in range(R.NEL):
            rows = np.where(cel == ce)[0]
            if len(rows) == 0: continue
            sub = L[:, rows].reshape(R.NAZ, 50 * len(rows))
            with np.errstate(all='ignore'):
                w = np.nanstd(sub, axis=1); m_ = np.nanmean(sub, axis=1)
            if np.isfinite(w).any(): wi.append(np.nanmean(w)); ac.append(np.nanstd(m_))
        res['within_bin'].append((float(np.nanmean(wi)), float(np.nanmean(ac))))
        res['s0'].append(float(blk.local_spacing(vx, vy))); res['scene_id'].append(int(row.scene_id))
        if c % 6 == 0: print(f'  scene {c+1}/{len(ids)}', flush=True)
    # ---------------- report
    ang = np.array([[c[1] for c in row] for row in res['shell']], float)
    th = np.array([[c[2] for c in row] for row in res['shell']], float)
    cnt = np.array([[c[0] for c in row] for row in res['shell']], float)
    print('\n=== 1. ACHIEVED angular sampling of the point cloud, by range (median over %d scenes, cycle 2024)' % len(ids))
    print('  shell (m)     returns   NN spacing (measured)   s0/r (theory)   0.5 m DSM would give   record bin')
    for s in range(len(shell_edges) - 1):
        r0, r1 = shell_edges[s], shell_edges[s + 1]; rm = math.sqrt(r0 * r1); raster = math.degrees(0.5 / rm)
        print('  %5.1f-%-6.1f %8d   %10.3f deg   %10.3f deg   %10.3f deg   5 deg' % (
            r0, r1, np.median(cnt[:, s]), np.nanmedian(ang[:, s]), np.nanmedian(th[:, s]), raster))
    cov = np.array(res['cover'], float)
    print('\n=== 1b. Angular COVERAGE of the near field (< 300 m) at three scales, by elevation band')
    print('  band            0.1 deg    0.5 deg    5 deg-az')
    for i, (lo, hi) in enumerate(BANDS):
        print('  %+4d..%+4d deg   %6.2f    %6.2f    %6.2f' % (lo, hi, np.median(cov[:, i, 0]), np.median(cov[:, i, 1]), np.median(cov[:, i, 2])))
    cm = np.array(res['cmp'], float)
    print('\n=== 2. POINTS vs 0.5 m DSM at a COMMON 0.5 deg scale, inside 300 m')
    print('  blocks with a surface: points %.2f, DSM %.2f' % (np.median(cm[:, 0]), np.median(cm[:, 1])))
    print('  median |log2 depth diff| where both see one: %.3f (%.0f %% depth)' % (np.median(cm[:, 3]), 100 * (2 ** np.median(cm[:, 3]) - 1)))
    print('  points see something NEARER (> 7 %%): %.2f   (> 2x nearer: %.2f)' % (np.median(cm[:, 4]), np.median(cm[:, 6])))
    print('  DSM nearer (> 7 %%): %.2f   (> 2x nearer: %.2f)' % (np.median(cm[:, 5]), np.median(cm[:, 7])))
    print('  RESTRICTED to blocks with >= 3 sampled directions (%.2f of blocks): median |log2 diff| %.3f (%.0f %% depth);'
          ' points nearer %.2f, DSM nearer %.2f; of the points-nearer cases %.2f are vegetation/building/facade returns' % (
        np.median(cm[:, 8]), np.median(cm[:, 9]), 100 * (2 ** np.median(cm[:, 9]) - 1), np.median(cm[:, 10]), np.median(cm[:, 11]), np.nanmedian(cm[:, 12])))
    ml = np.array(res['multilayer'], float)
    print('\n=== 3. MULTI-LAYER content (points only; a 2.5-D raster can carry none of it)')
    print('  directions with >= 2 layers separated by > 1 m: %.3f of directions with a return; median gap %.1f m' % (
        np.median(ml[:, 1] / np.maximum(ml[:, 0], 1)), np.nanmedian(ml[:, 2])))
    wb = np.array(res['within_bin'], float)
    print('\n=== 4. GRID adequacy: first-layer log2-depth spread WITHIN a 5 deg x el bin vs ACROSS bins')
    print('  within %.2f log2 (factor %.2f)   across %.2f log2 (factor %.2f)   ratio %.2f' % (
        np.nanmedian(wb[:, 0]), 2 ** np.nanmedian(wb[:, 0]), np.nanmedian(wb[:, 1]), 2 ** np.nanmedian(wb[:, 1]),
        np.nanmedian(wb[:, 0]) / np.nanmedian(wb[:, 1])))
    json.dump({'n_scenes': len(ids), 's0_median': float(np.nanmedian(res['s0'])), 'shell_edges': shell_edges.tolist(),
               'achieved_nn_deg': np.nanmedian(ang, 0).tolist(), 'theory_s0_over_r_deg': np.nanmedian(np.array([[c[2] for c in row] for row in res['shell']], float), 0).tolist(),
               'raster_deg': [math.degrees(0.5 / math.sqrt(shell_edges[s] * shell_edges[s + 1])) for s in range(len(shell_edges) - 1)],
               'coverage_bands': [list(b) for b in BANDS], 'coverage': np.median(cov, 0).tolist(),
               'pts_vs_dsm_block05': {'cover_points': float(np.median(cm[:, 0])), 'cover_dsm': float(np.median(cm[:, 1])),
                                      'median_abs_log2': float(np.median(cm[:, 3])), 'frac_points_nearer': float(np.median(cm[:, 4])),
                                      'frac_dsm_nearer': float(np.median(cm[:, 5])), 'frac_points_2x_nearer': float(np.median(cm[:, 6])),
                                      'frac_dsm_2x_nearer': float(np.median(cm[:, 7]))},
               'multilayer_frac': float(np.median(ml[:, 1] / np.maximum(ml[:, 0], 1))), 'multilayer_gap_m': float(np.nanmedian(ml[:, 2])),
               'within_bin_log2': float(np.nanmedian(wb[:, 0])), 'across_bin_log2': float(np.nanmedian(wb[:, 1]))},
              open(OUT / 'verify_resolution.json', 'w'), indent=1)
    print('\nwrote', OUT / 'verify_resolution.json')

if __name__ == '__main__':
    main()
