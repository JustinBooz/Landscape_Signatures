#!/usr/bin/env python
"""figure_nearfield.py — look at the near field directly: for chosen scenes, one azimuth slice and one panorama crop,
points vs the 0.5 m DSM, so the resolution question is answered by inspection as well as by statistics."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_pano as R

OUT = Path(__file__).resolve().parent / 'out'
rmeta = json.load(open(OUT / 'rasters' / 'rasters_meta.json'))
dsm = R.Level('dsm05', rmeta['dsm05']); a2 = R.Level('alti2', rmeta['alti2']); g30 = R.Level('glo30', rmeta['glo30']); a05 = R.Level('alti05', rmeta['alti05'])
sc = pd.read_parquet(OUT / 'scenes.parquet')
C = np.load(OUT / 'record_compact.npz')
sky = C['sky'][:, -1].reshape(len(C['scene_id']), -1).mean(1)
sid2row = {int(s): i for i, s in enumerate(C['scene_id'])}
blk = R.PointBlock(2024); print(f'{blk.n:,} points', flush=True)
DEG = R.DEG; MAZ, MEL = R.MAZ, R.MEL

def scene_rows(n=3):
    ok = sc.scene_id.map(lambda s: sid2row.get(int(s))).notna()
    v = sc[ok].copy(); v['sky'] = [sky[sid2row[int(s)]] for s in v.scene_id]
    return [v.iloc[int(i)] for i in (v.sky.values.argsort()[[2, len(v) // 2, len(v) - 3]])]

def dsm_profile(X, Y, z_eye, az_deg, rmax=300.0, step=0.25):
    r = np.arange(0.5, rmax, step)
    x = X + r * math.sin(math.radians(az_deg)); y = Y + r * math.cos(math.radians(az_deg))
    h = np.array([dsm.at(xi, yi) for xi, yi in zip(x, y)])
    el = np.degrees(np.arctan2(h - z_eye - r ** 2 / (2 * R.R_EFF), r))
    return r, el, np.sqrt(r ** 2 + (h - z_eye) ** 2)

rows = scene_rows()
fig, axs = plt.subplots(len(rows), 2, figsize=(15, 4.2 * len(rows)))
CLS = {0: ('ground', '#8c6d3f'), 1: ('vegetation', '#2e7d32'), 2: ('building roof', '#b23a48'), 3: ('water', '#2a6f97'),
       4: ('bridge', '#7b5ea7'), 6: ('facade', '#e07a1f'), 8: ('unclassified', '#888888')}
for ri, row in enumerate(rows):
    X, Y = float(row.x), float(row.y); vx, vy = X - R.BLOCK_X0, Y - R.BLOCK_Y0
    z_eye = float(a05.at(X, Y)) + float(row.h_cam)
    idx = blk.gather(vx, vy, 300.0)
    dx = blk.x[idx] - vx; dy = blk.y[idx] - vy; dz = blk.z[idx] - z_eye
    dh = np.sqrt(dx ** 2 + dy ** 2); keep = (dh <= 300) & (dh > 0.25)
    dx, dy, dz, dh = dx[keep], dy[keep], dz[keep], dh[keep]; g = blk.grp[idx][keep]
    az = np.degrees(np.arctan2(dx, dy)) % 360
    el = np.degrees(np.arctan2(dz - dh ** 2 / (2 * R.R_EFF), dh)); d3 = np.sqrt(dh ** 2 + dz ** 2)
    # pick the azimuth with the most near-field structure (most returns within 60 m)
    hist = np.histogram(az[d3 < 60], bins=72, range=(0, 360))[0]; a0 = (hist.argmax() + 0.5) * 5
    m = (np.abs((az - a0 + 180) % 360 - 180) < 2.5)
    ax = axs[ri, 0]
    for gi, (nm, col) in CLS.items():
        mm = m & (g == gi)
        if mm.sum(): ax.scatter(d3[mm], el[mm], s=1.5, c=col, label=f'{nm} ({mm.sum()})', alpha=0.55, linewidths=0)
    r_, el_, d_ = dsm_profile(X, Y, z_eye, a0)
    ax.plot(d_, el_, 'k-', lw=1.2, label='0.5 m DSM ray')
    gr = np.logspace(np.log10(0.5), np.log10(320), 200)
    ax.plot(gr, np.degrees(np.arctan2(-float(row.h_cam), np.sqrt(np.maximum(gr**2 - row.h_cam**2, 1e-6)))), ':', c='#999999', lw=1, label='flat ground at eye height %.1f m' % row.h_cam)
    ax.set_xscale('log'); ax.set_xlim(0.5, 320); ax.set_ylim(-90, 70)
    ax.set_xlabel('distance (m, log)'); ax.set_ylabel('elevation (°)')
    ax.set_title(f'scene {int(row.scene_id)} — 5° azimuth slice at {a0:.0f}° (sky {row.sky:.2f}); LiDAR returns vs the raster ray', fontsize=9)
    ax.legend(fontsize=6, markerscale=3, loc='upper right'); ax.grid(alpha=.2)
    # right: first-layer depth at 0.1° for the same 90° window, points vs DSM
    win = ((az - (a0 - 45)) % 360) < 90
    ai = (((az[win] - (a0 - 45)) % 360) * 10).astype(int).clip(0, 899); ei = ((el[win] + 90) * 10).astype(int).clip(0, 1799)
    P = np.full((900, 1800), np.inf); np.minimum.at(P, (ai, ei), d3[win].astype(np.float64)); P[~np.isfinite(P)] = np.nan
    D = np.full((900, 1800), np.inf)
    for k in range(900):
        r_, el_, d_ = dsm_profile(X, Y, z_eye, (a0 - 45) + k * 0.1)
        e_ = ((el_ + 90) * 10).astype(int).clip(0, 1799); np.minimum.at(D, (np.full(len(e_), k), e_), d_.astype(np.float64))
    D[~np.isfinite(D)] = np.nan
    ax = axs[ri, 1]
    img = np.full((1800, 900, 3), 1.0)
    lo, hi = np.log10(1), np.log10(300)
    cm = plt.get_cmap('viridis')
    both = ~np.isnan(P.T); img[both] = cm((np.clip(np.log10(P.T[both]), lo, hi) - lo) / (hi - lo))[:, :3]
    dd = np.isnan(P.T) & ~np.isnan(D.T)
    img[dd] = 0.45 * cm((np.clip(np.log10(D.T[dd]), lo, hi) - lo) / (hi - lo))[:, :3] + 0.55
    ax.imshow(img, origin='lower', aspect='auto', extent=[a0 - 45, a0 + 45, -90, 90])
    ax.set_ylim(-90, 70); ax.set_xlabel('azimuth (°)'); ax.set_ylabel('elevation (°)')
    ax.set_title('first-layer depth at 0.1°: saturated = a LiDAR return, pale = only the 0.5 m raster reaches it', fontsize=9)
plt.tight_layout(); plt.savefig(OUT / 'figures' / 'nearfield_points_vs_raster.png', dpi=115); plt.close()
print('wrote', OUT / 'figures' / 'nearfield_points_vs_raster.png')
