#!/usr/bin/env python3
"""Which study-panel candidates lie outside Switzerland or within 1,024 m of the national border? (Claude, 2026-10-10; user:
urban sites shown with 0 residents per hectare.) The ten surroundings fields come from Swiss-only sources (STATPOP, GWR,
Arealstatistik, swissTLM3D, swissALTI3D, ...): outside Switzerland they read as empty, and a 1,024 m window that crosses the
border is truncated. Read-only.

Boundary: BFS generalized national boundary G1 2025-01-01 (LV95). Inside/outside by exact point-in-polygon; distance to the
border from a 50 m Euclidean distance transform of the rasterised polygon (about +-50 m, plus the G1 generalisation).
Outputs national/border.npz (inside, border_distance_m for every capture of the national table) and selection/border_check.json.
"""
import io, json, zipfile
from pathlib import Path
import numpy as np, shapely
from scipy import ndimage
from matplotlib.path import Path as MPath

NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national'); SEL = NAT.parent / 'selection'
BOUND = Path('/media/jubooz/DISK_2/proxy_data/bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip')
RES = 50.0


def main():
    with zipfile.ZipFile(BOUND) as z:
        m = next(n for n in z.namelist() if 'G1 20250101/Country_G1_20250101_2056.geojson' in n); gj = json.loads(z.read(m))
    geom = shapely.union_all([shapely.geometry.shape(f['geometry']) for f in gj['features']]); shapely.prepare(geom)
    e = np.load(NAT / 'e.npy'); n = np.load(NAT / 'n.npy')
    inside = shapely.contains_xy(geom, e, n)
    x0, y0, x1, y1 = geom.bounds; x0 -= 3000; y0 -= 3000; x1 += 3000; y1 += 3000
    W = int((x1 - x0) / RES) + 1; H = int((y1 - y0) / RES) + 1
    gx = x0 + (np.arange(W) + 0.5) * RES; gy = y0 + (np.arange(H) + 0.5) * RES
    mask = np.zeros((H, W), bool)
    for row in range(0, H, 200):
        yy = gy[row:row + 200]; X, Y = np.meshgrid(gx, yy); mask[row:row + 200] = shapely.contains_xy(geom, X.ravel(), Y.ravel()).reshape(X.shape)
    d_in = ndimage.distance_transform_edt(mask) * RES; d_out = ndimage.distance_transform_edt(~mask) * RES
    ci = np.clip(((e - x0) / RES).astype(int), 0, W - 1); ri = np.clip(((n - y0) / RES).astype(int), 0, H - 1)
    dist = np.where(inside, d_in[ri, ci], -d_out[ri, ci])            # signed: positive inside
    np.savez(NAT / 'border.npz', inside=inside, border_distance_m=dist.astype(np.float32))
    src = np.load(NAT / 'source.npy'); usable = np.load(NAT / 'usable.npy'); season = np.load(NAT / 'season.npy', allow_pickle=True)
    pano = np.isin(src, (0, 3)) & (usable >= 39) & (season.astype(str) == '2')
    pop = np.load(NAT / 'env10.npy', mmap_mode='r')[:, 9]
    def share(m): return dict(n=int(m.sum()), outside=float((~inside[m]).mean()), window_crosses_border=float((dist[m] < 1024).mean()),
                              population_zero=float((np.asarray(pop)[m] == 0).mean()),
                              population_zero_with_window_inside=float((np.asarray(pop)[m & (dist >= 1024)] == 0).mean()))
    out = dict(all_captures=share(np.ones(len(e), bool)), summer_google_apple_39cells=share(pano))
    prop = json.loads((SEL / 'proposal.json').read_text()); ids = np.load(NAT / 'capture_id.npy', mmap_mode='r'); order = np.argsort(ids)
    def row(cid): return int(order[np.searchsorted(np.asarray(ids)[order], cid)])
    sites = [('single', i, s['capture_id']) for i, s in enumerate(prop['singles'])]
    sites += [(k, j, a['capture_id']) for k, v in prop['alternatives'].items() if k.startswith('single') for j, a in enumerate(v)]
    out['panel'] = [dict(slot=k, rank=j, capture_id=int(c), inside=bool(inside[row(c)]), border_distance_m=float(dist[row(c)]),
                         population=float(pop[row(c)])) for k, j, c in sites]
    out['pairs'] = [dict(pair_id=p['pair_id'], e=p.get('e'), n=p.get('n')) for p in prop['pairs']]
    for p in out['pairs']:
        if p['e'] is not None:
            p['inside'] = bool(shapely.contains_xy(geom, p['e'], p['n'])); p['border_distance_m'] = float(np.where(p['inside'], d_in, -d_out)[int((p['n'] - y0) / RES), int((p['e'] - x0) / RES)])
    (SEL / 'border_check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('panel',)}, indent=1))
    for r in out['panel']:
        if r['slot'] == 'single' or not r['inside'] or r['border_distance_m'] < 1024: print(r)


if __name__ == '__main__':
    main()
