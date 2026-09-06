#!/usr/bin/env python
"""prep_rasters.py — build the LV95 raster ladder for the pilot as memmap-able float32 mosaics.

Levels (draft §2.2 source ladder):  dsm05 (swissSURFACE3D raster 0.5 m, 7x7 km)  ->  alti2 (swissALTI3D 2 m, 35x35 km)
                                    ->  glo30 (Copernicus GLO-30 DSM warped to LV95 at 30 m, +-FAR_KM box)
plus alti05 (swissALTI3D 0.5 m, 3x3 km) as the eye-level DTM datum.
Also measures: GLO-30 (EGM2008) vs swissALTI3D 2 m (LN02) height offset on random land samples in the overlap
(the cross-border datum-shift measurand, draft §2.3), and the per-level nodata coverage.
"""
import json, re, time, sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parent
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument('--tile', default='2559-1142'); _ap.add_argument('--no-glo', action='store_true'); _args = _ap.parse_args()
TILE = tuple(int(v) for v in _args.tile.split('-')); FAR_KM = 250
DATA = ROOT / 'data' if TILE == (2559, 1142) else ROOT / 'data' / _args.tile
OUT = ROOT / 'out'; RAS = OUT / 'rasters' if TILE == (2559, 1142) else OUT / f'rasters_{_args.tile}'; RAS.mkdir(parents=True, exist_ok=True)

def mosaic_swiss(sub, res, R, name):
    """Place aligned swisstopo 1-km COG tiles into one float32 array; NaN where no tile / nodata."""
    x0, y0 = (TILE[0] - R) * 1000, (TILE[1] - R) * 1000
    n = int((2 * R + 1) * 1000 / res)
    arr = np.full((n, n), np.nan, np.float32)      # row 0 = north edge
    files = sorted((DATA / sub).glob('*.tif')); used = 0
    for f in files:
        m = re.search(r'_(\d{4})-(\d{4})_', f.name); tx, ty = int(m.group(1)), int(m.group(2))
        with rasterio.open(f) as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            a[a < -1000] = np.nan
            tr = src.transform
            assert abs(tr.a - res) < 1e-6 and abs(-tr.e - res) < 1e-6, (f.name, tr)
            c0 = int(round((tr.c - x0) / res)); r0 = int(round(((y0 + (2 * R + 1) * 1000) - tr.f) / res))
            h, w = a.shape
            if c0 < 0 or r0 < 0 or c0 + w > n or r0 + h > n:
                continue
            arr[r0:r0 + h, c0:c0 + w] = a; used += 1
    np.save(RAS / f'{name}.npy', arr)
    meta = {'x0': x0, 'y_top': y0 + (2 * R + 1) * 1000, 'res': res, 'n': n, 'tiles_used': used, 'tiles_found': len(files),
            'nan_frac': float(np.isnan(arr).mean())}
    print(name, meta, flush=True)
    return meta

def mosaic_glo30():
    cx, cy = TILE[0] * 1000 + 500, TILE[1] * 1000 + 500
    res = 30; half = FAR_KM * 1000
    x0, y_top = cx - half, cy + half
    n = int(2 * half / res)
    dst = np.full((n, n), np.nan, np.float32)
    dst_tr = from_origin(x0, y_top, res, res)
    files = sorted((DATA / 'glo30').glob('*.tif'))
    for f in files:
        with rasterio.open(f) as src:
            tmp = np.full((n, n), np.nan, np.float32)
            reproject(source=rasterio.band(src, 1), destination=tmp, dst_transform=dst_tr, dst_crs='EPSG:2056',
                      src_nodata=src.nodata, dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4)
            m = ~np.isnan(tmp); dst[m] = tmp[m]
        print('  glo30', f.name, 'filled %.3f' % (~np.isnan(dst)).mean(), flush=True)
    np.save(RAS / 'glo30.npy', dst)
    meta = {'x0': x0, 'y_top': y_top, 'res': res, 'n': n, 'tiles_found': len(files), 'nan_frac': float(np.isnan(dst).mean()),
            'vertical_datum': 'EGM2008 (as delivered; no shift applied — offset measured below)'}
    print('glo30', meta, flush=True)
    return meta

def sample(arr, meta, xs, ys):
    c = ((xs - meta['x0']) / meta['res']).astype(int); r = ((meta['y_top'] - ys) / meta['res']).astype(int)
    ok = (c >= 0) & (r >= 0) & (c < meta['n']) & (r < meta['n'])
    out = np.full(len(xs), np.nan, np.float32); out[ok] = arr[r[ok], c[ok]]
    return out

def main():
    t = time.time(); metas = {}
    metas['alti05'] = mosaic_swiss('alti05', 0.5, 1, 'alti05')
    metas['dsm05'] = mosaic_swiss('dsm05', 0.5, 3, 'dsm05')
    metas['alti2'] = mosaic_swiss('alti2', 2.0, 17, 'alti2')
    metas['glo30'] = None if _args.no_glo else mosaic_glo30()
    if _args.no_glo:
        metas['built'] = time.strftime('%Y-%m-%d %H:%M:%S'); json.dump(metas, open(RAS / 'rasters_meta.json', 'w'), indent=1); print('DONE (no glo) %.0fs' % (time.time() - t)); return
    # datum offset: GLO-30 vs swissALTI3D 2 m on random points inside the 2 m mosaic (land only = non-NaN in alti2)
    rng = np.random.default_rng(0); a2 = np.load(RAS / 'alti2.npy', mmap_mode='r'); g = np.load(RAS / 'glo30.npy', mmap_mode='r')
    m2 = metas['alti2']; xs = rng.uniform(m2['x0'], m2['x0'] + m2['n'] * m2['res'], 200000); ys = rng.uniform(m2['y_top'] - m2['n'] * m2['res'], m2['y_top'], 200000)
    v2 = sample(a2, m2, xs, ys); vg = sample(g, metas['glo30'], xs, ys)
    ok = ~np.isnan(v2) & ~np.isnan(vg); d = (vg - v2)[ok]
    # slope-stratified: GLO-30 (30 m) vs 2 m differ by terrain smoothing on slopes; report flat-terrain offset separately
    metas['datum_offset_glo30_minus_alti2_m'] = {'n': int(ok.sum()), 'mean': float(d.mean()), 'median': float(np.median(d)),
                                                'std': float(d.std()), 'p05': float(np.percentile(d, 5)), 'p95': float(np.percentile(d, 95))}
    # dsm05 vs alti2 in overlap (surface minus terrain = canopy/buildings; the mid-field DSM-vs-DTM bias input)
    d5 = np.load(RAS / 'dsm05.npy', mmap_mode='r'); m5 = metas['dsm05']
    xs5 = rng.uniform(m5['x0'], m5['x0'] + m5['n'] * m5['res'], 200000); ys5 = rng.uniform(m5['y_top'] - m5['n'] * m5['res'], m5['y_top'], 200000)
    s5 = sample(d5, m5, xs5, ys5); t2 = sample(a2, m2, xs5, ys5); ok5 = ~np.isnan(s5) & ~np.isnan(t2); dd = (s5 - t2)[ok5]
    metas['dsm05_minus_alti2_m'] = {'n': int(ok5.sum()), 'mean': float(dd.mean()), 'median': float(np.median(dd)),
                                    'p90': float(np.percentile(dd, 90)), 'p99': float(np.percentile(dd, 99)), 'frac_gt_2m': float((dd > 2).mean())}
    metas['built'] = time.strftime('%Y-%m-%d %H:%M:%S'); metas['seconds'] = round(time.time() - t, 1)
    json.dump(metas, open(RAS / 'rasters_meta.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in metas.items() if 'minus' in k}, indent=1)); print('DONE %.0fs' % (time.time() - t))

if __name__ == '__main__':
    main()
