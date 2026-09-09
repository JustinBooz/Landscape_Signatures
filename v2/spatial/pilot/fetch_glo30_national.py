#!/usr/bin/env python
"""fetch_glo30_national.py — Copernicus GLO-30 tiles for Switzerland + a 410 km buffer (the L13 = 409.6 km far field),
then one LV95 mosaic at 30 m (int16 metres, EGM2008 heights as delivered). Resumable; 404 (sea) tiles skipped."""
import math, time, json, urllib.request, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from pyproj import Transformer
ROOT = Path(__file__).resolve().parent; D = ROOT / 'data' / 'glo30_national'; D.mkdir(parents=True, exist_ok=True)
GLO = 'https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif'
BUF = 410_000; X0, X1, Y0, Y1 = 2_485_000 - BUF, 2_834_000 + BUF, 1_075_000 - BUF, 1_296_000 + BUF     # CH bbox + buffer (LV95)
T = Transformer.from_crs(2056, 4326, always_xy=True)
def tiles():
    pts = [T.transform(x, y) for x in np.linspace(X0, X1, 12) for y in np.linspace(Y0, Y1, 12)]
    lon0, lon1 = math.floor(min(p[0] for p in pts)), math.floor(max(p[0] for p in pts)); lat0, lat1 = math.floor(min(p[1] for p in pts)), math.floor(max(p[1] for p in pts))
    return [(la, lo) for la in range(lat0, lat1 + 1) for lo in range(lon0, lon1 + 1)]
def get(la, lo):
    name = GLO.format(lat='N%02d' % la, lon=('E%03d' % lo) if lo >= 0 else ('W%03d' % -lo)); dest = D / Path(name).name
    try:
        r = urllib.request.urlopen(urllib.request.Request(name, method='HEAD'), timeout=60); size = int(r.headers['Content-Length'])
    except urllib.error.HTTPError as e:
        return (la, lo, 'missing' if e.code == 404 else f'http{e.code}')
    if dest.exists() and dest.stat().st_size == size: return (la, lo, 'have')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(name, timeout=600) as r, open(dest.with_suffix('.part'), 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b)
            dest.with_suffix('.part').rename(dest); return (la, lo, 'downloaded')
        except Exception: time.sleep(5)
    return (la, lo, 'failed')
def mosaic():
    """reproject each 1-degree tile into ITS OWN window of the LV95 target (not the whole 1.35-gigacell array per tile)."""
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.transform import from_origin
    res = 30; n_x = int((X1 - X0) / res); n_y = int((Y1 - Y0) / res)
    dst = np.lib.format.open_memmap(D / 'glo30_national_lv95_30m_int16.npy', mode='w+', dtype=np.int16, shape=(n_y, n_x)); dst[:] = -32768
    files = sorted(D.glob('*.tif'))
    for i, f in enumerate(files):
        with rasterio.open(f) as src:
            bx0, by0, bx1, by1 = transform_bounds(src.crs, 'EPSG:2056', *src.bounds, densify_pts=21)
            c0 = max(0, int((bx0 - X0) / res) - 2); c1 = min(n_x, int(math.ceil((bx1 - X0) / res)) + 2)
            r0 = max(0, int((Y1 - by1) / res) - 2); r1 = min(n_y, int(math.ceil((Y1 - by0) / res)) + 2)
            if c1 <= c0 or r1 <= r0: continue
            win = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
            reproject(source=rasterio.band(src, 1), destination=win, dst_transform=from_origin(X0 + c0 * res, Y1 - r0 * res, res, res), dst_crs='EPSG:2056',
                      src_nodata=src.nodata, dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=6)
            m = ~np.isnan(win); block = dst[r0:r1, c0:c1]; block[m] = np.round(win[m]).astype(np.int16); dst[r0:r1, c0:c1] = block
        if i % 20 == 0 or i == len(files) - 1: print(f'  {i+1}/{len(files)} {f.name} window {r1-r0}x{c1-c0}', flush=True)
    dst.flush(); nod = float((dst == -32768).mean())
    json.dump(dict(x0=X0, y_top=Y1, res=res, n_x=n_x, n_y=n_y, nodata=-32768, dtype='int16', vertical_datum='EGM2008 as delivered', n_tiles=len(files), buffer_m=BUF, nodata_frac=nod), open(D / 'glo30_national_meta.json', 'w'), indent=1)
    print('mosaic done', dst.shape, 'nodata frac %.3f' % nod, flush=True)

if __name__ == '__main__':
    tl = tiles(); print(len(tl), 'candidate tiles', flush=True); st = {}
    with ThreadPoolExecutor(8) as ex:
        for f in as_completed([ex.submit(get, la, lo) for la, lo in tl]):
            la, lo, s = f.result(); st[s] = st.get(s, 0) + 1
    print('download summary', st, flush=True); mosaic(); print('GLO_NATIONAL_DONE')
