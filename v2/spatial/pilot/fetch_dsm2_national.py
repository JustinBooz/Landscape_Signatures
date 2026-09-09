#!/usr/bin/env python
"""fetch_dsm2_national.py — the ONE national 2 m DSM for the spatial field (raster-product redesign 2026-09-04).

Streams the 0.5 m swissSURFACE3D raster tiles (latest survey per km tile, via STAC, region-batched queries) over the
scene tiles + 3x3 neighbours, aggregates each 4x4 block to one 2 m cell (mean; a max band too), and writes both into a
national LV95 mosaic aligned to the km grid. The 0.5 m tiles are NOT kept (a bounded cache). uint16 decimetres with a
-500 m offset (0 = nodata; covers -500..+6053 m at 0.1 m), ~39 GB per band. Idempotent per tile (done-list), resumable,
same meta contract as glo30_national (plus scale/offset) so scene_cloud.Rasters reads it as 'dsm2'.

  python fetch_dsm2_national.py --tiles <tiles.txt|manifest> [--region-km 10] [--workers 8] [--cache DIR] [--out DIR]
  python fetch_dsm2_national.py --test-montreux        # local test: 7x7 km around 2559-1142 from the pilot's cached tiles,
                                                       #   then compare with a 4x4 mean of the pilot dsm05 mosaic
"""
import argparse, json, math, os, re, sys, time, threading
import urllib.request, urllib.parse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
STAC = 'https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swisssurface3d-raster/items'
T2W = Transformer.from_crs(2056, 4326, always_xy=True)
CH_X0, CH_X1, CH_Y0, CH_Y1 = 2_485_000, 2_834_000, 1_075_000, 1_296_000
RES, SRC_RES = 2.0, 0.5
SCALE, OFFSET, NODATA = 0.1, -500.0, 0                       # value = round((h - OFFSET) / SCALE); 0 = nodata
LOCK = threading.Lock()
def log(*a):
    with LOCK: print(time.strftime('%H:%M:%S'), *a, flush=True)

def wgs_bbox(x0, x1, y0, y1):
    pts = [T2W.transform(x, y) for x in np.linspace(x0, x1, 5) for y in np.linspace(y0, y1, 5)]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)

def stac_items(bbox):
    url = STAC + '?' + urllib.parse.urlencode({'bbox': ','.join('%.6f' % v for v in bbox), 'limit': 100}); out = []
    while url:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(url, timeout=120) as r: d = json.load(r)
                break
            except Exception as e:
                time.sleep(5 * (attempt + 1)); d = None
        if d is None: raise RuntimeError('STAC failed: ' + url)
        out += d.get('features', []); url = next((l['href'] for l in d.get('links', []) if l.get('rel') == 'next'), None)
    return out

def latest_assets(items, wanted):
    """tile (tx,ty) -> (year, href) for the 0.5 m COG, latest year, restricted to `wanted` tiles."""
    best = {}
    for it in items:
        m = re.search(r'_(\d{4})_(\d{4})-(\d{4})', it['id'])
        if not m: continue
        yr, tx, ty = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if (tx, ty) not in wanted: continue
        for k, a in it['assets'].items():
            if a['href'].endswith('_0.5_2056_5728.tif') and ((tx, ty) not in best or yr > best[(tx, ty)][0]):
                best[(tx, ty)] = (yr, a['href'])
    return best

def download(href, dest):
    if dest.exists() and dest.stat().st_size > 0: return dest
    dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_suffix('.part')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(href, timeout=300) as r, open(part, 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b)
            part.rename(dest); return dest
        except Exception: time.sleep(5 * (attempt + 1))
    return None

def aggregate(tif):
    """0.5 m tile -> (mean, max) 2 m arrays (uint16 dm+offset), and the tile's LV95 origin."""
    import rasterio
    with rasterio.open(tif) as src:
        a = src.read(1).astype(np.float32); tr = src.transform
        if src.nodata is not None: a[a == src.nodata] = np.nan
        a[a < -1000] = np.nan
        assert abs(tr.a - SRC_RES) < 1e-6, tr
        x0, yt = tr.c, tr.f
    h, w = a.shape; h4, w4 = h // 4 * 4, w // 4 * 4; a = a[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4)
    with np.errstate(all='ignore'):
        mean = np.nanmean(a, axis=(1, 3)); mx = np.nanmax(a, axis=(1, 3))
    def enc(v):
        u = np.zeros(v.shape, np.uint16); ok = np.isfinite(v); u[ok] = np.clip(np.round((v[ok] - OFFSET) / SCALE), 1, 65535).astype(np.uint16); return u
    return enc(mean), enc(mx), x0, yt

class Mosaic:
    def __init__(self, out_dir, bands=('mean', 'max')):
        self.dir = Path(out_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.n_x = int((CH_X1 - CH_X0) / RES); self.n_y = int((CH_Y1 - CH_Y0) / RES)
        self.arr = {}
        for b in bands:
            f = self.dir / f'dsm2_national_{b}_lv95_2m_u16.npy'
            self.arr[b] = np.lib.format.open_memmap(f, mode='r+' if f.exists() else 'w+', dtype=np.uint16, shape=(self.n_y, self.n_x))
        self.done_file = self.dir / 'tiles_done.txt'; self.done = set(self.done_file.read_text().split()) if self.done_file.exists() else set()
        self.years_file = self.dir / 'tile_years.json'; self.years = json.load(open(self.years_file)) if self.years_file.exists() else {}
    def write(self, tile, mean, mx, x0, yt, year=None):
        c0 = int(round((x0 - CH_X0) / RES)); r0 = int(round((CH_Y1 - yt) / RES)); h, w = mean.shape
        if c0 < 0 or r0 < 0 or c0 + w > self.n_x or r0 + h > self.n_y: return False
        self.arr['mean'][r0:r0 + h, c0:c0 + w] = mean; self.arr['max'][r0:r0 + h, c0:c0 + w] = mx
        with LOCK:
            self.done.add(tile); self.done_file.open('a').write(tile + '\n')
            if year is not None: self.years[tile] = int(year)
        return True
    def finish(self, extra):
        for a in self.arr.values(): a.flush()
        json.dump(self.years, open(self.years_file, 'w'))
        meta = dict(x0=CH_X0, y_top=CH_Y1, res=RES, n_x=self.n_x, n_y=self.n_y, dtype='uint16', scale=SCALE, offset=OFFSET, nodata=NODATA,
                    file='dsm2_national_mean_lv95_2m_u16.npy', file_max='dsm2_national_max_lv95_2m_u16.npy', source='swissSURFACE3D raster 0.5 m, latest survey per tile, 4x4 block mean/max',
                    vertical_datum='LN02 as delivered', n_tiles_done=len(self.done), **extra)
        json.dump(meta, open(self.dir / 'dsm2_national_meta.json', 'w'), indent=1); return meta

def wanted_tiles(spec):
    if spec == 'manifest':
        import pyarrow.parquet as pq
        m = pq.read_table('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_7b/manifest.parquet', columns=['lv95_easting', 'lv95_northing']).to_pandas()
        tx = (m.lv95_easting // 1000).astype(int); ty = (m.lv95_northing // 1000).astype(int)
        base = set(zip(tx.tolist(), ty.tolist()))
        return {(x + dx, y + dy) for (x, y) in base for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    return {tuple(int(v) for v in l.split('-')) for l in Path(spec).read_text().split() if l}

def run(wanted, out_dir, cache, region_km, workers, keep_cache):
    mo = Mosaic(out_dir); todo = {t for t in wanted if f'{t[0]}-{t[1]}' not in mo.done}
    log(f'{len(wanted)} tiles wanted, {len(mo.done)} done, {len(todo)} to do')
    xs = sorted({t[0] for t in todo}); ys = sorted({t[1] for t in todo}); n_missing = 0
    for rx in range(min(xs) // region_km * region_km, max(xs) + 1, region_km):
        for ry in range(min(ys) // region_km * region_km, max(ys) + 1, region_km):
            reg = {t for t in todo if rx <= t[0] < rx + region_km and ry <= t[1] < ry + region_km}
            if not reg: continue
            items = stac_items(wgs_bbox(rx * 1000, (rx + region_km) * 1000, ry * 1000, (ry + region_km) * 1000))
            assets = latest_assets(items, reg); n_missing += len(reg) - len(assets)
            def job(t):
                yr, href = assets[t]; dest = Path(cache) / Path(href).name
                f = download(href, dest)
                if f is None: return t, 'download failed'
                mean, mx, x0, yt = aggregate(f); ok = mo.write(f'{t[0]}-{t[1]}', mean, mx, x0, yt, year=yr)
                if not keep_cache:
                    try: f.unlink()
                    except OSError: pass
                return t, 'ok' if ok else 'outside grid'
            with ThreadPoolExecutor(workers) as ex:
                for fut in as_completed([ex.submit(job, t) for t in assets]):
                    t, st = fut.result()
                    if st != 'ok': log('tile', t, st)
            log(f'region {rx}-{ry}: {len(assets)}/{len(reg)} tiles; total done {len(mo.done)}')
    meta = mo.finish(dict(n_tiles_wanted=len(wanted), n_tiles_missing_in_stac=n_missing, built=time.strftime('%Y-%m-%d %H:%M:%S')))
    log('DSM2_DONE', {k: meta[k] for k in ('n_tiles_done', 'n_tiles_missing_in_stac')})

def assemble_blocks(block_root, out_dir):
    """Euler contract: <block_root>/<rx>-<ry>/{dsm2_mean_u16.npy, dsm2_max_u16.npy, meta.json{x0, y_top, res, n_x, n_y, scale, offset, nodata, tiles:{tile:year}}}
    -> the national memmap (same encoding, same grid). Idempotent: a block is skipped when all its tiles are in the done-list."""
    mo = Mosaic(out_dir); n_blocks = 0
    for d in sorted(Path(block_root).glob('*-*')):
        mj = d / 'meta.json'
        if not mj.exists(): continue
        m = json.load(open(mj)); tiles = m.get('tiles', {})
        if tiles and all(t in mo.done for t in tiles): continue
        assert abs(m['res'] - RES) < 1e-9 and abs(m['scale'] - SCALE) < 1e-12 and abs(m['offset'] - OFFSET) < 1e-9, f'block {d.name}: encoding mismatch'
        mean = np.load(d / 'dsm2_mean_u16.npy', mmap_mode='r'); mx = np.load(d / 'dsm2_max_u16.npy', mmap_mode='r')
        c0 = int(round((m['x0'] - CH_X0) / RES)); r0 = int(round((CH_Y1 - m['y_top']) / RES)); h, w = mean.shape
        # clip the block to the national grid (Euler regions start on 10 km lines and can overhang CH_X0 / CH_Y1)
        rs, cs = max(0, -r0), max(0, -c0); re_, ce = min(h, mo.n_y - r0), min(w, mo.n_x - c0)
        if re_ <= rs or ce <= cs: log('block', d.name, 'lies outside the national grid; skipped'); continue
        for band, arr in (('mean', mean), ('max', mx)):
            src = np.asarray(arr[rs:re_, cs:ce]); tgt = mo.arr[band][r0 + rs:r0 + re_, c0 + cs:c0 + ce]; tgt[src > 0] = src[src > 0]
        with LOCK:
            for t, y in tiles.items(): mo.done.add(t); mo.years[t] = int(y); mo.done_file.open('a').write(t + '\n')
        n_blocks += 1
    meta = mo.finish(dict(assembled_from=str(block_root), n_blocks=n_blocks, built=time.strftime('%Y-%m-%d %H:%M:%S')))
    log('ASSEMBLE_DONE', n_blocks, 'blocks;', meta['n_tiles_done'], 'tiles')

def test_montreux():
    """aggregate the pilot's 49 cached 0.5 m tiles (7x7 km) into a test mosaic and compare with a 4x4 mean of the pilot dsm05 mosaic."""
    out = ROOT / 'data' / 'dsm2_test'; wanted = {(x, y) for x in range(2556, 2563) for y in range(1139, 1146)}
    run(wanted, out, ROOT / 'data' / 'dsm05', region_km=10, workers=4, keep_cache=True)
    meta = json.load(open(out / 'dsm2_national_meta.json')); A = np.load(out / meta['file'], mmap_mode='r')
    ref_meta = json.load(open(ROOT / 'out' / 'rasters' / 'rasters_meta.json'))['dsm05']; R5 = np.load(ROOT / 'out' / 'rasters' / 'dsm05.npy', mmap_mode='r')
    n = ref_meta['n']; ref = np.asarray(R5).reshape(n // 4, 4, n // 4, 4)
    with np.errstate(all='ignore'): ref2 = np.nanmean(ref, axis=(1, 3))
    c0 = int((ref_meta['x0'] - CH_X0) / RES); r0 = int((CH_Y1 - ref_meta['y_top']) / RES); h, w = ref2.shape
    got = A[r0:r0 + h, c0:c0 + w].astype(np.float32); got = np.where(got > 0, got * SCALE + OFFSET, np.nan)
    ok = np.isfinite(ref2) & np.isfinite(got); d = np.abs(got[ok] - ref2[ok])
    print(f'TEST: cells compared {ok.sum():,}; coverage got {np.isfinite(got).mean():.4f} vs ref {np.isfinite(ref2).mean():.4f}; '
          f'|diff| max {d.max():.3f} m, p99 {np.percentile(d, 99):.3f} m (quantisation 0.1 m dm ⇒ expect ≤ 0.05 m); PASS={d.max() <= 0.051}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiles', default='manifest'); ap.add_argument('--out', default=str(ROOT / 'data' / 'dsm2_national'))
    ap.add_argument('--cache', default=str(ROOT / 'data' / 'dsm05_stream')); ap.add_argument('--region-km', type=int, default=10)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--keep-cache', action='store_true'); ap.add_argument('--test-montreux', action='store_true')
    ap.add_argument('--from-blocks', default=None, help='assemble Euler region blocks (<root>/<rx>-<ry>/dsm2_{mean,max}_u16.npy + meta.json) into the national memmap')
    a = ap.parse_args()
    if a.test_montreux: test_montreux()
    elif a.from_blocks: assemble_blocks(a.from_blocks, a.out)
    else: run(wanted_tiles(a.tiles), a.out, a.cache, a.region_km, a.workers, a.keep_cache)
