#!/usr/bin/env python
"""fetch_pilot_data.py — stage-0 spatial pilot: download the inputs around ONE swisstopo km tile.

Sources (all open):
  * swissSURFACE3D classified LiDAR, ALL cycles for the 3x3 km neighbourhood
      - 2018 cycle ships as zipped LAS  -> converted here to .laz (lazrs) and the zip removed
      - 2024 cycle ships as COPC (.copc.laz) -> kept as-is (octree LoD container, see draft §2.2)
  * swissSURFACE3D raster 0.5 m DSM, 7x7 km (mid-field surface, ladder level 0.5 m)
  * swissALTI3D 0.5 m DTM, 3x3 km (eye-level datum) and 2 m DTM, 35x35 km (ladder level 2 m, to 17 km)
  * Copernicus GLO-30 DSM (EGM2008), every 1-degree tile intersecting a +-FAR_KM box (far field to the true horizon)

Resumable: a file is skipped when its size equals the server Content-Length. Provenance -> data/fetch_manifest.json.
CPU/network only. No GPU.
"""
import json, os, re, sys, time, zipfile, io, math, threading
import urllib.request, urllib.parse, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument('--tile', default='2559-1142'); _ap.add_argument('--no-glo', action='store_true'); _args = _ap.parse_args()
TILE = tuple(int(v) for v in _args.tile.split('-'))
DATA = ROOT / 'data' if TILE == (2559, 1142) else ROOT / 'data' / _args.tile     # Montreux keeps its original layout
LIDAR_R, DSM05_R, ALTI05_R, ALTI2_R = 1, 3, 1, 17   # km-tile half-widths around TILE
FAR_KM = 250                                        # far-field box half-width (true horizon for 4,000 m peaks)
STAC = 'https://data.geo.admin.ch/api/stac/v0.9/collections/{col}/items'
GLO = 'https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif'
T2W = Transformer.from_crs(2056, 4326, always_xy=True)
LOG_LOCK = threading.Lock()

def log(*a):
    with LOG_LOCK:
        print(time.strftime('%H:%M:%S'), *a, flush=True)

def wgs_bbox_km(x0, x1, y0, y1):
    """WGS84 bbox of the LV95 rectangle spanned by km tiles x0..x1, y0..y1 (inclusive)."""
    xs = [x0 * 1000, (x1 + 1) * 1000]; ys = [y0 * 1000, (y1 + 1) * 1000]
    pts = [T2W.transform(x, y) for x in xs for y in ys]
    # LV95 rectangles bow in WGS84; add the edge midpoints for safety
    pts += [T2W.transform((xs[0] + xs[1]) / 2, y) for y in ys] + [T2W.transform(x, (ys[0] + ys[1]) / 2) for x in xs]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)

def stac_items(col, bbox):
    url = STAC.format(col=col) + '?' + urllib.parse.urlencode({'bbox': ','.join('%.6f' % v for v in bbox), 'limit': 100})
    out = []
    while url:
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    d = json.load(r)
                break
            except Exception as e:
                log('STAC retry', attempt, url[:80], e); time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError('STAC failed: ' + url)
        out += d.get('features', [])
        url = None
        for l in d.get('links', []):
            if l.get('rel') == 'next':
                url = l['href']
    return out

def tile_of(item_id):
    m = re.search(r'_(\d{4})_(\d{4})-(\d{4})', item_id)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))   # year, tx, ty

def head_size(url):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60)
        return int(r.headers.get('Content-Length', -1))
    except urllib.error.HTTPError as e:
        return -e.code
    except Exception:
        return -1

def download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = head_size(url)
    if size < 0:
        return {'url': url, 'dest': str(dest), 'status': 'missing', 'code': size}
    if dest.exists() and dest.stat().st_size == size:
        return {'url': url, 'dest': str(dest), 'status': 'have', 'bytes': size}
    part = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(part, 'wb') as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if part.stat().st_size != size:
                raise IOError('size mismatch %d != %d' % (part.stat().st_size, size))
            part.rename(dest)
            return {'url': url, 'dest': str(dest), 'status': 'downloaded', 'bytes': size}
        except Exception as e:
            log('retry', attempt, dest.name, e); time.sleep(5 * (attempt + 1))
    return {'url': url, 'dest': str(dest), 'status': 'failed'}

def plan():
    jobs, prov = [], {'tile': TILE, 'items': {}}
    tx, ty = TILE
    # --- swissSURFACE3D point clouds, all cycles, 3x3
    its = stac_items('ch.swisstopo.swisssurface3d', wgs_bbox_km(tx - LIDAR_R, tx + LIDAR_R, ty - LIDAR_R, ty + LIDAR_R))
    for it in its:
        yr, x, y = tile_of(it['id'])
        if abs(x - tx) > LIDAR_R or abs(y - ty) > LIDAR_R:
            continue
        for k, a in it['assets'].items():
            h = a['href']
            if h.endswith('.las.zip') or h.endswith('.laz'):
                jobs.append((h, DATA / 'surface3d' / Path(h).name))
                prov['items'][it['id']] = {'collection': 'swisssurface3d', 'year': yr, 'tx': x, 'ty': y, 'asset': h,
                                           'type': a.get('type'), 'created': it['properties'].get('created'), 'updated': it['properties'].get('updated')}
    # --- rasters: latest year per tile
    def latest(col, R, gsd_suffix, sub):
        its = stac_items(col, wgs_bbox_km(tx - R, tx + R, ty - R, ty + R))
        best = {}
        for it in its:
            yr, x, y = tile_of(it['id'])
            if abs(x - tx) > R or abs(y - ty) > R:
                continue
            for k, a in it['assets'].items():
                h = a['href']
                if h.endswith(gsd_suffix):
                    if (x, y) not in best or yr > best[(x, y)][0]:
                        best[(x, y)] = (yr, h, it)
        for (x, y), (yr, h, it) in best.items():
            jobs.append((h, DATA / sub / Path(h).name))
            prov['items'][it['id']] = {'collection': col.split('.')[-1], 'year': yr, 'tx': x, 'ty': y, 'asset': h,
                                       'created': it['properties'].get('created'), 'updated': it['properties'].get('updated')}
        return len(best)
    n1 = latest('ch.swisstopo.swisssurface3d-raster', DSM05_R, '_0.5_2056_5728.tif', 'dsm05')
    n2 = latest('ch.swisstopo.swissalti3d', ALTI05_R, '_0.5_2056_5728.tif', 'alti05')
    n3 = latest('ch.swisstopo.swissalti3d', ALTI2_R, '_2_2056_5728.tif', 'alti2')
    log('planned: lidar assets', sum(1 for j in jobs if 'surface3d' in str(j[1])), '| dsm05', n1, '| alti05', n2, '| alti2', n3)
    # --- GLO-30 far field
    cx, cy = tx * 1000 + 500, ty * 1000 + 500
    box = [(cx + dx, cy + dy) for dx in (-FAR_KM * 1000, 0, FAR_KM * 1000) for dy in (-FAR_KM * 1000, 0, FAR_KM * 1000)]
    ll = [T2W.transform(x, y) for x, y in box]
    lon0, lon1 = math.floor(min(p[0] for p in ll)), math.floor(max(p[0] for p in ll))
    lat0, lat1 = math.floor(min(p[1] for p in ll)), math.floor(max(p[1] for p in ll))
    glo = []
    for la in range(lat0, lat1 + 1):
        for lo in range(lon0, lon1 + 1):
            name = GLO.format(lat='N%02d' % la, lon='E%03d' % lo)
            glo.append((name, DATA / 'glo30' / Path(name).name))
    prov['glo30'] = {'lon_range': [lon0, lon1], 'lat_range': [lat0, lat1], 'n_tiles': len(glo), 'far_km': FAR_KM,
                     'note': 'Copernicus GLO-30 DSM, EGM2008 heights; AWS open bucket copernicus-dem-30m'}
    if _args.no_glo: glo = []
    log('planned: glo30 tiles', len(glo), 'lon', lon0, lon1, 'lat', lat0, lat1)
    return jobs + glo, prov

def convert_las_zip(zpath: Path):
    """zipped LAS -> .laz next to it (lazrs), then remove the zip. Returns dict with point stats."""
    import laspy, numpy as np
    out = zpath.with_name(zpath.name.replace('.las.zip', '.laz'))
    if out.exists():
        return {'laz': str(out), 'status': 'have'}
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.las')]
        assert len(names) == 1, names
        raw = z.read(names[0])
    las = laspy.read(io.BytesIO(raw))
    n = len(las.points)
    cls, cnt = np.unique(np.asarray(las.classification), return_counts=True)
    las.write(out)   # .laz => compressed via lazrs
    zpath.unlink()
    return {'laz': str(out), 'status': 'converted', 'n_points': int(n), 'point_format': int(las.header.point_format.id),
            'classes': {int(c): int(k) for c, k in zip(cls, cnt)}, 'version': str(las.header.version)}

def main():
    DATA.mkdir(parents=True, exist_ok=True)
    jobs, prov = plan()
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download, u, d): (u, d) for u, d in jobs}
        done = 0
        for f in as_completed(futs):
            r = f.result(); results.append(r); done += 1
            if r['status'] not in ('have',) or done % 100 == 0:
                log('%d/%d' % (done, len(jobs)), r['status'], Path(r['dest']).name)
    st = {}
    for r in results:
        st[r['status']] = st.get(r['status'], 0) + 1
    log('download summary', st)
    conv = {}
    for z in sorted((DATA / 'surface3d').glob('*.las.zip')):
        log('converting', z.name)
        try:
            conv[z.name] = convert_las_zip(z); log('  ->', conv[z.name].get('status'), conv[z.name].get('n_points'))
        except Exception as e:
            conv[z.name] = {'status': 'failed', 'error': repr(e)}; log('  FAILED', e)
    prov['downloads'] = results; prov['conversions'] = conv; prov['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (DATA / 'fetch_manifest.json').write_text(json.dumps(prov, indent=1))
    log('DONE')

if __name__ == '__main__':
    main()
