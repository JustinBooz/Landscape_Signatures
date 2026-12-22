#!/usr/bin/env python3
"""Biel/Bienne 15 km acquisition ledger (user directive 2026-09-30 16:30, DECISIONS; footprint = the city scope square of
`scene_graph_cities_U8E8_20260929`). Metadata stages only; pixels are fetched by fetch.py into a separate versioned
generation. Every stage is resumable (receipt per stage, page cursors on disk) and records its query, bounds, date and
pagination. Acquisition is separate from model eligibility: nothing here decides what trains.

Stages (run all or --stage X):
  held       every corpus row inside the square from the frozen manifest metadata (all sources, eligible or not)
  mapillary  census cut (2026-07-10 enumeration) + Graph API refresh over the bbox (new ids since the census)
  flickr     CH catalogue cut + refresh (photos uploaded after the catalogue's last upload date)
  commons    CH catalogue cut + geosearch refresh
  gbif       CH flora-photo catalogue cut + occurrence refresh (StillImage, HUMAN_OBSERVATION)
  panoramax  STAC search over the bbox (a source not yet in the corpus; CC-BY-SA)
  lookaround / streetview / streetside   coverage tiles through the streetlevel library (the route of the corpus's Apple and Google rows; user 2026-09-30)
  consolidate  one ledger.parquet + sources.json + coverage.json
Sources that cannot be harvested within the existing authorisation are recorded in sources.json, not silently skipped.
"""
import argparse, json, os, sys, time, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path('/home/jubooz/landscape_signatures'); OUT = REPO / 'v2_data/biel_acquisition_20260930'; OUT.mkdir(parents=True, exist_ok=True)
SCOPE = REPO / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929/scope.json'
CENSUS = REPO / 'graph_pipeline/outputs/mapillary_offroad_census/census_enriched.parquet'
META = REPO / 'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
FLICKR = REPO / 'v2_data/flickr/photos.parquet'; COMMONS = REPO / 'v2_data/commons/photos.parquet'; GBIF = REPO / 'v2_data/gbif/flora.parquet'
VERSION = 'biel_acquisition_v1_20260930'
COLS = ['source', 'source_id', 'sequence_id', 'collection_id', 'creator', 'captured_at', 'lon', 'lat', 'lv95_e', 'lv95_n', 'is_pano', 'license', 'url', 'thumbnail_url', 'camera', 'compass', 'status', 'held_uid', 'query_id', 'retries', 'last_error', 'first_seen', 'notes']


def log(m): print(f'[biel-ledger {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
def save_json(p, d): tmp = str(p) + '.tmp'; Path(tmp).write_text(json.dumps(d, indent=1, default=str)); os.replace(tmp, p)
def env_token(name):
    for line in (REPO / '.env').read_text().splitlines():
        if line.startswith(name + '='): return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise KeyError(name)


def footprint():
    sc = json.loads(SCOPE.read_text())['cities']['biel']; E, N, W = sc['center_e_km'] * 1000, sc['center_n_km'] * 1000, sc['width_km'] * 500
    from pyproj import Transformer; tr = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    corners = [tr.transform(E + dx, N + dy) for dx in (-W, W) for dy in (-W, W)]; lons = [c[0] for c in corners]; lats = [c[1] for c in corners]
    return dict(e_min=E - W, e_max=E + W, n_min=N - W, n_max=N + W, bbox_wgs84=[min(lons), min(lats), max(lons), max(lats)], center=[E, N], width_m=2 * W, source='scene_graph_cities_U8E8_20260929/scope.json')


def to_lv95(lon, lat):
    from pyproj import Transformer; tr = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True); e, n = tr.transform(np.asarray(lon, float), np.asarray(lat, float)); return e, n


def inside(fp, e, n): return (e >= fp['e_min']) & (e <= fp['e_max']) & (n >= fp['n_min']) & (n <= fp['n_max'])


def frame(rows, source, query_id, status='candidate'):
    df = pd.DataFrame(rows); df['source'] = source; df['status'] = status; df['query_id'] = query_id; df['retries'] = 0; df['last_error'] = ''; df['first_seen'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    for c in COLS:
        if c not in df.columns: df[c] = None
    return df[COLS]


# ---------------------------------------------------------------------------------------------------------- stages
def stage_held(fp):
    """Every corpus row inside the square, all sources, from the frozen manifest metadata (not the eligibility ledger)."""
    import pyarrow.dataset as ds
    d = ds.dataset(str(META), format='parquet'); cols = [c for c in d.schema.names if c in ('global_index', 'image_uid', 'embedding_file', 'sample_key', 'image_type', 'source', 'lv95_easting', 'lv95_northing', 'capture_date', 'camera_make', 'camera_model')]
    t = d.to_table(columns=cols, filter=(ds.field('lv95_easting') >= fp['e_min']) & (ds.field('lv95_easting') <= fp['e_max']) & (ds.field('lv95_northing') >= fp['n_min']) & (ds.field('lv95_northing') <= fp['n_max'])).to_pandas()
    # provider identity of a held row: the panorama / image id after the 'unified_' or 'mlypanoch_' prefix (Apple: numeric pano id;
    # Google: 22-character pano id; Mapillary: numeric image id; sequences: the first id of the pair); 4 crops per panorama
    t['provider_id'] = t.sample_key.astype(str).str.replace(r'^(?:unified_|mlypanoch_)', '', regex=True).str.split('_').str[0]
    rows = [dict(source=r.source, source_id=str(r.provider_id), sequence_id=None, creator=None, captured_at=str(r.capture_date), lv95_e=float(r.lv95_easting), lv95_n=float(r.lv95_northing), camera=f'{r.camera_make}|{r.camera_model}', held_uid=str(r.image_uid), notes=f'{r.embedding_file}:{r.image_type}; key={r.sample_key}') for r in t.itertuples()]
    df = frame(rows, 'corpus', 'frozen manifest metadata inside the square', status='held'); df['source'] = t.source.to_numpy()
    df.to_parquet(OUT / 'held.parquet'); save_json(OUT / 'held_receipt.json', dict(rows=int(len(df)), by_source=t.source.value_counts().to_dict(), distinct_provider_ids_by_source=t.groupby('source').provider_id.nunique().to_dict(), footprint=fp, written=time.strftime('%Y-%m-%dT%H:%M:%S')))
    log(f'held: {len(df)} corpus rows in the square; {t.source.value_counts().to_dict()}'); return df


def stage_mapillary(fp, refresh=True):
    import pyarrow.parquet as pq
    t = pq.read_table(CENSUS, columns=['id', 'lon', 'lat', 'lv95_e', 'lv95_n', 'captured_at', 'sequence_id', 'is_pano', 'creator_id', 'compass_angle', 'already_ingested', 'quality_score'],
                      filters=[('lv95_e', '>=', fp['e_min']), ('lv95_e', '<=', fp['e_max']), ('lv95_n', '>=', fp['n_min']), ('lv95_n', '<=', fp['n_max'])]).to_pandas()
    rows = [dict(source_id=str(r.id), sequence_id=r.sequence_id, creator=str(r.creator_id), captured_at=pd.to_datetime(r.captured_at, unit='ms').isoformat(), lon=r.lon, lat=r.lat, lv95_e=r.lv95_e, lv95_n=r.lv95_n, is_pano=bool(r.is_pano), license='CC-BY-SA-4.0 (Mapillary terms)', compass=r.compass_angle, notes=f'census 2026-07-10; already_ingested={bool(r.already_ingested)}') for r in t.itertuples()]
    census = frame(rows, 'mapillary', 'census_enriched.parquet 2026-07-10 cut to the LV95 square'); log(f'mapillary census cut: {len(census)} images, {t.sequence_id.nunique()} sequences')
    new = pd.DataFrame(columns=COLS); tiles_done = 0; tiles_total = 0; failed = []
    if refresh:
        import httpx, mercantile
        os.environ['MAPILLARY_TOKEN'] = env_token('MAPILLARY_TOKEN'); sys.path.insert(0, str(REPO / 'scripts/archive_ingestion')); import mapillary_census as MC
        b = fp['bbox_wgs84']; tiles = list(mercantile.tiles(b[0], b[1], b[2], b[3], MC.Z)); tiles_total = len(tiles); tdir = OUT / 'mapillary_tiles'; tdir.mkdir(exist_ok=True); recs = []
        with httpx.Client(timeout=60) as client:
            for t in tiles:
                fpth = tdir / f'{t.x}_{t.y}.json'
                if fpth.exists(): recs += json.loads(fpth.read_text()); tiles_done += 1; continue
                body = None
                for attempt in range(4):
                    try:
                        r = client.get(MC.TILE_URL.format(x=t.x, y=t.y))
                        if r.status_code == 200: body = r.content; break
                        if r.status_code == 429: time.sleep(5 * (attempt + 1)); continue
                        break
                    except httpx.HTTPError: time.sleep(2 ** attempt)
                if body is None: failed.append([t.x, t.y]); continue
                out = MC._decode_tile((t.x, t.y, body)); rr = [list(x) for x in out['records']]; fpth.write_text(json.dumps(rr, default=str)); recs += rr; tiles_done += 1; time.sleep(0.1)
        if recs:
            ids = [r[0] for r in recs]; lon = [r[1] for r in recs]; lat = [r[2] for r in recs]; e, n = to_lv95(lon, lat); keep = inside(fp, e, n)
            rows = [dict(source_id=str(r[0]), sequence_id=str(r[4]) if r[4] else None, creator=None, captured_at=pd.to_datetime(int(r[3]), unit='ms').isoformat() if r[3] else None, lon=r[1], lat=r[2], lv95_e=float(e[i]), lv95_n=float(n[i]), is_pano=bool(next((v for v in r[5:] if isinstance(v, bool)), False)), license='CC-BY-SA-4.0 (Mapillary terms)', notes=f'mly1_public z14 tiles refresh {time.strftime("%Y-%m-%d")}') for i, r in enumerate(recs) if keep[i]]
            new = frame(rows, 'mapillary', f'tiles.mapillary.com mly1_public z{MC.Z} over bbox {b}: {tiles_done}/{tiles_total} tiles, failed {len(failed)}')
        log(f'mapillary tile refresh: {tiles_done}/{tiles_total} tiles, {len(recs)} records, {len(new)} inside the square, failed tiles {len(failed)}')
    df = pd.concat([census, new], ignore_index=True); df = df.drop_duplicates('source_id', keep='last'); df.to_parquet(OUT / 'mapillary.parquet')
    save_json(OUT / 'mapillary_receipt.json', dict(census_rows=int(len(census)), refresh_rows=int(len(new)), unique=int(len(df)), refresh_complete=bool(refresh and tiles_total > 0 and tiles_done == tiles_total), tiles=[tiles_done, tiles_total], failed_tiles=failed, written=time.strftime('%Y-%m-%dT%H:%M:%S')))
    return df


def stage_flickr(fp, refresh=True):
    import pyarrow.parquet as pq
    b = fp['bbox_wgs84']; t = pq.read_table(FLICKR).to_pandas(); t = t[(t.lon >= b[0]) & (t.lon <= b[2]) & (t.lat >= b[1]) & (t.lat <= b[3])]
    e, n = to_lv95(t.lon.to_numpy(), t.lat.to_numpy()); keep = inside(fp, e, n); t = t[keep]; e, n = e[keep], n[keep]
    rows = [dict(source_id=str(r.photo_id), creator=str(r.owner), captured_at=str(r.datetaken), lon=r.lon, lat=r.lat, lv95_e=float(e[i]), lv95_n=float(n[i]), is_pano=False, license=str(r.license), url=r.url_o or r.url_l or r.url_c, thumbnail_url=r.url_c, notes=f'accuracy={r.accuracy}; uploaded={r.dateupload}; research use of all licences per v2/flickr_commons_gbif_ingestion.md; public display gated by licence') for i, r in enumerate(t.itertuples())]
    cat = frame(rows, 'flickr', 'CH catalogue v2_data/flickr/photos.parquet cut to the LV95 square'); new = pd.DataFrame(columns=COLS)
    if refresh:
        sys.path.insert(0, str(REPO / 'scripts/archive_ingestion')); import flickr_harvest as FH
        api = FH.Flickr(FH.load_api_key()); last = pd.to_datetime(pd.to_numeric(pq.read_table(FLICKR, columns=['dateupload']).to_pandas().dateupload, errors='coerce'), unit='s').max()
        tmin = int(last.timestamp()) if pd.notna(last) else FH.EPOCH_MIN; rows = []; page = 1; total = None
        while True:
            try: ph, total, pages = api.search(tuple(b), page=page, tmin=tmin)
            except Exception as ex: log(f'flickr refresh: {ex}'); break
            for p_ in ph: rows.append(FH.row_from_photo(p_))
            if page >= max(int(pages), 1) or not ph or page >= 40: break
            page += 1
        if rows:
            r = pd.DataFrame(rows); e2, n2 = to_lv95(r.lon.astype(float).to_numpy(), r.lat.astype(float).to_numpy()); k2 = inside(fp, e2, n2); r = r[k2]
            new = frame([dict(source_id=str(x.photo_id), creator=str(x.owner), captured_at=str(x.datetaken), lon=float(x.lon), lat=float(x.lat), lv95_e=float(e2[k2][i]), lv95_n=float(n2[k2][i]), is_pano=False, license=str(x.license), url=getattr(x, 'url_o', None) or getattr(x, 'url_l', None), notes=f'refresh uploads after {last}') for i, x in enumerate(r.itertuples())], 'flickr', f'flickr.photos.search bbox={b} min_upload_date={tmin} pages={page} total={total}')
        log(f'flickr refresh: {len(new)} new inside the square (api total {total})')
    df = pd.concat([cat, new], ignore_index=True).drop_duplicates('source_id', keep='last'); df.to_parquet(OUT / 'flickr.parquet')
    save_json(OUT / 'flickr_receipt.json', dict(catalogue_rows=int(len(cat)), refresh_rows=int(len(new)), unique=int(len(df)), licences=df.license.value_counts().to_dict(), written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'flickr: {len(df)} unique'); return df


def stage_commons(fp, refresh=True):
    import pyarrow.parquet as pq
    b = fp['bbox_wgs84']; t = pq.read_table(COMMONS).to_pandas(); t = t[(t.lon >= b[0]) & (t.lon <= b[2]) & (t.lat >= b[1]) & (t.lat <= b[3])]
    e, n = to_lv95(t.lon.to_numpy(), t.lat.to_numpy()); keep = inside(fp, e, n); t = t[keep]; e, n = e[keep], n[keep]
    rows = [dict(source_id=str(r.pageid), creator=str(r.artist)[:80], captured_at=str(r.datetime), lon=r.lon, lat=r.lat, lv95_e=float(e[i]), lv95_n=float(n[i]), is_pano=False, license=str(r.license), url=r.img_url, notes=f'{r.mime}; {r.width}x{r.height}; {str(r.title)[:80]}') for i, r in enumerate(t.itertuples())]
    cat = frame(rows, 'commons', 'CH catalogue v2_data/commons/photos.parquet cut to the LV95 square'); new = pd.DataFrame(columns=COLS)
    if refresh:
        sys.path.insert(0, str(REPO / 'scripts/archive_ingestion')); import commons_harvest as CH
        hits = []; stack = [(b[3], b[0], b[1], b[2])]      # gsbbox: top, left, bottom, right
        while stack:
            bb = stack.pop(); res = CH.geosearch(bb)
            if len(res) >= CH.GS_CAP: stack.extend(CH.split4(bb))
            else: hits.extend(res)
        known = set(cat.source_id); fresh = [h for h in {h['pageid']: h for h in hits}.values() if str(h['pageid']) not in known]
        info = {}; ids_ = [h['pageid'] for h in fresh]
        for k0 in range(0, len(ids_), 50):
            try: res_ = CH.imageinfo(ids_[k0:k0 + 50]) or []
            except Exception as ex: log(f'commons imageinfo: {ex}'); res_ = []
            for x in (res_.values() if isinstance(res_, dict) else res_):
                if isinstance(x, dict) and x.get('pageid') is not None: info[str(x['pageid'])] = x
            time.sleep(CH.SLEEP)
        rows = []
        for h in fresh:
            x = info.get(str(h['pageid']), {}); ee, nn = to_lv95([h['lon']], [h['lat']])
            if not inside(fp, ee, nn)[0]: continue
            rows.append(dict(source_id=str(h['pageid']), creator=str(x.get('artist', ''))[:80], captured_at=str(x.get('datetime', '')), lon=h['lon'], lat=h['lat'], lv95_e=float(ee[0]), lv95_n=float(nn[0]), is_pano=False, license=str(x.get('license', '')), url=x.get('img_url') or x.get('url'), notes=f"{x.get('mime', '')}; {h.get('title', '')[:80]}; geosearch refresh"))
        new = frame(rows, 'commons', f'geosearch tiling over {b} (cap {CH.GS_CAP}) + imageinfo, refresh {time.strftime("%Y-%m-%d")}'); log(f'commons refresh: {len(hits)} geosearch hits, {len(new)} new inside the square')
    df = pd.concat([cat, new], ignore_index=True).drop_duplicates('source_id', keep='last'); df.to_parquet(OUT / 'commons.parquet')
    save_json(OUT / 'commons_receipt.json', dict(catalogue_rows=int(len(cat)), refresh_rows=int(len(new)), unique=int(len(df)), licences=df.license.value_counts().head(12).to_dict(), written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'commons: {len(df)} unique'); return df


def stage_gbif(fp, refresh=True):
    import pyarrow.parquet as pq
    b = fp['bbox_wgs84']; t = pq.read_table(GBIF).to_pandas(); t = t[(t.lon >= b[0]) & (t.lon <= b[2]) & (t.lat >= b[1]) & (t.lat <= b[3])]
    e, n = to_lv95(t.lon.to_numpy(), t.lat.to_numpy()); keep = inside(fp, e, n); t = t[keep]; e, n = e[keep], n[keep]
    rows = [dict(source_id=str(r.gbif_id), creator=str(r.recorded_by)[:80], captured_at=str(r.event_date), lon=r.lon, lat=r.lat, lv95_e=float(e[i]), lv95_n=float(n[i]), is_pano=False, license=str(r.license), url=r.media_url, notes=f'{r.scientific_name}; uncertainty_m={r.coord_uncertainty_m}; flora teacher photo (not a scene row by default)') for i, r in enumerate(t.itertuples())]
    cat = frame(rows, 'gbif', 'CH flora catalogue v2_data/gbif/flora.parquet cut to the LV95 square'); new = pd.DataFrame(columns=COLS); gbif_complete = True
    if refresh:
        import httpx
        poly = f'POLYGON(({b[0]} {b[1]},{b[2]} {b[1]},{b[2]} {b[3]},{b[0]} {b[3]},{b[0]} {b[1]}))'; rows = []; offset = 0; gbif_complete = True
        with httpx.Client(timeout=60) as client:
            while offset < 100000:
                r = None
                for attempt in range(6):
                    r = client.get('https://api.gbif.org/v1/occurrence/search', params=dict(geometry=poly, mediaType='StillImage', basisOfRecord='HUMAN_OBSERVATION', limit=300, offset=offset))
                    if r.status_code == 429: time.sleep(10 * (attempt + 1)); continue
                    break
                if r is None or r.status_code != 200: log(f'gbif refresh: status {None if r is None else r.status_code} at offset {offset}; incomplete'); gbif_complete = False; break
                d = r.json(); res = d.get('results', [])
                for o in res:
                    m = (o.get('media') or [{}])[0]; rows.append(dict(source_id=str(o.get('gbifID')), creator=str(o.get('recordedBy', ''))[:80], captured_at=str(o.get('eventDate', '')), lon=o.get('decimalLongitude'), lat=o.get('decimalLatitude'), is_pano=False, license=str(o.get('license', '')), url=m.get('identifier'), notes=f"{o.get('scientificName', '')}; kingdom={o.get('kingdom', '')}; refresh"))
                offset += len(res)
                if d.get('endOfRecords', True) or not res: break
        if rows:
            r = pd.DataFrame(rows).dropna(subset=['lon', 'lat']); e2, n2 = to_lv95(r.lon.astype(float).to_numpy(), r.lat.astype(float).to_numpy()); k2 = inside(fp, e2, n2); r = r[k2].copy(); r['lv95_e'] = e2[k2]; r['lv95_n'] = n2[k2]
            new = frame(r.to_dict('records'), 'gbif', f'occurrence/search geometry={poly} mediaType=StillImage HUMAN_OBSERVATION, {offset} records'); log(f'gbif refresh: {offset} records, {len(new)} inside the square (all kingdoms)')
    df = pd.concat([cat, new], ignore_index=True).drop_duplicates('source_id', keep='last'); df.to_parquet(OUT / 'gbif.parquet')
    save_json(OUT / 'gbif_receipt.json', dict(catalogue_rows=int(len(cat)), refresh_rows=int(len(new)), unique=int(len(df)), refresh_complete=bool(not refresh or gbif_complete), written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'gbif: {len(df)} unique'); return df


def stage_panoramax(fp):
    import httpx
    b = fp['bbox_wgs84']; bbox = ','.join(f'{v:.6f}' for v in b); cur = OUT / 'panoramax_cursor.json'; state = json.loads(cur.read_text()) if cur.exists() else dict(pages=[], next=None, done=False)
    url = state['next'] or f'https://api.panoramax.xyz/api/search?bbox={bbox}&limit=500'
    with httpx.Client(timeout=120) as client:
        while not state['done']:
            r = None
            for attempt in range(5):
                try:
                    r = client.get(url)
                    if r.status_code == 429: time.sleep(10 * (attempt + 1)); continue
                    break
                except httpx.HTTPError: time.sleep(2 ** attempt)
            if r is None or r.status_code != 200: log(f'panoramax: request failed ({None if r is None else r.status_code}); cursor saved'); save_json(cur, state); break
            d = r.json(); feats = d.get('features', []); pf = OUT / f'panoramax_page{len(state["pages"]):04d}.json'; pf.write_text(json.dumps(feats)); state['pages'].append(pf.name)
            nxt = next((l['href'] for l in d.get('links', []) if l.get('rel') == 'next'), None); state['next'] = nxt; state['done'] = nxt is None or not feats; save_json(cur, state); log(f'panoramax page {len(state["pages"])}: {len(feats)} items'); url = nxt or url
    feats = [x for p in state['pages'] for x in json.loads((OUT / p).read_text())]; rows = []
    def _abs_href(f, key):
        """Asset href made absolute: the federated search returns instance-relative hrefs for some instances (2026-09-30: 28 mapcomplete
        items); the item's own record at api.panoramax.xyz carries the absolute href."""
        h = (f.get('assets', {}).get(key) or {}).get('href')
        if h and not h.startswith('http'):
            try:
                j = httpx.get(f"https://api.panoramax.xyz/api/collections/{f.get('collection')}/items/{f['id']}", timeout=60, follow_redirects=True).json(); h2 = (j.get('assets', {}).get(key) or {}).get('href')
                if h2 and h2.startswith('http'): return h2
            except Exception as ex: log(f'panoramax: could not resolve relative href of {f["id"]}: {ex}')
        return h
    if feats:
        lon = [f['geometry']['coordinates'][0] for f in feats]; lat = [f['geometry']['coordinates'][1] for f in feats]; e, n = to_lv95(lon, lat); keep = inside(fp, e, n)
        for i, f in enumerate(feats):
            if not keep[i]: continue
            p = f.get('properties', {}); lic = next((l.get('title') for l in f.get('links', []) if l.get('rel') == 'license'), p.get('license')); io = p.get('pers:interior_orientation', {}) or {}
            rows.append(dict(source_id=str(f['id']), sequence_id=f.get('collection'), collection_id=f.get('collection'), creator=str(p.get('geovisio:producer', '')), captured_at=str(p.get('datetime', '')), lon=lon[i], lat=lat[i], lv95_e=float(e[i]), lv95_n=float(n[i]), is_pano=bool(io.get('field_of_view') == 360 or p.get('geovisio:image', '').endswith('_360')), license=str(lic), url=(p.get('geovisio:image') if str(p.get('geovisio:image') or '').startswith('http') else _abs_href(f, 'hd')), thumbnail_url=p.get('geovisio:thumbnail'), camera=f"{io.get('camera_manufacturer')}|{io.get('camera_model')}|fov={io.get('field_of_view')}", compass=p.get('view:azimuth'), notes=f"status={p.get('geovisio:status')}; visibility={p.get('geovisio:visibility')}"))
    df = frame(rows, 'panoramax', f'api.panoramax.xyz/api/search bbox={bbox} limit=500, {len(state["pages"])} pages, complete={state["done"]}'); df.to_parquet(OUT / 'panoramax.parquet')
    save_json(OUT / 'panoramax_receipt.json', dict(items=int(len(feats)), inside=int(len(df)), collections=int(df.collection_id.nunique()) if len(df) else 0, complete=bool(state['done']), licences=df.license.value_counts().to_dict() if len(df) else {}, written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'panoramax: {len(df)} inside the square, {df.collection_id.nunique() if len(df) else 0} collections, complete={state["done"]}'); return df


NOT_HARVESTABLE = {
    'kartaview': 'KartaView (OpenStreetCam): API answers "Restricted access" without a registered API key; images are CC-BY-SA; needs a free account key created by the user',
    'instagram_social': 'not permitted (terms, no geodata API)',
    'municipal_cantonal_archives': 'Stadtarchiv Biel, Kantonsarchiv Bern, ETH e-pics: web catalogues without bulk access; licences vary; would need a request per archive',
    'swisstopo': 'aerial / oblique only, not street-level; not in scope of this collection',
}
TERMS_NOTE = {
    'apple': 'Apple Look Around via the streetlevel library (the route of the existing corpus rows); no published licence for research reuse: recorded as a terms caveat for the user, not a blocker',
    'google': 'Google Street View via the streetlevel library (the route of the existing corpus rows); Google Maps terms restrict storage: recorded as a terms caveat for the user, not a blocker',
    'bing': 'Bing Streetside via the streetlevel library; Microsoft terms restrict storage: recorded as a terms caveat for the user',
}


def _tile_grid(fp, step_m=250.0):
    """Sample points over the LV95 square at step_m spacing (finer than a z17 coverage tile, ~300 m at this latitude)."""
    from pyproj import Transformer; tr = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    es = np.arange(fp['e_min'], fp['e_max'] + step_m, step_m); ns = np.arange(fp['n_min'], fp['n_max'] + step_m, step_m); pts = [(e, n) for e in es for n in ns]
    lon, lat = tr.transform([p[0] for p in pts], [p[1] for p in pts]); return list(zip(lat, lon))


def _resumable_tiles(name, fp, fetch_tile, key_of, rows_of, sleep=0.15):
    """Sweep the square's coverage tiles once each (resumable by tile key), collecting panorama rows."""
    state_p = OUT / f'{name}_tiles.json'; state = json.loads(state_p.read_text()) if state_p.exists() else dict(done={}, failed={})
    pts = _tile_grid(fp); rows = []; t0 = time.time()
    for k, (lat, lon) in enumerate(pts):
        try:
            tile = fetch_tile(lat, lon); tk = key_of(tile, lat, lon)
            if tk in state['done']: continue
            r = rows_of(tile); state['done'][tk] = len(r); rows.extend(r)
            if len(state['done']) % 50 == 0: save_json(state_p, state); (OUT / f'{name}_rows_partial.json').write_text(json.dumps(rows, default=str)); log(f'{name}: {len(state["done"])} tiles, {len(rows)} rows, {time.time() - t0:.0f}s')
            time.sleep(sleep)
        except Exception as ex:
            state['failed'][f'{lat:.5f},{lon:.5f}'] = str(ex)[:200]
    save_json(state_p, state); prev = json.loads((OUT / f'{name}_rows_partial.json').read_text()) if (OUT / f'{name}_rows_partial.json').exists() else []
    return prev + rows if not rows or not prev else rows, state


def stage_lookaround(fp):
    from streetlevel import lookaround
    def rows_of(tile):
        out = []
        for pano in tile.panos:
            out.append(dict(source_id=f'{pano.id}_{pano.build_id}', sequence_id=None, creator='apple', captured_at=pano.date.isoformat() if getattr(pano, 'date', None) else None, lon=pano.lon, lat=pano.lat, is_pano=True, license='Apple Look Around (see TERMS_NOTE)', url=None, camera=f'lens={getattr(pano, "camera_metadata", None) is not None}', compass=getattr(pano, 'heading', None), notes=f'tile={tile.x},{tile.y}; elevation={getattr(pano, "elevation", None)}'))
        return out
    rows, state = _resumable_tiles('lookaround', fp, lookaround.get_coverage_tile_by_latlon, lambda t, la, lo: f'{t.x},{t.y}', rows_of)
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=COLS)
    if len(df): e, n = to_lv95(df.lon.to_numpy(), df.lat.to_numpy()); keep = inside(fp, e, n); df = df[keep].copy(); df['lv95_e'] = e[keep]; df['lv95_n'] = n[keep]; df = frame(df.to_dict('records'), 'apple', f'streetlevel lookaround coverage tiles z17 over the square, {len(state["done"])} tiles').drop_duplicates('source_id')
    df.to_parquet(OUT / 'lookaround.parquet'); save_json(OUT / 'lookaround_receipt.json', dict(tiles=len(state['done']), failed_points=len(state['failed']), rows=int(len(df)), terms=TERMS_NOTE['apple'], written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'lookaround: {len(df)} panoramas in the square from {len(state["done"])} tiles'); return df


def stage_streetview(fp):
    from streetlevel import streetview
    def rows_of(panos):
        return [dict(source_id=str(p.id), sequence_id=None, creator='google' if not streetview.is_third_party_panoid(p.id) else f'third_party', captured_at=(f'{p.date.year}-{p.date.month:02d}' if getattr(p, 'date', None) else None), lon=p.lon, lat=p.lat, is_pano=True, license='Google Street View (see TERMS_NOTE)', url=None, compass=getattr(p, 'heading', None), notes=f'third_party={streetview.is_third_party_panoid(p.id)}') for p in panos]
    rows, state = _resumable_tiles('streetview', fp, streetview.get_coverage_tile_by_latlon, lambda t, la, lo: ','.join(str(v) for v in streetview.wgs84_to_tile_coord(la, lo, 17)), rows_of)
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=COLS)
    if len(df): e, n = to_lv95(df.lon.to_numpy(), df.lat.to_numpy()); keep = inside(fp, e, n); df = df[keep].copy(); df['lv95_e'] = e[keep]; df['lv95_n'] = n[keep]; df = frame(df.to_dict('records'), 'google', f'streetlevel streetview coverage tiles z17 over the square, {len(state["done"])} tiles').drop_duplicates('source_id')
    df.to_parquet(OUT / 'streetview.parquet'); save_json(OUT / 'streetview_receipt.json', dict(tiles=len(state['done']), failed_points=len(state['failed']), rows=int(len(df)), terms=TERMS_NOTE['google'], written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'streetview: {len(df)} panoramas in the square from {len(state["done"])} tiles'); return df


def stage_streetside(fp):
    from streetlevel import streetside
    b = fp['bbox_wgs84']; stack = [(b[3], b[0], b[1], b[2])]; rows = []; calls = 0
    while stack:
        north, west, south, east = stack.pop(); res = streetside.find_panoramas_in_bbox(north, west, south, east, limit=50) or []; calls += 1; time.sleep(0.2)
        if len(res) >= 50 and (north - south) > 0.002: mid_lat = (north + south) / 2; mid_lon = (west + east) / 2; stack += [(north, west, mid_lat, mid_lon), (north, mid_lon, mid_lat, east), (mid_lat, west, south, mid_lon), (mid_lat, mid_lon, south, east)]; continue
        for p in res: rows.append(dict(source_id=str(p.id), creator='microsoft', captured_at=p.date.isoformat() if getattr(p, 'date', None) else None, lon=p.lon, lat=p.lat, is_pano=True, license='Bing Streetside (see TERMS_NOTE)', compass=getattr(p, 'heading', None), notes=f'bbox query {calls}'))
    df = pd.DataFrame(rows).drop_duplicates('source_id') if rows else pd.DataFrame(columns=COLS)
    if len(df): e, n = to_lv95(df.lon.to_numpy(), df.lat.to_numpy()); keep = inside(fp, e, n); df = df[keep].copy(); df['lv95_e'] = e[keep]; df['lv95_n'] = n[keep]; df = frame(df.to_dict('records'), 'bing', f'streetlevel streetside find_panoramas_in_bbox recursive over {b}, {calls} calls')
    df.to_parquet(OUT / 'streetside.parquet'); save_json(OUT / 'streetside_receipt.json', dict(calls=calls, rows=int(len(df)), terms=TERMS_NOTE['bing'], written=time.strftime('%Y-%m-%dT%H:%M:%S'))); log(f'streetside: {len(df)} panoramas in the square'); return df


def stage_consolidate(fp):
    parts = [pd.read_parquet(OUT / f'{s}.parquet') for s in ('held', 'mapillary', 'flickr', 'commons', 'gbif', 'panoramax', 'lookaround', 'streetview', 'streetside') if (OUT / f'{s}.parquet').exists()]
    df = pd.concat(parts, ignore_index=True)
    held = df[df.status == 'held']; held_ids = {(s, i) for s, i in zip(held.source, held.source_id)}
    cand = df[df.status != 'held'].copy()
    # provider-aware matching (F43 (7)): a candidate is held only when a held row of the SAME provider family carries its id
    FAMILY = {'mapillary': {'mapillary', 'mapillary_expansion', 'mapillary_sequence', 'mapillary_pano', 'mapillary_pano_ch'}, 'apple': {'apple'}, 'google': {'google'}, 'flickr': {'flickr'}, 'commons': {'commons'}, 'gbif': set(), 'panoramax': set(), 'bing': set()}
    held_keys = {(s_, str(i_).split('_')[0]) for s_, i_ in held_ids}
    is_held = np.array([any((h, str(i).split('_')[0]) in held_keys for h in FAMILY.get(s, set())) for s, i in zip(cand.source, cand.source_id)])
    cand.loc[is_held, 'status'] = 'held'; cand.loc[is_held, 'notes'] = cand.loc[is_held, 'notes'].astype(str) + '; matched a corpus row by provider id'
    ledger = pd.concat([held, cand], ignore_index=True); ledger['ledger_version'] = VERSION; ledger.to_parquet(OUT / 'ledger.parquet')
    def by_year(d):
        y = pd.to_datetime(d.captured_at, errors='coerce', utc=True).dt.year; return {int(k): int(v) for k, v in y.value_counts().sort_index().items() if pd.notna(k)}
    coverage = dict(version=VERSION, footprint=fp, written=time.strftime('%Y-%m-%dT%H:%M:%S'), rows=int(len(ledger)), by_source_status={f'{s}|{st}': int(c) for (s, st), c in ledger.groupby(['source', 'status']).size().items()},
                    candidates_not_held=int((ledger.status == 'candidate').sum()), by_source_year={s: by_year(d) for s, d in ledger[ledger.status == 'candidate'].groupby('source')},
                    sequences={s: int(d.sequence_id.nunique()) for s, d in ledger.groupby('source') if d.sequence_id.notna().any()}, panoramas=int(ledger.is_pano.fillna(False).astype(bool).sum()),
                    not_harvestable=NOT_HARVESTABLE, terms_notes=TERMS_NOTE, receipts={s: json.loads((OUT / f'{s}_receipt.json').read_text()) for s in ('held', 'mapillary', 'flickr', 'commons', 'gbif', 'panoramax', 'lookaround', 'streetview', 'streetside') if (OUT / f'{s}_receipt.json').exists()})
    save_json(OUT / 'coverage.json', coverage); save_json(OUT / 'sources.json', dict(harvested=sorted(set(ledger.source)), not_harvestable=NOT_HARVESTABLE, terms_notes=TERMS_NOTE, credentials=dict(mapillary='MAPILLARY_TOKEN in .env', flickr='Flickr_secret.md', commons='none needed', gbif='none needed', panoramax='none needed', apple='streetlevel lookaround Authenticator (no key)', google='streetlevel streetview (no key)', bing='streetlevel streetside (no key)', kartaview='missing')))
    log(f'ledger: {len(ledger)} rows; candidates not held {coverage["candidates_not_held"]}; {coverage["by_source_status"]}'); return ledger


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', default='all'); ap.add_argument('--no-refresh', action='store_true'); a = ap.parse_args()
    fp = footprint(); save_json(OUT / 'footprint.json', fp); log(f'footprint {fp}')
    stages = dict(held=lambda: stage_held(fp), mapillary=lambda: stage_mapillary(fp, not a.no_refresh), flickr=lambda: stage_flickr(fp, not a.no_refresh), commons=lambda: stage_commons(fp, not a.no_refresh), gbif=lambda: stage_gbif(fp, not a.no_refresh), panoramax=lambda: stage_panoramax(fp), lookaround=lambda: stage_lookaround(fp), streetview=lambda: stage_streetview(fp), streetside=lambda: stage_streetside(fp), consolidate=lambda: stage_consolidate(fp))
    for name, fn in stages.items():
        if a.stage not in ('all', name): continue
        if a.stage == 'all' and name != 'consolidate' and (OUT / f'{name}_receipt.json').exists(): log(f'{name}: receipt exists, skipped (rerun with --stage {name} to refresh)'); continue
        fn()


if __name__ == '__main__': main()
