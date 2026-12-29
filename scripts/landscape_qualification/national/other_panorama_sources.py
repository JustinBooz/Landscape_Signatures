#!/usr/bin/env python3
"""Bounded, metadata-only Swiss panorama discovery at predeclared STL seeds.

Only the six first-area, first-point seeds for distinct STL types are queried in
this pilot. All capture years returned by each provider are retained. No pixels
or model outcomes are read. Every live response is checkpointed before parsing.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import mercantile
import pyogrio
import requests
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

ROOT = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
SEEDS = BASE / 'apple_google_repeat_harvest_20261229/seeds.json'
HUMAN = BASE / 'apple_google_repeat_harvest_20261229/excluded_human_sites.json'
TERR = ROOT / 'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/territories/territories.json'
SHAPE = ROOT / 'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp'
OUT = BASE / 'other_panorama_sources_20261229'
MAX_HTTP = 150
MAX_RESPONSE_BYTES = 128 << 20
MAX_WALL_S = 600
SEARCH_RADIUS_M = 500


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + '\n')
    os.replace(tmp, path)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def select_seeds():
    doc = json.loads(SEEDS.read_text())
    out, seen = [], set()
    for s in doc['seeds']:
        if s['stl_type'] in seen or not s['seed_id'].endswith('-A1-P1'):
            continue
        seen.add(s['stl_type'])
        out.append(s)
        if len(out) == 6:
            break
    if len(out) != 6:
        raise ValueError('Six distinct first-area STL seeds unavailable')
    return out


def geometry_guard():
    t = json.loads(TERR.read_text())
    reserved = [box(x['bounds']['e_min'], x['bounds']['n_min'], x['bounds']['e_max'], x['bounds']['n_max'])
                for x in t['territories'] if x['role'] in ('validation', 'challenge')]
    train = [box(x['bounds']['e_min'], x['bounds']['n_min'], x['bounds']['e_max'], x['bounds']['n_max'])
             for x in t['territories'] if x['role'] == 'train']
    if len(reserved) != 2 or len(train) != 3:
        raise ValueError('Frozen territory role mismatch')
    human = json.loads(HUMAN.read_text())
    if human['buffer_m'] != 1000:
        raise ValueError('Human-site exclusion changed')
    human_points = [Point(v['E'], v['N']) for v in human['sites']]
    allowed = unary_union(train).difference(unary_union([g.buffer(2500) for g in reserved]))
    frame = pyogrio.read_dataframe(SHAPE, columns=['TYP_NR', 'NAME_DE'])
    if str(frame.crs) != 'EPSG:21781' or len(frame) != 456:
        raise ValueError('Official STL polygon binding changed')
    tr = Transformer.from_crs('EPSG:21781', 'EPSG:2056', always_xy=True)
    polys = [(int(r.TYP_NR), transform(tr.transform, r.geometry)) for _, r in frame.iterrows()]
    tree = STRtree([p[1] for p in polys])
    return allowed, reserved, human_points, polys, tree


class Meter:
    def __init__(self):
        self.start = time.monotonic()
        self.last = 0.0
        prior = OUT / 'http_receipts.json'
        self.log = json.loads(prior.read_text()) if prior.exists() else []
        self.calls = len(self.log)
        self.bytes = sum(r.get('bytes', 0) for r in self.log)

    def get(self, source: str, seed_id: str, url: str, suffix: str) -> bytes:
        if self.calls >= MAX_HTTP or time.monotonic() - self.start > MAX_WALL_S:
            raise RuntimeError('campaign HTTP/wall budget exhausted')
        wait = 1.0 - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.monotonic()
        self.calls += 1
        key = f'{source}_{seed_id}_{self.calls:03d}'
        # Never record a URL: Mapillary token may be in its query string.
        rec = {'source': source, 'seed_id': seed_id, 'query_key': key,
               'queried_at_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
        try:
            with requests.get(url, timeout=30, stream=True, headers={'User-Agent': 'SwissLandscapeSignatures-metadata/1'}) as r:
                rec['http_status'] = r.status_code
                chunks = []
                size = 0
                for chunk in r.iter_content(1 << 16):
                    if not chunk:
                        continue
                    size += len(chunk)
                    if self.bytes + size > MAX_RESPONSE_BYTES:
                        raise RuntimeError('response byte budget exhausted')
                    chunks.append(chunk)
                body = b''.join(chunks)
            self.bytes += len(body)
            rec['bytes'] = len(body)
            rec['sha256'] = sha(body)
            path = OUT / 'responses' / f'{key}.{suffix}'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            rec['response_path'] = str(path)
            self.log.append(rec)
            return body
        except Exception as exc:
            # Avoid requests exception text, which can include credential URL.
            rec['error_class'] = type(exc).__name__
            self.log.append(rec)
            raise RuntimeError(f'{source} {seed_id} {type(exc).__name__}') from None


def local_cache_probe(seeds):
    import pyarrow.parquet as pq
    files = {'bing': ROOT / 'v2_data/biel_acquisition_20260930/streetside.parquet',
             'panoramax': ROOT / 'v2_data/biel_acquisition_20260930/panoramax.parquet',
             'mapillary': ROOT / 'v2_data/biel_acquisition_20260930/mapillary.parquet'}
    status = {}
    for name, path in files.items():
        if not path.exists() or path.stat().st_size > 3 << 20:
            status[name] = {'available': False, 'reason': 'missing or over 3 MiB local probe cap'}
            continue
        tab = pq.read_table(path, columns=['lv95_e', 'lv95_n', 'is_pano'])
        e = tab['lv95_e'].to_pylist(); n = tab['lv95_n'].to_pylist(); pano = tab['is_pano'].to_pylist()
        status[name] = {'available': True, 'path': str(path), 'bytes': path.stat().st_size,
                        'nearby_panoramic_rows_by_seed': {
                            s['seed_id']: sum(bool(pano[i]) and math.hypot(e[i]-s['E'], n[i]-s['N']) <= SEARCH_RADIUS_M
                                              for i in range(len(e))) for s in seeds}}
    return status


def classify(lon, lat, seed, guard):
    to_lv95 = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
    E, N = to_lv95.transform(float(lon), float(lat))
    allowed, reserved, human, polys, tree = guard
    p = Point(E, N)
    types = sorted(set(polys[int(i)][0] for i in tree.query(p) if polys[int(i)][1].covers(p)))
    reserved_distance = min(p.distance(g) for g in reserved)
    human_distance = min((p.distance(g) for g in human), default=float('inf'))
    anchor_distance = math.hypot(E - seed['E'], N - seed['N'])
    ok = bool(allowed.covers(p) and human_distance >= 1000 and types == [seed['stl_type']]
              and anchor_distance <= SEARCH_RADIUS_M)
    return {'lv95_e': E, 'lv95_n': N, 'actual_stl_types': types,
            'reserved_distance_m': reserved_distance, 'human_site_distance_m': human_distance,
            'anchor_distance_m': anchor_distance, 'eligible_geography': ok}


def bing(seed, meter, refine=True):
    from streetlevel.streetside.api import build_find_panoramas_request_url
    from streetlevel.streetside.parse import parse_panoramas
    to_wgs = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    pages = []; capped = []
    def query(e0, n0, e1, n1, depth):
        corners = [to_wgs.transform(e, n) for e in (e0, e1) for n in (n0, n1)]
        lons, lats = zip(*corners)
        url = build_find_panoramas_request_url(max(lats), min(lons), min(lats), max(lons), 50)
        raw = meter.get('bing', seed['seed_id'], url, 'json')
        got = parse_panoramas(json.loads(raw))
        if len(got) < 50:
            pages.extend(got)
        elif depth >= (2 if refine else 0):
            pages.extend(got); capped.append([e0, n0, e1, n1])
        else:
            em=(e0+e1)/2; nm=(n0+n1)/2
            for b in ((e0,n0,em,nm),(em,n0,e1,nm),(e0,nm,em,n1),(em,nm,e1,n1)):
                query(*b,depth+1)
    query(seed['E']-SEARCH_RADIUS_M, seed['N']-SEARCH_RADIUS_M,
          seed['E']+SEARCH_RADIUS_M, seed['N']+SEARCH_RADIUS_M, 0)
    panos = list({p.id:p for p in pages}.values())
    out = []
    for p in panos:
        out.append({'provider': 'bing', 'provider_id': str(p.id), 'lat': p.lat, 'lon': p.lon,
                    'captured_at': p.date.isoformat() if p.date else None,
                    'year': p.date.year if p.date else None, 'heading_rad': p.heading,
                    'pitch_rad': p.pitch, 'roll_rad': p.roll, 'max_zoom': p.max_zoom,
                    'is_pano': True, 'sequence_next': p.next, 'sequence_previous': p.previous})
    return out, {'returned': len(out), 'complete': not capped,
                 'capped_terminal_boxes': capped,
                 'caveat': '50-row capped boxes are subdivided to depth 2; terminal caps remain explicitly partial.'}


def panoramax(seed, meter):
    to_wgs = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    corners = [to_wgs.transform(seed['E']+dx, seed['N']+dy)
               for dx in (-SEARCH_RADIUS_M, SEARCH_RADIUS_M)
               for dy in (-SEARCH_RADIUS_M, SEARCH_RADIUS_M)]
    lons, lats = zip(*corners)
    url = 'https://api.panoramax.xyz/api/search?bbox=' + ','.join(f'{v:.6f}' for v in
            (min(lons), min(lats), max(lons), max(lats))) + '&limit=500'
    items = []; page = 0; complete = False
    while url and page < 5:
        raw = meter.get('panoramax', seed['seed_id'], url, 'json')
        data = json.loads(raw)
        items.extend(data.get('features', []))
        url = next((x.get('href') for x in data.get('links', []) if x.get('rel') == 'next'), None)
        page += 1
        complete = not bool(url)
    out = []
    for f in items:
        p = f.get('properties') or {}
        io = p.get('pers:interior_orientation') or {}
        coords = f.get('geometry', {}).get('coordinates') or []
        if len(coords) < 2:
            continue
        captured = p.get('datetime')
        fov = io.get('field_of_view')
        # Asset-name suffixes do not establish a full sphere. Unknown stays
        # unknown until a provider representation record resolves the FOV.
        is_pano = True if fov == 360 else (False if fov is not None else None)
        out.append({'provider': 'panoramax', 'provider_id': str(f.get('id')),
                    'collection_id': f.get('collection'), 'lon': coords[0], 'lat': coords[1],
                    'captured_at': captured, 'year': int(str(captured)[:4]) if str(captured)[:4].isdigit() else None,
                    'is_pano': is_pano, 'field_of_view': fov,
                    'panorama_status': 'full_sphere' if is_pano is True else ('not_full_sphere' if is_pano is False else 'unknown'),
                    'asset_suffix_360_hint': str(p.get('geovisio:image') or '').endswith('_360'),
                    'camera_manufacturer': io.get('camera_manufacturer'),
                    'camera_model': io.get('camera_model'), 'heading_deg': p.get('view:azimuth'),
                    'asset_url': p.get('geovisio:image'),
                    'asset_url_status': 'absolute' if str(p.get('geovisio:image') or '').startswith('http') else 'unresolved',
                    'status': p.get('geovisio:status'), 'visibility': p.get('geovisio:visibility')})
    return out, {'returned': len(out), 'pages': page, 'complete': complete,
                 'panoramic': sum(x['is_pano'] for x in out)}


def mapillary(seed, meter):
    env = ROOT / '.env'
    token = os.environ.get('MAPILLARY_TOKEN')
    if not token and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith('MAPILLARY_TOKEN='):
                token = line.split('=', 1)[1].strip().strip('"').strip("'")
                break
    if not token:
        raise RuntimeError('Mapillary credential unavailable')
    to_wgs = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    corners = [to_wgs.transform(seed['E']+dx, seed['N']+dy)
               for dx in (-SEARCH_RADIUS_M, SEARCH_RADIUS_M)
               for dy in (-SEARCH_RADIUS_M, SEARCH_RADIUS_M)]
    lons, lats = zip(*corners)
    tiles = list(mercantile.tiles(min(lons), min(lats), max(lons), max(lats), 14))
    old = os.environ.get('MAPILLARY_TOKEN')
    os.environ['MAPILLARY_TOKEN'] = token
    try:
        sys.path.insert(0, str(ROOT / 'scripts/archive_ingestion'))
        from mapillary_census import _decode_tile
        decoded_tiles=[]
        for tile in tiles:
            url = f'https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{tile.x}/{tile.y}?access_token={token}'
            raw = meter.get('mapillary', seed['seed_id'], url, 'pbf')
            decoded = _decode_tile((tile.x, tile.y, raw))
            if decoded['error']:
                raise RuntimeError('Mapillary vector tile decode failed')
            decoded_tiles.append(decoded)
    finally:
        if old is None: os.environ.pop('MAPILLARY_TOKEN', None)
        else: os.environ['MAPILLARY_TOKEN'] = old
    out = []
    seen=set()
    for r in [r for d in decoded_tiles for r in d['records']]:
        if r[0] in seen:continue
        seen.add(r[0])
        ts = r[3]
        captured = dt.datetime.fromtimestamp(ts/1000, dt.timezone.utc).isoformat() if ts > 0 else None
        out.append({'provider':'mapillary', 'provider_id':str(r[0]), 'lon':r[1], 'lat':r[2],
                    'captured_at':captured, 'year':int(captured[:4]) if captured else None,
                    'sequence_id':r[4], 'is_pano':r[5], 'foot':r[6],
                    'heading_deg':r[7] if math.isfinite(r[7]) else None,
                    'creator_id':r[8], 'organization_id':r[9],
                    'quality_score':r[10] if math.isfinite(r[10]) else None})
    return out, {'returned':len(out), 'panoramic':sum(x['is_pano'] for x in out),
                 'tiles':[[t.x,t.y] for t in tiles], 'complete':True}


def write_pairs(rows):
    from scipy.spatial import cKDTree
    unique={}
    for r in rows:
        if r['is_pano'] and r['eligible_geography']:
            unique.setdefault((r['provider'],r['provider_id']),r)
    selected=list(unique.values())
    pairs=[]
    if selected:
        tree=cKDTree([(r['lv95_e'],r['lv95_n']) for r in selected])
        for i,j in tree.query_pairs(10.0):
            a,b=selected[i],selected[j]
            dist=math.hypot(a['lv95_e']-b['lv95_e'],a['lv95_n']-b['lv95_n'])
            if a['provider']==b['provider']:
                try:
                    ta=dt.datetime.fromisoformat(a['captured_at'].replace('Z','+00:00'))
                    tb=dt.datetime.fromisoformat(b['captured_at'].replace('Z','+00:00'))
                    delta_days=abs((ta-tb).total_seconds())/86400
                except (ValueError,TypeError):
                    delta_days=None
                kind='within_provider_repeat_candidate' if delta_days is not None and delta_days>=30 else 'nearby_same_acquisition'
            else:
                kind='cross_provider_candidate'
                delta_days=None
            pairs.append({'provider_a':a['provider'],'id_a':a['provider_id'],
                          'year_a':a.get('year'),'provider_b':b['provider'],
                          'id_b':b['provider_id'],'year_b':b.get('year'),
                          'offset_m':dist,'offset_stratum':'<=2' if dist<=2 else ('>2-5' if dist<=5 else '>5-10'),
                          'kind':kind,'capture_separation_days':delta_days,
                          'seed_ids':sorted({a['seed_id'],b['seed_id']})})
    pairs.sort(key=lambda r:(r['offset_m'],r['provider_a'],r['id_a'],r['provider_b'],r['id_b']))
    with (OUT/'matched_pairs.jsonl').open('w') as f:
        for r in pairs:f.write(json.dumps(r,sort_keys=True)+'\n')
    return {'eligible_unique_provider_ids':len(selected),
            'pair_counts_by_kind':dict(collections.Counter(r['kind'] for r in pairs)),
            'pair_counts_by_offset':dict(collections.Counter(r['offset_stratum'] for r in pairs)),
            'pair_file':str(OUT/'matched_pairs.jsonl')}


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--offline', action='store_true')
    a.add_argument('--pairs-only', action='store_true')
    a.add_argument('--full', action='store_true', help='Resumable all-186-seed metadata generation')
    a.add_argument('--full-preflight', action='store_true', help='Freeze bindings and limits without HTTP')
    args=a.parse_args()
    if args.full_preflight:
        run_full(dry_run=True)
        return
    if args.full:
        run_full()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if args.pairs_only:
        rows=[json.loads(x) for x in (OUT/'candidates.jsonl').read_text().splitlines()]
        summary=write_pairs(rows)
        p=OUT/'final.json'; d=json.loads(p.read_text()); d.update(summary); write_json(p,d)
        return
    seeds=select_seeds(); guard=geometry_guard()
    cache=local_cache_probe(seeds)
    write_json(OUT/'preflight.json', {'selected_seeds':seeds,'local_cache':cache,
        'max_http':MAX_HTTP,'max_response_bytes':MAX_RESPONSE_BYTES,'max_wall_s':MAX_WALL_S,
        'min_interval_s':1,'search_radius_m':SEARCH_RADIUS_M,
        'protection':'actual point: inside train, outside 2.5km reserved buffer and 1km human-site buffer, exactly selected STL type'})
    if args.offline:
        return
    meter=Meter(); rows=[]; source_receipts=[]
    for seed in seeds:
        for name, fn in [('bing',bing),('panoramax',panoramax),('mapillary',mapillary)]:
            state={'provider':name,'seed_id':seed['seed_id'],'status':'unknown'}
            try:
                found, info=fn(seed,meter)
                state.update(info); state['status']='complete' if info.get('complete') else 'partial'
                for item in found:
                    geo=classify(item['lon'],item['lat'],seed,guard)
                    item.update(geo)
                    item['seed_id']=seed['seed_id'];item['stl_type']=seed['stl_type']
                    item['metadata_query_status']=state['status']
                    rows.append(item)
                state['geographically_eligible_panoramas']=sum(x['is_pano'] and x['eligible_geography']
                    for x in rows if x['provider']==name and x['seed_id']==seed['seed_id'])
            except Exception as exc:
                # Do not expose credential-bearing request exception strings.
                state.update(status='blocked',error_class=type(exc).__name__,error=str(exc) if 'credential unavailable' in str(exc) else 'provider request or parse failure')
            source_receipts.append(state)
            write_json(OUT/'progress.json', {'http_calls':meter.calls,'response_bytes':meter.bytes,
                'elapsed_s':time.monotonic()-meter.start,'source_receipts':source_receipts})
            if time.monotonic()-meter.start > MAX_WALL_S:
                break
    # Full candidate metadata is retained, including excluded rows and non-panoramas,
    # with explicit eligibility flags; consumers must filter both conditions.
    with (OUT/'candidates.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    pair_summary=write_pairs(rows)
    write_json(OUT/'http_receipts.json',meter.log)
    years={name:dict(sorted(collections.Counter(str(r['year']) for r in rows
        if r['provider']==name and r['is_pano'] and r['year'] is not None).items()))
        for name in ('bing','panoramax','mapillary')}
    write_json(OUT/'final.json', {'schema':'other_panorama_sources_metadata_pilot_v1',
        'selected_seed_ids':[s['seed_id'] for s in seeds], 'source_receipts':source_receipts,
        'http_calls':meter.calls,'response_bytes':meter.bytes,'elapsed_s':time.monotonic()-meter.start,
        'rows':len(rows),'eligible_panoramic_rows':sum(r['is_pano'] and r['eligible_geography'] for r in rows),
        'returned_panorama_year_histograms':years,
        'image_download_implementable':{'bing':'existing streetlevel by-id cubemap adapter; subject to provider availability/terms',
            'panoramax':'existing Biel fetch adapter; absolute asset URL or metadata resolution needed for relative hrefs',
            'mapillary':'existing Graph API image/thumb adapter; retained token and panorama flag required'},
        'limitations':['Six seed-area pilot only; zero rows are not national no-coverage.',
            'No same-place repeat or cross-provider match is certified unless actual coordinates are <=10m; this file is discovery only.',
            'Provider response caps and blocked sources are recorded per seed.'],
        **pair_summary})


def run_full(dry_run=False):
    """Durably charged serial metadata sweep; base coverage precedes Bing refinement."""
    # This function is referenced by main after module initialization; Python has
    # defined it before main() is called through the bottom entry point below.
    import importlib.util
    import shutil
    import signal
    import sqlite3
    from types import SimpleNamespace

    global OUT
    OUT = BASE / 'other_panorama_sources_full_20261229'
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'process.lock').open('a')
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original=json.loads(SEEDS.read_text())['seeds']
    seq=sorted(original,key=lambda s:(int(s['seed_id'].rsplit('-P',1)[1]),int(s['stl_type']),s['area_id'],s['seed_id']))
    if len(seq)!=186 or len({s['seed_id'] for s in seq})!=186:
        raise ValueError('Frozen 186-seed binding changed')
    guard=geometry_guard()
    spec=importlib.util.spec_from_file_location('zug_acquisition',ROOT/'scripts/zug_wsl/acquisition.py')
    runtime=importlib.util.module_from_spec(spec); spec.loader.exec_module(runtime)
    seed_receipt=json.loads((SEEDS.parent/'seedreceipt.json').read_text())
    if seed_receipt['seed_sha256']!=hashlib.sha256(SEEDS.read_bytes()).hexdigest():
        raise ValueError('Seed receipt hash mismatch')
    admission=OUT/'root_admission.json'
    if not admission.exists():raise ValueError('Root full-frame admission missing')
    inputs=[admission,SEEDS,SEEDS.parent/'seedreceipt.json',HUMAN,TERR,SHAPE,SHAPE.with_suffix('.shx'),
            SHAPE.with_suffix('.dbf'),SHAPE.with_suffix('.prj'),Path(__file__),ROOT/'scripts/zug_wsl/acquisition.py']
    bindings={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs}
    budget={'max_http':2400,'max_response_bytes':512<<20,'max_single_response_bytes':16<<20,
            'max_wall_seconds':2700,'min_http_interval_seconds':1,'workers':1,
            'max_automatic_retries':0,'search_radius_m':SEARCH_RADIUS_M,
            'source_order':'balanced point round, STL type, area; Bing/Panoramax/Mapillary base before Bing refinement'}
    preflight=OUT/'source_freeze.json'
    frozen={'schema':'other_panorama_sources_full_freeze_v1','inputs':bindings,'budget':budget,
            'selected_seed_ids':[s['seed_id'] for s in seq],
            'code_sha256':bindings[str(Path(__file__))]['sha256'],
            'command':'/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/landscape_qualification/national/other_panorama_sources.py --full'}
    if preflight.exists() and json.loads(preflight.read_text())!=frozen:
        raise ValueError('Full-generation source freeze changed; cannot resume')
    if not preflight.exists():write_json(preflight,frozen)
    if dry_run:return
    db=sqlite3.connect(OUT/'request_ledger.sqlite');db.row_factory=sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text); '
        'create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    args=SimpleNamespace(max_requests=2400,max_gib=.5,response_mib=16,min_free_gib=40,retries=1,rps=1.0)
    session=runtime.Session(db,OUT,args)

    class DurableMeter:
        def __init__(self,session):self.session=session;self.queries=[]
        def get(self,source,seed_id,url,suffix):
            self.session.provider=source;self.session.context='other_panorama_all_years_metadata'
            response=self.session.get(url)
            self.queries.append({'source':source,'seed_id':seed_id,
                'request_key':response._zug_request_key,'attempt':response._zug_attempt,
                'body_path':str(self.session.last_path),'body_sha256':hashlib.sha256(response.content).hexdigest(),
                'body_bytes':len(response.content),'cache_or_new':'see request ledger'})
            return response.content

    meter=DurableMeter(session)
    started=time.monotonic(); stops_path=OUT/'provider_stops.json'
    stopped=json.loads(stops_path.read_text()) if stops_path.exists() else {}
    def on_alarm(_sig,_frame):raise TimeoutError('2700-second metadata wall cap')
    signal.signal(signal.SIGALRM,on_alarm);signal.alarm(2700)
    metadata=OUT/'metadata';metadata.mkdir(exist_ok=True)
    def counts():
        return db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
    existing_status={}
    for p in metadata.glob('*.json'):
        try:existing_status[p.name]=json.loads(p.read_text())['status']
        except Exception:existing_status[p.name]='unreadable'
    def progress(phase):
        q,b=counts()
        status=collections.Counter(existing_status.values())
        write_json(OUT/'progress.json',{'phase':phase,'updated_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
            'pid':os.getpid(),'elapsed_wall_seconds_this_process':time.monotonic()-started,
            'http_attempts_cumulative':q,'charged_response_bytes_cumulative':b,
            'completed_source_files':len(existing_status),'status_counts':dict(status),'stopped_providers':stopped,
            'limits':budget})
    def run_one(seed,name,fn,refine=False):
        path=metadata/f"{seed['seed_id']}_{name}.json"
        if not refine and path.exists():return
        if name in stopped:return
        if refine:
            prior=json.loads(path.read_text()) if path.exists() else None
            if not prior or prior['status']!='partial':return
        else:prior=None
        meter.queries=[]
        halt_all=None
        state={'schema':'other_panorama_seed_provider_v1','seed_id':seed['seed_id'],
            'provider':name,'phase':'bing_refinement' if refine else 'base','status':'running',
            'seed_stl_type':seed['stl_type'],'started_at_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
        try:
            found,info=fn(seed,meter,refine=True) if name=='bing' and refine else (
                fn(seed,meter,refine=False) if name=='bing' else fn(seed,meter))
            state.update(info)
            state['status']='complete' if info.get('complete') else 'partial'
            for item in found:
                item.update(classify(item['lon'],item['lat'],seed,guard))
                item['seed_id']=seed['seed_id'];item['stl_type']=seed['stl_type']
            state['metadata_rows']=found
            state['eligible_panorama_count']=sum(x['is_pano'] and x['eligible_geography'] for x in found)
        except Exception as exc:
            status=db.execute('select status from requests where provider=? order by created desc limit 1',(name,)).fetchone()
            code=int(status[0]) if status and status[0] is not None else None
            state.update(status='blocked' if code in (401,403,429) else 'failed',
                error_class=type(exc).__name__,http_status=code,
                error='provider denied or cooled down' if code in (401,403,429) else 'transport, budget or parse failure')
            message=str(exc)
            if isinstance(exc,runtime.Stop) and any(x in message for x in ('ceiling','Disk free-space floor')):
                halt_all=runtime.Stop('Cumulative metadata budget or disk floor reached')
            elif code in (401,403,429) or isinstance(exc,(runtime.Stop,runtime.Deferred)):
                stopped[name]={'reason':state['error'],'http_status':code,'at_seed':seed['seed_id']}
            else:
                stopped[name]={'reason':'provider request or parse failure; no blind repeats','http_status':code,'at_seed':seed['seed_id']}
            if name in stopped:write_json(stops_path,stopped)
        state['request_provenance']=meter.queries
        state['finished_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        q,b=counts();state['http_attempts_cumulative']=q;state['charged_response_bytes_cumulative']=b
        write_json(path,state)
        existing_status[path.name]=state['status']
        checkpoint=OUT/'candidate_checkpoint'/f"{seed['seed_id']}_{name}.jsonl"
        checkpoint.parent.mkdir(exist_ok=True)
        tmp=checkpoint.with_suffix('.jsonl.tmp')
        with tmp.open('w') as f:
            for item in state.get('metadata_rows',[]):f.write(json.dumps(item,sort_keys=True,allow_nan=False)+'\n')
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,checkpoint)
        progress('bing_refinement' if refine else 'base')
        if halt_all is not None:raise halt_all
    try:
        progress('base')
        for seed in seq:
            for name,fn in [('bing',bing),('panoramax',panoramax),('mapillary',mapillary)]:
                if time.monotonic()-started>2700:raise TimeoutError('metadata wall cap')
                run_one(seed,name,fn)
        progress('bing_refinement')
        for seed in seq:
            if time.monotonic()-started>2700:raise TimeoutError('metadata wall cap')
            run_one(seed,'bing',bing,refine=True)
    except (TimeoutError,runtime.Stop,runtime.Deferred) as exc:
        write_json(OUT/'stop.json',{'reason':type(exc).__name__,'message':str(exc)[:160],
            'at_utc':dt.datetime.now(dt.timezone.utc).isoformat()})
    finally:
        signal.alarm(0)
        progress('stopped_or_finalizing')
        allrows=[];receipts=[]
        for p in sorted(metadata.glob('*.json')):
            r=json.loads(p.read_text());receipts.append({k:v for k,v in r.items() if k!='metadata_rows'})
            for item in r.get('metadata_rows',[]):allrows.append(item)
        with (OUT/'candidates.jsonl').open('w') as f:
            for r in allrows:f.write(json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
        pair_summary=write_pairs(allrows)
        q,b=counts();unique={(r['provider'],r['provider_id']) for r in allrows}
        write_json(OUT/'final.json',{'schema':'other_panorama_sources_full_metadata_v1',
            'status':'complete' if len(receipts)==558 and all(r['status']=='complete' for r in receipts) else 'partial',
            'seed_count':len(seq),'source_file_count':len(receipts),'http_attempts':q,'charged_response_bytes':b,
            'elapsed_wall_seconds_this_process':time.monotonic()-started,'stopped_providers':stopped,
            'candidate_rows':len(allrows),'unique_provider_ids':len(unique),
            'eligible_panoramic_rows':sum(r['is_pano'] and r['eligible_geography'] for r in allrows),
            'panorama_year_counts_by_provider':{p:dict(sorted(collections.Counter(str(r['year']) for r in allrows
                if r['provider']==p and r['is_pano'] and r.get('year') is not None).items()))
                for p in ('bing','panoramax','mapillary')},
            'source_status_counts':dict(collections.Counter(r['provider']+':'+r['status'] for r in receipts)),
            'limits':budget,'source_freeze':str(preflight),**pair_summary})
        progress('finished')


if __name__=='__main__':main()
