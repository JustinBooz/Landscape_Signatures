#!/usr/bin/env python3
"""Metadata-first, bounded Apple Look Around / Google Street View repeat search.

`discover` queries only one Apple z17 coverage tile and one Google radius
metadata response per seed (serially), records all raw HTTP bodies via the
existing durable Zug acquisition Session, and writes an outcome record after
each seed. `fetch` is intentionally gated by a separate exact-candidate
admission JSON; it saves original Google JPEG tile response bytes and Apple
HEIC face response bytes without decoding or re-encoding.
"""
from __future__ import annotations
import argparse, dataclasses, datetime as dt, gzip, hashlib, importlib.util, json, math, os, signal, sqlite3, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qsl

REPO = Path(__file__).resolve().parents[3]
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229')
DEFAULT_SEEDS = OUT / 'seeds.json'
DEFAULT_SEED_RECEIPT = OUT / 'seedreceipt.json'
HUMAN_SITES = OUT / 'excluded_human_sites.json'
APPLE_ARCHIVE_RECEIPT = REPO / 'outputs/human_study_20261001/apple_2021_2026_20261008/coverage/receipts.jsonl'
APPLE_ARCHIVE_RAW = REPO / 'outputs/human_study_20261001/apple_2021_2026_20261008/coverage/raw'
ALL_YEARS_INVENTORY = OUT.parent / 'all_years_panorama_sources_20261229.json'
TERRITORIES = REPO / 'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/territories/territories.json'
STL = REPO / 'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp'
MAX_DISTANCE_M = 10.0
MIN_REPEAT_DAYS = 365
MAX_METADATA_REQUESTS = 600
MAX_METADATA_BYTES = 512 * 2**20
MAX_RESPONSE_BYTES = 16 * 2**20
MAX_METADATA_SECONDS = 900
MIN_FREE_GIB = 40


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def utcnow(): return dt.datetime.now(dt.timezone.utc).isoformat()


def date_record(d):
    if d is None: return {'value': None, 'precision': 'missing'}
    if isinstance(d, dt.datetime): return {'value': d.isoformat(), 'precision': 'instant'}
    if isinstance(d, dt.date): return {'value': d.isoformat(), 'precision': 'day'}
    if all(hasattr(d, k) for k in ('year', 'month')):
        day = getattr(d, 'day', None)
        return {'value': f"{d.year:04d}-{d.month:02d}" + (f'-{day:02d}' if day else ''), 'precision': 'day' if day else 'month'}
    return {'value': str(d), 'precision': 'source-string'}


def interval(d):
    """Conservative UTC interval implied by provider-reported date precision."""
    q = date_record(d); v = q['value']; p = q['precision']
    if not v: return None
    if p == 'month':
        y, m = map(int, v.split('-')); start = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
        ny, nm = (y + (m == 12), 1 if m == 12 else m + 1)
        end = dt.datetime(ny, nm, 1, tzinfo=dt.timezone.utc) - dt.timedelta(microseconds=1)
        return start, end
    if p == 'day':
        day = dt.date.fromisoformat(v); start = dt.datetime.combine(day, dt.time.min, dt.timezone.utc)
        return start, start + dt.timedelta(days=1) - dt.timedelta(microseconds=1)
    try:
        point = dt.datetime.fromisoformat(v.replace('Z', '+00:00'))
        if point.tzinfo is None: point = point.replace(tzinfo=dt.timezone.utc)
        return point, point
    except Exception: return None


def month_key(d):
    q = date_record(d)
    try: return tuple(map(int, q['value'][:7].split('-')))
    except Exception: return None

def calendar_month(d):
    k=month_key(d)
    return None if k is None else k[1]


def minimum_gap_days(a, b):
    ia, ib = interval(a), interval(b)
    if not ia or not ib: return None
    older, newer = (ia, ib) if ia[0] <= ib[0] else (ib, ia)
    return (newer[0] - older[1]).total_seconds() / 86400


def point_m(lon, lat, transformer):
    e, n = transformer.transform(float(lon), float(lat))
    if not math.isfinite(e) or not math.isfinite(n): raise ValueError('invalid transformed position')
    return float(e), float(n)


def dist(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])


def ordered_seeds(seeds):
    """Interleave point rounds across type and both chosen areas, outcome-blind."""
    by = {}
    for s in seeds:
        point = str(s['seed_id']).rsplit('-', 1)[-1]
        by.setdefault((int(s['stl_type']), str(s['area_id']), point), []).append(s)
    keys = sorted(by, key=lambda x: (int(x[2][1:]) if x[2].startswith('P') else 99, x[0], x[1]))
    out = []
    for key in keys:
        out.extend(sorted(by[key], key=lambda x: x['seed_id']))
    return out


def load_geo(territories_path=TERRITORIES, stl_path=STL, human_sites_path=HUMAN_SITES):
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.ops import unary_union
    t = json.loads(Path(territories_path).read_text())
    by = {x['path']: x for x in t['territories']}
    train = unary_union([box(*[by[k]['bounds'][z] for z in ('e_min','n_min','e_max','n_max')]) for k in ('LL','LR','RRL')])
    protected = unary_union([box(*[by[k]['bounds'][z] for z in ('e_min','n_min','e_max','n_max')]).buffer(2500.0) for k in ('RL','RRR')])
    hs = json.loads(Path(human_sites_path).read_text())
    from shapely.geometry import Point
    human_buffer = unary_union([Point(float(x['E']), float(x['N'])).buffer(float(hs['buffer_m'])) for x in hs['sites']])
    g = gpd.read_file(stl_path)
    if g.crs is None: raise ValueError('STL CRS unavailable')
    g = g.to_crs('EPSG:2056')
    field = next((x for x in ('TYP_NR','TYP_NR_1','TYP') if x in g.columns), None)
    if field is None: raise ValueError(f'no recognized STL type field in {list(g.columns)}')
    pieces={}
    for _,r in g.iterrows():
        if r[field] is not None and r.geometry is not None: pieces.setdefault(int(r[field]),[]).append(r.geometry)
    by_type={k:unary_union(v) for k,v in pieces.items()}
    return train, protected, human_buffer, by_type, field


def position_check(lon, lat, stl_type, transformer, train, protected, human_buffer, by_type):
    e, n = point_m(lon, lat, transformer)
    from shapely.geometry import Point
    p = Point(e, n)
    covering = sorted(k for k,g in by_type.items() if g.covers(p))
    geo = by_type.get(int(stl_type))
    return {'E': e, 'N': n, 'STL_type_ids_covering': covering, 'STL_type_count_covering': len(covering),
            'inside_requested_STL_type': bool(geo is not None and geo.covers(p)),
            'inside_training_geography': bool(train.covers(p)), 'inside_2500m_protected_buffer': bool(protected.covers(p)),
            'inside_1000m_human_site_buffer': bool(human_buffer.covers(p)),
            'eligible_position': bool(geo is not None and geo.covers(p) and covering == [int(stl_type)] and train.covers(p) and not protected.covers(p) and not human_buffer.covers(p))}


def as_google_candidate(p, tr, seed):
    e, n = point_m(p.lon, p.lat, tr)
    hdg = getattr(p, 'heading', None)
    return {'provider':'google','id':str(p.id),'lat':float(p.lat),'lon':float(p.lon),'E':e,'N':n,
            'capture_date':date_record(getattr(p, 'date', None)),
            'heading_radians':None if hdg is None else float(hdg),
            'heading_degrees':None if hdg is None else math.degrees(float(hdg)) % 360.0,
            'elevation_m':getattr(p,'elevation',None),'source':getattr(p,'source',None),
            'position_checks':position_check(p.lon,p.lat,seed['stl_type'],tr,*GEO_CACHE),
            'metadata':google_record_safe(p)}


def google_record_safe(p):
    def rec(x, top=False):
        if dataclasses.is_dataclass(x):
            if not top and type(x).__name__ == 'StreetViewPanorama':
                return {'id':str(x.id),'lat':x.lat,'lon':x.lon,'date':date_record(getattr(x,'date',None)),'record_reference':True}
            return {f.name:rec(getattr(x,f.name)) for f in dataclasses.fields(x)}
        if isinstance(x,(list,tuple)): return [rec(y) for y in x]
        if isinstance(x,dict): return {str(k):rec(v) for k,v in x.items()}
        if hasattr(x,'tolist'): return x.tolist()
        if hasattr(x,'isoformat'): return x.isoformat()
        if hasattr(x,'value'): return x.value
        return x
    return rec(p, True)


GEO_CACHE = (None, None, None, {})


def load_archived_apple_tiles(seeds):
    """Return exact archived z17 Apple raw tiles for only these seed coordinates."""
    from streetlevel.geo import wgs84_to_tile_coord
    wanted={tuple(map(int,wgs84_to_tile_coord(float(s['lat']),float(s['lon']),17))) for s in seeds}
    hits={}
    if not APPLE_ARCHIVE_RECEIPT.exists(): return hits
    for line in APPLE_ARCHIVE_RECEIPT.open():
        try: r=json.loads(line)
        except json.JSONDecodeError: continue
        tile=tuple(r.get('tile',()))
        if tile in wanted and r.get('status')=='ok': hits[tile]=r
    return hits


def parse_archived_apple(receipt):
    from streetlevel.lookaround.proto import GroundMetadataTile_pb2
    from streetlevel.lookaround.parse import parse_coverage_tile
    path=APPLE_ARCHIVE_RAW/receipt['raw_name']
    if not path.is_file(): raise FileNotFoundError(f'bound Apple raw tile absent: {path}')
    if sha256(path)!=receipt['raw_sha256']: raise ValueError(f'bound Apple raw tile hash mismatch: {path}')
    raw=gzip.decompress(path.read_bytes())
    expected=receipt.get('raw_payload_sha256')
    if expected and hashlib.sha256(raw).hexdigest()!=expected: raise ValueError(f'Apple tile payload hash mismatch: {path}')
    tile=GroundMetadataTile_pb2.GroundMetadataTile(); tile.ParseFromString(raw)
    return SimpleNamespace(panos=parse_coverage_tile(tile)), {'path':str(path.resolve()),'sha256':receipt['raw_sha256'],'bytes':path.stat().st_size,
                                      'raw_payload_sha256':hashlib.sha256(raw).hexdigest(),'source':'archived_raw_tile'}


def candidate_pairs(gs):
    from scipy.spatial import cKDTree
    pairs=[]
    if len(gs)<2: return pairs
    coords=[(x['E'],x['N']) for x in gs]
    for i,j in sorted(cKDTree(coords).query_pairs(MAX_DISTANCE_M,output_type='set')):
            a,b=gs[i],gs[j]
            da=a['capture_date']; db=b['capture_date']; gap=minimum_gap_days(a.get('_dateobj'),b.get('_dateobj'))
            if gap is None: continue
            same=calendar_month(a.get('_dateobj')) is not None and calendar_month(a.get('_dateobj'))==calendar_month(b.get('_dateobj'))
            d=dist((a['E'],a['N']),(b['E'],b['N']))
            safe=gap>=MIN_REPEAT_DAYS
            ka,kb=month_key(a.get('_dateobj')),month_key(b.get('_dateobj'))
            nominal=None if ka is None or kb is None else abs((ka[0]-kb[0])*12+ka[1]-kb[1])
            pairs.append({'a':a['id'],'b':b['id'],'distance_m':d,'same_calendar_month':same,
                          'nominal_months_apart':nominal,
                          'conservative_min_gap_days':gap,'meets_365_day_minimum':safe,
                          'eligible_primary_google_repeat':bool(safe and same and a['position_checks']['eligible_position'] and b['position_checks']['eligible_position']),
                          'eligible_other_month_google_repeat':bool(safe and not same and a['position_checks']['eligible_position'] and b['position_checks']['eligible_position'])})
    return sorted(pairs,key=lambda q:(not q['eligible_primary_google_repeat'],not q['same_calendar_month'],q['distance_m'],q['conservative_min_gap_days']))


def seed_row(seed, apple_tile, google, google_wire, apple_wire):
    global GEO_CACHE
    from pyproj import Transformer
    tr=Transformer.from_crs('EPSG:4326','EPSG:2056',always_xy=True)
    apple=[]
    if apple_tile:
        for p in apple_tile.panos:
            pos=position_check(p.lon,p.lat,seed['stl_type'],tr,*GEO_CACHE)
            hdg=getattr(p,'heading',None)
            apple.append({'provider':'apple','id':f'{p.id}_{p.build_id}','pano_id':str(p.id),'build_id':str(p.build_id),
                          'lat':float(p.lat),'lon':float(p.lon),'E':pos['E'],'N':pos['N'],
                          'capture_date':date_record(p.date),'heading_radians':None if hdg is None else float(hdg),
                          'heading_degrees':None if hdg is None else math.degrees(float(hdg))%360,
                          'coverage_type':getattr(getattr(p,'coverage_type',None),'name',None),'_dateobj':p.date,
                          'position_checks':pos,'metadata':{'raw_orientation':list(p.raw_orientation) if p.raw_orientation else None,'tile':list(p.tile) if p.tile else None,'has_blurs':p.has_blurs}})
    google_records=[]
    if google is not None:
        allp=[google]+list(getattr(google,'historical',None) or [])
        seen=set()
        for p in allp:
            if str(p.id) in seen: continue
            seen.add(str(p.id)); rec=as_google_candidate(p,tr,seed); rec['_dateobj']=getattr(p,'date',None); google_records.append(rec)
    pairs=candidate_pairs(google_records)
    eligible_google=[p for p in pairs if p['eligible_primary_google_repeat']]
    eligible_google_other=[p for p in pairs if p['eligible_other_month_google_repeat']]
    eligible_apple=[x for x in apple if x['position_checks']['eligible_position']]
    from scipy.spatial import cKDTree
    apple_repeat=[]
    apple_coords=[(a['E'],a['N']) for a in eligible_apple]
    close_apple=sorted(cKDTree(apple_coords).query_pairs(MAX_DISTANCE_M,output_type='set')) if len(apple_coords)>1 else []
    for i,j in close_apple:
            a,b=eligible_apple[i],eligible_apple[j]
            if a['id']==b['id']: continue
            gap=minimum_gap_days(a.get('_dateobj'),b.get('_dateobj'))
            separation=dist((a['E'],a['N']),(b['E'],b['N']))
            if gap is None: continue
            ka,kb=month_key(a.get('_dateobj')),month_key(b.get('_dateobj'))
            same=ka is not None and kb is not None and ka[1]==kb[1]
            apple_repeat.append({'a':a['id'],'b':b['id'],'distance_m':separation,
                'conservative_min_gap_days':gap,'nominal_months_apart':None if ka is None or kb is None else abs((ka[0]-kb[0])*12+ka[1]-kb[1]),
                'same_calendar_month':same,'meets_365_day_minimum':gap>=MIN_REPEAT_DAYS,
                'eligible_primary_apple_repeat':bool(gap>=MIN_REPEAT_DAYS and same and separation<=MAX_DISTANCE_M),
                'eligible_other_month_apple_repeat':bool(gap>=MIN_REPEAT_DAYS and not same and separation<=MAX_DISTANCE_M)})
    apple_google=[]
    eligible_google_obs=[gp for gp in google_records if gp['position_checks']['eligible_position']]
    if eligible_apple and eligible_google_obs:
      for ai,near in enumerate(cKDTree([(x['E'],x['N']) for x in eligible_apple]).query_ball_tree(
          cKDTree([(x['E'],x['N']) for x in eligible_google_obs]),MAX_DISTANCE_M)):
        ap=eligible_apple[ai]
        for gi in near:
            gp=eligible_google_obs[gi]
            separation=dist((ap['E'],ap['N']),(gp['E'],gp['N']))
            apple_google.append({'apple':ap['id'],'google':gp['id'],'distance_m':separation,
                                 'apple_capture_date':ap['capture_date'],'google_capture_date':gp['capture_date'],
                                 'cross_provider_date_gap_role':'recorded confound; not a repeat-eligibility rule'})
    crossed=[]
    for gp in eligible_google:
        ga=next(x for x in google_records if x['id']==gp['a']); gb=next(x for x in google_records if x['id']==gp['b'])
        for ap in eligible_apple:
            da,db=dist((ga['E'],ga['N']),(ap['E'],ap['N'])),dist((gb['E'],gb['N']),(ap['E'],ap['N']))
            if da<=MAX_DISTANCE_M and db<=MAX_DISTANCE_M:
                crossed.append({'google_a':ga['id'],'google_b':gb['id'],'apple':ap['id'],'apple_to_google_a_m':da,'apple_to_google_b_m':db,'all_pairwise_le_10m':True})
    for x in google_records: x.pop('_dateobj',None)
    for x in apple: x.pop('_dateobj',None)
    return {'seed':seed,'apple':apple,'google':google_records,'google_repeat_pairs':pairs,
            'eligible_google_repeat_pairs':eligible_google,'eligible_apple_observations':eligible_apple,
            'apple_repeat_pairs':apple_repeat,
            'eligible_apple_repeat_pairs':[p for p in apple_repeat if p['eligible_primary_apple_repeat']],
            'eligible_other_month_apple_repeat_pairs':[p for p in apple_repeat if p['eligible_other_month_apple_repeat']],
            'eligible_other_month_google_pairs':eligible_google_other,'apple_google_pairs':apple_google,
            'crossed_triplets':crossed,'raw_metadata_bodies':{'apple':apple_wire,'google':google_wire}}


def get_runtime():
    spec=importlib.util.spec_from_file_location('zug_acquisition',REPO/'scripts/zug_wsl/acquisition.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['discover','fetch'],required=True)
    ap.add_argument('--seeds',type=Path,default=DEFAULT_SEEDS); ap.add_argument('--seed-receipt',type=Path,default=DEFAULT_SEED_RECEIPT)
    ap.add_argument('--seed-limit',type=int,default=186); ap.add_argument('--history',type=Path,default=OUT/'metadata_v2.jsonl')
    ap.add_argument('--admission',type=Path); ap.add_argument('--max-requests',type=int,default=MAX_METADATA_REQUESTS)
    ap.add_argument('--retry-failed',action='store_true',help='one targeted rerun of prior failed seed metadata records')
    ap.add_argument('--max-response-mib',type=float,default=16); ap.add_argument('--max-gib',type=float,default=.5)
    ap.add_argument('--min-free-gib',type=int,default=MIN_FREE_GIB); ap.add_argument('--rps',type=float,default=1.0)
    a=ap.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    if a.stage!='discover': raise SystemExit('fetch stage remains gated pending a separate root admission')
    if a.seed_limit < 1 or a.seed_limit > 186: raise SystemExit('seed-limit must be between 1 and 186')
    if a.max_requests > MAX_METADATA_REQUESTS or a.max_gib > .5 or a.max_response_mib > 16 or a.min_free_gib < MIN_FREE_GIB or a.rps > 2:
        raise SystemExit('metadata caps may not be raised above 600 requests, 512 MiB total, 16 MiB/response, 40 GiB free floor, or 2 requests/s')
    seed_doc=json.loads(a.seeds.read_text()); sr=json.loads(a.seed_receipt.read_text())
    if sr.get('seed_sha256')!=sha256(a.seeds) or sr.get('seed_file')!=str(a.seeds): raise SystemExit('seed manifest and source receipt do not bind')
    if seed_doc.get('coordinate_system')!='EPSG:2056 (E,N) and transformed WGS84 (lat,lon)': raise SystemExit('unrecognized seed coordinate contract')
    orig=[dict(x) for x in seed_doc['seeds']]
    # Balanced interleave: point number first, then type and area, so the request cap
    # does not spend its budget on the first STL category.
    seq=ordered_seeds(orig)[:a.seed_limit]
    if a.retry_failed:
        seq=[s for s in ordered_seeds(orig) if (OUT/'metadata_v2'/(s['seed_id']+'.json')).exists()
             and json.loads((OUT/'metadata_v2'/(s['seed_id']+'.json')).read_text()).get('status')!='complete']
    geo_train,geo_protected,human_buffer,stl_geoms,stl_field=load_geo()
    global GEO_CACHE
    GEO_CACHE=(geo_train,geo_protected,human_buffer,stl_geoms)
    archive_tiles=load_archived_apple_tiles(seq)
    sl=Path('/home/jubooz/anaconda3/envs/baukultur_vpr/lib/python3.11/site-packages/streetlevel')
    source_paths=[a.seeds,a.seed_receipt,HUMAN_SITES,TERRITORIES,STL.with_suffix('.shp'),STL.with_suffix('.shx'),STL.with_suffix('.dbf'),STL.with_suffix('.prj'),Path(__file__),REPO/'scripts/zug_wsl/acquisition.py',APPLE_ARCHIVE_RECEIPT,ALL_YEARS_INVENTORY] + [APPLE_ARCHIVE_RAW/r['raw_name'] for r in archive_tiles.values()] + [sl/x for x in ('streetview/streetview.py','streetview/api.py','streetview/parse.py','streetview/panorama.py','lookaround/lookaround.py','lookaround/api.py','lookaround/parse.py')]
    source_hashes={str(p.resolve()):{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in source_paths if p.exists()}
    ledger=OUT/'request_ledger.sqlite'; db=sqlite3.connect(ledger); db.row_factory=sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text); create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    args=SimpleNamespace(max_requests=a.max_requests,max_gib=a.max_gib,response_mib=a.max_response_mib,min_free_gib=a.min_free_gib,retries=1,rps=a.rps)
    runtime=get_runtime(); session=runtime.Session(db,OUT,args)
    from streetlevel import lookaround, streetview
    from pyproj import Transformer
    tr=Transformer.from_crs('EPSG:4326','EPSG:2056',always_xy=True)
    started=time.monotonic(); started_iso=utcnow(); records=[]
    def alarm(_sig,_frm): raise TimeoutError('metadata wall limit reached')
    signal.signal(signal.SIGALRM,alarm); signal.alarm(MAX_METADATA_SECONDS)
    try:
        for seed in seq:
            key=seed['seed_id']; dest=OUT/'metadata_v2'/(key+'.json')
            if dest.exists() and json.loads(dest.read_text()).get('status')=='complete': records.append(json.loads(dest.read_text())); continue
            row={'seed':seed,'started':utcnow(),'status':'running'}
            apple_tile=None; google=None; apple_wire=None; google_wire=None
            try:
                from streetlevel.geo import wgs84_to_tile_coord
                tile_xy=tuple(map(int,wgs84_to_tile_coord(float(seed['lat']),float(seed['lon']),17)))
                archived=archive_tiles.get(tile_xy)
                if archived:
                    apple_tile,apple_wire=parse_archived_apple(archived)
                else:
                    session.context='metadata'; session.provider='apple'
                    apple_tile=lookaround.get_coverage_tile_by_latlon(float(seed['lat']),float(seed['lon']),session=session)
                    apple_wire={'path':str(session.last_path),'sha256':sha256(session.last_path),'bytes':Path(session.last_path).stat().st_size,'source':'live_apple_tile'}
                session.context='metadata'; session.provider='google'
                google_tile=streetview.get_coverage_tile_by_latlon(float(seed['lat']),float(seed['lon']),session=session)
                google_tile_wire={'path':str(session.last_path),'sha256':sha256(session.last_path),'bytes':Path(session.last_path).stat().st_size}
                # One exact-ID metadata call per seed at the nearest official Google pano.
                nearby=[]
                for p in google_tile:
                    e,n=point_m(p.lon,p.lat,tr); se,sn=point_m(seed['lon'],seed['lat'],tr)
                    if math.hypot(e-se,n-sn)<=150 and not getattr(p,'is_third_party',False): nearby.append((math.hypot(e-se,n-sn),p))
                google=None
                if nearby:
                    nearby.sort(key=lambda z:z[0]); session.provider='google'
                    google=streetview.find_panorama_by_id(str(nearby[0][1].id),download_depth=False,locale='en',session=session)
                    google_wire={'path':str(session.last_path),'sha256':sha256(session.last_path),'bytes':Path(session.last_path).stat().st_size}
                row=seed_row(seed,apple_tile,google,google_wire,apple_wire)
                row['google_coverage_tile']={'panorama_count':len(google_tile),'wire':google_tile_wire,
                    'candidate_ids_within_150m':[{'id':str(p.id),'lat':float(p.lat),'lon':float(p.lon),
                    'distance_m':d,'provider_kind':'third_party' if getattr(p,'is_third_party',False) else 'official'} for d,p in nearby]}
                row['status']='complete'
            except Exception as ex:
                row.update(status='failed',error=type(ex).__name__+': '+str(ex)[:200],apple_raw=apple_wire,google_raw=google_wire)
            row['finished']=utcnow(); row['request_counts']={'attempts':db.execute('select count(*) from requests').fetchone()[0], 'response_bytes':db.execute('select coalesce(sum(charged_bytes),0) from requests').fetchone()[0]}
            atomic_json(dest,row); records.append(row)
            a.history.parent.mkdir(parents=True,exist_ok=True)
            with a.history.open('a') as f: f.write(canonical_json(row)+'\n'); f.flush(); os.fsync(f.fileno())
            if db.execute('select count(*) from requests').fetchone()[0]>=MAX_METADATA_REQUESTS: break
            if db.execute('select coalesce(sum(charged_bytes),0) from requests').fetchone()[0]>=MAX_METADATA_BYTES: break
    except TimeoutError as ex:
        row={'status':'partial_timeout','error':str(ex)}; atomic_json(OUT/'metadata_partial.json',row)
    finally: signal.alarm(0)
    spent=db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
    source_hashes_after={str(p.resolve()):{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in source_paths if p.exists()}
    if source_hashes_after != source_hashes: raise SystemExit('input/source identity changed during metadata stage')
    allrows=[]
    for p in sorted((OUT/'metadata_v2').glob('*.json')): allrows.append(json.loads(p.read_text()))
    summary={'schema':'apple_google_repeat_harvest_metadata_v2','started':started_iso,'finished':utcnow(),'wall_seconds':time.monotonic()-started,
             'seed_file':str(a.seeds.resolve()),'seed_sha256':sha256(a.seeds),'seed_receipt_sha256':sha256(a.seed_receipt),
             'balanced_seed_order':[x['seed_id'] for x in seq],'processed':len(records),'complete':sum(x.get('status')=='complete' for x in records),
             'failed':sum(x.get('status')=='failed' for x in records),'attempts':spent[0],'response_bytes':spent[1],
             'limits':{'requests':MAX_METADATA_REQUESTS,'response_bytes':MAX_METADATA_BYTES,'one_response_bytes':MAX_RESPONSE_BYTES,'wall_seconds':MAX_METADATA_SECONDS,'min_free_gib':MIN_FREE_GIB,'workers':1,'automatic_retries':1},
             'rule':{'same_place_distance_m':MAX_DISTANCE_M,'google_repeat_min_conservative_gap_days':MIN_REPEAT_DAYS,'date_interval_rule':'month-only visits use the full calendar-month interval; a pair must have earliest-newer minus latest-older >=365 days; same calendar month is separately marked and preferred; exact calendar-day/time precision is never inferred'},
             'source_hashes_before':source_hashes,'source_hashes_after':source_hashes_after,'source_immutable':True,
             'google_history_candidate_count':sum(len(x.get('google',[])) for x in allrows),
             'eligible_google_repeat_count':sum(len(x.get('eligible_google_repeat_pairs',[])) for x in allrows),
             'eligible_apple_observation_count':sum(len(x.get('eligible_apple_observations',[])) for x in allrows),
             'eligible_apple_repeat_count':sum(len(x.get('eligible_apple_repeat_pairs',[])) for x in allrows),
             'eligible_other_month_google_count':sum(len(x.get('eligible_other_month_google_pairs',[])) for x in allrows),
             'apple_google_pair_count':sum(len(x.get('apple_google_pairs',[])) for x in allrows),
             'crossed_triplet_count':sum(len(x.get('crossed_triplets',[])) for x in allrows),
             'stl_field':stl_field,'territory_source':str(TERRITORIES),'raw_response_bodies':'request_ledger.sqlite referenced files under http/; no bodies copied'}
    if summary['attempts']>MAX_METADATA_REQUESTS or summary['response_bytes']>MAX_METADATA_BYTES or summary['wall_seconds']>MAX_METADATA_SECONDS: raise SystemExit('hard metadata budget exceeded')
    atomic_json(OUT/'metadata_receipt_v2.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
