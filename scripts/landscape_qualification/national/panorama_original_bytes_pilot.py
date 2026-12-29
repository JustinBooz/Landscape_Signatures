#!/usr/bin/env python3
"""Freeze and fetch a finite matched-panorama pilot, retaining original bytes once.

Selection uses metadata only. All imagery stays on the mounted disk; Google
JPEG tiles are never stitched/re-encoded and Apple HEIC faces stay original.
"""
from __future__ import annotations
import argparse, datetime as dt, fcntl, hashlib, importlib.util, io, json, math, os
from pathlib import Path
import signal, sqlite3, time
from types import SimpleNamespace
from urllib.parse import urlencode

REPO = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
META = BASE / 'apple_google_repeat_harvest_20261229'
OUT = BASE / 'panorama_original_bytes_pilot_20261229'


def digest(data): return hashlib.sha256(data).hexdigest()
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n'); os.replace(tmp, path)
def read_bound(path):
    data = Path(path).read_bytes(); return json.loads(data), {'path':str(path),'sha256':digest(data),'bytes':len(data)}
def runtime():
    spec=importlib.util.spec_from_file_location('retained_acquisition',REPO/'scripts/zug_wsl/acquisition.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def verify_positions(records, stl):
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import Point, box
    from shapely.ops import unary_union
    geo=gpd.read_file(REPO/'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp').to_crs(2056)
    territories=json.loads((REPO/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/territories/territories.json').read_text())['territories']
    rect=lambda x: box(*[x['bounds'][k] for k in ['e_min','n_min','e_max','n_max']])
    train=unary_union([rect(x) for x in territories if x['role']=='train'])
    excluded=unary_union([rect(x).buffer(2500) for x in territories if x['role'] in ('validation','challenge')])
    human=json.loads((META/'excluded_human_sites.json').read_text())
    tr=Transformer.from_crs(4326,2056,always_xy=True); points=[]
    for r in records:
        e,n=tr.transform(r['lon'],r['lat']); p=Point(e,n)
        types=sorted(set(int(v.TYP_NR) for _,v in geo.iterrows() if v.geometry.covers(p)))
        assert types==[stl] and train.covers(p) and not excluded.covers(p)
        assert all(p.distance(Point(v['E'],v['N']))>1000 for v in human['sites'])
        assert math.hypot(e-r['E'],n-r['N'])<1e-6
        points.append((e,n))
    return [math.hypot(a[0]-b[0],a[1]-b[1]) for i,a in enumerate(points) for b in points[i+1:]]


def make_plan():
    if (OUT/'plan.json').exists(): raise RuntimeError('Plan already frozen; use --fetch to resume')
    OUT.mkdir(parents=True,exist_ok=True)
    # Outcome-blind engineering pilot across different mapped categories. Two
    # sub-metre Google temporal/provider site plus two same-month Apple temporal sites.
    selections=[('STL35-A2-P2','google_temporal_with_apple'),('STL17-A1-P3','apple_temporal_same_month'),('STL17-A2-P1','apple_temporal_same_month')]
    sites=[];panoramas={};bindings=[]
    for sid,arm in selections:
        row,binding=read_bound(META/'metadata_v2'/f'{sid}.json');bindings.append(binding)
        assert row['status']=='complete'
        if arm=='google_temporal_with_apple':
            pair=min(row['apple_google_pairs'],key=lambda p:(p['distance_m'],p['apple'],p['google']))
            obs=[next(r for r in row['apple'] if r['id']==pair['apple']),next(r for r in row['google'] if r['id']==pair['google'])]
            neighbors,nb=read_bound(META/'google_neighbor_resolution_v1.json');bindings.append(nb)
            neighbor=next(v for v in neighbors['results'] if v['requested_id']=='R6amekOS1QXGyZrjFz6yCQ' and v['status']=='ok')
            extra={**neighbor['record'],'provider':'google'};obs.append(extra)
            values=sorted([obs[1]['capture_date']['value'],extra['capture_date']['value']])
            oy,om=map(int,values[0].split('-'));ny,nm=map(int,values[1].split('-'));assert om==nm
            older_upper=dt.datetime(oy+(om==12),1 if om==12 else om+1,1,tzinfo=dt.timezone.utc)-dt.timedelta(microseconds=1)
            gap=(dt.datetime(ny,nm,1,tzinfo=dt.timezone.utc)-older_upper).total_seconds()/86400;assert gap>=365
            pair={**pair,'google_temporal_a':obs[1]['id'],'google_temporal_b':extra['id'],'same_calendar_month':True,'conservative_google_gap_days':gap,'neighbor_wire':neighbor['wire']}
            row['raw_metadata_bodies']['google_temporal_neighbor']=neighbor['wire']
        else:
            pair=min(row['eligible_apple_repeat_pairs'],key=lambda p:(p['distance_m'],p['a'],p['b']))
            obs=[next(r for r in row['apple'] if r['id']==pair[k]) for k in ('a','b')]
            assert pair['same_calendar_month'] and pair['conservative_min_gap_days']>=365
        distances=verify_positions(obs,int(row['seed']['stl_type']));assert distances and max(distances)<=10
        sites.append({'seed_id':sid,'stl_type':row['seed']['stl_type'],'arm':arm,'pair':pair,'actual_pairwise_distances_m':distances,'raw_metadata_bodies':row['raw_metadata_bodies'],'panorama_keys':[r['provider']+':'+r['id'] for r in obs]})
        for obsrow in obs:
            key=obsrow['provider']+':'+obsrow['id']; rec={'key':key,'provider':obsrow['provider'],'id':obsrow['id'],'metadata':obsrow}
            if rec['provider']=='google':
                sizes=obsrow['metadata']['image_sizes']; z=len(sizes)-1; size=sizes[z]; tile=obsrow['metadata']['tile_size']
                rec.update(zoom=z,width=size['x'],height=size['y'],tile_width=tile['x'],tile_height=tile['y'],asset_count=math.ceil(size['x']/tile['x'])*math.ceil(size['y']/tile['y']))
            else: rec.update(zoom=0,faces=list(range(6)),asset_count=6,dimension_status='native zoom0; dimensions validated from original HEIC header')
            panoramas[key]=rec
    n=sum(x['asset_count'] for x in panoramas.values());assert n<=1000
    source=Path(__file__).read_bytes(); (OUT/'source_frozen.py').write_bytes(source)
    p={'schema':'original_bytes_pilot_v1','frozen_at':now(),'source_sha256':digest(source),'transport_sha256':digest((REPO/'scripts/zug_wsl/acquisition.py').read_bytes()),'metadata_bindings':bindings,'sites':sites,'panoramas':list(panoramas.values()),'forecast_image_requests':n,'limits':{'requests':1000,'response_bytes':2**30,'one_response_bytes':32*2**20,'wall_seconds':900,'min_free_gib':40,'rps':2,'max_attempts_per_request':2,'automatic_retries':False},'selection_scope':'Finite engineering pilot from two metadata-supported categories, not optimal national selection or sufficient scientific validation. No image/embedding outcomes used.','expected_bytes':'Unknown before first original responses; hard1GiB response cap. No precision/resolution reduction to fit caps.','not_done':['no stitching','no recompression','no encoder extraction','no model fitting']}
    save(OUT/'plan.json',p); print(json.dumps({'plan':str(OUT/'plan.json'),'sites':len(sites),'panoramas':len(panoramas),'image_calls':n}))


def fetch():
    plan,binding=read_bound(OUT/'plan.json')
    assert digest(Path(__file__).read_bytes())==plan['source_sha256']
    assert digest((REPO/'scripts/zug_wsl/acquisition.py').read_bytes())==plan['transport_sha256']
    for b in plan['metadata_bindings']:
        assert digest(Path(b['path']).read_bytes())==b['sha256'], 'Bound metadata changed before image fetch'
    for site in plan['sites']:
        for b in site['raw_metadata_bodies'].values():
            if b is not None:
                assert digest(Path(b['path']).read_bytes())==b['sha256'], 'Bound raw metadata changed'
    lock=(OUT/'fetch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(OUT/'request_ledger.sqlite');db.row_factory=sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text);create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    lim=plan['limits']; mod=runtime();session=mod.Session(db,OUT,SimpleNamespace(max_requests=lim['requests'],max_gib=1,response_mib=32,min_free_gib=40,retries=lim['max_attempts_per_request'],rps=lim['rps']))
    session.context='image_original'; started=time.monotonic(); status=[]; stop=None
    def expired(*_): raise TimeoutError('Image pilot wall ceiling')
    signal.signal(signal.SIGALRM,expired);signal.alarm(lim['wall_seconds'])
    from PIL import Image
    from streetlevel import lookaround
    import pillow_heif
    pillow_heif.register_heif_opener(); auth=lookaround.Authenticator()
    # Finish Apple temporal material before the slower Google tiled panoramas.
    ordered=sorted(plan['panoramas'],key=lambda p:(p['provider']!='apple',p['key']))
    try:
        for pano in ordered:
            path=OUT/'panoramas'/f"{pano['provider']}_{pano['id']}.json"
            old=json.loads(path.read_text()) if path.exists() else None
            if old and old.get('complete'):
                for asset in old['assets']:
                    q=Path(asset['path']); assert q.is_file() and digest(q.read_bytes())==asset['sha256']
                status.append(old);continue
            rec={'key':pano['key'],'metadata':pano['metadata'],'expected_assets':pano['asset_count'],'assets':[],'complete':False};save(path,rec)
            session.provider=pano['provider']
            if pano['provider']=='apple': specs=[{'face':f} for f in pano['faces']]
            else: specs=[{'x':x,'y':y} for x in range(math.ceil(pano['width']/pano['tile_width'])) for y in range(math.ceil(pano['height']/pano['tile_height']))]
            for spec in specs:
                if pano['provider']=='apple':
                    pid,build=map(int,pano['id'].split('_')); data=lookaround.get_panorama_face((pid,build),spec['face'],0,auth,session=session)
                else:
                    url='https://streetviewpixels-pa.googleapis.com/v1/tile?'+urlencode({'cb_client':'maps_sv.tactile','panoid':pano['id'],'x':spec['x'],'y':spec['y'],'zoom':pano['zoom']}); data=session.get(url).content
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        width,height=im.size;fmt=im.format;im.verify()
                    assert width>=32 and height>=32
                    if pano['provider']=='google':
                        assert fmt=='JPEG' and width==pano['tile_width'] and height==pano['tile_height']
                    else: assert fmt in ('HEIF','HEIC')
                except Exception:
                    rel=str(Path(session.last_path).relative_to(OUT))
                    bad=db.execute('select key,attempt,provider from requests where path=? order by attempt desc limit 1',(rel,)).fetchone()
                    if bad:
                        response=SimpleNamespace(_zug_request_key=bad['key'],_zug_attempt=bad['attempt'],_zug_provider=bad['provider'])
                        session.invalidate_response(response,'Image body failed frozen format/dimension verification')
                    raise
                asset={**spec,'path':str(session.last_path),'sha256':digest(data),'bytes':len(data),'width':width,'height':height,'format':fmt,'original_response_bytes':True}
                rec['assets'].append(asset);save(path,rec)
                save(OUT/'progress.json',{'at':now(),'elapsed_seconds':time.monotonic()-started,'current':pano['key'],'current_assets':len(rec['assets']),'completed_panoramas':sum(r['complete'] for r in status),'request_count':session.budget_attempts,'charged_bytes':session.budget_bytes,'plan_sha256':binding['sha256']})
            rec['complete']=len(rec['assets'])==rec['expected_assets'];save(path,rec);status.append(rec)
    except Exception as exc:
        stop={'class':type(exc).__name__,'message':str(exc)[:180] if isinstance(exc,(AssertionError,TimeoutError,mod.Stop,mod.Deferred)) else 'See retained provider request status; no credential URL emitted.'}
    finally:
        signal.alarm(0)
        receipt={'finished_at':now(),'wall_seconds':time.monotonic()-started,'plan_sha256':binding['sha256'],'source_sha256':plan['source_sha256'],'complete_panoramas':[r['key'] for r in status if r['complete']],'request_count':session.budget_attempts,'charged_bytes':session.budget_bytes,'stop_reason':stop,'all_planned_complete':len(status)==len(ordered) and stop is None,'originals_retained_once':True}
        save(OUT/'receipt.json',receipt);print(json.dumps(receipt))
    return 0 if stop is None else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',action='store_true');p.add_argument('--fetch',action='store_true');a=p.parse_args()
    if a.plan:make_plan()
    elif a.fetch:raise SystemExit(fetch())
    else:p.error('Choose --plan or --fetch')
