#!/usr/bin/env python3
"""Bounded metadata-only probe of Streetlevel's Google photometa endpoints.

The older GeoPhotoService.SingleImageSearch route is decommissioned. This
probe uses the library's documented coverage-tile route and fetches metadata
for the single nearest official pano ID per seed, which includes its history.
It never requests imagery.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, sqlite3, sys, time
from pathlib import Path
from types import SimpleNamespace

REPO=Path(__file__).resolve().parents[3]
OUT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229')
SEEDS=OUT/'seeds.json'

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def resolve_neighbors():
    from streetlevel import streetview
    from pyproj import Transformer
    from apple_google_repeat_harvest import date_record, load_geo, google_record_safe
    spec=importlib.util.spec_from_file_location('zug_acquisition',REPO/'scripts/zug_wsl/acquisition.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    db=sqlite3.connect(OUT/'request_ledger.sqlite'); db.row_factory=sqlite3.Row
    args=SimpleNamespace(max_requests=600,max_gib=.5,response_mib=16,min_free_gib=40,retries=1,rps=2.0)
    session=mod.Session(db,OUT,args)
    geos=load_geo(); from apple_google_repeat_harvest import GEO_CACHE
    GEO_CACHE=geos[:4]
    tr=Transformer.from_crs('EPSG:4326','EPSG:2056',always_xy=True)
    seed_by={x['seed_id']:x for x in json.loads(SEEDS.read_text())['seeds']}
    wanted={}; existing_ids=set(); contexts=[]
    for path in sorted((OUT/'metadata_v2').glob('*.json')):
        row=json.loads(path.read_text()); seed=row['seed'];
        for g in row.get('google',[]):
            existing_ids.add(g['id']); ge,gn=g['E'],g['N']
            m=g.get('metadata',{})
            for family in ('neighbors','links','historical'):
                for ref in m.get(family,[]) or []:
                    if not isinstance(ref,dict) or ref.get('id') is None or ref.get('lat') is None or ref.get('lon') is None: continue
                    e,n=tr.transform(float(ref['lon']),float(ref['lat'])); d=math.hypot(e-ge,n-gn)
                    if d<=10 and str(ref['id']) not in existing_ids:
                        wanted.setdefault(str(ref['id']),[]).append({'seed_id':seed['seed_id'],'stl_type':seed['stl_type'],
                            'parent_id':g['id'],'parent_E':ge,'parent_N':gn,'listed_distance_m':d,'source_family':family})
    wanted={pid:ctx for pid,ctx in wanted.items() if pid not in existing_ids}
    candidates=sorted(wanted.items(),key=lambda kv:(min(x['listed_distance_m'] for x in kv[1]),kv[0]))
    candidates=candidates[:max(0,600-db.execute('select count(*) from requests').fetchone()[0])]
    started=time.monotonic(); results=[]
    for pid,ctx in candidates:
        session.context='metadata'; session.provider='google'
        try:
            p=streetview.find_panorama_by_id(pid,download_depth=False,locale='en',session=session)
            wire=None if session.last_path is None else {'path':str(session.last_path),'sha256':sha256(session.last_path),'bytes':Path(session.last_path).stat().st_size}
            if p is None: record=None
            else:
                e,n=tr.transform(float(p.lon),float(p.lat)); stl=int(ctx[0]['stl_type'])
                record={'id':str(p.id),'lat':float(p.lat),'lon':float(p.lon),'E':float(e),'N':float(n),
                        'capture_date':date_record(getattr(p,'date',None)),
                        'heading_radians':None if getattr(p,'heading',None) is None else float(p.heading),
                        'source':getattr(p,'source',None),'position_checks':__import__('apple_google_repeat_harvest').position_check(p.lon,p.lat,stl,tr,*GEO_CACHE),
                        'metadata':google_record_safe(p),'historical_count':len(getattr(p,'historical',None) or [])}
            results.append({'requested_id':pid,'contexts':ctx,'status':'not_found' if p is None else 'ok',
                            'record':record,'wire':wire})
        except Exception as ex: results.append({'requested_id':pid,'contexts':ctx,'status':'failed','error':type(ex).__name__+': '+str(ex)[:200]})
    receipt={'schema':'google_neighbor_resolution_v1','started_monotonic':started,'elapsed_seconds':time.monotonic()-started,
             'seed_file':str(SEEDS),'seed_sha256':sha256(SEEDS),'metadata_receipt_sha256':sha256(OUT/'metadata_receipt_v2.json'),
             'candidate_ids':len(candidates),'unique_neighbor_ids_within10m':len(wanted),
             'requests_total':db.execute('select count(*) from requests').fetchone()[0],
             'charged_response_bytes_total':db.execute('select coalesce(sum(charged_bytes),0) from requests').fetchone()[0],
             'results':results}
    out=OUT/'google_neighbor_resolution_v1.json'
    out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(out),'elapsed_seconds':receipt['elapsed_seconds'],
                      'candidate_ids':receipt['candidate_ids'],'requests_total':receipt['requests_total'],
                      'charged_response_bytes_total':receipt['charged_response_bytes_total'],
                      'resolved':sum(x['status']=='ok' for x in results),'not_found':sum(x['status']=='not_found' for x in results),
                      'failed':sum(x['status']=='failed' for x in results)},indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resolve-neighbors',action='store_true');a=ap.parse_args()
    if a.resolve_neighbors: return resolve_neighbors()
    print('Use --resolve-neighbors to resolve exact Google IDs listed within 10 m in the saved metadata.')

if __name__=='__main__': main()
