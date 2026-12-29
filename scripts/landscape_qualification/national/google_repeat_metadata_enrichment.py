#!/usr/bin/env python3
"""Reproduce bounded Google nearby-ID metadata enrichment and candidate derivation.

This is a faithful reconstruction of the inline Python used for the existing
114-ID enrichment and compact candidate receipts; it was added after that run.
Default mode is offline and does not overwrite the original receipt files.
Network mode requires an explicit flag and uses the existing gated Session.
"""
from __future__ import annotations
import argparse, datetime as dt, hashlib, importlib.util, json, math, sqlite3, time
from pathlib import Path
from pyproj import Transformer
from scipy.spatial import cKDTree

REPO=Path(__file__).resolve().parents[3]
OUT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229')
DEC=json.JSONDecoder()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def extract_value(raw,key,kind):
    i=raw.find('"'+key+'":')
    if i<0:return [] if kind=='array' else None
    j=raw.find('[' if kind=='array' else '{',i)
    return DEC.raw_decode(raw,j)[0]

def interval(q):
    q=q or {};v=q.get('value');p=q.get('precision')
    if not v:return None
    try:
        if p=='month':
            y,m=map(int,v[:7].split('-'));lo=dt.datetime(y,m,1,tzinfo=dt.timezone.utc)
            yy,mm=(y+1,1) if m==12 else (y,m+1)
            hi=dt.datetime(yy,mm,1,tzinfo=dt.timezone.utc)-dt.timedelta(microseconds=1)
            return lo,hi,(y,m)
        if p=='day':
            lo=dt.datetime.combine(dt.date.fromisoformat(v[:10]),dt.time.min,dt.timezone.utc)
            return lo,lo+dt.timedelta(days=1)-dt.timedelta(microseconds=1),(lo.year,lo.month)
        z=dt.datetime.fromisoformat(v.replace('Z','+00:00'))
        if z.tzinfo is None:z=z.replace(tzinfo=dt.timezone.utc)
        return z,z,(z.year,z.month)
    except Exception:return None

def date_gap(a,b):
    x,y=interval(a),interval(b)
    if not x or not y:return None,False,None
    old,new=(x,y) if x[0]<=y[0] else (y,x)
    return (new[0]-old[1]).total_seconds()/86400,x[2][1]==y[2][1],abs((x[2][0]-y[2][0])*12+x[2][1]-y[2][1])

def resolve_neighbors():
    """Query each deduplicated Google ID listed within 10m; not run by default."""
    from streetlevel import streetview
    from apple_google_repeat_harvest import load_geo, google_record_safe, position_check, date_record
    spec=importlib.util.spec_from_file_location('zug_acquisition',REPO/'scripts/zug_wsl/acquisition.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    db=sqlite3.connect(OUT/'request_ledger.sqlite');db.row_factory=sqlite3.Row
    args=type('Budget',(),dict(max_requests=600,max_gib=.5,response_mib=16,min_free_gib=40,retries=1,rps=2.0))()
    session=mod.Session(db,OUT,args)
    tr=Transformer.from_crs(4326,2056,always_xy=True);geo=load_geo()
    wanted={};existing=set()
    for fp in sorted((OUT/'metadata_v2').glob('*.json')):
        raw=fp.read_text();row=extract_value(raw,'seed','object'); gs=extract_value(raw,'google','array')
        for g in gs:
            existing.add(g['id']);m=g.get('metadata',{})
            for family in ('neighbors','links','historical'):
                for ref in m.get(family,[]) or []:
                    if not isinstance(ref,dict) or ref.get('id') is None or ref.get('lat') is None or ref.get('lon') is None:continue
                    e,n=tr.transform(float(ref['lon']),float(ref['lat']));d=math.hypot(e-g['E'],n-g['N'])
                    if d<=10 and str(ref['id']) not in existing:
                        wanted.setdefault(str(ref['id']),[]).append({'seed_id':row['seed']['seed_id'],'stl_type':row['seed']['stl_type'],
                            'parent_id':g['id'],'parent_E':g['E'],'parent_N':g['N'],'listed_distance_m':d,'source_family':family})
        del raw
    wanted={k:v for k,v in wanted.items() if k not in existing}
    candidates=sorted(wanted.items(),key=lambda kv:(min(c['listed_distance_m'] for c in kv[1]),kv[0]))
    candidates=candidates[:max(0,600-db.execute('select count(*) from requests').fetchone()[0])]
    results=[];started=time.monotonic()
    for pid,contexts in candidates:
        session.context='metadata';session.provider='google'
        try:
            p=streetview.find_panorama_by_id(pid,download_depth=False,locale='en',session=session)
            wire=None if session.last_path is None else {'path':str(session.last_path),'sha256':sha(session.last_path),'bytes':Path(session.last_path).stat().st_size}
            if p is None:rec=None
            else:
                e,n=tr.transform(float(p.lon),float(p.lat));stl=int(contexts[0]['stl_type'])
                rec={'id':str(p.id),'lat':float(p.lat),'lon':float(p.lon),'E':float(e),'N':float(n),
                     'capture_date':date_record(getattr(p,'date',None)),
                     'heading_radians':None if getattr(p,'heading',None) is None else float(p.heading),
                     'source':getattr(p,'source',None),'position_checks':position_check(p.lon,p.lat,stl,tr,*geo[:4]),
                     'metadata':google_record_safe(p),'historical_count':len(getattr(p,'historical',None) or [])}
            results.append({'requested_id':pid,'contexts':contexts,'status':'not_found' if p is None else 'ok','record':rec,'wire':wire})
        except Exception as ex:results.append({'requested_id':pid,'contexts':contexts,'status':'failed','error':type(ex).__name__+': '+str(ex)[:200]})
    dest=OUT/'google_neighbor_resolution_reproduced_v1.json'
    doc={'schema':'google_neighbor_resolution_v1','reconstruction':'faithful source reconstruction added after original inline run; do not overwrite original receipt',
         'seed_sha256':sha(OUT/'seeds.json'),'candidate_ids':len(candidates),'unique_ids_considered':len(wanted),
         'elapsed_seconds':time.monotonic()-started,'requests_total':db.execute('select count(*) from requests').fetchone()[0],
         'charged_response_bytes_total':db.execute('select coalesce(sum(charged_bytes),0) from requests').fetchone()[0],'results':results}
    dest.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');return dest

def derive_google_pairs(resolution_path, output_path):
    from apple_google_repeat_harvest import load_geo,position_check
    geo=load_geo();tr=Transformer.from_crs(4326,2056,always_xy=True);byseed={}
    for fp in sorted((OUT/'metadata_v2').glob('*.json')):
        raw=fp.read_text();row=extract_value(raw,'seed','object');gs=extract_value(raw,'google','array');sid=row['seed']['seed_id']
        ent=byseed.setdefault(sid,{'seed':row['seed'],'path':str(fp),'obs':[]})
        ent['obs'].extend(g for g in gs if g.get('position_checks',{}).get('eligible_position'))
        del raw
    res=json.loads(Path(resolution_path).read_text())
    for r in res['results']:
        if r.get('status')!='ok':continue
        for ctx in r['contexts']:
            ent=byseed.get(ctx['seed_id']);g=r['record']
            if ent is None:continue
            pc=position_check(g['lon'],g['lat'],int(ent['seed']['stl_type']),tr,*geo[:4])
            if pc['eligible_position'] and not any(x['id']==g['id'] for x in ent['obs']):ent['obs'].append({**g,'position_checks':pc})
    primary=[];other=[];pair_seen=set();site_support=[]
    for sid,ent in byseed.items():
        obs=ent['obs'];found=0
        if len(obs)>1:
            for i,j in cKDTree([(x['E'],x['N']) for x in obs]).query_pairs(10.0):
                a,b=obs[i],obs[j];days,same,months=date_gap(a.get('capture_date'),b.get('capture_date'))
                if days is None:continue
                found+=1;key=tuple(sorted((a['id'],b['id'])))
                if key in pair_seen:continue
                pair_seen.add(key);item={'seed_id':sid,'stl_type':ent['seed']['stl_type'],'input_metadata_row':ent['path'],
                    'a_id':a['id'],'b_id':b['id'],'a_date':a.get('capture_date'),'b_date':b.get('capture_date'),
                    'distance_m':math.hypot(a['E']-b['E'],a['N']-b['N']),'conservative_min_gap_days':days,
                    'nominal_months_apart':months,'same_calendar_month':same,'a_EN':[a['E'],a['N']],'b_EN':[b['E'],b['N']]}
                if days>=365 and same:primary.append(item)
                elif days>=365:other.append(item)
        if found:site_support.append({'seed_id':sid,'stl_type':ent['seed']['stl_type'],'google_observation_count':len(obs),'close_pair_count':found})
    primary.sort(key=lambda x:(x['distance_m'],x['seed_id']));other.sort(key=lambda x:(x['distance_m'],x['seed_id']))
    doc={'schema':'resolved_google_repeat_candidates_v1','method':'per-seed cKDTree query_pairs(10m); no dense matrix/unrestricted pair enumeration',
         'neighbor_resolution_receipt':str(resolution_path),'seed_count':len(byseed),'seed_sites_with_google_close_pairs':len(site_support),
         'qualifying_same_month_365d_pairs':len(primary),'qualifying_other_month_365d_pairs':len(other),
         'primary_pairs':primary,'other_month_pairs':other,'site_pair_support':site_support}
    Path(output_path).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');return doc

def derive_within_type_contrasts(resolved_path, output_path):
    """Match repeat-supported harvested sites 100–500 m apart, without new search."""
    d=json.loads(Path(resolved_path).read_text())
    primary=d['primary_pairs']; other=d['other_month_pairs']
    bases={}
    for q in primary:
        bases.setdefault(q['seed_id'],q)
    allpairs=[('same_month_365d',q) for q in primary]+[('other_month_365d',q) for q in other]
    chosen=[];unsupported=[]
    for sid,base in sorted(bases.items()):
        bx=(base['a_EN'][0]+base['b_EN'][0])/2; by=(base['a_EN'][1]+base['b_EN'][1])/2
        options=[]
        for arm,q in allpairs:
            if q['seed_id']==sid or q['stl_type']!=base['stl_type']:continue
            if {q['a_id'],q['b_id']} & {base['a_id'],base['b_id']}:continue
            qx=(q['a_EN'][0]+q['b_EN'][0])/2; qy=(q['a_EN'][1]+q['b_EN'][1])/2
            dist=math.hypot(qx-bx,qy-by)
            if 100.0<=dist<=500.0:
                options.append((0 if arm=='same_month_365d' else 1,dist,q['seed_id'],arm,q))
        if not options:
            unsupported.append({'base_seed_id':sid,'stl_type':base['stl_type'],'reason':'no distinct same-type repeat-supported harvested site 100–500 m away with disjoint Google IDs'})
            continue
        _,dist,other_sid,arm,q=min(options,key=lambda x:(x[0],x[1],x[2]))
        chosen.append({'base_seed_id':sid,'secondary_seed_id':other_sid,'stl_type':base['stl_type'],
            'base_pair_arm':'same_month_365d','secondary_pair_arm':arm,'site_distance_m':dist,
            'base_google_ids':[base['a_id'],base['b_id']],'secondary_google_ids':[q['a_id'],q['b_id']],
            'base_pair':base,'secondary_pair':q})
    doc={'schema':'within_type_repeat_supported_place_contrasts_v1',
         'source_resolution':str(resolved_path),
         'method':'only already-harvested seeds with resolved, eligible Google repeat pairs; pair midpoints compared; 100–500m; IDs disjoint; same-month arm preferred; no geographic all-pairs matrix and no new HTTP',
         'base_primary_seed_count':len(bases),'supported_base_count':len(chosen),'unsupported_base_count':len(unsupported),
         'contrasts':chosen,'unsupported':unsupported}
    Path(output_path).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');return doc

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['derive','resolve','contrasts'],default='derive')
    ap.add_argument('--allow-network',action='store_true')
    ap.add_argument('--resolution',type=Path,default=OUT/'google_neighbor_resolution_v1.json')
    ap.add_argument('--output',type=Path,default=OUT/'resolved_google_repeat_candidates_reproduced_v1.json')
    a=ap.parse_args()
    if a.mode=='resolve':
        if not a.allow_network:raise SystemExit('network mode requires --allow-network and a fresh root budget admission')
        dest=resolve_neighbors();print(dest);return
    if a.mode=='contrasts':
        dest=a.output if a.output!=OUT/'resolved_google_repeat_candidates_reproduced_v1.json' else OUT/'within_type_repeat_supported_place_contrasts_v1.json'
        doc=derive_within_type_contrasts(a.resolution,dest);print(json.dumps({'output':str(dest),'supported':doc['supported_base_count'],'unsupported':doc['unsupported_base_count']}));return
    doc=derive_google_pairs(a.resolution,a.output);print(json.dumps({'output':str(a.output),'primary':len(doc['primary_pairs']),'other_month':len(doc['other_month_pairs'])}))

if __name__=='__main__':main()
