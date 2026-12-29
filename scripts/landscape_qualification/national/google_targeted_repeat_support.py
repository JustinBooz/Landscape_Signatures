#!/usr/bin/env python3
"""Bounded exact-month, second-place Google repeat support; metadata only."""
from __future__ import annotations
import collections,datetime as dt,hashlib,importlib.util,json,math,os,signal,sqlite3,time
from pathlib import Path
from types import SimpleNamespace
from pyproj import Transformer

ROOT=Path('/home/jubooz/landscape_signatures')
BASE=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
QUANTITY=BASE/'apple_google_repeat_harvest_20261229/panorama_quantity_matched_20261229'
CAT=QUANTITY/'selected_metadata.json'
OUT=QUANTITY/'targeted_support'
OTHER=ROOT/'scripts/landscape_qualification/national/other_panorama_sources.py'
ZUG=ROOT/'scripts/zug_wsl/acquisition.py'
CAP_HTTP=300;CAP_BYTES=64<<20;CAP_WALL=480

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
 q.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(q,p)
def load_module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def date(p):
 x=getattr(p,'date',None)
 if x is None:return None
 return f'{x.year:04d}-{x.month:02d}' if hasattr(x,'month') else None
def point(p):return {'id':str(p.id),'lat':float(p.lat),'lon':float(p.lon),'month':date(p)}

def plan(catalog,other):
 gs={x['id']:x['metadata'] for x in catalog['panoramas'] if x['provider']=='google'}
 by=collections.defaultdict(list)
 for g in catalog['pair_groups']['google_primary']:by[g['seed_id']].append(g)
 tr=Transformer.from_crs(4326,2056,always_xy=True);guard=other.geometry_guard()
 sites=[];base_pairs=[]
 for seed in sorted(by):
  groups=by[seed];first=groups[0]['pair_record'];base=gs[first['a_id']]
  anchor={'E':base['E'],'N':base['N'],'stl_type':groups[0]['stl_type']}
  targets=set()
  for g in groups:
   a=g['pair_record']['a_date']['value'][:7];b=g['pair_record']['b_date']['value'][:7]
   targets.add(tuple(sorted((a,b))))
   base_pairs.append({'seed_id':seed,'stl_type':anchor['stl_type'],'months':list(sorted((a,b))),
     'ids':[g['pair_record']['a_id'],g['pair_record']['b_id']],
     'E':g['pair_record']['a_EN'][0],'N':g['pair_record']['a_EN'][1]})
  excluded={x.split(':',1)[1] for g in groups for x in g['members']}
  candidates=[]
  for pid,v in gs.items():
   if pid in excluded:continue
   dist=math.hypot(v['E']-base['E'],v['N']-base['N'])
   if not 100<=dist<=500:continue
   geo=other.classify(v['lon'],v['lat'],anchor,guard)
   if not geo['eligible_geography']:continue
   month=v['capture_date']['value'][:7] if v['capture_date']['value'] else None
   hit=month in {m for pair in targets for m in pair}
   candidates.append({'id':pid,'E':v['E'],'N':v['N'],'lat':v['lat'],'lon':v['lon'],
                      'month':month,'distance_from_primary_m':dist,'metadata':v['metadata'],
                      'ranking':[-int(hit),dist,pid],'source':'selected_catalog'})
  # The full base-neighbor graph contributes locations beyond 100 m, even if
  # their capture month is unknown. It is never truncated to the old <=10 m set.
  for g in groups:
   v=gs[g['pair_record']['a_id']]
   for n in v['metadata'].get('neighbors',[]):
    pid=str(n['id'])
    if pid in excluded or pid in gs:continue
    E,N=tr.transform(n['lon'],n['lat']);dist=math.hypot(E-base['E'],N-base['N'])
    if not 100<=dist<=500:continue
    geo=other.classify(n['lon'],n['lat'],anchor,guard)
    if not geo['eligible_geography']:continue
    candidates.append({'id':pid,'E':E,'N':N,'lat':n['lat'],'lon':n['lon'],
                       'month':None,'distance_from_primary_m':dist,'metadata':None,
                       'ranking':[0,dist,pid],'source':'base_neighbor_reference'})
  chosen=[]
  for c in sorted(candidates,key=lambda x:x['ranking']):
   if all(math.hypot(c['E']-z['E'],c['N']-z['N'])>=100 for z in chosen):
    chosen.append(c)
   if len(chosen)==2:break
  for rank,c in enumerate(chosen,1):
   site={k:v for k,v in c.items() if k not in ('metadata','ranking')}
   site.update(site_id=f'{seed}-S{rank}',seed_id=seed,stl_type=anchor['stl_type'],
               target_month_pairs=[list(x) for x in sorted(targets)],
               primary_base_E=base['E'],primary_base_N=base['N'])
   site['cached_current_metadata']=c['metadata']
   sites.append(site)
 return sites,base_pairs

def main():
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--preflight',action='store_true');args=a.parse_args()
 OUT.mkdir(parents=True,exist_ok=True)
 catalog=json.loads(CAT.read_text());other=load_module(OTHER,'other_panorama_sources_support')
 sites,bases=plan(catalog,other)
 inputs=[CAT,OTHER,ZUG,Path(__file__),other.SEEDS,other.HUMAN,other.TERR,other.SHAPE,
         other.SHAPE.with_suffix('.shx'),other.SHAPE.with_suffix('.dbf'),other.SHAPE.with_suffix('.prj')]
 bindings={str(p):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in inputs}
 budget={'http_calls':CAP_HTTP,'charged_response_bytes':CAP_BYTES,'per_response_bytes':4<<20,
         'wall_seconds':CAP_WALL,'rps':2,'image_calls':0,'max_locations_per_primary_seed':2,
         'same_place_max_m':10,'second_place_min_m':100,'second_place_max_m':500,
         'candidate_month_rule':'identical ordered YYYY-MM pair; primary >=365d remains separate'}
 freeze={'schema':'google_targeted_support_freeze_v1','bindings':bindings,'budget':budget,
         'sites':sites,'base_pairs':bases}
 frozen=OUT/'source_freeze.json'
 if frozen.exists() and json.loads(frozen.read_text())!=freeze:raise RuntimeError('Source/input freeze changed')
 if not frozen.exists():dump(frozen,freeze)
 if args.preflight:
  print(json.dumps({'sites':len(sites),'seeds':len({x['seed_id'] for x in sites}),
                    'source_sha256':bindings[str(Path(__file__))]['sha256']}));return
 import fcntl
 lock=(OUT/'process.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 runtime=load_module(ZUG,'zug_support_runtime')
 db=sqlite3.connect(OUT/'request_ledger.sqlite');db.row_factory=sqlite3.Row
 db.executescript('create table if not exists state(key text primary key,value text);'
  'create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
 session=runtime.Session(db,OUT,SimpleNamespace(max_requests=CAP_HTTP,max_gib=CAP_BYTES/(1<<30),
  response_mib=4,min_free_gib=40,retries=1,rps=2));session.provider='google';session.context='targeted_support_metadata'
 from streetlevel import streetview
 tr=Transformer.from_crs(4326,2056,always_xy=True);guard=other.geometry_guard()
 start=time.monotonic()
 def alarm(*_):raise TimeoutError('wall cap')
 signal.signal(signal.SIGALRM,alarm);signal.alarm(CAP_WALL)
 states={}
 for site in sites:
  p=OUT/'sites'/f"{site['site_id']}.json"
  if p.exists():states[site['site_id']]=json.loads(p.read_text());continue
  state={'site_id':site['site_id'],'site':{k:v for k,v in site.items() if k!='cached_current_metadata'},
         'observations':[],'pending_ids':[],'queried_ids':[],'errors':[],'wire':[],'status':'pending'}
  cached=site['cached_current_metadata']
  if cached:
   state['observations'].append({'id':site['id'],'lat':site['lat'],'lon':site['lon'],
    'month':site['month'],'E':site['E'],'N':site['N'],'source':'selected_catalog'})
   refs=cached.get('neighbors',[])+cached.get('historical',[])
   for r in refs:
    E,N=tr.transform(r['lon'],r['lat'])
    if math.hypot(E-site['E'],N-site['N'])<=10:state['pending_ids'].append(str(r['id']))
  else:state['pending_ids']=[site['id']]
  state['pending_ids']=list(dict.fromkeys(state['pending_ids']))
  dump(p,state);states[site['site_id']]=state
 def qualified(s):
  obs=s['observations'];matches=[]
  for i,a in enumerate(obs):
   for b in obs[i+1:]:
    if not a['month'] or not b['month'] or a['month']==b['month']:continue
    target=sorted((a['month'],b['month']))
    if target not in s['site']['target_month_pairs']:continue
    distance=math.hypot(a['E']-b['E'],a['N']-b['N'])
    if distance<=10:matches.append({'ordered_months':target,'ids':[a['id'],b['id']],
                                   'within_site_offset_m':distance})
  return matches
 stopped=None
 try:
  for round_index in range(24):
   active=False
   for site in sites:
    s=states[site['site_id']];p=OUT/'sites'/f"{site['site_id']}.json"
    s['matches']=qualified(s)
    if s['matches'] or not s['pending_ids'] or len(s['queried_ids'])>=24:continue
    active=True;pid=s['pending_ids'].pop(0)
    if pid in s['queried_ids'] or any(x['id']==pid for x in s['observations']):continue
    try:
     pano=streetview.find_panorama_by_id(pid,session=session)
     s['queried_ids'].append(pid)
     if pano is None:raise ValueError('no panorama by ID')
     rec=point(pano);E,N=tr.transform(rec['lon'],rec['lat']);rec.update(E=E,N=N)
     geo=other.classify(rec['lon'],rec['lat'],{'E':site['E'],'N':site['N'],'stl_type':site['stl_type']},guard)
     dist=math.hypot(E-site['E'],N-site['N'])
     rec['position_checks']=geo;rec['within_site_offset_m']=dist
     rec['official']=not streetview.is_third_party_panoid(pid)
     rec['source']='live_by_id';rec['wire_path']=str(session.last_path)
     if dist<=10 and geo['eligible_geography'] and rec['official']:
      s['observations'].append(rec)
      for v in list(getattr(pano,'neighbors',[]) or [])+list(getattr(pano,'historical',[]) or []):
       ve,vn=tr.transform(v.lon,v.lat)
       if math.hypot(ve-site['E'],vn-site['N'])<=10 and str(v.id) not in s['queried_ids']:
        s['pending_ids'].append(str(v.id))
     s['wire'].append({'id':pid,'path':str(session.last_path),'sha256':digest(session.last_path)})
    except Exception as ex:
     s['errors'].append({'id':pid,'error_class':type(ex).__name__})
     if isinstance(ex,(runtime.Stop,runtime.Deferred)):
      stopped=type(ex).__name__;dump(p,s);raise
    s['pending_ids']=list(dict.fromkeys(s['pending_ids']))
    s['matches']=qualified(s);s['status']='matched' if s['matches'] else 'searching'
    dump(p,s)
    q,b=db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
    dump(OUT/'progress.json',{'sites':len(sites),'round':round_index,'matched_sites':sum(bool(x.get('matches')) for x in states.values()),
      'http_attempts':q,'charged_response_bytes':b,'elapsed_seconds':time.monotonic()-start})
   if not active:break
 except (TimeoutError,runtime.Stop,runtime.Deferred) as ex:stopped=type(ex).__name__
 finally:
  signal.alarm(0)
  for s in states.values():s['matches']=qualified(s)
  q,b=db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
  edges=[]
  for s in states.values():
   for match in s['matches']:
    for base in bases:
     if base['stl_type']==s['site']['stl_type'] and base['months']==match['ordered_months']:
      dist=math.hypot(base['E']-s['site']['E'],base['N']-s['site']['N'])
      if 100<=dist<=500:edges.append({'primary_seed':base['seed_id'],'second_site':s['site_id'],
       'months':match['ordered_months'],'primary_ids':base['ids'],'second_ids':match['ids'],
       'place_separation_m':dist,'within_second_site_offset_m':match['within_site_offset_m']})
  dump(OUT/'final.json',{'schema':'google_targeted_repeat_support_v1','status':'partial' if stopped else 'complete_search',
   'stop_reason':stopped,'planned_sites':len(sites),'matched_sites':sum(bool(s['matches']) for s in states.values()),
   'new_edges':edges,'new_capture_ids':sorted({pid for e in edges for pid in e['second_ids']}),
   'http_attempts':q,'charged_response_bytes':b,'elapsed_seconds':time.monotonic()-start,
   'source_freeze':str(frozen),'limits':budget,
   'interpretation':'Candidate exact ordered YYYY-MM matched second places only; independent-scene and visual checks remain separate.'})

if __name__=='__main__':main()
