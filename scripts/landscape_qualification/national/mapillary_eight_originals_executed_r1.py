#!/usr/bin/env python3
"""Frozen eight-ID Mapillary original-image extension; no discovery or retries."""
import argparse, hashlib, importlib.util, io, json, math, os, signal, sqlite3, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit, urlencode
from PIL import Image
import numpy as np
ROOT=Path('/home/jubooz/landscape_signatures')
Q=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229')
OUT=Q/'mapillary_images_r1'
FEAS=Q/'other_provider_repeat_feasibility.json'
FLAT=Q/'other_provider_repeat_flat_catalog.jsonl'
TRANS=ROOT/'scripts/zug_wsl/acquisition.py'
RENDER=ROOT/'scripts/landscape_qualification/national/panorama_matched_views.py'
REPROJ=ROOT/'scripts/archive_ingestion/reproject_fix.py'
LIMIT={'requests':24,'response_bytes':128<<20,'single_response_bytes':16<<20,'wall_seconds':480,'rps':2,'min_free_gib':40,'max_attempts_per_request':1}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(t,p)
def load_runtime():
 spec=importlib.util.spec_from_file_location('bounded_mapillary_transport',TRANS);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def token():
 t=os.environ.get('MAPILLARY_TOKEN')
 if not t:
  env=ROOT/'.env'
  if env.exists():
   for line in env.read_text().splitlines():
    if line.startswith('MAPILLARY_TOKEN='):t=line.split('=',1)[1].strip().strip('"').strip("'");break
 if not t:raise RuntimeError('Mapillary credential unavailable')
 return t

def plan():
 assert not (OUT/'plan.json').exists(),'immutable plan exists'
 f=json.loads(FEAS.read_text());rows=[json.loads(l) for l in FLAT.open()]
 wanted=[x for x in f['greedy_capture_disjoint_summary'] if x['provider']=='mapillary'];assert len(wanted)==2
 selected=[]
 for s in wanted:
  r=next(x for x in rows if x['provider']=='mapillary' and x['capture_ids']==s['capture_ids'])
  assert r['ordered_months']==['2017-09','2026-02'] and r['stl_type']==33 and 100<=r['center_distance_m']<=500
  selected.append(r)
 ids=[id for c in selected for id in c['capture_ids']];assert len(ids)==len(set(ids))==8
 captures=[]
 for c in selected:
  for place in (c['place_a'],c['place_b']):
   assert place['offset_m']<=10 and place['stl_type']==33
   for s in place['sources']:
    assert s['is_pano'] and s['eligible_geography'] and s['actual_stl_types']==[33]
    assert s['reserved_distance_m']>=2500 and s['human_site_distance_m']>=1000
    captures.append(s)
 assert len(captures)==8 and {x['provider_id'] for x in captures}==set(ids)
 catalog={'schema':'mapillary_selected_eight_v1','contrasts':selected,'captures':captures,
  'acquisition_dependence':'Two contrasts share 2017 and 2026 route sequences; distinct places, not independent acquisitions.',
  'source_bindings':{str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in (FEAS,FLAT)}}
 save(OUT/'catalog.json',catalog)
 p={'schema':'mapillary_eight_originals_v1','ids':ids,'catalog_sha256':sha(OUT/'catalog.json'),
  'source_sha256':sha(__file__),'transport_sha256':sha(TRANS),'render_sha256':sha(RENDER),'reproject_sha256':sha(REPROJ),
  'limits':LIMIT,'metadata_fields':['id','thumb_original_url','camera_type'],
  'image_rule':'Only exact-ID thumb_original_url; HTTPS provider CDN, no redirects; camera_type spherical, exact 2:1 RGB source >=3328x1664. No 2048 fallback.',
  'render_rule':'Existing RF.equi_to_pers, common 3328x1664 Pillow LANCZOS RGB, 518x518 64 degrees, JPEG q90 subsampling0; phase0 and +45 each 4 views.',
  'qualification':'Metadata-selected STL33 exact ordered months; >=365 day pairs <=10m; two distinct places >=100m; shared route sequence retained.'}
 save(OUT/'plan.json',p)
 save(OUT/'admission.json',{'plan_path':str(OUT/'plan.json'),'plan_sha256':sha(OUT/'plan.json'),'catalog_path':str(OUT/'catalog.json'),
    'catalog_sha256':sha(OUT/'catalog.json'),'command':f'{sys.executable} {__file__} --fetch','limits':LIMIT})
 print(json.dumps({'planned_captures':8,'contrast_count':2,'plan_sha256':sha(OUT/'plan.json')}))

def fetch():
 p=json.loads((OUT/'plan.json').read_text());adm=json.loads((OUT/'admission.json').read_text());assert adm['plan_sha256']==sha(OUT/'plan.json')
 assert p['source_sha256']==sha(__file__) and p['transport_sha256']==sha(TRANS) and p['catalog_sha256']==sha(OUT/'catalog.json')
 assert p['render_sha256']==sha(RENDER) and p['reproject_sha256']==sha(REPROJ)
 catalog=json.loads((OUT/'catalog.json').read_text())
 for path,b in catalog['source_bindings'].items():assert sha(path)==b['sha256']
 import fcntl
 lock=(OUT/'fetch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 db=sqlite3.connect(OUT/'request_ledger.sqlite');db.row_factory=sqlite3.Row
 db.executescript('create table if not exists state(key text primary key,value text);create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
 rt=load_runtime();lim=p['limits'];session=rt.Session(db,OUT,SimpleNamespace(max_requests=lim['requests'],max_gib=lim['response_bytes']/2**30,
  response_mib=lim['single_response_bytes']/2**20,min_free_gib=lim['min_free_gib'],retries=1,rps=lim['rps']))
 session.provider='mapillary';session.context='mapillary_eight_exact_original'
 started=time.monotonic();start_epoch=time.time();db.execute("insert or ignore into state values('first_start_epoch',?)",(str(start_epoch),));db.commit()
 first=float(db.execute("select value from state where key='first_start_epoch'").fetchone()[0]);remaining=lim['wall_seconds']-(time.time()-first)
 if remaining<=0:raise RuntimeError('Wall cap exhausted')
 def alarm(*_):raise TimeoutError('Wall cap')
 signal.signal(signal.SIGALRM,alarm);signal.alarm(max(1,math.ceil(remaining)))
 complete=[];fail=[];stop=None
 try:
  auth=token()
  for s in catalog['captures']:
   pid=s['provider_id'];manifest=OUT/'native'/f'{pid}.json'
   if manifest.exists():
    old=json.loads(manifest.read_text())
    if old.get('status')=='complete' and sha(old['image']['path'])==old['image']['sha256']:
     complete.append(pid);continue
    if old.get('status')=='failed':fail.append({'id':pid,'reason':old.get('reason')});continue
   rec={'id':pid,'status':'pending','source':s};save(manifest,rec)
   try:
    murl='https://graph.mapillary.com/'+pid+'?'+urlencode({'fields':','.join(p['metadata_fields']),'access_token':auth})
    response=session.get(murl);raw=response.content;meta=json.loads(raw)
    assert str(meta.get('id'))==pid,'returned ID mismatch'
    assert str(meta.get('camera_type','')).lower()=='spherical','camera type is not confirmed spherical'
    url=meta.get('thumb_original_url');assert url,'original URL unavailable; 2048 fallback prohibited'
    u=urlsplit(url);host=(u.hostname or '').lower();assert u.scheme=='https' and (host.endswith('.fbcdn.net') or host.endswith('.mapillary.com')),'unexpected original-image host'
    rec['metadata_response']={'path':str(session.last_path),'sha256':sha(session.last_path),'bytes':len(raw),
      'returned_id':pid,'camera_type':meta['camera_type'],'original_url_host':host}
    save(manifest,rec)
    image=session.get(url).content
    with Image.open(io.BytesIO(image)) as im:
     w,h=im.size;fmt=im.format;im.verify()
    assert w>=3328 and h>=1664 and w==2*h,'original source resolution/aspect below full equirect floor'
    rec['image']={'path':str(session.last_path),'sha256':hashlib.sha256(image).hexdigest(),'bytes':len(image),'width':w,'height':h,'format':fmt}
    rec['status']='complete';save(manifest,rec);complete.append(pid)
   except (rt.Stop,rt.Deferred,TimeoutError):raise
   except Exception as ex:
    rec['status']='failed';rec['reason']=f'{type(ex).__name__}: {str(ex)[:120]}'
    save(manifest,rec);fail.append({'id':pid,'reason':rec['reason']})
   save(OUT/'progress.json',{'completed':complete,'failures':fail,'requests':session.budget_attempts,'charged_response_bytes':session.budget_bytes,
    'elapsed_seconds':time.time()-first,'plan_sha256':adm['plan_sha256']})
 except Exception as ex:stop={'class':type(ex).__name__,'reason':str(ex)[:130] if isinstance(ex,(rt.Stop,rt.Deferred,TimeoutError)) else type(ex).__name__}
 finally:
  signal.alarm(0)
  receipt={'schema':'mapillary_eight_fetch_receipt_v1','plan_sha256':adm['plan_sha256'],'complete_ids':complete,'failures':fail,'stop':stop,
   'requests':session.budget_attempts,'charged_response_bytes':session.budget_bytes,'elapsed_since_first_start':time.time()-first,
   'wall_seconds_this_process':time.monotonic()-started,'all_complete':len(complete)==8 and not fail and not stop}
  save(OUT/'fetch_receipt.json',receipt);print(json.dumps(receipt))
 return 0 if receipt['all_complete'] else 2

def render():
 p=json.loads((OUT/'plan.json').read_text());adm=json.loads((OUT/'admission.json').read_text());assert sha(OUT/'plan.json')==adm['plan_sha256']
 assert sha(RENDER)==p['render_sha256'] and sha(REPROJ)==p['reproject_sha256']
 sys.path.insert(0,str(RENDER.parent));import panorama_matched_views as RV
 rows=[];qc=[];status=[]
 for s in json.loads((OUT/'catalog.json').read_text())['captures']:
  pid=s['provider_id'];native=OUT/'native'/f'{pid}.json'
  if not native.exists():status.append({'id':pid,'status':'missing_native'});continue
  rec=json.loads(native.read_text())
  if rec.get('status')!='complete':status.append({'id':pid,'status':rec.get('status')});continue
  asset=rec['image'];data=Path(asset['path']).read_bytes();assert hashlib.sha256(data).hexdigest()==asset['sha256']
  with Image.open(io.BytesIO(data)) as source:equ=source.convert('RGB')
  assert equ.size==(asset['width'],asset['height'])
  if equ.size!=RV.EQUI_SIZE:equ=equ.resize(RV.EQUI_SIZE,Image.Resampling.LANCZOS)
  for phase in (0,45):
   views=[];flags=[]
   for index,base_yaw in enumerate(RV.GOOGLE_YAWS):
    yaw=base_yaw+math.radians(phase);im=RV.RF.equi_to_pers(equ,yaw,64.0)
    assert im.size==(518,518)
    f=RV.RF.crop_qc_flags(np.asarray(im,dtype=np.uint8));flags.append(f)
    path=OUT/'views'/f'{pid}__standard64__phase{phase}_v{index}.jpg';path.parent.mkdir(parents=True,exist_ok=True)
    buf=io.BytesIO();im.save(buf,'JPEG',quality=90,subsampling=0);raw=buf.getvalue();tmp=path.with_suffix('.jpg.tmp');tmp.write_bytes(raw);os.replace(tmp,path)
    v={'index':index,'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'width':518,'height':518,
      'equi_relative_yaw_rad':yaw,'qc_flags':f};views.append(v)
    rows.append({'key':'mapillary:'+pid,'provider':'mapillary','id':pid,'seed_id':s.get('seed_id'),'stl_type':33,
      'capture_month':s['captured_at'][:7],'variant':'standard64','phase_deg':phase,'view_index':index,'fov_deg':64,
      **{k:v[k] for k in ('path','sha256','bytes','width','height')},'source_native_manifest_path':str(native),
      'source_native_manifest_sha256':sha(native)})
   mr={'schema':'mapillary_four_views_v1','key':'mapillary:'+pid,'variant':'standard64','phase_deg':phase,'fov_deg':64,'status':'complete',
    'views':views,'input_manifest':{'path':str(native),'sha256':sha(native)},'source_angular_canvas':list(RV.EQUI_SIZE),
    'renderer_sha256':p['render_sha256'],'reproject_sha256':p['reproject_sha256'],'qc_flags_by_view':flags,
    'any_magenta_glitch':any('magenta_glitch' in f for f in flags)}
   mpath=OUT/'view_manifests'/f'{pid}__standard64__phase{phase}.json';save(mpath,mr)
   for row in rows[-4:]:row['manifest_path']=str(mpath);row['manifest_sha256']=sha(mpath)
   qc.append({'key':'mapillary:'+pid,'variant':'standard64','phase_deg':phase,'qc_flags_by_view':flags,'any_magenta_glitch':mr['any_magenta_glitch']})
  status.append({'id':pid,'status':'rendered'})
 flat=OUT/'views_flat.jsonl';flat.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
 save(OUT/'pixel_qc.json',{'schema':'matched_view_pixel_qc_v1','rule_source':'scripts/archive_ingestion/reproject_fix.py::crop_qc_flags',
  'rows':qc,'counts':{'variant_phase_captures':len(qc),'any_magenta_glitch':sum(x['any_magenta_glitch'] for x in qc)}})
 final={'schema':'mapillary_eight_render_final_v1','plan_sha256':adm['plan_sha256'],'fetch_receipt':str(OUT/'fetch_receipt.json'),
  'status':status,'rendered_captures':sum(x['status']=='rendered' for x in status),'view_rows':len(rows),
  'views_flat_path':str(flat),'views_flat_sha256':sha(flat),'pixel_qc_path':str(OUT/'pixel_qc.json'),
  'contrast_membership':'Use catalog.json contrasts; require all four members rendered per contrast. Shared 2017/2026 acquisition sequences retained.'}
 save(OUT/'final.json',final);print(json.dumps(final))
 return 0 if final['rendered_captures']==8 else 2
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--plan',action='store_true');ap.add_argument('--fetch',action='store_true');ap.add_argument('--render',action='store_true');a=ap.parse_args()
 assert sum([a.plan,a.fetch,a.render])==1
 raise SystemExit(plan() if a.plan else fetch() if a.fetch else render())
