#!/usr/bin/env python3
"""One targeted correction: archived equirectangular metadata, first image request only."""
import hashlib,importlib.util,io,json,math,os,signal,sqlite3,sys,time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from PIL import Image
Q=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229')
R1=Q/'mapillary_images_r1';OUT=Q/'mapillary_images_r2'
TRANS=Path('/home/jubooz/landscape_signatures/scripts/zug_wsl/acquisition.py')
IDS=['825053591435408','478443813391419','294781188761407','163617185670313']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(t,p)
def mod():
 sp=importlib.util.spec_from_file_location('mapillary_corrected_transport',TRANS);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def prepare():
 assert not (OUT/'correction_plan.json').exists()
 for name in ('catalog.json','plan.json'):(OUT/name).write_bytes((R1/name).read_bytes())
 for p in json.loads((R1/'catalog.json').read_text())['captures']:
  if p['provider_id'] not in IDS:
   src=R1/'native'/f"{p['provider_id']}.json";x=json.loads(src.read_text());assert x['status']=='complete' and sha(x['image']['path'])==x['image']['sha256']
   dest=OUT/'native'/src.name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(src.read_bytes())
 db=sqlite3.connect(R1/'request_ledger.sqlite');db.row_factory=sqlite3.Row
 meta=[]
 for pid in IDS:
  rr=db.execute('select path,sha256,charged_bytes,status from requests where url like ? and status=200',('%graph.mapillary.com/'+pid+'?%',)).fetchall()
  assert len(rr)==1,(pid,len(rr));r=rr[0];path=R1/r['path'];assert sha(path)==r['sha256']
  m=json.loads(path.read_text());assert str(m.get('id'))==pid and m.get('camera_type')=='equirectangular' and m.get('thumb_original_url')
  u=urlsplit(m['thumb_original_url']);host=(u.hostname or '').lower();assert u.scheme=='https' and (host.endswith('.fbcdn.net') or host.endswith('.mapillary.com'))
  meta.append({'id':pid,'path':str(path),'sha256':r['sha256'],'bytes':r['charged_bytes'],'camera_type':m['camera_type'],'image_host':host})
 first=float(sqlite3.connect(R1/'request_ledger.sqlite').execute("select value from state where key='first_start_epoch'").fetchone()[0])
 r1receipt=json.loads((R1/'fetch_receipt.json').read_text());assert r1receipt['requests']==12 and r1receipt['charged_response_bytes']==5156163
 plan={'schema':'mapillary_equirectangular_one_correction_v1','ids':IDS,'r1_plan_sha256':sha(R1/'plan.json'),
  'r1_receipt_sha256':sha(R1/'fetch_receipt.json'),'r1_source_sha256':sha(R1/'acquire.py'),'r2_source_sha256':sha(__file__),
  'transport_sha256':sha(TRANS),'catalog_sha256':sha(OUT/'catalog.json'),'saved_metadata':meta,'first_start_epoch':first,
  'global_limits':{'requests':24,'response_bytes':128<<20,'single_response_bytes':16<<20,'wall_seconds':480,'rps':2,'min_free_gib':40},
  'already_used':{'requests':12,'charged_response_bytes':5156163},
  'remaining':{'requests':12,'response_bytes':(128<<20)-5156163},
  'correction':'Graph camera_type=equirectangular denotes the full-sphere equirect projection; accept this established type. Actual returned image must still be 2:1 and >=3328x1664. Metadata is replayed from original raw responses; no new metadata requests or retry.'}
 save(OUT/'correction_plan.json',plan)
 save(OUT/'admission.json',{'plan_path':str(OUT/'plan.json'),'plan_sha256':sha(OUT/'plan.json'),'catalog_sha256':sha(OUT/'catalog.json'),
  'correction_plan_path':str(OUT/'correction_plan.json'),'correction_plan_sha256':sha(OUT/'correction_plan.json'),
  'command':f'{sys.executable} {__file__} --fetch','global_limits':plan['global_limits']})
 print(json.dumps({'ids':IDS,'correction_plan_sha256':sha(OUT/'correction_plan.json'),'remaining_requests':12}))
def fetch():
 import fcntl
 plan=json.loads((OUT/'correction_plan.json').read_text());adm=json.loads((OUT/'admission.json').read_text())
 assert sha(OUT/'correction_plan.json')==adm['correction_plan_sha256'] and sha(__file__)==plan['r2_source_sha256']
 for k,p in [('r1_plan_sha256',R1/'plan.json'),('r1_receipt_sha256',R1/'fetch_receipt.json'),('r1_source_sha256',R1/'acquire.py'),('transport_sha256',TRANS),('catalog_sha256',OUT/'catalog.json')]:assert sha(p)==plan[k]
 lock=(OUT/'fetch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 db=sqlite3.connect(OUT/'request_ledger.sqlite');db.row_factory=sqlite3.Row
 db.executescript('create table if not exists state(key text primary key,value text);create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
 rt=mod();lim=plan['global_limits'];session=rt.Session(db,OUT,SimpleNamespace(max_requests=plan['remaining']['requests'],
  max_gib=plan['remaining']['response_bytes']/2**30,response_mib=16,min_free_gib=40,retries=1,rps=2))
 session.provider='mapillary';session.context='mapillary_equirectangular_exact_original_correction'
 first=plan['first_start_epoch'];remaining=lim['wall_seconds']-(time.time()-first)
 if remaining<=0:raise RuntimeError('Original 8-minute wall ceiling exhausted')
 def alarm(*_):raise TimeoutError('Original wall ceiling')
 signal.signal(signal.SIGALRM,alarm);signal.alarm(max(1,math.ceil(remaining)))
 complete=[];failed=[];stop=None;started=time.monotonic()
 try:
  for meta in plan['saved_metadata']:
   pid=meta['id'];manifest=OUT/'native'/f'{pid}.json';assert sha(meta['path'])==meta['sha256']
   m=json.loads(Path(meta['path']).read_text());assert str(m['id'])==pid and m['camera_type']=='equirectangular'
   url=m['thumb_original_url'];u=urlsplit(url);host=(u.hostname or '').lower();assert u.scheme=='https' and host==meta['image_host']
   rec={'id':pid,'status':'pending','metadata_response':{'path':meta['path'],'sha256':meta['sha256'],'camera_type':m['camera_type']}}
   save(manifest,rec)
   try:
    raw=session.get(url).content
    with Image.open(io.BytesIO(raw)) as im:
     w,h=im.size;fmt=im.format;im.verify()
    assert w>=3328 and h>=1664 and w==2*h,'actual source below true equirectangular 3328x1664 floor'
    rec['image']={'path':str(session.last_path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'width':w,'height':h,'format':fmt}
    rec['status']='complete';save(manifest,rec);complete.append(pid)
   except (rt.Stop,rt.Deferred,TimeoutError):raise
   except Exception as ex:
    rec['status']='failed';rec['reason']=f'{type(ex).__name__}: {str(ex)[:120]}'
    save(manifest,rec);failed.append({'id':pid,'reason':rec['reason']})
   save(OUT/'progress.json',{'complete_ids':complete,'failures':failed,'r2_requests':session.budget_attempts,
    'r2_charged_response_bytes':session.budget_bytes,'global_requests':12+session.budget_attempts,
    'global_charged_response_bytes':5156163+session.budget_bytes,'global_elapsed_seconds':time.time()-first})
 except Exception as ex:stop={'class':type(ex).__name__,'reason':str(ex)[:120] if isinstance(ex,(rt.Stop,rt.Deferred,TimeoutError)) else type(ex).__name__}
 finally:
  signal.alarm(0)
  rec={'schema':'mapillary_equirectangular_correction_receipt_v1','complete_ids':complete,'failures':failed,'stop':stop,
   'r2_requests':session.budget_attempts,'r2_charged_response_bytes':session.budget_bytes,
   'global_requests':12+session.budget_attempts,'global_charged_response_bytes':5156163+session.budget_bytes,
   'global_elapsed_seconds':time.time()-first,'wall_seconds_this_process':time.monotonic()-started,
   'all_eight_native_complete':len(complete)==4 and not failed and not stop}
  save(OUT/'fetch_receipt.json',rec);print(json.dumps(rec))
 return 0 if rec['all_eight_native_complete'] else 2
if __name__=='__main__':
 assert len(sys.argv)==2 and sys.argv[1] in ('--plan','--fetch')
 raise SystemExit(prepare() if sys.argv[1]=='--plan' else fetch())
