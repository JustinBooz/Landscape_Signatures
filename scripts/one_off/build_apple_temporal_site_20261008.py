#!/usr/bin/env python3
"""Resumable, CPU-only source-photo browser for all 271 exact corpus-linked locations."""
import argparse, concurrent.futures as cf, hashlib, json, math, shutil, threading, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
from PIL import Image
import pillow_heif
from streetlevel import lookaround

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1'
OUT=ROOT/'outputs/human_study_20261001/apple_temporal_site_20261008'
WEB=OUT/'public'
CODE=ROOT/'study_sites/apple_temporal_271'
LOCAL=threading.local()

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def plain(v):
 if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
 if isinstance(v,(list,tuple,np.ndarray)):return [plain(x) for x in v]
 if isinstance(v,np.generic):return plain(v.item())
 if isinstance(v,float) and not math.isfinite(v):return None
 return v

def dump(p,v):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(plain(v),ensure_ascii=False,allow_nan=False,separators=(',',':')));t.replace(p)

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);WEB.mkdir(exist_ok=True)
 verified=json.loads((SOURCE/'INDEPENDENT_VERIFICATION.json').read_text());assert verified['passed']
 assert sha(SOURCE/'SUMMARY.json')==verified['summary_sha256']
 table_hashes={x['parquet']:x['sha256'] for x in json.loads((SOURCE/'tables.json').read_text())}
 inputs={x:sha(SOURCE/x) for x in ['pairs.parquet','panoramas.parquet','buildings.parquet','endpoint_corpus_links.parquet']}
 assert all(v==table_hashes[k] for k,v in inputs.items())
 p=OUT/'INPUTS.json';binding=dict(inputs=inputs,zoom=3,display_max_side=960,default_pair='same camera first, distance ascending, stable pair ID tie-break',population='all exact corpus-parent-linked before captures; all their pairs retained')
 if p.exists():assert json.loads(p.read_text())==binding
 else:dump(p,binding)
 links=pd.read_parquet(SOURCE/'endpoint_corpus_links.parquet');pairs=pd.read_parquet(SOURCE/'pairs.parquet')
 pairs=pairs[pairs.before_endpoint_id.isin(links.loc[links.corpus_parent_matched,'endpoint_id'])].copy()
 assert pairs.before_endpoint_id.nunique()==271 and len(pairs)==1695
 buildings=pd.read_parquet(SOURCE/'buildings.parquet').set_index('EGID')
 ids=set(pairs.before_endpoint_id)|set(pairs.after_endpoint_id)
 panos=pd.read_parquet(SOURCE/'panoramas.parquet');panos=panos[panos.endpoint_id.isin(ids)].copy()
 assert len(panos)==1959
 panos['asset_key']=panos.endpoint_id.map(lambda x:hashlib.sha256(x.encode()).hexdigest()[:24])
 lnk=links.set_index('endpoint_id')
 images={}
 for r in panos.to_dict('records'):
  images[r['endpoint_id']]={k:r[k] for k in ['pano_id','build_id','lat','lon','date','camera_type','heading_rad','asset_key']}
  images[r['endpoint_id']]['faces']=[f'images/{r["asset_key"]}-{f}.jpg' for f in range(4)]
 locations=[]
 for before,group in pairs.groupby('before_endpoint_id'):
  group=group.sort_values(['same_camera_type','separation_m','pair_id'],ascending=[False,True,True])
  allids=sorted(set(int(x) for e in group.egids for x in e)); b=buildings.loc[allids]
  opts=[]
  for r in group.to_dict('records'):
   opts.append(dict(pair_id=r['pair_id'],after=r['after_endpoint_id'],distance=r['separation_m'],same_camera=r['same_camera_type'],egids=r['egids'],nearest_before=r['nearest_building_before_m'],nearest_after=r['nearest_building_after_m']))
  locations.append(dict(id=images[before]['asset_key'],before=before,capture_id=int(lnk.loc[before].capture_id),municipality=' / '.join(sorted(b.GGDENAME.unique())),canton=' / '.join(sorted(b.GDEKT.unique())),lat=images[before]['lat'],lon=images[before]['lon'],pairs=opts,buildings=[dict(egid=int(egid),year=int(r.GBAUJ),month=plain(r.construction_month),address=plain(r.registered_addresses),area_m2=plain(r.GAREA),floors=plain(r.GASTW),dwellings=plain(r.GANZWHG)) for egid,r in b.iterrows()]))
 locations.sort(key=lambda x:(x['canton'],x['municipality'],x['id']))
 dump(WEB/'data.json',dict(locations=locations,images=images,counts=dict(locations=len(locations),pairs=len(pairs),panoramas=len(panos)),scope='Exploratory image review; no study pairs selected. Corpus parent matches do not certify Apple build revision identity.',attribution='Source imagery © Apple Maps. Registered buildings: Swiss Federal Building Register, snapshot 2026-08-04.'))
 panos[['endpoint_id','pano_id','build_id','asset_key']].to_parquet(OUT/'image_requests.parquet',index=False)
 print('Prepared 271 locations,1695 pairs,1959 panoramas',flush=True)

class Session(requests.Session):
 def request(self,*a,**kw):kw.setdefault('timeout',(15,60));return super().request(*a,**kw)

def fetch_pano(r):
 if not hasattr(LOCAL,'session'):LOCAL.session=Session();LOCAL.auth=lookaround.Authenticator()
 receipt=OUT/'images_receipts'/f'{r.asset_key}.json'
 if receipt.exists():
  d=json.loads(receipt.read_text())
  if all((WEB/x['path']).exists() and sha(WEB/x['path'])==x['sha256'] for x in d['images']):return True,r.asset_key
 records=[]
 for face in range(4):
  raw=OUT/'raw'/f'{r.asset_key}-{face}.heic';dst=WEB/'images'/f'{r.asset_key}-{face}.jpg'
  raw.parent.mkdir(exist_ok=True);dst.parent.mkdir(exist_ok=True)
  for attempt in range(4):
   try:
    if not raw.exists():
     payload=lookaround.get_panorama_face((int(r.pano_id),int(r.build_id)),face,3,LOCAL.auth,session=LOCAL.session)
     t=raw.with_suffix('.tmp');t.write_bytes(payload);t.replace(raw)
    im=Image.open(raw).convert('RGB');original=im.size;im.thumbnail((960,960))
    temp=dst.with_suffix('.tmp');im.save(temp,format='JPEG',quality=86,optimize=True);temp.replace(dst)
    records.append(dict(face=face,path=str(dst.relative_to(WEB)),sha256=sha(dst),raw_sha256=sha(raw),original_size=original,display_size=im.size));break
   except Exception as e:
    if attempt==3:return False,dict(endpoint_id=r.endpoint_id,error=type(e).__name__+': '+str(e)[:120])
    time.sleep(2**attempt)
 dump(receipt,dict(endpoint_id=r.endpoint_id,pano_id=r.pano_id,build_id=r.build_id,zoom=3,images=records,retrieved_at=datetime.now(timezone.utc).isoformat()))
 return True,r.asset_key

def images(workers):
 pillow_heif.register_heif_opener();requests_=pd.read_parquet(OUT/'image_requests.parquet');fail=[];ok=0
 with cf.ThreadPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(fetch_pano,r) for r in requests_.itertuples(index=False)]
  for f in cf.as_completed(futures):
   success,result=f.result()
   if success:ok+=1
   else:fail.append(result)
   if (ok+len(fail))%50==0:print(f'Images: {ok}/{len(requests_)} complete panoramas; {len(fail)} failures',flush=True)
 dump(OUT/'image_acquisition.json',dict(complete=not fail,panoramas=ok,failures=fail,faces=ok*4))
 if fail:raise RuntimeError(f'{len(fail)} image requests remain; resume images stage')


def package():
 d=json.loads((WEB/'data.json').read_text());a=json.loads((OUT/'image_acquisition.json').read_text());assert a['complete'] and a['panoramas']==len(d['images'])
 for item in d['images'].values():
  r=json.loads((OUT/'images_receipts'/f'{item["asset_key"]}.json').read_text())
  assert (item['pano_id'],item['build_id'])==(r['pano_id'],r['build_id'])
  assert [f['path'] for f in r['images']]==item['faces']
  for f in r['images']:assert sha(WEB/f['path'])==f['sha256']
 for name in ['index.html','app.js','style.css']:
  shutil.copyfile(CODE/name,WEB/name)
 (WEB/'_headers').write_text('/*\n  X-Robots-Tag: noindex, nofollow\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n/images/*\n  Cache-Control: public, max-age=31536000, immutable\n/data.json\n  Cache-Control: public, max-age=300\n')
 (WEB/'robots.txt').write_text('User-agent: *\nDisallow: /\n')
 public=[p for p in WEB.rglob('*') if p.is_file()]
 assert len(public)<20000 and max(p.stat().st_size for p in public)<25*1024**2
 dump(OUT/'BUILD_VERIFIED.json',dict(locations=len(d['locations']),pairs=sum(len(x['pairs']) for x in d['locations']),images=len(d['images']),face_files=a['faces'],files=len(public),bytes=sum(p.stat().st_size for p in public),data_sha256=sha(WEB/'data.json'),all_source_photo_hashes_verified=True,site_files={n:sha(WEB/n) for n in ['index.html','app.js','style.css']},implementation_sha256=sha(__file__),study_pairs_selected=False))
 print('Public site assembled; photo hashes and complete location/pair coverage verified',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','images','package']);p.add_argument('--workers',type=int,default=8);args=p.parse_args()
 if args.stage=='prepare':prepare()
 elif args.stage=='images':images(args.workers)
 else:package()
