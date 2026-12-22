#!/usr/bin/env python3
"""Recover exact-provider-ID panoramas for the existing non-temporal library.
Never substitutes a nearby position; non-panoramic sources remain unavailable.
"""
import os,sys,json,hashlib,io,time,threading,concurrent.futures as cf
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,requests
from PIL import Image
import pillow_heif
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'scripts/archive_ingestion'),str(ROOT/'graph_pipeline')]
from reproject_fix import _mapillary_token
from streetlevel import lookaround,streetview
from stitch_study_temporal_panoramas_20261009 import project
BASE=Path(os.environ.get('STUDY_PANORAMA_OUT','/media/jubooz/DISK_4/human_study_panel_design_20261009/non_temporal_panoramas'));BASE.mkdir(parents=True,exist_ok=True)
LIB=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009');LOCAL=threading.local()
pillow_heif.register_heif_opener()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2));q.replace(p)
class Session(requests.Session):
 def request(self,*a,**kw):kw.setdefault('timeout',45);return super().request(*a,**kw)
def fetch(r):
 cid=str(r['capture_id']);receipt=BASE/(cid+'.json');dest=BASE/(cid+'.jpg')
 if receipt.exists():
  record=json.loads(receipt.read_text())
  if record.get('ready') and dest.exists() and sha(dest)==record['image_sha256']:return record
 source=r['source'];pid=str(r['pano_id']).strip();record={'location_id':cid,'source':source,'pano_id':pid,'ready':False,'nearby_substitution':False}
 if not hasattr(LOCAL,'session'):LOCAL.session=Session()
 s=LOCAL.session
 s.headers.update({'User-Agent':'Mozilla/5.0','Referer':'https://www.google.com/'})
 try:
  if source.startswith('mapillary'):
   response=s.get('https://graph.mapillary.com/'+pid,params={'fields':'thumb_original_url,thumb_2048_url,camera_type,captured_at,geometry,compass_angle','access_token':TOKEN})
   if response.status_code!=200:raise ValueError('Provider metadata HTTP '+str(response.status_code))
   meta=response.json();is_pano=meta.get('camera_type')=='spherical' or source in ['mapillary_pano','mapillary_pano_ch']
   if not is_pano:raise ValueError('Provider does not identify this capture as panoramic')
   url=meta.get('thumb_original_url') or meta.get('thumb_2048_url')
   if not url:raise ValueError('No panorama source URL')
   response=s.get(url)
   if response.status_code!=200:raise ValueError('Panorama download HTTP '+str(response.status_code))
   raw=BASE/(cid+'.source.jpg');raw.write_bytes(response.content)
   with Image.open(raw) as im:
    if abs(im.width/im.height-2)>.02:raise ValueError('Source is not a 2:1 equirectangular panorama')
    image=im.convert('RGB');image.thumbnail((4096,2048),Image.Resampling.LANCZOS)
   record.update(source_sha256=sha(raw),source_resolution=list(Image.open(raw).size),date=datetime.fromtimestamp(meta['captured_at']/1000,timezone.utc).isoformat() if meta.get('captured_at') else None,camera_type=meta.get('camera_type'),heading_degrees=meta.get('compass_angle'),heading_reference='provider image bearing; not georeferenced in viewer')
  elif source=='google':
   from streetlevel.streetview import api,parse
   raw=s.get(api.build_find_panorama_by_id_request_url(pid,False,'en'))
   msg=json.loads(raw.text[4:])[1][0]
   pano=parse.parse_panorama_message(msg) if msg[0][0] in (1,3) else None
   if pano is None or str(pano.id)!=pid:raise ValueError('Exact panorama ID unavailable')
   image=streetview.get_panorama(pano,zoom=3).convert('RGB');image.thumbnail((4096,2048),Image.Resampling.LANCZOS)
   if abs(image.width/image.height-2)>.02:raise ValueError('Incomplete panorama geometry')
   record.update(date=str(pano.date),heading_degrees=float(np.degrees(pano.heading)) if pano.heading is not None else None,heading_reference='provider image bearing; not georeferenced in viewer')
  elif source=='apple':
   tile=lookaround.get_coverage_tile_by_latlon(r['lat'],r['lon'],session=s)
   candidates=[p for p in tile.panos if str(p.id)==pid]
   if len(candidates)!=1:raise ValueError('Exact panorama ID not uniquely recoverable')
   p=candidates[0]
   if p.date.isoformat()!=str(r['capture_date']):raise ValueError('Exact-ID capture timestamp changed')
   if not hasattr(LOCAL,'auth'):LOCAL.auth=lookaround.Authenticator()
   faces=[];raws=[]
   for face in range(6):
    raw=BASE/f'{cid}.face{face}.heic'
    if not raw.exists():raw.write_bytes(lookaround.get_panorama_face(p,face,3,LOCAL.auth,session=s))
    with Image.open(raw) as im:faces.append(np.asarray(im.convert('RGB')))
    raws.append({'face':face,'sha256':sha(raw)})
   pixels,coverage=project(faces,p.camera_metadata,p.heading,p.pitch,p.roll,width=4096)
   if not coverage.all():raise ValueError('Incomplete spherical source coverage')
   image=Image.fromarray(pixels);record.update(build_id=str(p.build_id),date=p.date.isoformat(),source_faces=raws,heading_reference='north-centered and pose-leveled using provider metadata')
  else:raise ValueError('No panoramic source for this camera record')
  tmp=dest.with_suffix('.tmp');image.save(tmp,format='JPEG',quality=92,subsampling=0);tmp.replace(dest)
  record.update(ready=True,image=str(dest),image_sha256=sha(dest),width=image.width,height=image.height,source_identity='exact provider panorama ID; newly recovered pixels; original model crops not silently reused as panorama scores')
 except Exception as error:
  # Do not put signed image URLs or credential-bearing request URLs into logs.
  record.update(reason=str(error) if isinstance(error,ValueError) else type(error).__name__)
 save(receipt,record);return record
if __name__=='__main__':
 TOKEN=_mapillary_token();frame=pd.read_parquet(os.environ.get('STUDY_PANORAMA_FRAMES',str(LIB/'option_frames.parquet'))).drop_duplicates('capture_id');rows=frame.to_dict('records');done=[];begin=time.time()
 with cf.ThreadPoolExecutor(4) as pool:
  futures=[pool.submit(fetch,r) for r in rows]
  for f in cf.as_completed(futures):
   done.append(f.result())
   if len(done)%10==0:print(json.dumps({'reviewed':len(done),'ready':sum(x['ready'] for x in done),'total':len(rows),'seconds':time.time()-begin}),flush=True)
 save(BASE/'inventory.json',{'complete':True,'locations':len(done),'ready':sum(x['ready'] for x in done),'records':done})
 print(json.dumps({'complete':True,'ready':sum(x['ready'] for x in done),'locations':len(done)}),flush=True)
