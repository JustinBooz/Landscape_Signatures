#!/usr/bin/env python3
"""Nine exact existing national captures, source-only panorama presentation; no scoring."""
import concurrent.futures as cf,datetime,hashlib,json,sys,time,threading,os,shutil,math
from pathlib import Path
from dataclasses import asdict
import numpy as np,requests
from PIL import Image
import pillow_heif
from pyproj import Transformer
ROOT=Path('/home/jubooz/landscape_signatures');OUT=Path('/media/jubooz/EXTERNAL_2/human_study_image_discovery_reselection_20261014/panoramas');sys.path.insert(0,str(ROOT/'scripts/one_off'))
from stitch_study_temporal_panoramas_20261009 import project
from streetlevel import lookaround
from streetlevel.lookaround import api,parse
from streetlevel import geo
from streetlevel.lookaround.panorama import CameraMetadata,LensProjection,OrientedPosition
IDS=[68991,247677,284392,325946,375889,400709,423882,455330]
INPUTS=[ROOT/'outputs/human_study_20261001/image_discovery_reselection_20261014/reviewed_context/CONTEXT.json']
for name in ['single_panoramas','source_faces','provider_metadata','receipts']:(OUT/name).mkdir(parents=True,exist_ok=True)
pillow_heif.register_heif_opener();LOCAL=threading.local();TRANS=Transformer.from_crs(4326,2056,always_xy=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,j):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
class Session(requests.Session):
 def request(self,*a,**kw):kw.setdefault('timeout',45);return super().request(*a,**kw)
def session():
 if not hasattr(LOCAL,'session'):LOCAL.session=Session()
 return LOCAL.session
def getmeta(r):
 cid=r['capture_id'];v=r['views'][0];pid=str(v['pano_id']);mp=OUT/'provider_metadata'/f'{cid}.json'
 if mp.exists():
  m=json.loads(mp.read_text());assert m['pano_id']==pid and m['date']==v['capture_date'];return m
 x,y=geo.wgs84_to_tile_coord(v['lat'],v['lon'],17)
 tile,etag=api.get_coverage_tile(x,y,session=session());tp=OUT/'provider_metadata'/f'{cid}_tile.pbf';tp.write_bytes(tile.SerializeToString());panos=parse.parse_coverage_tile(tile);matches=[p for p in panos if str(p.id)==pid]
 assert len(matches)==1, f'Expected exactly one matching provider panorama ID; found {len(matches)}'
 p=matches[0];assert p.date.isoformat()==v['capture_date'],'Provider timestamp differs from exact canonical capture'
 pe,pn=TRANS.transform(p.lon,p.lat);e=r['release_location']['capture_e'];n=r['release_location']['capture_n'];offset=math.hypot(pe-e,pn-n);assert offset<0.5,f'Canonical coordinate discrepancy exceeds explicit0.5m metadata audit bound: {offset}m'
 assert len(p.camera_metadata)==6
 horizontal_tilt=max(abs(getattr(c.position,k)) for c in p.camera_metadata[:4] for k in ['pitch','roll']);translation=max(abs(getattr(c.position,k)) for c in p.camera_metadata for k in ['x','y','z']);assert horizontal_tilt<=1e-6 and translation<=1e-6,'Unsupported camera extrinsics'
 m={'capture_id':cid,'source':'apple','pano_id':str(p.id),'build_id':str(p.build_id),'date':p.date.isoformat(),'lat':p.lat,'lon':p.lon,'e':e,'n':n,'provider_e':pe,'provider_n':pn,'provider_canonical_discrepancy_m':offset,'coverage_type':p.coverage_type.name,'has_blurs':p.has_blurs,'heading_rad':p.heading,'pitch_rad':p.pitch,'roll_rad':p.roll,'calibration':[asdict(c) for c in p.camera_metadata],'provider_tile':{'x':x,'y':y,'zoom':17,'etag':etag,'path':str(tp),'sha256':sha(tp),'retrieved_at':datetime.datetime.now(datetime.timezone.utc).isoformat()},'canonical_views':[{'global_index':x['global_index'],'pano_id':x['pano_id'],'image_uid':x['image_uid'],'sample_key':x['sample_key'],'capture_date':x['capture_date']} for x in r['views']],'exact_id_and_date_verified':True,'canonical_lat':v['lat'],'canonical_lon':v['lon'],'coordinates_scope':'Canonical e/n retained; current exact-ID provider coordinates separately recorded. Small metadata discrepancy is not a nearby-location replacement.','first_four_camera_pitch_roll_max_abs_rad':horizontal_tilt,'all_face_translation_max_abs_m':translation,'nearby_substitution':False}
 save(mp,m);return m
def work(r):
 start=time.time();cid=r['capture_id'];recpath=OUT/'receipts'/f'{cid}.json';dest=OUT/'single_panoramas'/f'{cid}.jpg'
 if recpath.exists():
  rec=json.loads(recpath.read_text())
  if rec.get('ready') and sha(dest)==rec['image_sha256']:return rec
 m=getmeta(r);print('IDENTITY',cid,m['pano_id'],m['date'],m['coverage_type'],flush=True)
 if not hasattr(LOCAL,'auth'):LOCAL.auth=lookaround.Authenticator()
 faces=[];sources=[];newbytes=0
 for index in range(6):
  raw=OUT/'source_faces'/f'{cid}_face{index}.heic'
  if not raw.exists():
   if shutil.disk_usage(OUT).free<2*2**30:raise RuntimeError('Output filesystem reserve below2GiB')
   for attempt in range(3):
    try:
     payload=lookaround.get_panorama_face((int(m['pano_id']),int(m['build_id'])),index,3,LOCAL.auth,session=session());tmp=raw.with_suffix('.tmp');tmp.write_bytes(payload)
     with Image.open(tmp) as im:im.load()
     tmp.replace(raw);newbytes+=len(payload);break
    except Exception:
     if attempt==2:raise
     time.sleep(2**attempt)
  with Image.open(raw) as im:faces.append(np.asarray(im.convert('RGB')))
  sources.append({'face':index,'path':str(raw),'sha256':sha(raw),'bytes':raw.stat().st_size,'width':faces[-1].shape[1],'height':faces[-1].shape[0]})
 cameras=[CameraMetadata(LensProjection(**c['lens_projection']),OrientedPosition(**c['position'])) for c in m['calibration']]
 pixels,cov=project(faces,cameras,m['heading_rad'],m['pitch_rad'],m['roll_rad'],width=4096)
 assert cov.all(),'Incomplete sphere: do not synthesize pixels'
 tmp=dest.with_suffix('.tmp');Image.fromarray(pixels).save(tmp,format='JPEG',quality=92,subsampling=0);tmp.replace(dest)
 rec={**{k:m[k] for k in ['capture_id','source','pano_id','build_id','date','e','n','lat','lon','coverage_type','exact_id_and_date_verified','nearby_substitution','provider_e','provider_n','provider_canonical_discrepancy_m','canonical_lat','canonical_lon','coordinates_scope','first_four_camera_pitch_roll_max_abs_rad','all_face_translation_max_abs_m']},'ready':True,'image':str(dest),'image_sha256':sha(dest),'width':4096,'height':2048,'source_zoom':3,'source_faces':sources,'provider_metadata':{'path':str(OUT/'provider_metadata'/f'{cid}.json'),'sha256':sha(OUT/'provider_metadata'/f'{cid}.json')},'calibration':m['calibration'],'heading_rad':m['heading_rad'],'pitch_rad':m['pitch_rad'],'roll_rad':m['roll_rad'],'north_centered':True,'metadata_level_correction':True,'pixel_coverage':float(cov.mean()),'uncovered_pixels':int((~cov).sum()),'geometry':'Existing project() in stitch_study_temporal_panoramas_20261009.py; inverse upstream spherical-face mapping, provider YXZ pose, deterministic overlap5,4,3,2,1,0 and bilinear source sampling. No synthesized pixels, exposure alteration, registration warp or new inference.','geometry_code':{'path':str(ROOT/'scripts/one_off/stitch_study_temporal_panoramas_20261009.py'),'sha256':sha(ROOT/'scripts/one_off/stitch_study_temporal_panoramas_20261009.py')},'scope':'Exact same national source capture and timestamp, newly retrieved full source lens images for presentation. Frozen original crop-based scores are unchanged and are not represented as scores of this panorama.','output_bytes':dest.stat().st_size,'new_download_bytes':newbytes,'seconds':time.time()-start,'code_sha256':sha(__file__)}
 save(recpath,rec);print('READY',cid,'bytes',newbytes,'coverage',rec['pixel_coverage'],'seconds',round(rec['seconds'],1),flush=True);return rec
rows={}
for p in INPUTS:
 for r in json.loads(p.read_text())['sites']:
  if r['capture_id'] in IDS:
   assert all(x['source']=='apple' for x in r['views']);assert len({str(x['pano_id']) for x in r['views']})==1;assert len({x['capture_date'] for x in r['views']})==1;rows[r['capture_id']]=r
assert set(rows)==set(IDS)
results=[];failures=[]
with cf.ThreadPoolExecutor(max_workers=2) as pool:
 futures={pool.submit(work,rows[i]):i for i in IDS}
 for f in cf.as_completed(futures):
  try:results.append(f.result())
  except Exception as e:failures.append({'capture_id':futures[f],'error_type':type(e).__name__,'error':str(e) if isinstance(e,(AssertionError,ValueError,RuntimeError)) else type(e).__name__});print('FAILED',failures[-1],flush=True)
results.sort(key=lambda r:IDS.index(r['capture_id']))
manifest={'schema':'exact_single_panoramas_20261014_v1','complete':not failures,'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'capture_ids':IDS,'ready':len(results),'failures':failures,'records':results,'inputs':[{'path':str(p),'sha256':sha(p)} for p in INPUTS],'workers':2,'no_model_fit':True,'no_gpu':True,'no_inference':True,'no_nearby_substitution':True,'source_download_bytes_this_run':sum(x['new_download_bytes'] for x in results),'code_sha256':sha(__file__)}
save(OUT/'SINGLE_PANORAMAS.json',manifest);print('COMPLETE',len(results),'FAILURES',len(failures),flush=True)
