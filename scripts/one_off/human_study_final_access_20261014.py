import json,hashlib,time,datetime,concurrent.futures,urllib.parse
from pathlib import Path
import requests
from shapely.geometry import Point,shape
from bs4 import BeautifulSoup
ROOT=Path('/home/jubooz/landscape_signatures'); OUT=ROOT/'outputs/human_study_20261001/full_database_sets_20261014'; CACHE=OUT/'street_access_evidence'
BASE='https://api3.geo.admin.ch/rest/services/ech/MapServer'
STREET='ch.swisstopo.amtliches-strassenverzeichnis';ROAD='ch.swisstopo.swisstlm3d-strassen'; RAIL='ch.swisstopo.swisstlm3d-eisenbahnnetz'; HIKE='ch.swisstopo.swisstlm3d-wanderwege'
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--finalists',nargs='+',required=True);ap.add_argument('--output',default='FINAL_ACCESS.json');args=ap.parse_args()
CACHE.mkdir(parents=True,exist_ok=True)
inputs=[Path(p) for p in args.finalists]; by={}
for p in inputs:
 d=json.loads(p.read_text())
 for st in d['sets']:
  for r in st['singles']:
   if not r.get('excluded_after_review'):by[r['capture_id']]={k:r[k] for k in ['capture_id','e','n','source','municipality']}
old=json.loads((ROOT/'outputs/human_study_20261001/urban_revision_20261014/assets/ASSETS.json').read_text())
for r in old['temporal_endpoints']:
 if r['profile_row'] in [119,120,406,407]:
  key='temporal_'+str(r['profile_row']);by[key]=dict(capture_id=key,e=r['e'],n=r['n'],source=r['source'],municipality=r['municipality'])
rows=list(by.values())
def sha(b):return hashlib.sha256(b).hexdigest()
def get(url,path,params=None):
 prepared=requests.Request('GET',url,params=params).prepare().url
 metapath=path.with_suffix(path.suffix+'.request.json')
 if path.exists() and metapath.exists():
  b=path.read_bytes(); meta=json.loads(metapath.read_text()); assert meta['url']==prepared
 else:
  for retry in range(3):
   try:
    r=requests.get(prepared,timeout=40);r.raise_for_status(); b=r.content; break
   except Exception:
    if retry==2:raise
    time.sleep(1+retry)
  path.write_bytes(b);meta={'url':prepared,'retrieved_at':datetime.datetime.now(datetime.timezone.utc).isoformat()};metapath.write_text(json.dumps(meta,indent=2))
 meta.update(raw_file=str(path.relative_to(ROOT)),sha256=sha(b),bytes=len(b));return b,meta
def popup(f,cid):
 b,m=get(f"{BASE}/{f['layerBodId']}/{f['featureId']}/htmlPopup",CACHE/f"{cid}_{f['layerBodId'].split('.')[-1]}_{f['featureId']}.html",{'lang':'en'})
 soup=BeautifulSoup(b,'html.parser');values={}
 for tr in soup.find_all('tr'):
  c=tr.find_all(['th','td']);
  if len(c)>=2:values[c[0].get_text(' ',strip=True).rstrip(':')]=c[1].get_text(' ',strip=True)
 return dict(m,featureId=f['featureId'],distance_to_capture_m=f['distance_to_capture_m'],values=values)
def one(r):
 cid=r['capture_id']; e,n=r['e'],r['n']; pt=Point(e,n)
 params={'sr':2056,'tolerance':0,'lang':'en','limit':100,'geometry':f'{e-30},{n-30},{e+30},{n+30}','geometryType':'esriGeometryEnvelope','layers':'all:'+','.join([STREET,ROAD,RAIL,HIKE]),'geometryFormat':'geojson','returnGeometry':'true'}
 b,m=get(BASE+'/identify',CACHE/f'{cid}_identify_60m.json',params);raw=json.loads(b); seen={}
 for f in raw.get('results',[]):
  key=(f.get('layerBodId'),str(f.get('featureId')))
  if key not in seen:
   ff=f.copy();ff['distance_to_capture_m']=pt.distance(shape(f['geometry'])) if f.get('geometry') else None;seen[key]=ff
 feats=sorted(seen.values(),key=lambda f:f['distance_to_capture_m'] if f['distance_to_capture_m'] is not None else float('inf'))
 streets=[f for f in feats if f['layerBodId']==STREET]; linear=[f for f in streets if f['geometry']['type'] in ['LineString','MultiLineString']]
 roads=[f for f in feats if f['layerBodId']==ROAD]
 pops=[popup(f,cid) for f in roads[:3]]
 nearest=linear[0] if linear else None
 names=[f['properties'].get('stn_label') for f in linear]
 out={'capture_id':cid,'municipality_label_from_nomination':r['municipality'],'exact_capture_lv95':{'e':e,'n':n},'source':r['source'],'query_bbox_width_m':60,'query':m,'raw_result_count':len(raw.get('results',[])),'deduplicated_feature_count':len(feats),'features_with_exact_returned_geometry':feats,'nearest_official_linear_street':nearest,'nearby_official_linear_streets':linear,'nearby_official_named_areas':[f for f in streets if f not in linear],'nearest_road':roads[0] if roads else None,'nearest_three_road_popups':pops,'nearby_hiking_features':[f for f in feats if f['layerBodId']==HIKE],'nearby_rail_features':[f for f in feats if f['layerBodId']==RAIL],'location_description':f"Near {names[0]}, {r['municipality']}" if names else f"{r['municipality']}; no linear street returned in 60m box",'description_is_not_address':True,'road_owner_attribute':pops[0]['values'].get('Owner') if pops else None,'road_restriction_attribute':pops[0]['values'].get('Restriction') if pops else None,'public_access_confirmed':False,'safe_stationary_footprint_confirmed':False,'camera_audio_lidar_permission_confirmed':False,'coordinates_substituted':False,'access_interpretation':'Road ownership and restriction fields describe the mapped segment. They do not establish a safe tripod or recording position, pedestrian access at the camera point, or recording permission.'}
 out['map_url']='https://map.geo.admin.ch/?'+urllib.parse.urlencode(dict(lang='en',topic='ech',bgLayer='ch.swisstopo.pixelkarte-farbe',layers=','.join([STREET,ROAD,RAIL,HIKE]),E=e,N=n,zoom=11,crosshair='marker'))
 print(cid,out['location_description'],round(nearest['distance_to_capture_m'],2) if nearest else None,pops[0]['values'] if pops else None,flush=True)
 return out
results=[]; errors=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
 fs={ex.submit(one,r):r['capture_id'] for r in rows}
 for f in concurrent.futures.as_completed(fs):
  try:results.append(f.result())
  except Exception as e:errors.append({'capture_id':fs[f],'error':repr(e)})
order={r['capture_id']:i for i,r in enumerate(rows)};results.sort(key=lambda r:order[r['capture_id']])
metadata={}
for layer in [STREET,ROAD,RAIL,HIKE]:
 try:
  b,m=get(BASE+'/'+layer,CACHE/f'{layer}.json',{'lang':'en'});metadata[layer]={'response':json.loads(b),'binding':m}
 except Exception as e:metadata[layer]={'error':repr(e)}
output={'schema':'human-study-final-street-access-v1','complete':not errors,'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'captures':len(results),'errors':errors,'inputs':[{'path':str(p),'sha256':sha(p.read_bytes())} for p in inputs],'method':'Query official GeoAdmin street directory, swissTLM3D roads, rail and hiking layers in exact 60m-wide EPSG:2056 box around each unchanged capture coordinate. Deduplicate layer/feature ID; rank by Shapely point-to-returned-geometry Euclidean distance in metres. Official street name is nearest linear street geometry, never a containing named area. Preserve all returned features and fetch official English popup for up to three nearest mapped roads to decode attributes. Distances are not pedestrian routes. Queries and raw response bytes are cached with URL, retrieval time and SHA256. At most two requests run concurrently.','layer_metadata':metadata,'sources':[{'title':'GeoAdmin identify documentation','url':'https://docs.geo.admin.ch/access-data/identify-features.html'},{'title':'Official street directory','url':'https://www.swisstopo.admin.ch/en/official-directory-of-streets'},{'title':'swissTLM3D landscape model','url':'https://www.swisstopo.admin.ch/en/landscape-model-swisstlm3d'}],'records':results,'limitations':['Current map attributes are not historical capture-date attributes.','Nearest street is a geometric location descriptor, not a street address.','Mapped road ownership/restrictions do not certify pedestrian access, a safe stationary position, or recording permission.','No coordinates were substituted and no selection was changed.','A 60m query can omit more distant alternative paths; absence is not proof that none exists.']}
(OUT/args.output).write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n');print('COMPLETE',len(results),'ERRORS',errors,flush=True)
