#!/usr/bin/env python3
"""Six 90-degree rectilinear cube faces covering the interactive sphere exactly.
The exported panorama pixels are the source, not an inferred nearby image.
"""
import json,hashlib,concurrent.futures as cf,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];BASE=Path('/media/jubooz/DISK_4/human_study_panel_design_20261009');LIB=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009');OUT=BASE/'sphere_faces';OUT.mkdir(exist_ok=True);cv2.setNumThreads(1)
POSES=[(0,0),(90,0),(180,0),(270,0),(0,90),(0,-90)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rays(yaw,pitch,size=518):
 y,p=np.radians([yaw,pitch]);fw=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]);right=np.array([np.cos(y),0,-np.sin(y)]);up=np.array([-np.sin(y)*np.sin(p),np.cos(p),-np.cos(y)*np.sin(p)]);u=(np.arange(size)+.5)*2/size-1;x,z=np.meshgrid(u,-u);v=fw+x[...,None]*right+z[...,None]*up;return v/np.linalg.norm(v,axis=-1,keepdims=True)
def prepare(row):
 sid=row['scene_id'];key=hashlib.sha256(sid.encode()).hexdigest()[:24];receipt=OUT/(key+'.json');source=Path(row['image']);digest=sha(source);binding={'panorama_sha256':digest,'recipe_sha256':sha(__file__)}
 if receipt.exists():
  r=json.loads(receipt.read_text())
  if r['binding']==binding and all(sha(f['path'])==f['sha256'] for f in r['faces']):return r
 im=np.asarray(Image.open(source).convert('RGB'));h,w=im.shape[:2];assert abs(w/h-2)<.02;faces=[]
 for i,(yaw,pitch) in enumerate(POSES):
  v=rays(yaw,pitch);mx=((.5+np.arctan2(v[...,0],v[...,2])/(2*np.pi))*w-.5).astype(np.float32);my=np.clip((.5-np.arcsin(v[...,1])/np.pi)*h-.5,0,h-1).astype(np.float32);pixels=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);path=OUT/f'{key}-{i}.png';Image.fromarray(pixels).save(path);faces.append({'face':i,'yaw':yaw,'pitch':pitch,'fov':90,'path':str(path),'sha256':sha(path)})
 r={**row,'asset_key':key,'binding':binding,'faces':faces};receipt.write_text(json.dumps(r,indent=2));return r
if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'temporal';data=json.loads((LIB/'review/data.json').read_text());rows={}
 if mode=='temporal':
  for loc in data['temporal']:
   for ep in [loc['before']]+[p['after'] for p in loc['pairs']]:rows[ep['id']]={'scene_id':ep['id'],'image':str(LIB/'review'/ep['panorama']['image']),'kind':'temporal','date':ep['date']}
  assert len(rows)==392
 else:
  inventory=json.loads((BASE/'non_temporal_panoramas/inventory.json').read_text())
  for r in inventory['records']:
   if r['ready']:rows['scene:'+r['location_id']]={'scene_id':'scene:'+r['location_id'],'image':r['image'],'kind':'non_temporal','date':r.get('date')}
 done=[]
 with cf.ThreadPoolExecutor(4) as pool:
  for r in pool.map(prepare,rows.values()):
   done.append(r)
   if len(done)%20==0:print(json.dumps({'prepared':len(done),'total':len(rows)}),flush=True)
 (OUT/(mode+'_manifest.json')).write_text(json.dumps({'recipe':'six disjoint 90-degree cube faces, 518px, entire sphere; equal face solid angles','recipe_sha256':sha(__file__),'records':done},indent=2));print('COMPLETE',len(done),flush=True)
