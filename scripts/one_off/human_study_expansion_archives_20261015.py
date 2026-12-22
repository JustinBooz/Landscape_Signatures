#!/usr/bin/env python3
"""Exact archived Google views when current tiles are inaccessible. No substitution."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import json,hashlib
from pathlib import Path
import pandas as pd,pyarrow.parquet as pq
import human_study_expansion_20261015 as E
from human_study_reselection_photos_20261013 import recover,metadata,validate_photo,write,RELEASE
os.environ['STUDY_PANORAMA_OUT']=str(E.DATA/'panoramas')
import acquire_study_scene_panoramas_20261009 as A
from datetime import datetime
from PIL import Image,ImageDraw

def main():
 local=pd.read_parquet(E.DATA/'local/held_images.parquet');held=set(local.pano_id.dropna())
 rank=json.loads((E.OUT/'TEMPORAL_CONSTRUCTION_RANKING.json').read_text())['records'];picks=[]
 for site in sorted(set(r['site'] for r in rank)):
  pool=[r for r in rank if r['site']==site and r['before_year']<=2014 and r['before_pano_id'] in held and r['metrics']['250']['buildings']>=3]
  if pool:picks.append(pool[0])
 gids=local[local.pano_id.isin([r['before_pano_id'] for r in picks])].global_index.astype(int).tolist()
 views=pq.read_table(RELEASE/'views.parquet',columns=['capture_id','global_index'],filters=[('global_index','in',gids)],use_threads=False).to_pandas()
 by=local.merge(views,on='global_index',validate='one_to_one');ids=sorted(views.capture_id.unique().astype(int).tolist());folder=E.DATA/'temporal_archived_views';folder.mkdir(exist_ok=True)
 photos,errors=recover(ids,folder,False);exact=metadata(ids);records=[]
 for r in picks:
  cids=by[by.pano_id.eq(r['before_pano_id'])].capture_id.unique();assert len(cids)==1
  cid=int(cids[0]);photo=photos[cid];validation=validate_photo(photo,exact[cid],folder,dict(capture_id=cid,e=r['before_e'],n=r['before_n'],source='google'))
  ar=A.fetch(dict(capture_id=r['pair_id']+'_after',source='apple',pano_id=r['after_pano_id'],lat=r['after_lat'],lon=r['after_lon'],capture_date=datetime.fromisoformat(r['after_date']).isoformat()))
  record=dict(pair=r,before_capture_id=cid,before=photo,validation=validation,after=ar,scope='Exact archived original Google camera views; not a recovered full sphere. After is exact Apple panorama. New temporal pair has not been jointly scored with Option C.')
  sheet=Image.new('RGB',(1600,850),'white');draw=ImageDraw.Draw(sheet);draw.text((10,8),f"{r['query_municipality']} {r['before_date']} / {r['after_date']} | {r['separation_m']:.2f} m | {r['metrics']['250']['buildings']} interval buildings",fill='black')
  for j,v in enumerate(photo['views'][:4]):
   with Image.open(folder/'images'/f"{v['global_index']}.jpg") as im:im=im.convert('RGB');im.thumbnail((390,325));sheet.paste(im,(j*400,40))
   draw.text((j*400+6,380),str(v['global_index'])+' exact archived view',fill='black')
  draw.text((10,420),'AFTER exact panorama equatorial strip; directions are not yet aligned to original views',fill='black')
  if ar['ready']:
   with Image.open(ar['image']) as im:im=im.crop((0,im.height*.24,im.width,im.height*.76));im.thumbnail((1580,380));sheet.paste(im,(10,450))
  target=folder/(r['site']+'.jpg');sheet.save(target,quality=92);record['sheet']=str(target);records.append(record)
 write(E.OUT/'ARCHIVED_TEMPORAL_REVIEW.json',dict(complete=True,records=records,errors=errors,scope='Best ranked older-than-2015 pair per queried neighborhood with >=3 interval buildings AND an exact locally held Google panorama identity. Availability restriction explicit; all numerical pairs retained in the prior ranking.'))
 print('COMPLETE',len(records),flush=True)
if __name__=='__main__':main()
