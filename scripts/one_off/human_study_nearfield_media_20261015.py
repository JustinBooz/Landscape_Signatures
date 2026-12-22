#!/usr/bin/env python3
import os,json,concurrent.futures as cf
from datetime import datetime
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from PIL import Image,ImageDraw
import human_study_expansion_20261015 as E
os.environ['STUDY_PANORAMA_OUT']=str(E.DATA/'panoramas')
import acquire_study_scene_panoramas_20261009 as A
from human_study_reselection_photos_20261013 import write
rows=json.loads((E.OUT/'NEAR_FIELD_PAIRS.json').read_text())['records']
def fetch(r):
 a=A.fetch(dict(capture_id=r['pair_id']+'_after',source=r['after_provider'],pano_id=r['after_pano_id'],lat=r['after_lat'],lon=r['after_lon'],capture_date=datetime.fromisoformat(r['after_date']).isoformat()))
 if a['ready']:
  with Image.open(a['image']) as im:
   strip=im.crop((0,im.height*.24,im.width,im.height*.76));strip.thumbnail((1600,450));sheet=Image.new('RGB',(1600,450),'white');sheet.paste(strip,(0,25));ImageDraw.Draw(sheet).text((8,6),f"{r['site']} {r['after_date']} | {r['metrics']['100']['buildings']} interval buildings within 100m | {r['separation_m']:.2f}m",fill='black');sheet.save(E.DATA/'temporal_review'/('near_'+r['site']+'.jpg'),quality=92)
 print(r['site'],a['ready'],flush=True);return dict(pair=r,after=a)
with cf.ThreadPoolExecutor(2) as pool:out=list(pool.map(fetch,rows))
write(E.OUT/'NEAR_FIELD_MEDIA.json',dict(complete=True,records=out))
