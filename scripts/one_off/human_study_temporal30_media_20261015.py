#!/usr/bin/env python3
import os,json,argparse,concurrent.futures as cf
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
from datetime import datetime
from PIL import Image,ImageDraw
import human_study_temporal30_20261015 as T
os.environ['STUDY_PANORAMA_OUT']=str(T.DATA/'panoramas')
import acquire_study_scene_panoramas_20261009 as A
def main():
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=70);args=p.parse_args()
 records=json.loads((T.OUT/'RANKING.json').read_text())['review_queue'][:args.limit]
 folder=T.DATA/'review';folder.mkdir(exist_ok=True);old={}
 for q in (T.OLD/'panoramas').glob('*.json'):
  r=json.loads(q.read_text())
  if r.get('ready'):old[(r['pano_id'],r.get('date'))]=r
 def one(pair):
  dt=datetime.fromisoformat(pair['after_date']).isoformat();r=old.get((pair['after_pano_id'],dt))
  if r is None:r=A.fetch(dict(capture_id=pair['pair_id']+'_after',source='apple',pano_id=pair['after_pano_id'],lat=pair['after_lat'],lon=pair['after_lon'],capture_date=dt))
  result=dict(pair=pair,after=r)
  if r.get('ready'):
   assert r['pano_id']==pair['after_pano_id'] and r['date']==dt
   im=Image.open(r['image']).convert('RGB');im=im.crop((0,im.height*.20,im.width,im.height*.80));im.thumbnail((1600,480))
   sheet=Image.new('RGB',(1600,520),'white');sheet.paste(im,(0,38));draw=ImageDraw.Draw(sheet)
   draw.text((8,5),f"{pair['pair_id']} | {pair['site']} {pair['query_municipality']} | {pair['before_date']} to {dt[:10]} | {pair['separation_m']:.2f}m",fill='black')
   draw.text((8,20),f"100m: {pair['metrics']['100']['buildings']} buildings, {pair['metrics']['100']['registered_ground_area_m2']:.0f}m2. Later panorama only; earlier view not reviewed yet.",fill='black')
   image=folder/(pair['pair_id']+'.jpg');sheet.save(image,quality=93);result['sheet']=str(image)
  T.M.dump(folder/(pair['pair_id']+'.json'),result);print(pair['site'],pair['pair_id'],r.get('ready'),r.get('reason',''),flush=True);return result
 with cf.ThreadPoolExecutor(2) as pool:results=list(pool.map(one,records))
 T.write('MEDIA.json',dict(complete=True,requested=len(records),records=results))
 for i in range(0,len(results),4):
  sheet=Image.new('RGB',(1600,2080),'white')
  for j,r in enumerate(results[i:i+4]):
   if r.get('sheet'):sheet.paste(Image.open(r['sheet']),(0,j*520))
  sheet.save(folder/f'contact_{i//4:02d}.jpg',quality=91)
 print('MEDIA_COMPLETE',len(results),flush=True)
if __name__=='__main__':main()
