#!/usr/bin/env python3
"""Recover exact panorama IDs for the bounded expansion review; no fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json,concurrent.futures as cf
from datetime import datetime
from PIL import Image,ImageDraw
import human_study_expansion_20261015 as E
os.environ['STUDY_PANORAMA_OUT']=str(E.DATA/'panoramas')
import acquire_study_scene_panoramas_20261009 as A
from human_study_reselection_photos_20261013 import write

def main():
    pairs=json.loads((E.OUT/'TEMPORAL_CONSTRUCTION_RANKING.json').read_text())['review_pairs']
    rows=[]
    for pair in pairs:
        for side in ['before','after']:
            date=pair[side+'_date']
            if pair[side+'_provider']=='apple':date=datetime.fromisoformat(date).isoformat()
            rows.append(dict(capture_id=pair['pair_id']+'_'+side,source=pair[side+'_provider'],pano_id=pair[side+'_pano_id'],lat=pair[side+'_lat'],lon=pair[side+'_lon'],capture_date=date))
    # Visually useful urban and settlement-edge alternatives; every selection is recorded separately.
    selected=[261804,336249,850228,1383358,1444482,1495833]
    for row in json.loads((E.OUT/'C_ALTERNATIVE_PHOTOS.json').read_text())['records']:
        if row['capture_id'] in selected:
            view=row['photo']['views'][0];rows.append(dict(capture_id='c_'+str(row['capture_id']),source=view['source'],pano_id=view['pano_id'],lat=view['lat'],lon=view['lon'],capture_date=view['capture_date']))
    done=[]
    with cf.ThreadPoolExecutor(3) as pool:
        for receipt in pool.map(A.fetch,rows):
            done.append(receipt);print(json.dumps({k:receipt.get(k) for k in ['location_id','ready','reason']}),flush=True)
    write(E.OUT/'PANORAMA_RECOVERY.json',dict(complete=True,requested=len(rows),ready=sum(r['ready'] for r in done),records=done))
    index={r['location_id']:r for r in done}
    sheets=E.DATA/'temporal_review';sheets.mkdir(exist_ok=True)
    for pair in pairs:
        sheet=Image.new('RGB',(1600,860),'white');draw=ImageDraw.Draw(sheet)
        draw.text((12,8),f"{pair['site']} {pair['query_municipality']} | {pair['separation_m']:.2f} m | {pair['metrics']['250']['buildings']} interval buildings / {pair['metrics']['250']['registered_ground_area_m2']:.0f} m2 within 250 m",fill='black')
        for i,side in enumerate(['before','after']):
            r=index[pair['pair_id']+'_'+side];y=35+i*410
            draw.text((12,y),f"{side} {pair[side+'_provider']} {pair[side+'_date']} | provider bearing; no image-content alignment",fill='black')
            if r['ready']:
                with Image.open(r['image']) as im:
                    # Equatorial strip of the exact sphere, with original horizontal bearing retained.
                    strip=im.crop((0,im.height*.24,im.width,im.height*.76));strip.thumbnail((1580,380));sheet.paste(strip,(10,y+24))
            else:draw.text((12,y+40),str(r.get('reason')),fill='red')
        sheet.save(sheets/(pair['site']+'.jpg'),quality=92)
    print('COMPLETE',sum(r['ready'] for r in done),len(rows),flush=True)
if __name__=='__main__':main()
