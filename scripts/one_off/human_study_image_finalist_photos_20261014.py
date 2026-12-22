#!/usr/bin/env python3
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from human_study_image_inventory_nominees_20261014 import OUT,DATA,save,sha
from human_study_reselection_photos_20261013 import metadata,recover,validate_photo,error_record

def main():
 proposals=json.loads((OUT/'NUMERICAL_SET_PROPOSALS.json').read_text());ids=sorted({cid for p in proposals['proposals'] for cid in p['single_capture_ids']})
 save(OUT/'FINALIST_IDS.json',ids)
 directory=globals().get('PHOTO_DATA',DATA)/'finalist_photos';directory.mkdir(parents=True,exist_ok=True);exact=metadata(ids);photos,errors=recover(ids,directory,False)
 records=[];allids=np.load(DATA/'capture_id.npy');xy=np.load(DATA/'xy.npy')
 for cid in ids:
  ni=np.searchsorted(allids,cid);rows=exact.get(cid,[]);photo=photos[cid];nominee=dict(capture_id=cid,e=float(xy[ni,0]),n=float(xy[ni,1]),source=rows[0]['source'] if rows else 'unknown')
  try:validation=validate_photo(photo,rows,directory,nominee)
  except Exception as e:validation=dict(status='failed',error=error_record('identity',e));photo={'views':[]}
  records.append(dict(capture_id=cid,nominee=nominee,photo=photo,validation=validation,exact_metadata=rows))
 sheets=globals().get('PHOTO_DATA',DATA)/'contact_sheets';sheets.mkdir(exist_ok=True);paths=[]
 for start in range(0,len(records),3):
  sheet=Image.new('RGB',(1600,1050),'white');d=ImageDraw.Draw(sheet)
  for row,record in enumerate(records[start:start+3]):
   y=row*350;cid=record['capture_id'];d.text((10,y+5),f'capture {cid} | {record["nominee"]["source"]} | EPSG2056 {record["nominee"]["e"]:.1f}, {record["nominee"]["n"]:.1f}',fill='black')
   for j,v in enumerate(record['photo'].get('views',[])):
    path=directory/'images'/f'{v["global_index"]}.jpg';im=Image.open(path).convert('RGB');im.thumbnail((390,290));sheet.paste(im,(j*400,y+30));d.text((j*400+5,y+325),f'{v["global_index"]} | support {v["n_usable"]}/64',fill='black')
  path=sheets/f'page_{start//3:02d}.jpg';sheet.save(path,quality=90);paths.append(str(path))
 save(OUT/'FINALIST_PHOTOS.json',dict(complete=True,proposal_sha256=sha(OUT/'NUMERICAL_SET_PROPOSALS.json'),records=records,contact_sheets=paths,photo_root=str(directory),visual_review_complete=False))
if __name__=='__main__':main()
