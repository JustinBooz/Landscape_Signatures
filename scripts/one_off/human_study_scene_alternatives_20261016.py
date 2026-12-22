#!/usr/bin/env python3
"""Recover every retained C exchange for exact scene review; no new search or fit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import json, shutil, argparse
from pathlib import Path
from PIL import Image, ImageDraw
from human_study_reselection_photos_20261013 import metadata,recover,validate_photo,write,sha
ROOT=Path('/home/jubooz/landscape_signatures')
OUT=ROOT/'outputs/human_study_20261001/scene_alternatives_20261016'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_scene_alternatives_20261016')
PRIOR=ROOT/'outputs/human_study_20261001/option_c_expansion_20261015'

def main():
 OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
 audit=json.loads((PRIOR/'C_EXCHANGE_AUDIT.json').read_text())
 assert audit['complete'] and sha(Path(audit['source']))==audit['source_sha256']
 ids=sorted({r['capture_id'] for r in audit['records']})
 folder=DATA/'photos';folder.mkdir(exist_ok=True)
 old=json.loads((PRIOR/'C_ALTERNATIVE_PHOTOS.json').read_text())
 # Copy, never change, the previous independently identity-checked cache.
 for sub in ['images','capture_manifests']:
  src=Path(old['photo_root'])/sub
  if src.exists():shutil.copytree(src,folder/sub,dirs_exist_ok=True)
 metapath=OUT/'EXACT_METADATA.json'
 if not metapath.exists():write(metapath,metadata(ids))
 exact={int(k):v for k,v in json.loads(metapath.read_text()).items()}
 photos,errors=recover(ids,folder,False);records=[]
 for cid in ids:
  proposal=next(r for r in audit['records'] if r['capture_id']==cid)
  nom=dict(proposal,source=exact[cid][0]['source'])
  validation=validate_photo(photos[cid],exact[cid],folder,nom)
  records.append(dict(capture_id=cid,photo=photos[cid],exact_metadata=exact[cid],validation=validation,proposal=proposal))
 records.sort(key=lambda r:(r['proposal']['slot'],r['proposal']['rank']))
 sheets=[]
 for start in range(0,len(records),3):
  im=Image.new('RGB',(1600,1020),'white');draw=ImageDraw.Draw(im)
  for j,r in enumerate(records[start:start+3]):
   y=j*340;p=r['proposal'];draw.text((10,y+5),f"CID {r['capture_id']} | slot {p['slot']+1} | rank {p['rank']} | score {p['score']:.5f}",fill='black')
   for k,v in enumerate(r['photo']['views']):
    f=folder/'images'/f"{v['global_index']}.jpg"
    with Image.open(f) as pic:
     pic=pic.convert('RGB');pic.thumbnail((390,275));im.paste(pic,(k*400,y+28))
    draw.text((k*400+5,y+310),f"{v['global_index']} | {v['n_usable']}/64",fill='black')
  p=folder/f'page_{start//3:02d}.jpg';im.save(p,quality=92);sheets.append(str(p))
 write(OUT/'PHOTOS.json',dict(complete=not errors,records=records,photo_root=str(folder),contact_sheets=sheets,errors=errors,source_sha256=sha(PRIOR/'C_EXCHANGE_AUDIT.json'),scope='All 96 retained C exchanges, including its six originals. These are outputs of the completed full-population search, not a new all-database preference search.'))
 print('COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
