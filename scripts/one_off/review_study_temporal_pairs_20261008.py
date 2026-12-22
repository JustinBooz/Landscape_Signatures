#!/usr/bin/env python3
"""Bounded source-pixel review sheets; no model evaluation or semantic score."""
import io,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
import pillow_heif
from streetlevel import lookaround
import study_temporal_candidates_20261008 as M

def choose():
 seeds={s['site']:s for s in json.loads((M.OUT/'seeds.json').read_text())}
 picks=[]
 for name in ['papieri','suurstoffi','franklin']:
  d=pd.read_parquet(M.OUT/'sites'/name/'pairs_v2.parquet')
  if name=='papieri':d=d[(d.before_year==2021)&(d.after_year==2024)&d.same_provider]
  else:d=d[(d.before_year<=2014)&(d.after_year>=2021)]
  if name=='franklin':d=d[d.after_year>=2024]
  se,sn=M.TR.transform(seeds[name]['lon'],seeds[name]['lat'])
  d=d.copy();d['centre_dist']=np.hypot(d.before_e-se,d.before_n-sn)
  r=json.loads(d.sort_values(['centre_dist','separation_m']).iloc[0].to_json(double_precision=15));r['site']=name;picks.append(r)
 M.dump(M.OUT/'review_selection.json',dict(rule='purposive feasibility: oldest pre-2015 where available, post-2023 at Franklin; 2021/2024 Apple at Papieri; nearest query centre then least displacement; not national or visual ranking',pairs=picks))
 return picks

def apple(r,prefix,s,dest):
 pid=r[prefix+'_pano_id'];bid=r[prefix+'_build_id'];photos=[]
 for face in range(4):
  p=dest/f'apple_{pid}_{bid}_f{face}.heic'
  if not p.exists():
   data=lookaround.get_panorama_face((int(pid),int(bid)),face,3,lookaround.Authenticator(),session=s)
   p.write_bytes(data)
  photos.append((Image.open(p).convert('RGB'),dict(path=str(p),sha256=M.sha(p),face=face)))
 return photos

def google(r,prefix,s,dest):
 pid=r[prefix+'_pano_id'];p=M.history(s,pid);assert p
 # Existing project endpoint for source tiles; assemble actual image size, no thumbnails.
 zoom=2;w,h=p.image_sizes[zoom].x,p.image_sizes[zoom].y;tw,th=p.tile_size.x,p.tile_size.y
 im=Image.new('RGB',(w,h));receipt=[]
 for x in range(math.ceil(w/tw)):
  for y in range(math.ceil(h/th)):
   q=dest/f'google_{pid}_z{zoom}_{x}_{y}.jpg'
   if not q.exists():
    u=f'https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={pid}&x={x}&y={y}&zoom={zoom}&nbt=1&fover=2'
    q.write_bytes(s.get(u).content)
   tile=Image.open(q).convert('RGB');im.paste(tile,(x*tw,y*th));receipt.append(dict(path=str(q),sha256=M.sha(q)))
 return [(im,dict(tiles=receipt,heading_rad=p.heading,date=str(p.date),image_size=[w,h]))]

def main():
 pillow_heif.register_heif_opener();s=M.Session();s.headers.update(M.HEADERS)
 picks=choose();reports=[]
 for r in picks:
  dest=M.OUT/'review'/r['site'];dest.mkdir(parents=True,exist_ok=True)
  canvas=Image.new('RGB',(1600,680),'white');draw=ImageDraw.Draw(canvas);row_receipts=[]
  for yi,prefix in enumerate(['before','after']):
   photos=(apple if r[prefix+'_provider']=='apple' else google)(r,prefix,s,dest)
   for k,(im,receipt) in enumerate(photos):
    if len(photos)==1: im=im.resize((1600,290));canvas.paste(im,(0,yi*340+38))
    else:
     im.thumbnail((398,290));canvas.paste(im,(k*400,yi*340+38));draw.text((k*400+4,yi*340+20),f'raw face {k}, independent camera orientation',fill='black')
    row_receipts.append(dict(prefix=prefix,provider=r[prefix+'_provider'],pano_id=r[prefix+'_pano_id'],source=receipt))
   draw.text((6,yi*340+3),f'{r["site"]} | {prefix}: {r[prefix+"provider"] if prefix+"provider" in r else r[prefix+"_provider"]} {r[prefix+"_date"]} | displacement {r["separation_m"]:.2f} m',fill='black')
  p=dest/'unregistered_contact_sheet.jpg';canvas.save(p,quality=92)
  reports.append(dict(site=r['site'],pair=r,source_images=row_receipts,sheet=str(p),sheet_sha256=M.sha(p),status='source faces/equirect only, not orientation-registered study stimuli'))
  M.dump(dest/'receipt.json',reports[-1]);print(r['site'],p,flush=True)
 M.dump(M.OUT/'pixel_review_receipts.json',dict(script_sha256=M.sha(__file__),panels=reports))

if __name__=='__main__':main()
