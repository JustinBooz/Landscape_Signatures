#!/usr/bin/env python3
"""Audit retained full-population exchanges around C and recover exact previews."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HS_RUN']=''
os.environ['HS_ELIGIBILITY']='T3_quality_vehicle_pano_summer'
os.environ['HS_URBAN_PROXY']='built_population_0.9'
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='2'
import sys,json
from pathlib import Path
ROOT=Path('/home/jubooz/landscape_signatures')
sys.path.insert(0,str(ROOT/'v2_data/engineering/human_study_finish_20261014'))
import human_study_database_search_20261014 as s
from human_study_reselection_photos_20261013 import metadata,recover,validate_photo,write,sha,clean
import numpy as np
from PIL import Image,ImageDraw
OUT=ROOT/'outputs/human_study_20261001/option_c_expansion_20261015'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_option_c_expansion_20261015')

def main():
 OUT.mkdir(exist_ok=True,parents=True);DATA.mkdir(exist_ok=True,parents=True)
 src=ROOT/'outputs/human_study_20261001/full_database_sets_20261014/run_T3_quality_vehicle_pano_summer__built_population_0.9/pass_11/COMPLETE.json'
 d=json.loads(src.read_text());base=d['states'][0];assert base==[945321,1211942,1085841,246445,65545,1190628]
 db=s.Database();ids=sorted({c for c in base}|{r['capture_id'] for slot in d['exchange_lists'][0] for r in slot});vals=db.anchors(ids);ix={c:i for i,c in enumerate(ids)}
 def arrays(st):
  idx=[ix[c] for c in st]+list(range(len(ids),len(ids)+4));return [v[idx] for v in vals]
 rows=[]
 for slot,candidates in enumerate(d['exchange_lists'][0]):
  for rank,r in enumerate(candidates):
   cid=r['capture_id'];st=base.copy();st[slot]=cid;p,q,e,g,source,year,xy=arrays(st)
   delta=s.distances(p,q,e,g,p,q,e,g);delta[np.arange(10),np.arange(10)]=0;score=float(s.direct(delta,source,year));assert abs(score-r['balanced'])<2e-6
   row=int(db.lookup[cid]);rows.append(dict(slot=slot,rank=rank,capture_id=cid,base_capture_id=base[slot],unchanged=cid==base[slot],set_capture_ids=st,score=score,retained_score_ratio=score/d['base_scores'][0],e=float(xy[slot,0]),n=float(xy[slot,1]),distance_to_replaced_site_m=float(np.linalg.norm(xy[slot]-db.xy[db.lookup[base[slot]]])),provisional_urban=bool(db.urban[row]),provisional_periurban=bool(db.peri[row]),source=int(source[slot]),year=float(year[slot])))
 write(OUT/'C_EXCHANGE_AUDIT.json',dict(complete=True,source=str(src),source_sha256=sha(src),source_counts=d['counts'],base=base,base_score=d['base_scores'][0],records=rows,scope='All retained 16 outputs per slot from the completed full-population scan, independently re-scored. No new search or small-pool optimum claimed. Current variants are conditional one-scene substitutions around user-favored C, not a claim that five singles must remain fixed in future sets.'))
 # Photo-review budget follows the user's preference, without changing the previous searchable population.
 review=[]
 for slot in [0,2,4]:
  review.extend([r for r in rows if r['slot']==slot and not r['unchanged']][:6])
 wanted=sorted(set(r['capture_id'] for r in review));folder=DATA/'c_alternative_photos';folder.mkdir(exist_ok=True,parents=True)
 exact=metadata(wanted);photos,errors=recover(wanted,folder,False);records=[]
 for cid in wanted:
  nom=next(r for r in review if r['capture_id']==cid);nom=dict(nom,source=exact[cid][0]['source'])
  validation=validate_photo(photos[cid],exact[cid],folder,nom)
  records.append(dict(capture_id=cid,photo=photos[cid],exact_metadata=exact[cid],validation=validation,proposal=nom))
 sheets=[]
 for start in range(0,len(records),3):
  image=Image.new('RGB',(1600,1020),'white');draw=ImageDraw.Draw(image)
  for j,r in enumerate(records[start:start+3]):
   y=j*340;pr=r['proposal'];draw.text((10,y+4),f"{r['capture_id']} slot {pr['slot']+1} score {pr['score']:.5f} displacement {pr['distance_to_replaced_site_m']:.0f}m",fill='black')
   for k,v in enumerate(r['photo'].get('views',[])[:4]):
    f=folder/'images'/f"{v['global_index']}.jpg"
    if not f.exists():continue
    im=Image.open(f).convert('RGB');im.thumbnail((390,275));image.paste(im,(k*400,y+28));draw.text((k*400+5,y+310),f"{v['global_index']} | support {v['n_usable']}/64",fill='black')
  f=folder/f'page_{start//3:02d}.jpg';image.save(f,quality=90);sheets.append(str(f))
 write(OUT/'C_ALTERNATIVE_PHOTOS.json',dict(complete=True,records=records,contact_sheets=sheets,photo_root=str(folder),review_scope='First six retained alternatives for each of C urban/periurban slots 1,3,5; 18 capture outputs, not an eligibility restriction.',visual_review_complete=False))
 print('C_ALTERNATIVES',len(rows),'independent scalar checks;',len(records),'exact photo identities; sheets',sheets,flush=True)

if __name__=='__main__':main()
