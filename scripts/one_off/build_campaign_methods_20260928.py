"""Illustrate the measured patch-to-place path using one audited corpus image.

No refitting, invented atom names, or screenshot-based data reconstruction.
"""
from pathlib import Path
import json,shutil,hashlib
from collections import defaultdict
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
OUT=BASE/'campaign_findings_20260927'
ASSETS=OUT/'methods_assets';ASSETS.mkdir(exist_ok=True)
GALLERY=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/mapped_directional_galleries_U4E8_20260928'
FLAT=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
ROW=6026158;DIRECTION=9;SELECTED=[1533,279,732]
receipt=json.loads((GALLERY/'verify_complete.json').read_text())
assert receipt['complete'] and receipt['rows_covered']==106 and receipt['scope']=='gallery'
candidates=pd.read_parquet(GALLERY/'candidates.parquet');rec=candidates[candidates.global_index==ROW].iloc[0]
assert rec.eligible and rec.direction==DIRECTION and rec.label=='L01'
bits=int(rec.E_bits_hex,16)
frozen=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy',mmap_mode='r')
assert bits==int(frozen[ROW]) and bits.bit_count()==62
examples=json.loads((OUT/'global_axis_pairs/examples/examples.json').read_text())
side=next(s for d in examples if d['direction']==DIRECTION for s in d['sides'] if s['label']=='L01')
assert side['image']['original_global_index']==ROW and side['image']['retained_regions']==62
assert side['image']['image_uid']==rec.image_uid
ptr=np.load(FLAT/'indptr.npy',mmap_mode='r')
indices=np.memmap(FLAT/'indices_uint16.mmap',dtype=np.uint16,mode='r')
values=np.memmap(FLAT/'values_uint16.mmap',dtype=np.uint16,mode='r')
score_fit=BASE/'token_scores_r1024'
direction_vector=np.load(score_fit/'axes_f32.npy',mmap_mode='r')[:,DIRECTION-1]
direction_offset=float(np.load(score_fit/'offset_f32.npy',mmap_mode='r')[DIRECTION-1])
terms={1533:'clear blue sky',279:'mountainous region',732:'dirt path'}
concepts=pd.read_parquet(BASE/'concept_atlas/concepts.parquet')
for atom,term in terms.items():
 q=concepts[(concepts.object_kind=='atom')&(concepts.object==f'a{atom}')]
 assert term in set(q.wording)
patches=[];pooled=defaultdict(float);patch_scores=[]
for cell in range(64):
 kept=bool(bits>>cell&1)
 start,end=int(ptr[ROW*64+cell]),int(ptr[ROW*64+cell+1])
 ids=np.asarray(indices[start:end],dtype=np.uint16)
 strengths=np.asarray(values[start:end],dtype=np.uint16).view(np.float16).astype(np.float32)
 assert len(ids)==len(strengths)
 top=np.argsort(-strengths)[:5] if kept else []
 if kept:
  for atom,strength in zip(ids,strengths):pooled[int(atom)]+=float(strength)/62
  norm=float(np.linalg.norm(strengths))
  score=float(np.dot(strengths,direction_vector[ids])/norm-direction_offset) if norm>0 else None
  if score is not None:patch_scores.append(score)
 else:score=None
 patches.append(dict(cell=cell,row=cell//8+1,column=cell%8+1,retained=kept,
  active_atoms=int(len(ids)) if kept else None,
  direction_score=score,
  selected={str(atom):float(strengths[np.flatnonzero(ids==atom)[0]]) if kept and np.any(ids==atom) else 0 for atom in SELECTED},
  top=[dict(atom=int(ids[i]),strength=round(float(strengths[i]),5)) for i in top]))
assert sum(x['retained'] for x in patches)==62
assert len(patch_scores)==62 and abs(np.mean(patch_scores)-side['actual_score'])<0.0001
photo=OUT/'global_axis_pairs/images/6026158.jpg';assert photo.exists()
shutil.copy2(photo,ASSETS/'ridge_original.jpg')
geo=BASE/'direction_atlas_r1024/maps/d009.png';shutil.copy2(geo,ASSETS/'direction9_national.png')
locations=OUT/'global_axis_pairs/examples/d009_locations.svg';shutil.copy2(locations,ASSETS/'direction9_examples.svg')
photo_sha=hashlib.sha256(photo.read_bytes()).hexdigest()
info=dict(image_id=ROW,image_uid=rec.image_uid,source=str(side['image']['source']),place=side['image']['name'],direction=DIRECTION,axis_score=side['actual_score'],retained=62,total=64,patches=patches,
 selected_atoms=[dict(atom=a,term=terms[a],mean_strength=pooled[a]) for a in SELECTED],
 top_scene_profile=[dict(atom=a,mean_strength=x) for a,x in sorted(pooled.items(),key=lambda y:-y[1])[:8]],
 photo_sha256=photo_sha,mask_hex=rec.E_bits_hex,
 direction_score_recomputed=float(np.mean(patch_scores)),
 note='Atom strengths are stored sparse ViT-L region-code activations for this original corpus row. Each direction score uses the L2-normalized code projected on the exact fitted direction and centered by the stored offset, then averaged over the 62 retained cells. Selected words are verbatim automatically recorded caption associations, not validated object names. Scene profile is the mean of each retained patch atom activation; the separate whole-image scene dictionary is not reconstructed by this mean.')
(ASSETS/'measured_example.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
template=(ROOT/'scripts/one_off/methods_illustrated_template.html').read_text()
page=template.replace('__METHOD_DATA__',json.dumps(info,ensure_ascii=False).replace('</','<\\/')).replace('__SCENE_PLACE__',str(info['place'])).replace('__SCENE_SCORE__',f'{info["axis_score"]:+.3f}')
(OUT/'methods.html').write_text(page)
print(json.dumps(dict(page=str(OUT/'methods.html'),row=ROW,retained=62,photo_sha256=photo_sha),indent=2))
