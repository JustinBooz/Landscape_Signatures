"""Bounded candidate prediction using accepted geographic heads; no fitting or release mutation."""
import os,sys,json,time,hashlib,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'graph_pipeline'))
import numpy as np
import torch
from explanatory_axes.multilevel import geographic as GEO
from explanatory_axes.multilevel.geo_result_compat import numerically_accepted
OUT=ROOT/'outputs/human_study_20261001/learned_comparative_sites_20261007';OUT.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
ATLAS=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001'
torch.set_num_threads(4)
def write(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
locs=json.loads((ATLAS/'locations.json').read_text());locs=[r for r in locs if np.isfinite([r['easting'],r['northing']]).all()]
write('candidates.json',locs);xy=torch.tensor([[r['easting'],r['northing']] for r in locs],dtype=torch.float64)
s=json.loads((BASE/'synthesis_2048_20261007/summary.json').read_text());chosen=[r for r in s['best_observed_per_length'] if r['length'] in [2048,4096,8192]]
receipts=[]
for row in chosen:
 length=int(row['length']);out=OUT/f'geographic_{length}.npy';rp=Path(row['result']);r=json.loads(rp.read_text());assert numerically_accepted(r)
 if out.exists() and (OUT/f'geographic_{length}.json').exists():continue
 t=time.time();write('status.json',dict(state='loading',length=length,unix=t));print('loading',length,rp,flush=True)
 heads,extra=GEO.load_head(rp.parent/'heads.pt','cpu');values=[]
 for a in range(0,len(xy),8):
  with torch.no_grad():v=heads.f(xy[a:a+8]).numpy()
  assert np.isfinite(v).all();values.append(v.copy())
  if a%80==0:print('scored',length,a,len(xy),flush=True)
 values=np.concatenate(values);np.save(out,values)
 rec=dict(length=length,ridge=row['ridge'],result=str(rp),head=str(rp.parent/'heads.pt'),training_identity=r['identity']['training'],result_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),prediction_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),shape=list(values.shape),seconds=time.time()-t,scope='Existing atlas candidates only; not a national representative sample',model='Frozen visual-reference geographic head, not joint optimization')
 write(f'geographic_{length}.json',rec);print('DONE',rec,flush=True);del heads,values;gc.collect()
write('status.json',dict(state='geographic_profiles_complete',candidates=len(xy),unix=time.time()))
