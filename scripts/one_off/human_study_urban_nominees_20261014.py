#!/usr/bin/env python3
"""Bounded metadata nomination of urban-coverage additions; no model fitting.

Ranks built footprint and resident density jointly in the existing reference
bank. These are review nominations, never automatic urban scene labels.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/urban_revision_20261014'
OUT.mkdir(parents=True,exist_ok=True)
AN=Path('/home/jubooz/.cache/landscape-signatures/national-structure-20261013')
NAT=Path('/media/jubooz/DISK_4/study_panel_20261010/national')
META=Path('/media/jubooz/EXTERNAL_3/human_study_preparation_20261007/national_v1/captures')
t=time.monotonic()
receipt=json.loads((AN/'MEMBERSHIPS_COMPLETE.json').read_text())
mb=receipt['artifacts']['bank_metadata'];mp=Path(mb['path'])
assert hashlib.sha256(mp.read_bytes()).hexdigest()==mb['sha256']
m=pd.read_parquet(mp);ids=m.capture_id.to_numpy(np.int64)
nid=np.load(NAT/'capture_id.npy',mmap_mode='r')
lookup=np.full(9945391,-1,np.int32);lookup[nid]=np.arange(len(nid),dtype=np.int32)
nr=lookup[ids];assert (nr>=0).all() and np.array_equal(nid[nr],ids)
env=np.array(np.load(NAT/'env10.npy',mmap_mode='r')[nr],dtype=np.float64)
border=np.load(NAT/'border.npz')['border_distance_m'][nr]
eligible=(border>=1024)&(m.split.to_numpy()!=2)&np.isfinite(env).all(1)
ranks=np.zeros((len(ids),2))
for j,k in enumerate([0,9]):
    ref=np.sort(env[eligible,k]);ranks[:,j]=(np.searchsorted(ref,env[:,k],'left')+np.searchsorted(ref,env[:,k],'right'))/(2*len(ref))
score=ranks.min(1)
rows=np.flatnonzero(eligible)
order=rows[np.lexsort((ids[rows],-ranks[rows].mean(1),-score[rows]))]
picked=[];coordinates=[]
# Eight geographic blocks, then four Apple acquisitions for source-matched
# alternatives. Separate budgets are documented; neither source is ineligible.
for source,budget in [(None,8),('apple',4)]:
    n=0
    for i in order:
        if source is not None and str(m.iloc[i].source_name)!=source:continue
        coordinate=np.array([m.iloc[i].capture_e,m.iloc[i].capture_n])
        if any(np.linalg.norm(coordinate-previous)<10000 for previous in coordinates):continue
        coordinates.append(coordinate);picked.append(int(i));n+=1
        if n==budget:break
rows=[]
cols=['capture_id','municipality_name_2025','canton_2025','municipality_polygon_match_count','year','date_resolution']
for block in sorted(set(int(ids[i])//50000 for i in picked)):
    wanted=[int(ids[i]) for i in picked if int(ids[i])//50000==block]
    rows.extend(pd.read_parquet(META/f'part-{block:05d}.parquet',columns=cols,filters=[('capture_id','in',wanted)]).to_dict('records'))
loc={r['capture_id']:r for r in rows};nom=[]
fields=json.loads((NAT/'TABLE.json').read_text())['env_fields']
for i in picked:
    q=m.iloc[i];v=loc[int(ids[i])]
    nom.append(dict(capture_id=int(ids[i]),bank_row=i,national_row=int(nr[i]),e=float(q.capture_e),n=float(q.capture_n),
        source=str(q.source_name),support_fraction=float(q.support_fraction),supported_views=int(q.n_supported_views),
        municipality=str(v['municipality_name_2025']),canton=str(v['canton_2025']),
        environmental_context1024=dict(zip(fields,env[i].tolist())),built_reference_rank=float(ranks[i,0]),
        population_reference_rank=float(ranks[i,1]),min_joint_rank=float(score[i]),
        screen_border_distance_m=float(border[i]),visual_classification='pending exact photograph review'))
d=dict(schema='urban-coverage-nomination-v1',complete=True,nominees=nom,eligible_bank_rows=int(eligible.sum()),
    rule='Rank by minimum of built footprint/population reference-bank midranks, then their mean and capture ID; each nominee at least10km from earlier nominees. First8 all-source nominees plus4 additional Apple nominees for matched-source alternatives. Review budgets and10km diversity are operational choices, not definitions of urbanity.',
    scope='262144 existing bank, split2 excluded, Swiss raster border>=1024m, finite ten-field environmental context. All canonical coordinates remain potentially eligible.',
    bank_metadata_binding=mb,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=time.monotonic()-t,
    model_fits=0,gpu_used=False,profile_scan=False)
(OUT/'URBAN_NOMINEES.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
(OUT/'urban_ids.json').write_text(json.dumps([r['capture_id'] for r in nom]))
print(json.dumps(nom,ensure_ascii=False,indent=2))
