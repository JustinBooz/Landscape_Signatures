#!/usr/bin/env python3
"""Compare the paired Zürich 25/50 m core pilots on their common 50 m grid."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_city_core_v2_20260928/pilot'
OUT=BASE/'resolution_assessment.json'
KS=[5,10,20,50,100,200,500]

def load(cell):
    root=BASE/f'{cell}m/zurich/window_00'
    z=np.load(root/'n00030_labels.npz')
    lattice=np.load(root/'lattice.npz')
    H=int(lattice['H']);W=int(lattice['W'])
    rasters={}
    for K in KS:
        full=np.full(H*W,-1,np.int32)
        full[z['cells']]=z['labels'][list(z['K']).index(K)]
        rasters[K]=full.reshape(H,W)
    return root,z,lattice,rasters

r25,z25,l25,m25=load(25)
r50,z50,l50,m50=load(50)
pad25=round(7000/25);pad50=round(7000/50)
rows=[]
for K in KS:
    a=m25[K][pad25:-pad25,pad25:-pad25]
    b=m50[K][pad50:-pad50,pad50:-pad50]
    # Four 25 m subcells vote for the corresponding 50 m cell. Ties use the
    # first deterministic row-major label; ARI is invariant to label identity.
    blocks=a.reshape(b.shape[0],2,b.shape[1],2).transpose(0,2,1,3).reshape(*b.shape,4)
    down=np.empty(b.shape,np.int32)
    for i in range(b.shape[0]):
        for j in range(b.shape[1]):
            values,counts=np.unique(blocks[i,j][blocks[i,j]>=0],return_counts=True)
            down[i,j]=values[np.argmax(counts)] if len(values) else -1
    for width in (15,10,5):
        side=width*20;start=(b.shape[0]-side)//2;stop=start+side
        aa=down[start:stop,start:stop];bb=b[start:stop,start:stop]
        valid=(aa>=0)&(bb>=0)
        rows.append(dict(width_km=width,K=K,
                         adjusted_rand_25m_vs_50m=float(adjusted_rand_score(aa[valid],bb[valid])),
                         valid_50m_cells=int(valid.sum()),regions_25m=int(np.unique(aa[valid]).size),
                         regions_50m=int(np.unique(bb[valid]).size)))

def metrics(root):
    d=pd.read_parquet(root/'n00030_levels.parquet')
    return d[d.K.isin(KS)][['K','stability_mean','capture_sensitivity_mean',
                            'source_reweight_sensitivity_mean','direction_weighting_sensitivity_mean',
                            'sharpness','cells_min','images_min']].to_dict('records')

def support_summary(z,cell):
    H=round(15000/cell);side=(2*z['resolution']+1)*cell
    full=side.reshape(H,H)
    out={}
    for width in (15,10,5):
        n=round(width*1000/cell);start=(H-n)//2;q=full[start:start+n,start:start+n]
        out[str(width)]=dict(median_m=float(np.median(q)),p90_m=float(np.percentile(q,90)))
    return out

result=dict(
    status='paired pilot complete',city='Zürich',support_level=30,
    comparison=rows,metrics_25m=metrics(r25),metrics_50m=metrics(r50),
    effective_support_25m=support_summary(z25,25),
    effective_support_50m=support_summary(z50,50),
    decision_rule='Adopt 25 m only if it produces reproducible additional boundaries: acceptable robustness at the added cuts and material agreement with the independently binned 50 m field. Otherwise use 50 m as the production lattice. No threshold is silently converted into a scientific resolution claim.',
)
OUT.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
