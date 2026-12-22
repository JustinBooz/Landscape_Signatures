#!/usr/bin/env python3
"""Evaluate frozen photograph judgments against frozen regional mask bytes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import build_exterior_mask_v1 as M
from compile_exterior_mask_v1_labels import sha
BASE=M.OUT/'validation'

def metrics(a):
    # E retained, E total, C retained, C total
    e,et,c,ct=a.sum(axis=0)
    return np.array([e/et if et else np.nan,1-c/ct if ct else np.nan,c/(e+c) if e+c else np.nan])

def main():
    receipt=json.loads((BASE/'cell_labels/complete.json').read_text())
    for p,h in receipt['products'].items():assert sha(p)==h
    q=pd.read_parquet(BASE/'cell_labels/cells.parquet')
    p=pd.read_parquet(BASE/'cell_labels/photos.parquet').sort_values('global_index')
    gids=p.global_index.to_numpy();y=q.pivot(index='global_index',columns='cell',values='visual_label').loc[gids].to_numpy()
    out={'complete':True,'pass':False,'scope':'One-reader source-balanced 80-photo prospective audit; not corpus prevalence or zero contamination','mask_complete_sha256':sha(M.OUT/'complete.json'),'labels_complete_sha256':sha(BASE/'cell_labels/complete.json'),'script_sha256':sha(__file__),'arms':{}}
    keys=['exterior_retention','confound_removal','retained_known_confound_fraction']
    for arm in ['primary','relaxed','strict']:
        bits=np.load(M.OUT/f'{arm}_bits.npy',mmap_mode='r')[gids]
        keep=((bits[:,None]>>np.arange(64,dtype=np.uint64))&1).astype(bool)
        keep[keep.sum(axis=1)<8]=False
        a=np.column_stack([((y=='E')&keep).sum(1),(y=='E').sum(1),((y=='C')&keep).sum(1),(y=='C').sum(1)])
        m=metrics(a);rng=np.random.default_rng(20260925)
        boot=np.array([metrics(a[rng.integers(0,len(a),len(a))]) for _ in range(5000)])
        lo,hi=np.nanquantile(boot,[.025,.975],axis=0)
        passed=bool(m[0]>=.80 and m[1]>=.75 and m[2]<=.10)
        result={'point_pass':passed,'metrics':{k:{'value':float(v),'photo_bootstrap_95':[float(l),float(h)]} for k,v,l,h in zip(keys,m,lo,hi)},'counts':dict(zip(['retained_E','total_E','retained_C','total_C'],map(int,a.sum(0)))),'per_source':{},'per_view':{},'retained_no_exterior':[],'bits_sha256':sha(M.OUT/f'{arm}_bits.npy')}
        for field in ['source','whole_view']:
            for value in p[field].unique():
                ix=p[field].to_numpy()==value
                result['per_source' if field=='source' else 'per_view'][value]={'photos':int(ix.sum()),'counts':a[ix].sum(0).tolist(),'metrics':dict(zip(keys,[None if np.isnan(v) else float(v) for v in metrics(a[ix])]))}
        for i,g in enumerate(gids):
            if not (y[i]=='E').any() and keep[i].any():result['retained_no_exterior'].append({'global_index':int(g),'kept_cells':np.where(keep[i])[0].tolist(),'reason':p.iloc[i].reason})
        result['confidence_bounds_pass']=bool(lo[0]>=.8 and lo[1]>=.75 and hi[2]<=.1)
        out['arms'][arm]=result
    out['pass']=out['arms']['primary']['point_pass']
    out['provisional']=out['pass'] and not out['arms']['primary']['confidence_bounds_pass']
    (BASE/'mask_validation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
