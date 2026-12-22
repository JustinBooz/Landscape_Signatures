#!/usr/bin/env python3
"""Descriptive subspace and independently aligned score comparison of F3-L arms."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from common_caption_control_diagnostic import corr,sha,ROOT
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924'

def subspace(a,b):
    # SVD rank handling avoids QR inventing unsupported directions for rank deficiency.
    def span(x):
        u,s,_=np.linalg.svd(x,full_matrices=False)
        return u[:,s>max(x.shape)*np.finfo(float).eps*s[0]] if len(s) and s[0]>0 else u[:,:0]
    qa,qb=span(np.asarray(a,float)),span(np.asarray(b,float))
    cs=np.linalg.svd(qa.T@qb,compute_uv=False)
    return dict(rank_a=qa.shape[1],rank_b=qb.shape[1],cosines=np.clip(cs,0,1).tolist())

def matching(x,y,w):
    c=corr(x,y,w);assert np.isfinite(c).all(),'Constant score in matching'
    i,j=linear_sum_assignment(-np.abs(c))
    return i,j,np.where(c[i,j]>=0,1.,-1.)

def battery():
    rng=np.random.default_rng(42);x=rng.normal(size=(200,3));y=x[:,[2,0,1]]*[-1,1,-1]
    i,j,s=matching(x,y,np.ones(len(x)))
    assert np.array_equal(j,[1,2,0]) and np.array_equal(s,[1,-1,-1])
    assert np.allclose(x[:,i],y[:,j]*s)
    a=rng.normal(size=(9,3));q=np.linalg.qr(rng.normal(size=(3,3)))[0]
    assert np.allclose(subspace(a,a@q)['cosines'],1)
    assert subspace(np.column_stack([a[:,0],a[:,0]]),a)['rank_a']==1
    return dict(signed_permutation='pass',rotation_invariance='pass',rank_deficiency='pass')

def main():
    checks=battery();frames={};pools={};identities={}
    for arm in ['rec','iso','lo']:
        d=BASE/arm;fit=json.loads((d/'complete.json').read_text());score=json.loads((d/'common_panel/complete.json').read_text())
        assert score['fit_receipt_sha256']==sha(d/'complete.json')
        for n,h in fit['products'].items():assert sha(d/n)==h
        for n,h in score['products'].items():assert sha(d/'common_panel'/n)==h
        with np.load(d/f'{arm}_axes.npz') as z:basis=z['basis'].astype(float)
        frames[arm]=(basis,np.load(d/'common_panel'/f'{arm}.npy').astype(float))
        pools[arm]=pd.read_parquet(d/'common_panel/pool.parquet');identities[arm]=sha(d/'common_panel/complete.json')
    pool=pools['rec']
    assert all(p.image_uid.equals(pool.image_uid) for p in pools.values())
    observed=np.logical_and.reduce([np.isfinite(x).all(1) for _,x in frames.values()])
    w=pool.scene_weight.to_numpy();fit=observed&pool.fold.isin([0,1]).to_numpy();test=observed&pool.fold.isin([2,3]).to_numpy()
    reports=[]
    for arm in ['iso','lo']:
        for k in [16,32,64,128]:
            a,x=frames['rec'];b,y=frames[arm]
            if min(a.shape[1],b.shape[1])<k:continue
            i,j,sign=matching(x[fit,:k],y[fit,:k],w[fit])
            testc=corr(x[test,:k],y[test,:k],w[test])
            reports.append(dict(arm=arm,k=k,subspace=subspace(a[:,:k],b[:,:k]),fit_rows=int(fit.sum()),test_rows=int(test.sum()),matches=[dict(rec_axis_0based=int(ii),arm_axis_0based=int(jj),sign=int(s),test_correlation=float(testc[ii,jj]*s)) for ii,jj,s in zip(i,j,sign)]))
    out=BASE/'frame_comparison';out.mkdir(exist_ok=True)
    result=dict(complete=True,checks=checks,inputs=identities,script_sha256=sha(__file__),comparisons=reports,scope='Diagnostic rank grid, not admitted dimensions. Native regional coordinate subspace angles; score matching learned on caption folds 0/1 and evaluated on 2/3, retrospective relative to axis discovery. Stability cannot certify landscape meaning; paired axes are not causal correspondences.')
    (out/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
