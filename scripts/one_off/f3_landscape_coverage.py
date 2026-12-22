#!/usr/bin/env python3
"""Retrospective F3-L span coverage on the registered covariance population."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from score_f3_landscape_panel import ROOT, BASE, sha, identity
sys.path.insert(0, str(ROOT/'graph_pipeline'))
from explanatory_axes.core import Moments
SPEC=ROOT/'v2/f3_landscape_coverage_20260924.md'

def coverage(basis, mean, moments):
    b=np.asarray(basis, dtype=float)
    u,s,_=np.linalg.svd(b, full_matrices=False)
    q=u[:, s > max(b.shape)*np.finfo(float).eps*s[0]] if len(s) and s[0]>0 else u[:,:0]
    c=moments.covariance(); delta=moments.mean-mean
    total=float(np.trace(c)); energy=total+float(delta@delta)
    projected=float(np.sum(q*(c@q))); shifted=projected+float(np.sum((delta@q)**2))
    assert total>0 and energy>0
    return dict(rank=q.shape[1], centered_fraction=projected/total,
                affine_projection_fraction=shifted/energy, total_variance=total,
                baseline_energy=energy)

def battery():
    rng=np.random.default_rng(24);x=rng.normal(size=(127,5));w=rng.uniform(.1,2,127)
    m=Moments(5);m.update(x,w);b=rng.normal(size=(5,2));mu=rng.normal(size=5)
    q=np.linalg.qr(b)[0];y=x-m.mean
    got=coverage(b,mu,m)
    assert np.allclose(got['centered_fraction'],np.sum(w[:,None]*(y@q)**2)/np.sum(w[:,None]*y*y))
    y=x-mu
    assert np.allclose(got['affine_projection_fraction'],np.sum(w[:,None]*(y@q)**2)/np.sum(w[:,None]*y*y))
    rotated=coverage(b@np.array([[2.,3.],[-1.,4.]]),mu,m)
    assert np.isclose(got['centered_fraction'],rotated['centered_fraction'])
    assert coverage(np.column_stack([b[:,0],b[:,0]]),mu,m)['rank']==1
    assert coverage(np.empty((5,0)),mu,m)['centered_fraction']==0
    return dict(direct_weighted_projection='pass',affine_projection='pass',
                span_invariance='pass',rank_deficiency='pass',zero_rank='pass')

def run(arm):
    checks=battery();d=BASE/arm;f=d/'complete.json';receipt=json.loads(f.read_text())
    assert receipt['complete'] and receipt['prepared_sha256']==sha(BASE/'prepared.json')
    for name,h in receipt['products'].items():assert sha(d/name)==h
    root=(ROOT/'graph_pipeline/outputs_v2_vitl_tunnel/explanatory_axes_20260924' if arm=='iso'
          else ROOT/'graph_pipeline/outputs_v2_vitl_rec/explanatory_axes_20260924')
    stats=json.loads((root/'stats.done.json').read_text());bundle=root/'input/bundle.json'
    assert sha(bundle)==stats['bundle']['sha256']
    meta=json.loads(bundle.read_text());assert identity(meta['source']['path'])==meta['source_identity']
    prepared=json.loads((BASE/'prepared.json').read_text())
    anchor_paths=[p for p in prepared['large_inputs'] if p.endswith(f'/{arm}_embeddings_normed.mmap') or p.endswith(f'/outputs_v2_vitl_{arm}/embeddings_normed.mmap')]
    assert len(anchor_paths)==1 and meta['source_identity']==prepared['large_inputs'][anchor_paths[0]],'Coverage covariance is from a different ViT-L reconstruction'
    mp=root/'moments.npz';assert sha(mp)==stats['products'][str(mp)]['sha256']
    with np.load(mp) as z:
        assert int(z['cursor'])==meta['n_selected']
        folds=[Moments.restore(z,f'f{i}_') for i in range(4)]
    assert [m.count for m in folds]==meta['split_counts']
    allm=Moments(len(folds[0].mean))
    for m in folds:allm.merge(m)
    assert allm.count==meta['n_selected']
    with np.load(d/f'{arm}_axes.npz') as z:b=z['basis'].astype(float);mu=z['mean']
    report=json.loads((d/'discovery_report.json').read_text());k=int(report['K'])
    records=[]
    for label,m in [('all_selected',allm)]+[(f'fold_{i}',m) for i,m in enumerate(folds)]:
        for n in range(b.shape[1]+1):
            records.append(dict(population=label,count=m.count,weight=m.weight,prefix=n,
                                numerical_prefix=(n==k),**coverage(b[:,:n],mu,m)))
    result=dict(complete=True,arm=arm,checks=checks,numerical_K=k,stored_columns=b.shape[1],
                population_rows=meta['n_selected'],weighting=meta['weighting'],
                population_provenance=meta['provenance'],records=records,
                inputs={str(p):sha(p) for p in [f,mp,bundle,root/'stats.done.json',SPEC,Path(__file__)]},
                scope='Selected-population retrospective orthogonal span coverage; not full-corpus coverage, independent validation, or semantic certification.')
    out=d/'coverage';out.mkdir(exist_ok=True)
    (out/'complete.tmp.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'complete.tmp.json').replace(out/'complete.json')
    print(arm,meta['n_selected'],'rows; numerical K',k,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iso','rec']);ap.add_argument('--check',action='store_true');a=ap.parse_args()
    if a.check:print(json.dumps(battery()))
    else:
        assert a.arm,'--arm required';run(a.arm)
