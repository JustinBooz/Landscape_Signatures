#!/usr/bin/env python3
"""Same-cohort held-out PCA coverage and leading-span comparison."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
BASE=GP/'outputs_v2_vitl_regionfirst_geometry'
NEW=BASE/'explanatory_axes_20260924'
OLD=BASE/'explanatory_axes_matched_baseline_20260925'
OUT=BASE/'matched_axis_comparison_20260925'
SPEC=ROOT/'v2/region_first_matched_axis_control_20260925.md'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    assert (NEW/'fit.done.json').exists() and (OLD/'fit.done.json').exists()
    same=[]
    for name in ('uids','xy','place','weights','folds'):
        a=np.load(NEW/'input'/f'{name}.npy',mmap_mode='r')
        b=np.load(OLD/'input'/f'{name}.npy',mmap_mode='r')
        assert np.array_equal(a,b),name
        same.append(name)
    nrows=np.load(NEW/'input/rows.npy',mmap_mode='r')
    brows=np.load(OLD/'input/rows.npy',mmap_mode='r')
    original=np.load(BASE/'original_row.npy',mmap_mode='r')
    assert np.array_equal(original[nrows],brows)
    n=json.loads((NEW/'geometry.json').read_text())
    b=json.loads((OLD/'geometry.json').read_text())
    assert n['n_train']==b['n_train'] and n['weight']==b['weight']
    with np.load(NEW/'geometry.npz',allow_pickle=False) as z:
        qn=z['basis'];ln=z['eigenvalues']
    with np.load(OLD/'geometry.npz',allow_pickle=False) as z:
        qb=z['basis'];lb=z['eigenvalues']
    assert qn.shape==qb.shape==(1024,1024)
    spans={}
    for k in (8,16,32,64,128,256):
        singular=np.linalg.svd(qn[:,:k].T@qb[:,:k],compute_uv=False)
        spans[str(k)]=dict(mean_squared_cosine=float(np.mean(singular**2)),
            median_principal_angle_deg=float(np.median(np.degrees(
                np.arccos(np.clip(singular,-1,1))))),
            worst_principal_angle_deg=float(np.degrees(np.arccos(
                np.clip(singular.min(),-1,1)))))
    coverage={}
    for fold in ('train','validation','test'):
        x=n['coverage'][fold];y=b['coverage'][fold]
        coverage[fold]={
            'region_first_total_variance':x['total_variance'],
            'matched_baseline_total_variance':y['total_variance'],
            'region_first_K_centred':x['K_centred'],
            'matched_baseline_K_centred':y['K_centred'],
            'centred_coverage':{str(k):dict(region_first=float(x['centred'][k-1]),
                matched_baseline=float(y['centred'][k-1]),
                difference=float(x['centred'][k-1]-y['centred'][k-1]))
                for k in (8,16,32,64,128,256)},
        }
    OUT.mkdir(exist_ok=True)
    report=dict(complete=True,n_selected=len(nrows),
        exact_matched_arrays=same,exact_original_row_mapping=True,
        matched_training_weight=n['weight'],
        participation_ratio=dict(region_first=n['participation_ratio'],
                                 matched_baseline=b['participation_ratio']),
        entropy_rank=dict(region_first=n['entropy_rank'],
                          matched_baseline=b['entropy_rank']),
        eigenspectrum_top8=dict(region_first=ln[:8].tolist(),
                                matched_baseline=lb[:8].tolist()),
        coverage=coverage,leading_span_concordance=spans,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),
            NEW/'fit.done.json',OLD/'fit.done.json',
            NEW/'geometry.json',OLD/'geometry.json')},
        scope='Same selected photographs/weights/folds; numerical comparison, not semantic mask certification')
    path=OUT/'complete.json'
    if path.exists():assert json.loads(path.read_text())==report
    else:path.write_text(json.dumps(report,indent=2)+'\n')
    print('matched axis comparison complete',len(nrows),flush=True)


if __name__=='__main__':main()
