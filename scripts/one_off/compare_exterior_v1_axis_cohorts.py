#!/usr/bin/env python3
"""Compare selector and all-eligible masked ViT-L explanatory frames."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import build_exterior_mask_v1 as M
ROOT=M.ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
A=ROOT/'explanatory_axes_20260925';B=ROOT/'explanatory_axes_all_20260925';OUT=ROOT/'explanatory_axes_cohort_comparison_20260925'

def main():
    OUT.mkdir(exist_ok=True)
    g={}
    for name,p in [('selector',A),('all_eligible',B)]:
        meta=json.loads((p/'geometry.json').read_text())
        bundle=json.loads((p/'input/bundle.json').read_text())
        g[name]=dict(rows=int(bundle['n_selected']),test_coverage={str(k):float(meta['coverage']['test']['reconstruction'][k-1]) for k in [16,32,64,128]},
            test_k90=meta['coverage']['test']['K_reconstruction'].get('0.9'),source_report_sha256=M.sha(p/'geometry.json'))
    frames={};kvalues=[16,32,64,128]
    for k in kvalues:
        for p in [A,B]:assert (p/f'semantic_k{k}.done.json').exists()
        with np.load(A/f'axes_k{k}.npz') as a,np.load(B/f'axes_k{k}.npz') as b:
            qa=a['basis'].astype(np.float64);qb=b['basis'].astype(np.float64)
            pa=a['pca_basis'].astype(np.float64);pb=b['pca_basis'].astype(np.float64)
        gram=qa.T@qb;u,s,vt=np.linalg.svd(pa.T@pb)
        ia,ib=linear_sum_assignment(-np.abs(gram))
        a=json.loads((A/f'axes_k{k}.json').read_text())['frames']['semantic']['poles']['test']
        b=json.loads((B/f'axes_k{k}.json').read_text())['frames']['semantic']['poles']['test']
        matches=[]
        for i,j in zip(ia,ib):
            sign=1 if gram[i,j]>=0 else -1
            per={}
            for side in ['positive','negative']:
                peer_side=side if sign>0 else ('negative' if side=='positive' else 'positive')
                ta={x['term'] for x in a[i]['poles'].get(side,{}).get('terms',[])}
                tb={x['term'] for x in b[j]['poles'].get(peer_side,{}).get('terms',[])}
                per[side]=dict(shared=sorted(ta&tb),jaccard=len(ta&tb)/len(ta|tb) if ta|tb else None)
            matches.append(dict(selector_axis=int(i),all_axis=int(j),sign=sign,absolute_direction_cosine=float(abs(gram[i,j])),heldout_terms=per))
        frames[str(k)]=dict(pca_span_cosines=s.tolist(),pca_span_min=float(s.min()),pca_span_median=float(np.median(s)),
            matched_semantic_axis_median=float(np.median([x['absolute_direction_cosine'] for x in matches])),matches=matches)
    M.save(OUT/'comparison.json',dict(complete=True,cohorts=g,frames=frames,inputs={str(p):M.sha(p) for p in [Path(__file__),A/'geometry.json',B/'geometry.json',*[q/f'axes_k{k}.json' for q in [A,B] for k in kvalues]]},scope='Shared native dimensions, distinct selector populations; held-out term agreement descriptive; no automatic semantic naming'))
    print('axis cohort comparison ready',OUT,flush=True)
if __name__=='__main__':main()
