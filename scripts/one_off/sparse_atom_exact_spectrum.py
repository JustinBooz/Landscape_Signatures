#!/usr/bin/env python3
"""Exact spectrum of the full atom-space covariance from the stored Gram matrices.

C = (G - n mu mu^T)/(n-1) in float64 for the grand total and for the two
split halves (folds 0+2 vs 1+3); eigendecomposition with LAPACK 'evr'
(the 'evd' workspace 1+6n+2n^2 overflows the 32-bit LAPACK integer at
n = 32,768 in this LP64 build). Outputs the complete eigenvalue curve, the
top-R loadings in the format the existing pole / transfer / photo consumers
read, the held-out variance curves, split-half axis agreement, principal
angles, and per-cohort transfer statistics computed by algebra. No axis count
or name is chosen; every rank is characterized.

Modes: battery | pilot | run
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg as sl

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off')]
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import sparse_atom_full_gram as G

OUT=G.OUT
STORE=G.STORE
AXES=G.AXES
D=B.M
R_STORE=1024          # loadings kept on disk (all eigenvalues are kept)
R_HALF=1024           # eigenpairs per split half
SUBSPACES=(8,16,32,64,128,256,512)

def covariance(gram,atom_sum,n):
    mu=atom_sum/n
    C=gram/(n-1)
    C-=(n/(n-1))*np.outer(mu,mu)
    return C,mu

def top_eigh(C,r):
    """All eigenvalues (descending) and the top-r eigenvectors via 'evr'."""
    n=C.shape[0]
    w=sl.eigh(C,eigvals_only=True,driver='evr',overwrite_a=False,check_finite=False)
    w_top,V=sl.eigh(C,subset_by_index=[n-r,n-1],driver='evr',overwrite_a=True,check_finite=False)
    order=np.argsort(w)[::-1];w=w[order]
    o=np.argsort(w_top)[::-1];w_top=w_top[o];V=V[:,o]
    assert np.allclose(w[:r],w_top,rtol=1e-8,atol=1e-12)
    return w,V

def principal_angles(A,Bm):
    s=np.linalg.svd(A.T@Bm,compute_uv=False)
    return np.degrees(np.arccos(np.clip(s,-1,1)))

def battery():
    rng=np.random.default_rng(1)
    n=400;d=60
    X=rng.standard_normal((n,d))@np.diag(np.linspace(3,.1,d))
    gram=X.T@X;s=X.sum(0)
    C,mu=covariance(gram,s,n)
    assert np.allclose(C,np.cov(X,rowvar=False),atol=1e-10)
    w,V=top_eigh(C.copy(),8)
    w_ref,V_ref=np.linalg.eigh(C)
    assert np.allclose(w,w_ref[::-1],atol=1e-9) and np.allclose(np.abs(np.sum(V*V_ref[:,::-1][:,:8],0)),1,atol=1e-8)
    a=principal_angles(V[:,:4],V[:,:4]);assert np.allclose(a,0,atol=1e-5)
    b=principal_angles(V[:,:4],V[:,4:8]);assert np.allclose(b,90,atol=1e-5)
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'spectrum_battery.json',dict(complete=True,checks=5,script_sha256=M.sha(__file__)))
    print('exact spectrum battery PASS 5',flush=True)

def pilot():
    """evr vs evd agreement, time and memory at n=16384; the full-size evr workspace query."""
    import resource
    from scipy.linalg import lapack
    n=16384
    rng=np.random.default_rng(2);A=rng.standard_normal((n,n),dtype=np.float64);A=(A@A.T)/n
    report=dict(n=n,threads=os.environ.get('OPENBLAS_NUM_THREADS'))
    t=time.time();w1,V1=sl.eigh(A,driver='evd');report['evd_seconds']=time.time()-t
    t=time.time();w2=sl.eigh(A,eigvals_only=True,driver='evr');report['evr_values_seconds']=time.time()-t
    t=time.time();w3,V3=sl.eigh(A,subset_by_index=[n-1024,n-1],driver='evr');report['evr_top1024_seconds']=time.time()-t
    report['eigenvalue_max_abs_diff']=float(np.abs(w1-w2).max())
    report['top1024_vector_min_abs_cos']=float(np.abs(np.sum(V1[:,-1024:]*V3,0)).min())
    report['max_rss_gb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
    lw=lapack.get_lapack_funcs('syevd_lwork',dtype=np.float64)
    report['dsyevd_lwork_query_n32768']=float(np.asarray(lw(32768,lower=1)[0]))
    report['dsyevd_lwmin_formula_n32768']=1+6*32768+2*32768**2
    report['projection_full_evr_values_minutes']=report['evr_values_seconds']*8/60
    report['projection_full_evr_top1024_minutes']=report['evr_top1024_seconds']*8/60
    M.save(OUT/'spectrum_pilot.json',dict(complete=True,**report,script_sha256=M.sha(__file__)))
    print('exact spectrum pilot',json.dumps(report),flush=True)

def load_sym(path):
    return np.load(path)

def run():
    cert=json.loads((OUT/'spectrum_battery.json').read_text());assert cert['script_sha256']==M.sha(__file__)
    done=json.loads((OUT/'complete.json').read_text());assert done['complete']
    with np.load(STORE/'moments.npz') as z:
        s_tot=z['atom_sum_total'];n_tot=int(z['tokens_total'])
        s_fold=z['atom_sum_fold'];n_fold=z['tokens_fold']
        names=[str(x) for x in z['cohort_names']];s_coh=z['atom_sum_cohort'];n_coh=z['tokens_cohort']
    dest=OUT/'full_exact';dest.mkdir(exist_ok=True)
    mom=json.loads((AXES/'moments_complete.json').read_text())
    trace_cert=float(mom['total_variance'])
    # 1. grand total
    if not (dest/'rayleigh.npz').exists():
        C,mu=covariance(load_sym(STORE/'gram_total_f64.npy'),s_tot,n_tot)
        trace=float(np.trace(C))
        assert abs(trace-trace_cert)/trace_cert<1e-7,(trace,trace_cert)  # certified trace came from float32-product second moments
        t=time.time();w,V=top_eigh(C,R_STORE);dt=time.time()-t;del C
        np.savez(dest/'rayleigh.npz',eigenvalues=w,atom_loadings=V.astype(np.float32),
            residual_relative=0.,explained_fraction=np.cumsum(np.maximum(w,0))/trace)
        M.save(dest/'complete.json',dict(complete=True,rank_search_rung=R_STORE,iteration=0,
            method='exact evr on the one-pass float64 Gram',nonzero_tokens=n_tot,retained_tokens=n_tot,
            full_atom_trace=trace,rayleigh_fraction=float(np.maximum(w[:R_STORE],0).sum()/trace),
            residual_relative=0.,eigh_seconds=dt,result_sha256=M.sha(dest/'rayleigh.npz'),
            ranks_at={str(t_):int(np.flatnonzero(np.cumsum(np.maximum(w,0))/trace>=t_)[0]+1) for t_ in (.5,.75,.9,.95,.99)},
            warning='Exact spectrum; no axis count or names accepted'))
        print('exact spectrum total done',dt,flush=True)
    with np.load(dest/'rayleigh.npz') as z:w=z['eigenvalues'];V=z['atom_loadings'].astype(np.float64)
    trace=float(json.loads((dest/'complete.json').read_text())['full_atom_trace'])
    # 2. split halves (0+2 vs 1+3): held-out variance curves, matched cosines, principal angles.
    halves={'A':(0,2),'B':(1,3)}
    H={}
    for key,folds in halves.items():
        p=dest/f'half_{key}.npz'
        if p.exists():
            with np.load(p) as z:H[key]=dict(w=z['eigenvalues'],V=z['atom_loadings'].astype(np.float64),trace=float(z['trace']),n=int(z['tokens']))
            continue
        gram=load_sym(STORE/f'gram_fold{folds[0]}_f64.npy');gram+=load_sym(STORE/f'gram_fold{folds[1]}_f64.npy')
        s=s_fold[folds[0]]+s_fold[folds[1]];n=int(n_fold[folds[0]]+n_fold[folds[1]])
        C,mu=covariance(gram,s,n);del gram
        tr=float(np.trace(C));t=time.time();wh,Vh=top_eigh(C,R_HALF);dt=time.time()-t;del C
        np.savez(p,eigenvalues=wh,atom_loadings=Vh.astype(np.float32),trace=tr,tokens=n,folds=np.array(folds),eigh_seconds=dt)
        H[key]=dict(w=wh,V=Vh,trace=tr,n=n)
        print('exact spectrum half',key,n,dt,flush=True)
    # held-out curve: variance of half B captured by the top-k axes of half A (needs C_B V_A: rebuild C_B once).
    def heldout(fit,test):
        folds=halves[test]
        gram=load_sym(STORE/f'gram_fold{folds[0]}_f64.npy');gram+=load_sym(STORE/f'gram_fold{folds[1]}_f64.npy')
        s=s_fold[folds[0]]+s_fold[folds[1]];n=int(n_fold[folds[0]]+n_fold[folds[1]])
        C,mu=covariance(gram,s,n);del gram
        Vf=H[fit]['V'][:,:R_HALF]
        cap=np.einsum('ij,ij->j',Vf,C@Vf);del C
        return np.cumsum(cap)/H[test]['trace']
    stab={}
    if not (dest/'split_half.json').exists():
        curveAB=heldout('A','B');curveBA=heldout('B','A')
        VA=H['A']['V'];VB=H['B']['V']
        cos=np.abs(VA.T@VB)
        matched=cos.max(1)[:R_HALF]
        angles={str(k):principal_angles(VA[:,:k],VB[:,:k]).tolist() for k in SUBSPACES}
        gtot=np.abs(V.T@VA).max(1)
        stab=dict(complete=True,halves={k:dict(folds=list(halves[k]),tokens=H[k]['n'],trace=H[k]['trace']) for k in halves},
            heldout_fraction_A_axes_on_B=curveAB.tolist(),heldout_fraction_B_axes_on_A=curveBA.tolist(),
            within_half_fraction_A=(np.cumsum(np.maximum(H['A']['w'][:R_HALF],0))/H['A']['trace']).tolist(),
            within_half_fraction_B=(np.cumsum(np.maximum(H['B']['w'][:R_HALF],0))/H['B']['trace']).tolist(),
            matched_abs_cosine_A_to_B=matched.tolist(),total_axis_best_match_in_A=gtot.tolist(),
            principal_angles_deg=angles,
            note='Characterization at every rank; no cutoff applied')
        M.save(dest/'split_half.json',stab)
        print('exact spectrum split-half done',flush=True)
    # 3. per-cohort transfer by algebra, same keys as the streaming script.
    tdir=OUT/'source_transfer_full_exact';tdir.mkdir(exist_ok=True)
    if not (tdir/'complete.json').exists():
        mu_tot=s_tot/n_tot;sources={}
        for c,name in enumerate(names):
            n=int(n_coh[c])
            if n<2:continue
            C,mu=covariance(load_sym(STORE/f'gram_{name}_f32.npy').astype(np.float64),s_coh[c],n)
            CV=C@V;variance=np.einsum('ij,ij->j',V,CV)
            resid=np.linalg.norm(CV-V*variance,axis=0)/max(np.linalg.norm(C),1e-30)
            shift=(mu-mu_tot)@V;del C,CV
            np.savez(tdir/f'{name}.npz',tokens=n,variance=variance,residual=resid,mean_shift=shift,
                cohort_trace=float(np.trace(covariance(load_sym(STORE/f'gram_{name}_f32.npy').astype(np.float64),s_coh[c],n)[0])))
            sources[name]=dict(tokens=n,eigenvariance=variance.tolist(),source_mean_shift=shift.tolist(),eigen_residual=resid.tolist())
            print('exact spectrum transfer',name,n,flush=True)
        M.save(tdir/'complete.json',dict(complete=True,fit=str(dest/'rayleigh.npz'),fit_sha256=M.sha(dest/'rayleigh.npz'),
            rank_search_rung=R_STORE,sources=sources,precision='cohort Grams stored float32 (~1e-7 relative)',
            note='Algebraic source transfer of the exact axes; no names or counts'))
    M.save(dest/'summary.json',dict(complete=True,tokens=n_tot,trace=trace,
        explained_fraction_at=dict((str(k),float(np.cumsum(np.maximum(w,0))[k-1]/trace)) for k in (8,16,32,64,128,256,512,1024)),
        ranks_at=json.loads((dest/'complete.json').read_text())['ranks_at'],
        split_half=str(dest/'split_half.json'),transfer=str(tdir/'complete.json'),
        script_sha256=M.sha(__file__)))
    print('exact spectrum complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','pilot','run'])
    a=ap.parse_args()
    {'battery':battery,'pilot':pilot,'run':run}[a.mode]()
