#!/usr/bin/env python
"""Independent geometry + caption half refits for the frozen DINO axis frame."""
import argparse
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'graph_pipeline'))
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from explanatory_axes import cli as A, core as C
SPEC=REPO/'v2/dino_axis_characterization_prereg.md'
CERT=REPO/'graph_pipeline/outputs_synthetic/dino_axis_characterization/CERTIFIED.json'


def identity():
    return A.digest({'script':A.sha(__file__),'spec':A.sha(SPEC),'instrument':A.instrument_identity()})


def match(reference,candidate):
    gram=reference.T@candidate
    i,j=linear_sum_assignment(-np.abs(gram))
    C.require(np.array_equal(i,np.arange(reference.shape[1])),'incomplete matching')
    signed=gram[i,j]
    return {'candidate_indices':j,'signed_cosines':signed,'absolute_cosines':np.abs(signed)}


def half_basis(moments,x,p,w,k):
    lam,q=C.eigensystem(moments)
    C.require(lam[k-1]>max(lam[0]*1e-12,1e-15),'null half eigenspace')
    scores=(x-moments.mean)@q[:,:k]
    load,eligible=C.term_loadings(scores,p,w,50)
    r,rotation=C.varimax(load,starts=4)
    basis,_=C.canonicalize(q[:,:k]@r)
    return basis,{'rotation':rotation,'eligible_terms':int(eligible.sum())}


def battery():
    if CERT.exists():CERT.unlink()
    rng=np.random.default_rng(20260923);checks={}
    q=np.linalg.qr(rng.normal(size=(30,6)))[0];perm=rng.permutation(6);sign=rng.choice([-1,1],6)
    ans=match(q,q[:,perm]*sign)
    checks['sign_permutation']=bool(np.allclose(ans['absolute_cosines'],1) and np.array_equal(perm[ans['candidate_indices']],np.arange(6)))
    checks['identity']=bool(np.allclose(match(q,q)['signed_cosines'],1))
    full=np.linalg.qr(rng.normal(size=(30,12)))[0]
    checks['different_subspace']=bool(match(full[:,:6],full[:,6:])['absolute_cosines'].max()<1e-12)
    n=6000;k=3;truth=np.linalg.qr(rng.normal(size=(12,k)))[0]
    latent=rng.laplace(size=(n,k));x=latent@truth.T+rng.normal(scale=.02,size=(n,12))
    p=sparse.csr_matrix(np.c_[latent>0,latent<0]);bases=[]
    for h in (0,1):
        ix=np.arange(n)%2==h;m=C.Moments(12);m.update(x[ix],np.ones(ix.sum()))
        b,_=half_basis(m,x[ix],p[ix],np.ones(ix.sum()),k);bases.append(b)
    checks['planted_half0']=bool(match(truth,bases[0])['absolute_cosines'].min()>.95)
    checks['planted_half1']=bool(match(truth,bases[1])['absolute_cosines'].min()>.95)
    checks['independent_half_agreement']=bool(match(*bases)['absolute_cosines'].min()>.95)
    checks['orthonormal']=bool(all(np.allclose(b.T@b,np.eye(k),atol=1e-10) for b in bases))
    report={'identity':identity(),'passed':all(checks.values()),'checks':checks}
    A.atomic_json(CERT.parent/'battery_report.json',report)
    C.require(report['passed'],'characterization battery failed')
    A.atomic_json(CERT,report);print(json.dumps(report),flush=True)


def run(args):
    cert=json.loads(CERT.read_text());C.require(cert['passed'] and cert['identity']==identity(),'stale characterization certificate')
    A.certificate()
    for stage in ('fit','snapshot',f'semantic_k{args.rank}'):A.require_stage(args.source,stage)
    meta,a,x=A.load_bundle(args.source/'input')
    frame=args.source/f'axes_k{args.rank}.npz';mom=args.source/'moments.npz';cap=args.source/'captions.npz'
    key=A.digest({'identity':identity(),'bundle':meta,'frame':A.identity(frame),'moments':A.identity(mom),'captions':A.identity(cap),'rank':args.rank})
    args.out.mkdir(parents=True,exist_ok=True)
    with A.output_lock(args.out):
        done=args.out/'half_refit.done.json'
        if done.exists():
            old=json.loads(done.read_text());C.require(old['key']==key,'changed half-refit inputs')
            C.require(A.identity(args.out/'half_refit.json')==old['product'],'changed half-refit output')
            print('half-refit receipt verified',flush=True);return
        with np.load(frame) as z:reference=z['basis']
        with np.load(cap) as z:
            pos=z['pos'];p=sparse.csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
        folds=a['folds'][pos];reports=[]
        for h in (0,1):
            hp=args.out/f'half_{h}.npz';rp=args.out/f'half_{h}.json'
            if hp.exists() and rp.exists():
                rep=json.loads(rp.read_text());C.require(rep['key']==key and rep['basis']==A.identity(hp),'changed half checkpoint')
            else:
                print(f'full half refit {h}: eigensystem and semantic orientation',flush=True)
                with np.load(mom) as z:m=C.Moments.restore(z,f'f{h}_')
                ix=folds==h;rows=a['rows'][pos[ix]]
                xx=np.asarray(x[rows],dtype=np.float64)
                basis,details=half_basis(m,xx,p[ix],a['weights'][pos[ix]],args.rank)
                A.atomic_npz(hp,basis=basis,mean=m.mean)
                rep={'key':key,'basis':A.identity(hp),'half':h,'n_geometry':m.count,'n_captioned':int(ix.sum()),
                     **details,**match(reference,basis)}
                A.atomic_json(rp,rep);rep=json.loads(rp.read_text())
            reports.append(rep)
        c=np.array([r['absolute_cosines'] for r in reports]);minimum=c.min(0)
        report={'rank':args.rank,'halves':reports,'minimum_cosine':minimum,
                'screen':{'threshold':.8,'passes':minimum>=.8,'n_pass':int((minimum>=.8).sum()),
                          'standing':'operational descriptive stability screen, not a p-value'},
                'curve':{str(t):int((minimum>=t).sum()) for t in (.5,.6,.7,.75,.8,.85,.9,.95)},
                'scope':'each half independently refits native PCA and semantic rotation; no peer veto'}
        A.atomic_json(args.out/'half_refit.json',report)
        A.atomic_json(done,{'key':key,'product':A.identity(args.out/'half_refit.json')})
        print(json.dumps(A.clean({'minimum_cosines':minimum,'curve':report['curve']})),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['battery','run'])
    ap.add_argument('--source',type=Path,default=REPO/'graph_pipeline/outputs_v2_7b/explanatory_axes_20260923')
    ap.add_argument('--out',type=Path,default=REPO/'graph_pipeline/outputs_v2_7b/explanatory_axes_20260923/characterization')
    ap.add_argument('--rank',type=int,default=64);args=ap.parse_args()
    battery() if args.stage=='battery' else run(args)
