#!/usr/bin/env python3
"""Independent E1 geographic-control replay. Actual use requires root admission.

Covariance eigenvectors give projection bases; singular values are computed only
for the registered SVD numerical-rank gate. No geographic-control module import.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.spatial import cKDTree

ROOT = Path('/home/jubooz/landscape_signatures')
SYSPATH = ROOT/'scripts/landscape_qualification/national'
sys.path.insert(0,str(SYSPATH))
import e3_feasibility_benchmark as loader

SIZES = {'count.npy':640352,'sums.npy':81948800,'lattice.npz':5771206,'membership.npz':140345848}
SHA = {'count.npy':'77d27781fb3205c2122a06e741ede6d15387bac22f49e2b7fcd6914a9433d1d1',
       'sums.npy':'6ba422f3e89cd3fa9d3a4b62a2e890617ccbacedab03b538412b6bd6a7c5ea80',
       'lattice.npz':'51d46fb651480ca7a4cede8ffd8951515cb61fbcc0a00e67515bd00c45a1de94',
       'membership.npz':'0408b1da9806a9027e2353fb81c63e13a53c466119d35a4875a370c8d72b4345'}
HELPER_SHA = '8324ce099d7025f53cbab12296585ee4f0410f052aa8a0e09b0f6bf9842c4920'
CAPACITIES=(39,64); RANKS=(1,4,16,64); READ_CAP=1<<30; OUTPUT_CAP=8<<20


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def blocks(xy):
    return np.floor((xy-np.array([2483.,1072.]))/20.).astype(np.int64)


def nblocks(xy):
    return int(len(np.unique(blocks(xy),axis=0))) if len(xy) else 0


def folds(xy,fold):
    block=blocks(xy)
    labels=(block[:,0]*1000003+block[:,1]*9176)%3
    te=labels==fold
    distances=cKDTree(xy[te]).query(xy,k=1,workers=1)[0]
    return (~te)&(distances>=2.),te


def centers(xy,k,seed):
    rng=np.random.default_rng(seed)
    first=int(rng.integers(len(xy)))
    chosen=[first]
    d=np.einsum('ij,ij->i',xy-xy[first],xy-xy[first])
    for _ in range(1,k):
        j=int(np.argmax(d));chosen.append(j)
        q=xy-xy[j]
        d=np.minimum(d,np.einsum('ij,ij->i',q,q))
    return xy[np.array(chosen,dtype=np.int64)]


def assignment(xy,c):
    # Direct distances, preserving the lowest-index argmin tie rule.
    return np.argmin(np.sum((xy[:,None,:]-c[None,:,:])**2,axis=2),axis=1)


def fit(y):
    if not len(y): return None,None,0
    mu=y.mean(axis=0,dtype=np.float64)
    x=y-mu
    singular=svdvals(x)
    if len(singular) and singular[0]>0:
        tol=np.finfo(np.float64).eps*max(x.shape)*singular[0]
        rank=int(np.count_nonzero(singular>tol))
    else: rank=0
    gram=x.T@x
    evals,vec=eigh(gram,check_finite=False)
    order=np.argsort(evals)[::-1]
    return vec[:,order[:64]],mu,rank


def support(ntrain,ntest,train_xy,test_xy,rank,k):
    out=[]
    if ntrain<k+1: out.append('training_rows_lt_rank_plus_one')
    if ntest<2: out.append('test_rows_lt_two')
    if nblocks(train_xy)<2: out.append('training_has_lt_two_20km_blocks')
    if nblocks(test_xy)<2: out.append('test_has_lt_two_20km_blocks')
    if rank<k: out.append('numerical_rank_below_requested_rank')
    return out


def energy(z,basis):
    p=z@basis
    return float(np.sum(p*p,dtype=np.float64))


def norm2(z):
    return float(np.sum(z*z,dtype=np.float64))


def replay(xy,y,labels,categories,region_constructor=None):
    out=[];regions=[];total_test=0
    for fold in range(3):
        tr,te=folds(xy,fold)
        total_test+=int(te.sum())
        pb,pm,pr=fit(y[tr])
        tf={c:fit(y[tr&(labels==c)]) for c in range(len(categories))}
        for capacity in CAPACITIES:
            seed=fold*1000+900+capacity
            if region_constructor is None:
                cc=centers(xy[tr],capacity,seed)
                train_reg=assignment(xy[tr],cc)
                test_reg=assignment(xy[te],cc)
            else:
                cc,train_reg,test_reg,got_seed=region_constructor(xy[tr],xy[te],fold,capacity)
                if got_seed!=seed: raise AssertionError('generated constructor seed mismatch')
            reg=np.full(len(y),-1,dtype=np.int16)
            reg[tr]=train_reg;reg[te]=test_reg
            gf={g:fit(y[tr&(reg==g)]) for g in range(capacity)}
            rr=[]
            for g in range(capacity):
                gt=tr&(reg==g);ge=te&(reg==g);both=xy[gt|ge]
                rr.append(dict(region=g,center_xy_km=cc[g].tolist(),train_cells=int(gt.sum()),test_cells=int(ge.sum()),
                    train_blocks=nblocks(xy[gt]),test_blocks=nblocks(xy[ge]),
                    observed_bbox_km=([float(both[:,0].min()),float(both[:,1].min()),float(both[:,0].max()),float(both[:,1].max())] if len(both) else None),
                    max_observed_distance_from_center_km=(float(np.linalg.norm(both-cc[g],axis=1).max()) if len(both) else None),
                    numerical_rank=gf[g][2]))
            regions.append(dict(fold=fold,capacity=capacity,seed=seed,regions=rr,
                official_type_train_sizes={str(c):int(np.sum(tr&(labels==c))) for c in range(len(categories))},
                official_type_test_sizes={str(c):int(np.sum(te&(labels==c))) for c in range(len(categories))}))
            for k in RANKS:
                preason=support(int(tr.sum()),int(te.sum()),xy[tr],xy[te],pr,k)
                greason={g:support(int(np.sum(tr&(reg==g))),int(np.sum(te&(reg==g))),xy[tr&(reg==g)],xy[te&(reg==g)],gf[g][2],k) for g in range(capacity)}
                for c in range(len(categories)):
                    tc=tr&(labels==c);ec=te&(labels==c)
                    tb,tm,trank=tf[c]
                    treason=support(int(tc.sum()),int(ec.sum()),xy[tc],xy[ec],trank,k)
                    ix=np.flatnonzero(ec)
                    can=np.array([j for j in ix if not greason[int(reg[j])]],dtype=np.int64)
                    if treason or preason: can=np.array([],dtype=np.int64)
                    ib=nblocks(xy[can])
                    ireason=[]
                    if len(can)<2: ireason.append('intersection_test_cells_below_2')
                    if ib<2: ireason.append('intersection_test_blocks_below_2')
                    eligible=can if not ireason else np.array([],dtype=np.int64)
                    row=dict(fold=fold,capacity=capacity,category=c,rank=k,all_test_cells=int(len(ix)),
                        type_train_cells=int(tc.sum()),type_train_blocks=nblocks(xy[tc]),type_test_blocks=nblocks(xy[ec]),
                        type_numerical_rank=trank,pooled_numerical_rank=pr,type_support_reasons=treason,
                        pooled_support_reasons=preason,geographic_region_reasons_on_type_test={str(g):greason[int(g)] for g in np.unique(reg[ix]) if greason[int(g)]},
                        pre_intersection_support_cell_indices=can.tolist(),pre_intersection_support_cells=int(len(can)),
                        pre_intersection_support_blocks=ib,intersection_support_reasons=ireason,
                        supported_cell_indices=eligible.tolist(),supported_cells=int(len(eligible)),
                        unsupported_cells=int(len(ix)-len(eligible)))
                    if len(eligible):
                        z=y[eligible]-tm
                        e=norm2(z)
                        if e>0:
                            row.update(test_energy=e,type_projection_energy=energy(z,tb[:,:k]),pooled_projection_energy=energy(z,pb[:,:k]))
                            geo=0.;br=[];bs=blocks(xy[eligible]);rg=reg[eligible]
                            for g in np.unique(rg): geo+=energy(z[rg==g],gf[int(g)][0][:,:k])
                            row['geography_projection_energy']=geo
                            for b in np.unique(bs,axis=0):
                                mask=np.all(bs==b,axis=1)
                                zz=z[mask];r=rg[mask];be=0.
                                for g in np.unique(r): be+=energy(zz[r==g],gf[int(g)][0][:,:k])
                                br.append(dict(block_x=int(b[0]),block_y=int(b[1]),cells=int(mask.sum()),test_energy=norm2(zz),
                                    type_projection_energy=energy(zz,tb[:,:k]),geography_projection_energy=be,pooled_projection_energy=energy(zz,pb[:,:k])))
                            row['block_energy_sums']=br;row['supported']=True
                        else:
                            row.update(supported=False,reason=['zero_test_energy'],supported_cell_indices=[],supported_cells=0,unsupported_cells=int(len(ix)))
                    else:
                        row.update(supported=False,reason=treason or preason or ireason or ['no_geographic_region_with_rank_and_fold_support'])
                    out.append(row)
    return out,regions,total_test


def aggregate(rows,k,capacity,total):
    rr=[r for r in rows if r['rank']==k and r['capacity']==capacity and r['supported']]
    e=sum(r['test_energy'] for r in rr);t=sum(r['type_projection_energy'] for r in rr)
    g=sum(r['geography_projection_energy'] for r in rr);p=sum(r['pooled_projection_energy'] for r in rr)
    cats=sorted({r['category'] for r in rr});equal=[]
    for c in cats:
        cr=[r for r in rr if r['category']==c];ce=sum(r['test_energy'] for r in cr)
        if ce>0: equal.append(sum(r['type_projection_energy']-r['geography_projection_energy'] for r in cr)/ce)
    return dict(capacity=capacity,rank=k,supported_type_fold_pairs=len(rr),supported_cells=sum(r['supported_cells'] for r in rr),
        total_fold_assigned_cells=total,unsupported_cells=total-sum(r['supported_cells'] for r in rr),supported_types=len(cats),
        test_energy=e,type_projection_energy=t,geography_projection_energy=g,pooled_projection_energy=p,
        type_fraction=t/e if e>0 else None,geography_fraction=g/e if e>0 else None,pooled_fraction=p/e if e>0 else None,
        type_minus_geography_fraction=(t-g)/e if e>0 else None,type_minus_pooled_fraction=(t-p)/e if e>0 else None,
        geography_minus_pooled_fraction=(g-p)/e if e>0 else None,
        equal_supported_type_minus_geography_fraction=float(np.mean(equal)) if equal else None,
        supported_type_fold_coverage={str(c):sum(r['category']==c for r in rr) for c in cats})


def compare(expected,observed,path='',stats=None):
    if stats is None: stats={'numeric_fields':0,'max_abs':0.,'max_scaled':0.,'exact_fields':0}
    if isinstance(expected,dict):
        if not isinstance(observed,dict) or set(expected)!=set(observed):
            raise AssertionError(f'{path}: keys mismatch {set(expected)^set(observed) if isinstance(observed,dict) else type(observed)}')
        for k in expected: compare(expected[k],observed[k],path+'/'+str(k),stats)
    elif isinstance(expected,list):
        if not isinstance(observed,list) or len(expected)!=len(observed): raise AssertionError(f'{path}: list length mismatch')
        for i,(a,b) in enumerate(zip(expected,observed)): compare(a,b,path+'/'+str(i),stats)
    elif isinstance(expected,float):
        if not isinstance(observed,(int,float)) or not np.isfinite(observed): raise AssertionError(f'{path}: nonfinite/missing')
        err=abs(expected-observed);scaled=err/max(1.,abs(expected),abs(observed))
        stats['numeric_fields']+=1;stats['max_abs']=max(stats['max_abs'],err);stats['max_scaled']=max(stats['max_scaled'],scaled)
        if scaled>2e-7: raise AssertionError(f'{path}: numeric mismatch {expected} vs {observed}, scaled {scaled}')
    else:
        stats['exact_fields']+=1
        if expected!=observed: raise AssertionError(f'{path}: exact mismatch {expected} vs {observed}')
    return stats


def check_result(result,xy,y,labels,categories,region_constructor=None):
    if result.get('ranks')!=list(RANKS) or result.get('capacities')!=list(CAPACITIES):
        raise AssertionError('frozen ranks/capacities mismatch')
    rows,regions,total=replay(xy,y,labels,categories,region_constructor=region_constructor)
    stats={'numeric_fields':0,'max_abs':0.,'max_scaled':0.,'exact_fields':0}
    compare(rows,result['type_fold_rank_records'],'records',stats)
    for row in rows:
        if row['supported']:
            for field in ('test_energy','type_projection_energy','geography_projection_energy','pooled_projection_energy'):
                block_sum=sum(b[field] for b in row['block_energy_sums'])
                if abs(block_sum-row[field])>2e-8*max(1.,abs(row[field])):
                    raise AssertionError(f'block-to-record energy closure: {field}')
    # Production region reports include a prose construction label, omitted here.
    actual_regions=[{k:v for k,v in x.items() if k!='construction'} for x in result['region_reports']]
    compare(regions,actual_regions,'regions',stats)
    ag=[aggregate(rows,k,c,total) for c in CAPACITIES for k in RANKS]
    compare(ag,result['aggregates'],'aggregates',stats)
    identical={}
    for k in RANKS:
        a=[sorted(i for r in rows if r['rank']==k and r['capacity']==c and r['supported'] for i in r['supported_cell_indices']) for c in CAPACITIES]
        identical[str(k)]=a[0]==a[1]
    compare(identical,result['common_support_identical_by_rank'],'capacity_support',stats)
    return stats,len(rows),len(regions)


def actual(args):
    if any(p.is_symlink() or not p.is_file() for p in (args.admission,args.result)):
        raise SystemExit('admission/result regular-file refusal')
    admission=json.loads(args.admission.read_text())
    if admission.get('schema')!='e1_geographic_control_verifier_admission_v1' or admission.get('verifier_sha256')!=digest(__file__) or admission.get('result_sha256')!=digest(args.result) or admission.get('output')!=str(args.output):
        raise SystemExit('root verifier admission mismatch')
    if {k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}!={k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}:
        raise SystemExit('one numerical thread required')
    if digest(SYSPATH/'e3_feasibility_benchmark.py')!=HELPER_SHA: raise SystemExit('loader changed')
    implementation=SYSPATH/'type_direction_geographic_control.py'
    if digest(implementation)!=admission.get('implementation_sha256'):
        raise SystemExit('frozen implementation changed')
    paths={name:(args.fields/name if name!='membership.npz' else args.membership) for name in SIZES}
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size!=SIZES[n] for n,p in paths.items()): raise SystemExit('source stat refusal')
    # Four source traversals include both hashes plus two conservative loader
    # traversals. Result is hashed, parsed, and hashed again for the receipt.
    logical=4*sum(SIZES.values())+3*args.result.stat().st_size+args.admission.stat().st_size+2*implementation.stat().st_size+2*(SYSPATH/'e3_feasibility_benchmark.py').stat().st_size+2*Path(__file__).stat().st_size+2*OUTPUT_CAP
    if logical>READ_CAP: raise SystemExit('read cap refusal')
    if args.output.exists(): raise SystemExit('nonempty/output exists refusal')
    args.output.mkdir(parents=True)
    prestat={n:(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino) for n,p in paths.items()}
    pre={n:digest(p) for n,p in paths.items()}
    if pre!=SHA or admission.get('source_sha256')!=SHA: raise SystemExit('source/admission hash refusal')
    result=json.loads(args.result.read_text())
    if result.get('source_sha256')!=SHA or result.get('implementation_sha256')!=admission.get('implementation_sha256'):
        raise SystemExit('candidate result binding refusal')
    if result.get('helper_sha256',{}).get('e3_feasibility_benchmark.py')!=HELPER_SHA:
        raise SystemExit('candidate helper binding refusal')
    xy,y,labels,categories,pop=loader.load_inputs(args.fields,args.membership)
    if len(y)!=23991 or len(categories)!=39 or result.get('population')!=pop: raise SystemExit('population mismatch')
    start=time.monotonic();cpu=time.process_time()
    stats,nrecords,nregions=check_result(result,xy,y,labels,categories)
    post={n:digest(p) for n,p in paths.items()}
    poststat={n:(p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino) for n,p in paths.items()}
    if post!=pre or poststat!=prestat: raise SystemExit('source changed')
    report={'status':'independent_actual_replay_pass','candidate_result_sha256':digest(args.result),'verifier_sha256':digest(__file__),
        'source_sha256':pre,'records_checked':nrecords,'region_reports_checked':nregions,'comparison':stats,
        'logical_read_upper_bound_bytes':logical,
        'elapsed_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'limitation':'Independent replay of admitted 256-direction summaries, not source-image/native-feature remeasurement; target had prior global fit exposure.'}
    raw=(json.dumps(report,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(raw)>OUTPUT_CAP: raise SystemExit('output cap refusal')
    path=args.output/'verification.json';path.write_bytes(raw)
    if digest(path)!=hashlib.sha256(raw).hexdigest(): raise SystemExit('output readback mismatch')
    print(json.dumps({'path':str(path),'sha256':digest(path),'bytes':len(raw)}))


def selftest():
    # Independent tiny oracle: covariance basis/energy and fixed group centers.
    rng=np.random.default_rng(41)
    x=rng.normal(size=(36,8));xy=np.column_stack((np.arange(36,dtype=float)*21+2483.5,np.arange(36,dtype=float)*3+1072.5))
    b,mu,rank=fit(x)
    _,s,vh=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    assert rank==8
    assert abs(energy(x-mu,b[:,:4])-energy(x-mu,vh[:4].T))<1e-8
    assert np.array_equal(centers(xy,5,939),centers(xy,5,939))
    assert nblocks(xy[[0,1]])==2
    print(json.dumps({'status':'generated_oracle_pass','rank':rank,'max_energy_gap':abs(energy(x-mu,b[:,:4])-energy(x-mu,vh[:4].T))}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--selftest',action='store_true')
    p.add_argument('--result',type=Path);p.add_argument('--admission',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--fields',type=Path,default=loader.DEFAULT_FIELDS);p.add_argument('--membership',type=Path,default=loader.DEFAULT_MEMBERSHIP)
    a=p.parse_args()
    if a.selftest: selftest();return
    if not all((a.result,a.admission,a.output)): raise SystemExit('actual replay requires result, root admission and output')
    actual(a)

if __name__=='__main__': main()
