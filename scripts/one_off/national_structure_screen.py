#!/usr/bin/env python3
"""Exact automated discovery screen, frozen before check-side analysis."""
from pathlib import Path
import argparse, ctypes, hashlib, json, os, subprocess, time
import numpy as np
from threadpoolctl import threadpool_limits
from national_review_workbench import Workbench
from national_pattern_engine import file_sha, write_json, digest
ROOT=Path(__file__).resolve().parents[2]
OUT=Path.home()/'.cache/landscape-signatures/national-structure-20261013'
REG=ROOT/'v2/national_structure_synthesis_registration_20261013.md'
CPP=Path(__file__).with_name('national_structure_counts.cpp')

def kernel(out):
    libpath=out/'counts.so'; sig=out/'counts-build.json'
    binding={'cpp_sha256':file_sha(CPP),'flags':['-O3','-march=native','-shared','-fPIC','-fopenmp']}
    if not sig.exists():
        subprocess.run(['g++',*binding['flags'],str(CPP),'-o',str(libpath)],check=True)
        write_json(sig,dict(binding=binding,binary_sha256=file_sha(libpath)))
    else:
        old=json.loads(sig.read_text());assert old['binding']==binding and old['binary_sha256']==file_sha(libpath)
    lib=ctypes.CDLL(str(libpath)); f=lib.intersections
    f.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    def call(packed,result):
        assert packed.dtype==np.uint64 and packed.flags.c_contiguous and result.dtype==np.uint32 and result.flags.c_contiguous
        f(packed.ctypes.data,result.ctypes.data,packed.shape[0],packed.shape[1],4)
    return call

def packed_bool(m):
    m=np.asarray(m,bool)
    pad=(-m.shape[1])%64
    return np.ascontiguousarray(np.packbits(np.pad(m,((0,0),(0,pad))),axis=1,bitorder='little').view(np.uint64))

def certify(call):
    rng=np.random.default_rng(493); b=rng.random((40,313))<.2;p=packed_bool(b); c=np.zeros((40,40),np.uint32);call(p,c)
    expected=b.astype(np.uint32)@b.astype(np.uint32).T
    assert np.array_equal(c,expected)
    return dict(features=40,observations=313,padding_bits=7,exact=True)

def consolidate(inter,n,threshold):
    reps=[]; mapping=[]
    for i in range(len(n)):
        if reps:
            union=n[i]+n[reps]-inter[i,reps]
            jac=np.divide(inter[i,reps],union,out=np.zeros(len(reps),float),where=union>0)
            matches=np.flatnonzero(jac>=threshold)
        else: matches=[]
        if len(matches):
            r=reps[int(matches[0])];mapping.append((r,float(jac[int(matches[0])])))
        else:reps.append(i);mapping.append((i,1.))
    return reps,mapping

def run(out):
    out.mkdir(parents=True,exist_ok=True); started=time.monotonic();call=kernel(out); test=certify(call)
    app=Workbench();e=app.patterns();e._prepare();m=2*e.d;rows=np.flatnonzero(e.discovery);n=len(rows)
    binding=dict(model=e.provenance,registration_sha256=file_sha(REG),thresholds=e.thresholds_hash,split=e.split_info,strata=e.strata_info,primary_tail=.1,feature_index='2*zero_based_axis + (0=low,1=high)',cpp_sha256=file_sha(CPP))
    if (out/'SCREEN_COMPLETE.json').exists():
        done=json.loads((out/'SCREEN_COMPLETE.json').read_text());assert done['binding']==binding;print('SCREEN reused',flush=True);return
    write_json(out/'BINDING.json',binding);write_json(out/'CATALOG.json',e.catalog())
    bits=np.lib.format.open_memmap(out/'discovery_bits.npy',mode='w+',dtype=np.uint64,shape=(m,(n+63)//64))
    scount=np.zeros((m,e.n_strata),np.int64);ns=np.bincount(e.strata[rows],minlength=e.n_strata)
    for start in range(0,e.d,32):
        cols=np.arange(start,min(start+32,e.d)); x=np.asarray(e.x[np.ix_(rows,cols)])
        for j,a in enumerate(cols):
            for pole in (0,1):
                mask=x[:,j]<=e.thresholds[1,pole,a] if pole==0 else x[:,j]>=e.thresholds[1,pole,a]
                bits[2*a+pole]=packed_bool(mask[None,:])[0]
                scount[2*a+pole]=np.bincount(e.strata[rows][mask],minlength=e.n_strata)
    bits.flush();np.save(out/'discovery_stratum_counts.npy',scount);np.save(out/'discovery_stratum_n.npy',ns)
    print('Packed all 4224 poles',round(time.monotonic()-started,2),flush=True)
    count=np.lib.format.open_memmap(out/'discovery_intersections.npy',mode='w+',dtype=np.uint32,shape=(m,m))
    ts=time.monotonic();call(bits,count);count.flush();pair_seconds=time.monotonic()-ts
    print('All feature pair intersections',round(pair_seconds,2),flush=True)
    with threadpool_limits(limits=4): expected=(scount/np.where(ns>0,ns,1))@scount.T
    np.save(out/'discovery_expected.npy',expected)
    score=count.astype(np.float64)-expected
    eligible=(count>=100)&(count>=1.25*expected)&(score>0)
    for a in range(e.d):eligible[2*a:2*a+2,2*a:2*a+2]=False
    eligible_upper=np.triu(eligible,1)
    scores=np.where(eligible,score,-np.inf);best=np.argmax(scores,axis=1)
    nominations=sorted({tuple(sorted((i,int(j)))) for i,j in enumerate(best) if np.isfinite(scores[i,j])},key=lambda ij:(-score[ij],ij))
    write_json(out/'POLE_COVERAGE.json',[dict(feature=i,axis=i//2,pole='high' if i%2 else 'low',partner=int(best[i]) if np.isfinite(scores[i,best[i]]) else None) for i in range(m)])
    del scores,eligible_upper
    joint=np.ascontiguousarray(np.array([bits[i]&bits[j] for i,j in nominations],dtype=np.uint64))
    inter=np.empty((len(nominations),len(nominations)),np.uint32);call(joint,inter);jcounts=np.diag(inter).copy()
    maps={};reps={}
    for threshold in (.7,.8,.9): reps[str(threshold)],maps[str(threshold)]=consolidate(inter,jcounts,threshold)
    pairs=[]
    for k,(i,j) in enumerate(nominations):
        cond=e._frozen_conditions([dict(axis=i//2,pole='high' if i%2 else 'low'),dict(axis=j//2,pole='high' if j%2 else 'low')],.1)
        pairs.append(dict(nomination_index=k,features=[i,j],conditions=cond,discovery_count=int(count[i,j]),discovery_expected=float(expected[i,j]),discovery_lift=float(count[i,j]/expected[i,j]),discovery_excess=float(score[i,j]),representative_index=maps['0.8'][k][0],jaccard_to_representative=maps['0.8'][k][1]))
    # This immutable definition precedes any check-side pair counts or diagnostics.
    frozen=dict(binding=binding,screen=dict(total_distinct_axis_pairs=2*e.d*(e.d-1),eligible_pairs=int(np.triu(eligible,1).sum()),minimum_joint=100,minimum_lift=1.25,nomination_rule='Best positive excess pair per pole; union; descending excess',nominated_pairs=len(pairs),represented_poles=int(np.isfinite(np.max(np.where(eligible,score,-np.inf),axis=1)).sum())),pairs=pairs,representatives=reps['0.8'],dedup_sensitivity={k:len(v) for k,v in reps.items()},dedup_maps={k:maps[k] for k in maps},frozen_before_check=True)
    frozen['definition_sha256']=digest(frozen)
    write_json(out/'NOMINATIONS.json',frozen)
    np.save(out/'nominated_joint_intersections.npy',inter)
    # Direct Python checks independent of the C++ bit arithmetic and matrix baseline.
    rng=np.random.default_rng(321);checks=[]
    for z in rng.choice(len(pairs),size=min(30,len(pairs)),replace=False):
        p=pairs[int(z)]; masks=e._masks(p['conditions']);actual=int((masks[0]&masks[1]&e.discovery).sum())
        exp=sum(int((masks[0]&e.discovery&(e.strata==s)).sum())*int((masks[1]&e.discovery&(e.strata==s)).sum())/int((e.discovery&(e.strata==s)).sum()) for s in range(e.n_strata) if (e.discovery&(e.strata==s)).any())
        assert actual==p['discovery_count'] and abs(exp-p['discovery_expected'])<1e-7
        checks.append(dict(pair=p['features'],count=actual,expected_error=abs(exp-p['discovery_expected'])))
    done=dict(complete=True,binding=binding,producer_sha256=file_sha(__file__),kernel_test=test,independent_checks=checks,pair_seconds=pair_seconds,total_seconds=time.monotonic()-started,screen=frozen['screen'],dedup_sensitivity=frozen['dedup_sensitivity'],definition_sha256=frozen['definition_sha256'])
    write_json(out/'SCREEN_COMPLETE.json',done);print(json.dumps({k:done[k] for k in ('screen','dedup_sensitivity','pair_seconds','total_seconds')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);a=p.parse_args();run(a.out)
