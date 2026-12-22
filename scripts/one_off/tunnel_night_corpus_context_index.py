#!/usr/bin/env python3
"""Resumable whole-corpus measured tunnel/night atom activation burden."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import ROOT,sha

GP=ROOT/'graph_pipeline';SEP=GP/'outputs_v2_7b/landscape_content_separation_20260923'
POOLED=SEP/'pooled_region_responses';FLAGS=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/atoms.parquet'
OUT=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
SPEC=ROOT/'v2/tunnel_night_corpus_context_index_20260924.md';N=16576564

def identity(p):
    p=Path(p);s=p.stat();return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def atomic(p,obj):
    q=p.with_suffix('.tmp.json');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p)

def masses(indptr,indices,data,observed,tunnel,night):
    n=len(indptr)-1;assert len(observed)==n and indptr[0]==0 and indptr[-1]==len(indices)==len(data)
    assert np.all(np.diff(indptr)>=0) and np.isfinite(data).all() and (data>=0).all()
    assert ((indices>=0)&(indices<len(tunnel))).all()
    rid=np.repeat(np.arange(n),np.diff(indptr))
    tm=tunnel[indices];nm=night[indices]
    total=np.bincount(rid,weights=data,minlength=n)
    t_mass=np.bincount(rid[tm],weights=data[tm],minlength=n)
    n_mass=np.bincount(rid[nm],weights=data[nm],minlength=n)
    t_count=np.bincount(rid[tm],minlength=n);n_count=np.bincount(rid[nm],minlength=n)
    out=np.full((n,4),np.nan,np.float32);valid=np.asarray(observed,bool)&(total>0)
    out[valid,0]=t_mass[valid]/total[valid];out[valid,1]=n_mass[valid]/total[valid]
    out[valid,2]=t_count[valid];out[valid,3]=n_count[valid]
    assert np.nanmin(out[:,:2])>=0 if valid.any() else True
    assert np.nanmax(out[:,:2])<=1+1e-6 if valid.any() else True
    return out,valid

def battery():
    ip=np.array([0,2,3,3,4]);ix=np.array([0,1,2,1]);data=np.array([1.,2.,3.,4.]);obs=np.array([1,1,0,1],bool)
    t=np.array([False,True,True]);n=np.array([True,False,True]);x,v=masses(ip,ix,data,obs,t,n)
    assert np.array_equal(v,[True,True,False,True])
    assert np.allclose(x[v,0],[2/3,1.,1.]) and np.allclose(x[v,1],[1/3,1.,0.])
    assert np.array_equal(x[v,2],[1,1,1]) and np.array_equal(x[v,3],[1,1,0])
    assert np.isnan(x[2]).all()
    try:
        masses(ip,ix,np.array([1.,-2.,3.,4.]),obs,t,n)
    except AssertionError:
        pass
    else:
        raise AssertionError('negative coefficient accepted')
    try:
        masses(ip,ix,data,np.array([1,1,1],bool),t,n)
    except AssertionError:
        pass
    else:
        raise AssertionError('misaligned observed rows accepted')
    return dict(flagged_mass='pass',overlapping_flags='pass',zero_observed='pass',counts='pass',negative_refused='pass',alignment_refused='pass')

def contract():
    checks=battery();flagrec=json.loads((FLAGS.parent/'complete.json').read_text())
    assert flagrec['complete'] and sha(FLAGS)==flagrec['products']['atoms.parquet']
    flags=pd.read_parquet(FLAGS).sort_values('atom')
    assert len(flags)==32768 and np.array_equal(flags.atom.to_numpy(),np.arange(32768))
    paths=sorted((POOLED/'parts').glob('*.means.npz'));assert len(paths)==2028
    return paths,flags.tunnel_both_same_route.to_numpy(bool),flags.night_both_same_route.to_numpy(bool),dict(
        n=N,parts=len(paths),checks=checks,flags_sha256=sha(FLAGS),flag_receipt_sha256=sha(FLAGS.parent/'complete.json'),
        pooled_contract_sha256=sha(POOLED/'contract.json'),script_sha256=sha(__file__),spec_sha256=sha(SPEC))

def run():
    paths,tunnel,night,c=contract();OUT.mkdir(exist_ok=True,parents=True);(OUT/'parts').mkdir(exist_ok=True)
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==c,'Stale corpus-context contract'
    else:atomic(cp,c)
    for j,p in enumerate(paths,1):
        dst=OUT/'parts'/p.name.replace('.means.npz','.npz');receipt=dst.with_suffix('.done.json');ident=identity(p)
        if receipt.exists():
            assert dst.exists(),'Missing output with receipt'
            r=json.loads(receipt.read_text());assert r['source']==ident and r['contract_sha256']==sha(cp)
            assert r['output_sha256']==sha(dst),'Corrupt saved part'
        else:
            assert not dst.exists(),'Output without receipt'
            with np.load(p,allow_pickle=False) as z:
                gi=z['global_index'].astype(np.int64);ip=z['indptr'];ix=z['indices'].astype(np.int64);data=z['data'].astype(np.float64);obs=z['response_observed'].astype(bool)
            assert len(gi)>0 and np.array_equal(gi,np.arange(gi[0],gi[0]+len(gi)))
            x,valid=masses(ip,ix,data,obs,tunnel,night)
            assert identity(p)==ident
            tmp=dst.with_suffix('.tmp.npz');np.savez(tmp,global_index=gi,values=x,defined=valid)
            os.replace(tmp,dst)
            atomic(receipt,dict(source=ident,contract_sha256=sha(cp),output_sha256=sha(dst),row0=int(gi[0]),rows=len(gi),defined=int(valid.sum())))
        if j%100==0:print('Context parts',j,'/',len(paths),flush=True)
    target=OUT/'scores.npy'
    if target.exists():
        arr=np.load(target,mmap_mode='r+');assert arr.shape==(N,4) and arr.dtype==np.float32
    else:arr=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(N,4))
    covered=np.zeros(N,bool);defined=0
    for p in paths:
        src=OUT/'parts'/p.name.replace('.means.npz','.npz');r=json.loads(src.with_suffix('.done.json').read_text())
        assert sha(src)==r['output_sha256'] and r['contract_sha256']==sha(cp)
        with np.load(src,allow_pickle=False) as z:gi=z['global_index'];values=z['values'];valid=z['defined']
        assert len(gi)==r['rows'] and len(values)==len(gi) and not covered[gi].any()
        covered[gi]=True;arr[gi]=values;defined+=int(valid.sum())
    assert covered.all();arr.flush()
    qs={}
    for i,name in enumerate(['tunnel_share','night_share']):
        x=np.asarray(arr[:,i]);finite=np.isfinite(x);qs[name]=dict(defined=int(finite.sum()),
            q10=float(np.quantile(x[finite],.1)),median=float(np.quantile(x[finite],.5)),q90=float(np.quantile(x[finite],.9)))
    atomic(OUT/'complete.json',dict(complete=True,rows=N,defined=defined,parts=len(paths),
        contract_sha256=sha(cp),scores_sha256=sha(target),quantiles=qs,
        columns=['tunnel_share','night_share','tunnel_active_atoms','night_active_atoms'],
        scope='All-row atom-motif burden index; undefined rows retained; no image classification or filtering.'))
    print('Full corpus context index complete',N,'rows',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');a=ap.parse_args()
    if a.check:print(json.dumps(battery()))
    else:run()
