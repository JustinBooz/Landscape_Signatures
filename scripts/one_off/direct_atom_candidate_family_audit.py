#!/usr/bin/env python3
"""Fixed-panel recall audit of candidate families against a growing union oracle.

Panel: the 768 fixed queries (8 sources x 4 coverage bands). Existing union
members: pooled-127 top-2,000 (wider_k2000.npy) and the width-512 CountSketch
top-1,000 with their exact scores (spatial_union_exact_scores.npy). This script
adds further sketch families (a width-W sketch file, optionally folded to a
narrower width), searches the 768 queries exhaustively on the CPU, exact-scores
only the candidates not already scored, and reports top-50 recall of every
family at every prefix against the exact top-50 within the whole union, per
stratum, per coverage band and overall, plus the proposer-vs-exact score
spread. The registered rule is applied mechanically; nothing else decides.

Modes: add --family NAME --sketch DIR [--fold W]   |   report
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E
import direct_atom_candidate_recall_audit as A
import direct_atom_spatial_countsketch_w as W

OUT=A.OUT
FAM=OUT/'families'
K_SEARCH=1000
PREFIXES=(50,100,150,200,300,500,1000)
RULE=dict(mean=.95,q10=.85,k_max=512)

def load_panel():
    q=np.load(OUT/'queries.npy');strata=json.loads((OUT/'query_strata.json').read_text())['strata']
    return q,strata

def existing_union(q):
    """ids and exact scores already held for the panel: pooled 2000 + sketch512 1000."""
    pool=np.load(OUT/'wider_k2000.npy');sk=np.load(OUT/'spatial_sketch_k1000.npy')
    sc=np.load(OUT/'spatial_union_exact_scores.npy')
    assert pool.shape==(len(q),2000) and sk.shape==(len(q),1000) and sc.shape==(len(q),3000)
    ids=np.concatenate([pool,sk],1)
    return {'pooled':pool,'sketch512':sk},ids,sc

def search_cpu(vec,q,width,fold_to):
    """Exhaustive inner product of the panel queries against every sketch row (CPU, chunked)."""
    n=vec.shape[0]
    Q=np.asarray(vec[q],np.float32)
    if fold_to:Q=W.fold(Q,fold_to)
    best_s=np.full((len(q),K_SEARCH),-np.inf,np.float32);best_i=np.full((len(q),K_SEARCH),-1,np.int32)
    step=250_000
    for a in range(0,n,step):
        b=min(a+step,n);X=np.asarray(vec[a:b],np.float32)
        if fold_to:X=W.fold(X,fold_to)
        s=Q@X.T
        # remove self match
        self_hit=(q[:,None]>=a)&(q[:,None]<b)
        rows=np.flatnonzero(self_hit.any(1))
        s[rows,q[rows]-a]=-np.inf
        k=min(K_SEARCH,b-a)
        part=np.argpartition(-s,k-1,axis=1)[:,:k]
        cs=np.concatenate([best_s,np.take_along_axis(s,part,1)],1)
        ci=np.concatenate([best_i,part.astype(np.int32)+a],1)
        top=np.argpartition(-cs,K_SEARCH-1,axis=1)[:,:K_SEARCH]
        best_s=np.take_along_axis(cs,top,1);best_i=np.take_along_axis(ci,top,1)
        if (a//step)%16==0:print('family search',a,'/',n,flush=True)
    o=np.argsort(-best_s,axis=1)
    return np.take_along_axis(best_i,o,1),np.take_along_axis(best_s,o,1)

def exact_for(q,cand,ids_known,sc_known):
    """Exact kernel scores for cand (len(q) x K); reuse known scores where the id is known."""
    out=np.full(cand.shape,np.nan,np.float32)
    for j in range(len(q)):
        lut=dict(zip(ids_known[j].tolist(),sc_known[j].tolist()))
        out[j]=[lut.get(int(c),np.nan) for c in cand[j]]
    missing=np.isnan(out)
    if missing.any():
        flat=json.loads((F.OUT/'complete.json').read_text())
        original=np.load(A.GEO/'original_row.npy',mmap_mode='r')
        ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
        ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
        val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
        norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r');bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
        energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r');Ksp=E.spatial_kernel();lut=E.half_lut()
        for j in range(len(q)):
            m=np.flatnonzero(missing[j])
            if len(m)==0:continue
            z=A.exact_scores(np.asarray(original[q[j:j+1]],np.int64),original,cand[j:j+1,m],ptr,ix,val,norm,bits,energy,Ksp,lut)
            out[j,m]=z[0]
            if j%64==0:print('family exact',j,'/',len(q),'missing so far',int(missing[:j+1].sum()),flush=True)
    return out

def add(name,sketch_dir,fold_to):
    FAM.mkdir(exist_ok=True)
    q,strata=load_panel()
    sketch_dir=Path(sketch_dir);done=json.loads((sketch_dir/'complete.json').read_text());assert done['complete']
    vec=np.load(sketch_dir/'sketch_f16.npy',mmap_mode='r');width=int(done['width'])
    target=FAM/f'{name}.npz'
    if target.exists():print('family exists',name);return
    cand,prop=search_cpu(vec,q,width,fold_to)
    fams,ids_known,sc_known=existing_union(q)
    for p in sorted(FAM.glob('*.npz')):
        with np.load(p) as z:ids_known=np.concatenate([ids_known,z['ids']],1);sc_known=np.concatenate([sc_known,z['exact']],1)
    exact=exact_for(q,cand,ids_known,sc_known)
    assert np.isfinite(exact).all()
    np.savez(target,ids=cand,proposer=prop,exact=exact,width=width,fold_to=fold_to or 0,
        sketch_sha256=done['sketch_sha256'])
    M.save(FAM/f'{name}.json',dict(complete=True,family=name,sketch=str(sketch_dir),width=width,fold_to=fold_to or 0,
        searched=K_SEARCH,exact_pairs=int(cand.size),sha256=M.sha(target)))
    print('family added',name,width,fold_to,flush=True)

def top50(ids,scores,prefix):
    o=np.argsort(-scores[:prefix],kind='stable');seen=set();out=[]
    for i in o:
        k=int(ids[i])
        if k<0 or k in seen:continue
        seen.add(k);out.append(k)
        if len(out)==50:break
    return set(out)

def report():
    q,strata=load_panel()
    fams,ids_known,sc_known=existing_union(q)
    families={'pooled':(fams['pooled'],sc_known[:,:2000]),'sketch512':(fams['sketch512'],sc_known[:,2000:3000])}
    spread={}
    for p in sorted(FAM.glob('*.npz')):
        with np.load(p) as z:
            families[p.stem]=(z['ids'],z['exact']);ids_known=np.concatenate([ids_known,z['ids']],1);sc_known=np.concatenate([sc_known,z['exact']],1)
            spread[p.stem]=dict(std_proposer_minus_exact_top200=float(np.std(z['proposer'][:,:200]-z['exact'][:,:200])),
                width=int(z['width']),fold_to=int(z['fold_to']))
    recall={f:{str(k):np.zeros(len(q)) for k in PREFIXES} for f in families}
    for j in range(len(q)):
        ref=top50(ids_known[j],sc_known[j],ids_known.shape[1])-{int(q[j])}
        for f,(ids,sc) in families.items():
            for k in PREFIXES:
                if k>ids.shape[1]:recall[f][str(k)][j]=np.nan;continue
                got=top50(ids[j],sc[j],k)-{int(q[j])}
                recall[f][str(k)][j]=len(ref&got)/max(len(ref),1)
    strata_arr=np.array(strata);bands=np.array([s.split('|')[1] for s in strata])
    def summ(v):
        v=v[np.isfinite(v)]
        return dict(mean=float(v.mean()),q10=float(np.quantile(v,.1)),min=float(v.min())) if len(v) else None
    table={}
    for f in families:
        table[f]={}
        for k in PREFIXES:
            v=recall[f][str(k)]
            if not np.isfinite(v).any():continue
            per_stratum={s:summ(v[strata_arr==s]) for s in sorted(set(strata))}
            worst=min(per_stratum.values(),key=lambda d:d['mean'])
            table[f][str(k)]=dict(overall=summ(v),by_band={b:summ(v[bands==b]) for b in sorted(set(bands))},
                per_stratum=per_stratum,worst_stratum_mean=worst['mean'],
                passes_overall=bool(summ(v)['mean']>=RULE['mean'] and summ(v)['q10']>=RULE['q10']),
                passes_every_stratum=bool(all(d['mean']>=RULE['mean'] and d['q10']>=RULE['q10'] for d in per_stratum.values())))
    # rule: smallest K (then cheapest family = narrowest width) passing overall and in every stratum
    order=[]
    for f in families:
        w={'pooled':127,'sketch512':512}.get(f,spread.get(f,{}).get('fold_to') or spread.get(f,{}).get('width',10**9))
        for k in PREFIXES:
            if k<=RULE['k_max'] and str(k) in table[f]:order.append((k,w,f))
    chosen_strict=next(((f,k) for k,w,f in sorted(order) if table[f][str(k)]['passes_every_stratum']),None)
    chosen_overall=next(((f,k) for k,w,f in sorted(order) if table[f][str(k)]['passes_overall']),None)
    M.save(OUT/'family_audit.json',dict(complete=True,queries=len(q),rule=RULE,union_size=int(ids_known.shape[1]),
        families=list(families),spread=spread,table=table,
        selected_every_stratum=chosen_strict,selected_overall=chosen_overall,
        reference='exact top-50 within the union of all listed families (candidate-limited oracle)',
        note='Recall of every family at every prefix is reported; the rule selects, nothing is hidden'))
    print('family audit report',json.dumps(dict(selected_every_stratum=chosen_strict,selected_overall=chosen_overall,
        overall={f:{k:round(table[f][k]['overall']['mean'],4) for k in table[f]} for f in table})),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['add','report'])
    ap.add_argument('--family');ap.add_argument('--sketch');ap.add_argument('--fold',type=int,default=0)
    a=ap.parse_args()
    if a.mode=='add':add(a.family,a.sketch,a.fold or None)
    else:report()
